"""The transcript of a podcast clip (ported from the old app's podcast/pipeline.py).

    find the episode → publisher transcript, or: download audio → 16 kHz WAV →
    Qwen3-ASR (primed with the show's dictionary and notes) → senko speakers →
    Claude glossary + edit → Claude article

Same stages, constants and models as the old app. What changed is the I/O:
the job's state goes out as progress notifications instead of `item["transcript"]`,
and nothing is written to the library: the result is a ProcessResult with
transcript.json and article.md as attachments (docs/plugins/podcast.md).

Machine-local working files live in the job's cache_dir (the core keeps it per
clip): the audio and WAV while recognition runs (deleted after), then the raw
recognition and speakers (kept, so `redo: polish` can redo the editing without
recognising the audio again) and a copy of the last transcript (for
`redo: article`).
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
import time
import wave
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

import httpx

from jxplugin_shared import Job, PluginError
from jxplugin_shared import claude as claude_mod

from . import dictionary, polish
from . import episode as pp

log = logging.getLogger("jxplugin.podcast")

STAGES = {
    "resolve": "查找单集",
    "download": "下载音频",
    "asr": "语音识别",
    "diarize": "区分说话人",
    "fetch": "读取节目方文字稿",
    "glossary": "整理术语和说话人",
    "edit": "精修文字稿",
    "article": "改写成文章",
    "done": "完成",
}
MAX_AUDIO = 2 * 1024 ** 3
TRANSCRIPT = "transcript.json"
ARTICLE = "article.md"


def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class Progress:
    """Stage + fraction reporting, with the old app's Chinese stage labels as the message."""

    def __init__(self, job: Job):
        self.job = job
        self.stage = "resolve"

    def set(self, stage: str, frac: float | None = None) -> None:
        self.stage = stage
        self.job.progress(stage, frac, STAGES.get(stage, stage))

    async def progress(self, frac: float) -> None:
        self.job.progress(self.stage, frac, STAGES.get(self.stage, self.stage))


# ---- audio ----------------------------------------------------------------------

async def download(client: httpx.AsyncClient, url: str, dest: Path, prog: Progress) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    part = dest.with_suffix(dest.suffix + ".part")
    async with client.stream("GET", url, headers={"User-Agent": pp.UA_DESKTOP}, timeout=60,
                             follow_redirects=True) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length") or 0)
        n = 0
        with open(part, "wb") as f:
            async for chunk in r.aiter_bytes(1 << 20):
                n += len(chunk)
                if n > MAX_AUDIO:
                    raise PluginError("media.too_large", "音频超过 2 GB")
                f.write(chunk)
                if total:
                    await prog.progress(n / total)
    os.replace(part, dest)
    return dest


def to_wav(src: Path | str, dst: Path) -> float:
    """Any audio → 16 kHz mono 16-bit WAV (what both models want). Returns seconds."""
    import av

    if dst.exists() and dst.stat().st_size > 44:
        with wave.open(str(dst)) as w:
            return w.getnframes() / w.getframerate()
    tmp = dst.with_suffix(".part.wav")
    frames = 0
    with av.open(str(src)) as c, wave.open(str(tmp), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        rs = av.AudioResampler(format="s16", layout="mono", rate=16000)
        for f in c.decode(audio=0):
            for g in rs.resample(f):
                b = g.to_ndarray().tobytes()
                frames += len(b) // 2
                w.writeframes(b)
        for g in rs.resample(None):
            b = g.to_ndarray().tobytes()
            frames += len(b) // 2
            w.writeframes(b)
    os.replace(tmp, dst)
    return frames / 16000


def ml_command(*args: str) -> list[str]:
    script = os.environ.get("JXPLUGIN_PODCAST_ML")  # tests: a stand-in for the models
    return [sys.executable, script, *args] if script else [sys.executable, "-m", "jxplugin_podcast.ml", *args]


async def run_ml(args: list[str], timeout: float, prog: Progress) -> None:
    p = await asyncio.create_subprocess_exec(*ml_command(*args), stdout=asyncio.subprocess.PIPE,
                                             stderr=asyncio.subprocess.PIPE)
    prog.job.track(p)
    err_tail: list[bytes] = []

    async def read_err():
        async for line in p.stderr:
            err_tail.append(line)
            del err_tail[:-20]

    async def read_out():
        async for line in p.stdout:
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(ev, dict) and "progress" in ev:
                await prog.progress(float(ev["progress"]))

    try:
        await asyncio.wait_for(asyncio.gather(read_out(), read_err(), p.wait()), timeout)
    except TimeoutError:
        p.kill()
        raise RuntimeError(f"{args[0]} 超时")
    except asyncio.CancelledError:
        p.kill()
        raise
    finally:
        prog.job.untrack(p)
    if p.returncode:
        tail = b"".join(err_tail).decode(errors="replace").strip().splitlines()
        raise RuntimeError(f"{args[0]} 失败：{tail[-1] if tail else p.returncode}")


def asr_context(title: str | None, pod: dict, d: dict) -> str:
    """Words to prime speech recognition with: confirmed spellings, people, show notes."""
    words = dictionary.vocabulary(d) + [p["name"] for p in pod.get("persons") or [] if p.get("name")]
    notes = pp.notes_plain(pod.get("notes") or "")
    head = " ".join(dict.fromkeys(w for w in words if w))
    return (head + "\n" + (title or "") + "\n" + notes)[:1500].strip()


# ---- the run ---------------------------------------------------------------------

def hints_of(job: Job) -> dict:
    """The page adapter's findings (ClipDraft.extra podcast.*, notes, title, date)."""
    h = {k: job.extra(k) for k in ("podcast.source", "podcast.audio_url", "podcast.show", "podcast.show_id",
                                   "podcast.episode_id", "podcast.feed_url", "podcast.guid", "podcast.duration_s",
                                   "podcast.cover_url", "podcast.hosts", "podcast.paid")}
    h["notes_md"] = job.draft.get("markdown") or ""
    h["title"] = job.clip.get("title") or job.draft.get("title")
    h["published_at"] = job.clip.get("published_at") or job.draft.get("published_at")
    return {k: v for k, v in h.items() if v not in (None, "", [])}


async def find_episode(job: Job, client: httpx.AsyncClient) -> dict:
    try:
        return await pp.parse(job.url, client, hints_of(job))
    except PermissionError as e:
        raise PluginError("extract.not_supported", str(e)) from e
    except ValueError as e:
        raise PluginError("extract.not_supported" if "不认识" in str(e) or "单集" in str(e)
                          else "extract.no_content", str(e)) from e


async def run(job: Job, client: httpx.AsyncClient | None = None) -> dict:
    """The whole job → ProcessResult. options.redo: "all" (speech recognition again),
    "polish" (reuse it; picks up the dictionary), "article" (only the rewrite). Without
    it, whatever the cache already has (an earlier failed run) is reused."""
    own = client is None
    client = client or httpx.AsyncClient(timeout=60, follow_redirects=True)
    polish.JOB = job
    claude_mod.CALLS.clear()
    try:
        return await _run(job, client, job.options.get("redo") or "")
    finally:
        polish.JOB = None
        if own:
            await client.aclose()


async def _run(job: Job, client: httpx.AsyncClient, redo: str) -> dict:
    prog = Progress(job)
    prog.set("resolve")
    parsed = await find_episode(job, client)
    pod = parsed["podcast"]
    if not pod.get("audio_url"):
        raise PluginError("extract.no_content", "没有音频地址")
    d = dictionary.load((job.options.get("dictionary") or None), pod.get("show"))
    meta = {"show": pod.get("show"), "title": parsed.get("title"), "notes": pod.get("notes") or "",
            "chapters": pod.get("chapters") or []}
    cache = job.cache_dir
    stats: dict = {}

    old = _read_json(cache / TRANSCRIPT)
    if redo == "article" and old and old.get("paragraphs"):
        article, article_meta = await _article(prog, old, meta, stats)
        old["stats"] = {**(old.get("stats") or {}), **stats, "claude": claude_mod.usage_summary()}
        return _result(job, parsed, old, article, article_meta)

    lang = polish.lang_of((parsed.get("title") or "") + (pod.get("notes") or ""))
    source = "asr"
    units = None
    if pod.get("transcript"):
        prog.set("fetch")
        try:
            r = await client.get(pod["transcript"]["url"], timeout=60)
            r.raise_for_status()
            units = polish.cue_units(r.text, pod["transcript"].get("type") or pod["transcript"]["url"])
            source = "publisher"
        except (httpx.HTTPError, ValueError, KeyError) as e:
            log.warning("publisher transcript failed for %s: %s", job.id, e)
            units = None

    if not units:
        if redo == "all":
            for name in ("asr.json", "diar.json"):
                (cache / name).unlink(missing_ok=True)
        ext = Path(urlparse(pod["audio_url"]).path).suffix.lower() or ".mp3"
        audio = cache / f"audio{ext if len(ext) <= 5 else '.mp3'}"
        wav = cache / "audio.wav"
        if not (cache / "asr.json").exists() or not (cache / "diar.json").exists():
            prog.set("download", 0)
            t = time.time()
            if urlparse(pod["audio_url"]).path.lower().endswith(".m3u8"):  # a stream: PyAV reads it itself
                seconds = await asyncio.to_thread(to_wav, pod["audio_url"], wav)
            else:
                await download(client, pod["audio_url"], audio, prog)
                seconds = await asyncio.to_thread(to_wav, audio, wav)
            stats["download_seconds"] = round(time.time() - t)
        else:
            seconds = pod.get("duration") or 3600
        stats["audio_seconds"] = round(seconds)
        if not (cache / "asr.json").exists():
            prog.set("asr", 0)
            t = time.time()
            await run_ml(["asr", str(wav), str(cache / "asr.json"), "--context",
                          asr_context(parsed.get("title"), pod, d),
                          "--language", "Chinese" if lang == "zh" else "English"],
                         timeout=600 + seconds * 0.5, prog=prog)
            stats["asr_seconds"] = round(time.time() - t)
        if not (cache / "diar.json").exists():
            prog.set("diarize")
            t = time.time()
            try:
                await run_ml(["diarize", str(wav), str(cache / "diar.json")], timeout=600 + seconds * 0.2,
                             prog=prog)
            except RuntimeError as e:  # without speakers the transcript is still useful
                log.warning("diarization failed for %s: %s", job.id, e)
                (cache / "diar.json").write_text("[]")
            stats["diarize_seconds"] = round(time.time() - t)
        # Audio is big; the raw recognition and speakers stay, enough to redo the editing.
        for f in cache.glob("audio*"):
            f.unlink(missing_ok=True)
        asr = json.loads((cache / "asr.json").read_text())
        diar = json.loads((cache / "diar.json").read_text())
        lang = polish.lang_of(asr.get("text") or "") if asr.get("text") else lang
        units = polish.asr_units(asr, diar)
    if not units:
        raise PluginError("extract.no_content", "没有识别出文字")
    for u in units:
        u["text"] = dictionary.apply(u["text"], d)

    prog.set("glossary")
    t = time.time()
    g = await polish.glossary(units, meta["notes"], d, lang, pod.get("persons") or [])
    stats["glossary_seconds"] = round(time.time() - t)
    (cache / "glossary.json").write_text(json.dumps(g, ensure_ascii=False, indent=1))

    prog.set("edit", 0)
    t = time.time()
    paras = await polish.edit(units, g, lang, on_progress=prog.progress)
    stats["edit_seconds"] = round(time.time() - t)
    for p in paras:
        p["text"] = dictionary.apply(p["text"], d)

    tr = {
        "schema_version": 1,
        "version": 1,
        "kind": "podcast",
        "lang": lang,
        "source": source,
        "models": {"asr": None if source != "asr" else os.environ.get("JXPLUGIN_ASR_MODEL", "Qwen3-ASR-1.7B-8bit"),
                   "glossary": polish.GLOSSARY_MODEL, "edit": polish.EDIT_MODEL},
        "glossary": {k: g.get(k) for k in ("terms", "speakers", "speaker_map", "number_style")},
        "created_at": now_iso(),
        "paragraphs": paras,
    }
    article, article_meta = await _article(prog, tr, meta, stats)
    tr["models"]["article"] = polish.ARTICLE_MODEL
    tr["stats"] = {**stats, "claude": claude_mod.usage_summary()}
    (cache / TRANSCRIPT).write_text(json.dumps(tr, ensure_ascii=False, indent=1), encoding="utf-8")
    return _result(job, parsed, tr, article, article_meta)


async def _article(prog: Progress, tr: dict, meta: dict, stats: dict) -> tuple[str, dict]:
    prog.set("article", 0)
    t = time.time()
    text = await polish.article(tr["paragraphs"], meta, tr.get("glossary") or {}, tr.get("lang") or "zh",
                                on_progress=prog.progress)
    stats["article_seconds"] = round(time.time() - t)
    return text, {"file": ARTICLE, "model": polish.ARTICLE_MODEL, "created_at": now_iso(), "chars": len(text)}


def _read_json(p: Path) -> dict | None:
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _result(job: Job, parsed: dict, tr: dict, article: str, article_meta: dict) -> dict:
    """ProcessResult: text = show notes + edited transcript; transcript.json and article.md attached."""
    pod = parsed["podcast"]
    (job.workdir / TRANSCRIPT).write_text(json.dumps(tr, ensure_ascii=False, indent=1), encoding="utf-8")
    (job.workdir / ARTICLE).write_text(article, encoding="utf-8")
    author = {"name": pod.get("show") or None}
    page_author = job.clip.get("author") or job.draft.get("author") or {}
    url = page_author.get("url") or pod.get("feed_url")
    if url:
        author["url"] = url
    if page_author.get("avatar_url"):
        author["avatar_url"] = page_author["avatar_url"]
    extra = {
        "podcast.source": pod.get("source"),
        "podcast.show": pod.get("show"),
        "podcast.show_key": pod.get("show_key"),
        "podcast.audio_url": pod.get("audio_url"),
        "podcast.duration_s": pod.get("duration"),
        "podcast.feed_url": pod.get("feed_url"),
        "podcast.guid": pod.get("guid"),
        "podcast.episode_id": pod.get("episode_id"),
        "podcast.link": pod.get("link"),
        "podcast.persons": pod.get("persons") or [],
        "podcast.chapters": [{"start_s": int(t), "title": title} for t, title in pod.get("chapters") or []],
        "podcast.transcript_source": tr.get("source"),
        "podcast.article": article_meta,
    }
    job.progress("done", 1.0, f"{len(tr['paragraphs'])} 段文字稿，改写稿 {article_meta['chars']} 字")
    out = {
        "title": parsed.get("title"),
        "text": pp.render_body(pod, tr["paragraphs"]),
        "author": author,
        "media": parsed.get("media") and [{"url": m["url"], "type": "image"} for m in parsed["media"]] or [],
        "attachments": [{"name": TRANSCRIPT, "path": TRANSCRIPT}, {"name": ARTICLE, "path": ARTICLE}],
        "comments": [],
        "extra": {k: v for k, v in extra.items() if v is not None},
        "parser": pp.PARSER,
    }
    if parsed.get("published_at"):
        out["published_at"] = parsed["published_at"]
    return out
