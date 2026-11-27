"""YouTube videos as an article: the transcript, with a few key frames.

Ported from the old app's parsers/youtube.py: same behaviour and the same tuned
constants. What changed is only the I/O: frames are written as files under the
job's workdir (`files/frame-<ms>.jpg`) instead of an in-memory fetcher, and the
result is the plugin's ProcessResult (see plugin.py, docs/plugins/youtube.md).

The clip keeps the video's captions as text, in paragraphs under the
chapters' headings, with a picture only where the video shows something worth
seeing (a slide, a chart, a quoted article it lingers on), about one every
two or three minutes. The readers play the
video itself from YouTube (an embedded player); the clip never keeps the video.

yt-dlp reads the page (title, channel, chapters, caption tracks) and downloads
a video-only file of at most 720p into a temporary folder; PyAV decodes it to
pick the frames, and the folder is removed as soon as the frames are chosen.
A video with no captions still gets its frames and description.
"""

from __future__ import annotations

import io
import json
import logging
import os
import re
import threading
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple
from urllib.parse import parse_qs, urlparse

from PIL import Image, ImageChops, ImageFilter, ImageStat

log = logging.getLogger("jxplugin.youtube")

ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")

# Paragraphs (see paragraphs).
PARA_MIN = 150        # characters before a paragraph may end at a sentence end or pause
PARA_MAX = 280        # characters after which it ends at the next line anyway
PAUSE = 2.5           # seconds of silence between lines that count as a pause

# Frame picking (see pick_frames).
SAMPLE_EVERY = 0.5    # seconds between the small frames compared
THUMB = (64, 36)      # size they are compared at
CHANGE = 0.12         # mean difference from the last kept frame that starts a new section
SETTLE = 0.02         # motion under this between samples: the picture has settled
SETTLE_WAIT = 3.0     # take the frame anyway this long after the change
MIN_GAP = 8.0         # seconds between scene starts, at least
SECONDS_PER_FRAME = 150  # about one picture per this many seconds, at most
HOLD_CAP = 30.0       # a picture on screen longer than this counts as this long
TEXT_MIN = 30         # characters of writing that make a frame worth showing
NO_TEXT_FRAMES = 3    # frames for a video that never shows writing
DETAIL_SIZE = (320, 180)  # size the detail of a frame is measured at
MIN_DETAIL = 5.0      # a frame with less detail than this is (almost) empty
FRAME_WIDTH = 1280
LONG_VIDEO = 2 * 3600  # longer than this: download 480p instead of 720p
# Comments: the top ones, as YouTube sorts them (yt-dlp's max_comments:
# total, top-level, replies, replies per thread).
MAX_COMMENTS = ["60", "40", "20", "5"]


def video_id(url: str) -> str | None:
    u = urlparse(url)
    host = (u.hostname or "").lower()
    if host == "youtu.be" or host.endswith(".youtu.be"):
        vid = u.path.strip("/").split("/")[0]
    elif "v" in parse_qs(u.query):
        vid = parse_qs(u.query)["v"][0]
    else:
        m = re.match(r"/(?:shorts|live|embed|v)/([^/?#]+)", u.path)
        vid = m.group(1) if m else ""
    return vid if ID_RE.match(vid or "") else None


def start_seconds(url: str) -> int | None:
    """The `t=` of a link that points at a moment (`t=90`, `t=1m30s`)."""
    q = parse_qs(urlparse(url).query)
    t = (q.get("t") or q.get("start") or [""])[0]
    m = re.fullmatch(r"(?:(\d+)h)?(?:(\d+)m)?(?:(\d+)s?)?", t)
    if not t or not m:
        return None
    h, mi, s = (int(x or 0) for x in m.groups())
    return h * 3600 + mi * 60 + s


def clock(sec: float) -> str:
    sec = int(sec)
    h, m, s = sec // 3600, sec % 3600 // 60, sec % 60
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


# ---- captions ---------------------------------------------------------------

ZH_ORDER = ("zh-Hans", "zh-CN", "zh", "zh-SG", "zh-Hant", "zh-TW", "zh-HK")


def pick_track(info: dict) -> tuple[str, dict, str] | None:
    """(language, format, how) of the Chinese captions to keep, or None.

    Only Chinese is kept. `how`: "uploaded" (captions the uploader made),
    "auto" (YouTube's speech recognition of a Chinese video) or "translated"
    (YouTube's machine translation of the captions into Chinese).
    """
    def fmt(formats):
        by_ext = {f.get("ext"): f for f in formats or []}
        return by_ext.get("json3") or by_ext.get("vtt")

    def first_zh(tracks: dict) -> str | None:
        keys = [k for k in tracks if fmt(tracks[k])]
        ranked = sorted((k for k in keys if k.removesuffix("-orig").startswith("zh")),
                        key=lambda k: (not k.endswith("-orig"),
                                       ZH_ORDER.index(k.removesuffix("-orig"))
                                       if k.removesuffix("-orig") in ZH_ORDER else len(ZH_ORDER)))
        return ranked[0] if ranked else None

    subs = {k: v for k, v in (info.get("subtitles") or {}).items() if k != "live_chat"}
    if lang := first_zh(subs):
        return lang, fmt(subs[lang]), "uploaded"
    auto = info.get("automatic_captions") or {}
    if not auto:
        return None
    if lang := first_zh(auto):
        spoken = [k for k in auto if k.endswith("-orig")]
        spoken_zh = lang.endswith("-orig") or (spoken and spoken[0].startswith("zh")) \
            or (info.get("language") or "").startswith("zh")
        return lang.removesuffix("-orig"), fmt(auto[lang]), "auto" if spoken_zh else "translated"
    return None


def parse_json3(data: bytes) -> list[tuple[float, str]]:
    """[(start seconds, text)] from YouTube's json3 captions."""
    out = []
    for e in json.loads(data).get("events") or []:
        text = "".join(s.get("utf8", "") for s in e.get("segs") or []).replace("\n", " ").strip()
        if text:
            out.append((e.get("tStartMs", 0) / 1000, text))
    return _dedupe(out)


VTT_TIME = re.compile(r"(?:(\d+):)?(\d+):(\d+)\.(\d+)\s+-->")


def parse_vtt(data: bytes) -> list[tuple[float, str]]:
    out, start, lines = [], None, []
    for line in data.decode("utf-8", "replace").splitlines() + [""]:
        m = VTT_TIME.match(line)
        if m:
            h, mi, s, ms = m.groups()
            start = int(h or 0) * 3600 + int(mi) * 60 + int(s) + int(ms) / 1000
            lines = []
        elif not line.strip():
            if start is not None and lines:
                out.append((start, " ".join(lines)))
            start, lines = None, []
        elif start is not None:
            lines.append(re.sub(r"<[^>]+>", "", line).strip())
    return _dedupe(out)


def _dedupe(lines: list[tuple[float, str]]) -> list[tuple[float, str]]:
    """Automatic captions repeat the previous line as a new one grows; keep the new part."""
    out: list[tuple[float, str]] = []
    for t, text in lines:
        if out and text.startswith(out[-1][1]):
            rest = text[len(out[-1][1]):].strip()
            if not rest:
                continue
            text = rest
        out.append((t, text))
    return out


CJK = re.compile(r"[\u3400-\u9fff]")
ENDS_IN_PUNCT = re.compile(r"[。！？，、；：…—,.!?;:）)》」』”]$")


def join_lines(lines: list[str]) -> str:
    """One paragraph from caption lines.

    Chinese captions usually come without punctuation, with spaces where the
    speaker pauses: those pauses and line ends become commas (unless the text
    before already ends in punctuation, or both sides are Latin letters or
    digits).
    """
    text = " ".join(s.strip() for s in lines if s.strip())
    if not text or len(CJK.findall(text)) < len(text) / 4:
        return text
    parts = [p for p in re.split(r"\s+", text) if p]
    out = parts[0]
    for p in parts[1:]:
        if ENDS_IN_PUNCT.search(out):
            pass
        elif re.search(r"[A-Za-z0-9]$", out) and re.match(r"[A-Za-z0-9]", p):
            out += " "
        else:
            out += "，"
        out += p
    return out


CHAPTER_LINE = re.compile(r"^\s*[\[(]?((?:\d{1,2}:)?\d{1,2}:\d{2})[\])]?\s*[-–—:|·]?\s*(\S.*?)\s*$", re.M)


def chapters(info: dict) -> list[tuple[float, str]]:
    """[(start, title)]: the timestamps in the description, in the video's own
    words, when it lists them from 0:00; else the chapters YouTube gives (which
    it may have translated)."""
    found = []
    for m in CHAPTER_LINE.finditer(info.get("description") or ""):
        nums = [int(x) for x in m.group(1).split(":")]
        sec = sum(n * 60 ** i for i, n in enumerate(reversed(nums)))
        found.append((float(sec), m.group(2)))
    starts = [t for t, _ in found]
    if len(found) >= 2 and starts[0] == 0 and starts == sorted(starts):
        return found
    return [(float(c.get("start_time") or 0), c.get("title") or "") for c in info.get("chapters") or []]


# ---- frames -----------------------------------------------------------------

Sample = tuple[float, Image.Image, float]  # (seconds, small greyscale frame, detail)

def _diff(a: Image.Image, b: Image.Image) -> float:
    return sum(ImageStat.Stat(ImageChops.difference(a, b)).mean) / 255


def detail(im: Image.Image) -> float:
    """How much there is to see: the mean edge strength of a greyscale frame."""
    return ImageStat.Stat(im.filter(ImageFilter.FIND_EDGES)).mean[0]


def section_starts(samples: list[Sample], min_gap: float) -> list[float]:
    """Times where the picture becomes something new.

    A section starts where the picture differs enough from the last section's
    picture (and min_gap has passed). That picture is taken once the motion
    settles (a slide finished building, a transition over), or SETTLE_WAIT later.
    """
    starts = [samples[0][0]]
    ref, pending = None, samples[0][0]
    for i, (t, im, _) in enumerate(samples):
        if pending is not None:
            moving = i > 0 and _diff(im, samples[i - 1][1]) >= SETTLE
            if not moving or t - pending >= SETTLE_WAIT:
                ref, pending = im, None
            continue
        if t - starts[-1] >= min_gap and _diff(im, ref) > CHANGE:
            starts.append(t)
            pending = t
    return starts


class Candidate(NamedTuple):
    time: float
    thumb: Image.Image
    hold: float       # seconds this picture stays on screen
    detail: float
    text: str = ""    # what is written on it (OCR), when known


def candidates(samples: list[Sample]) -> list[Candidate]:
    """One candidate per scene (see section_starts): its most detailed sample."""
    if not samples:
        return []
    starts = section_starts(samples, MIN_GAP)
    out = []
    for k, start in enumerate(starts):
        end = starts[k + 1] if k + 1 < len(starts) else float("inf")
        inside = [i for i, smp in enumerate(samples) if start + 0.5 <= smp[0] < end]
        if not inside:
            continue
        i = max(inside, key=lambda j: samples[j][2])
        if samples[i][2] < MIN_DETAIL:
            continue
        lo = hi = i
        while lo > 0 and _diff(samples[lo - 1][1], samples[i][1]) <= CHANGE:
            lo -= 1
        while hi + 1 < len(samples) and _diff(samples[hi + 1][1], samples[i][1]) <= CHANGE:
            hi += 1
        out.append(Candidate(samples[i][0], samples[i][1], samples[hi][0] - samples[lo][0] + SAMPLE_EVERY,
                             samples[i][2]))
    return out


def _text_size(text: str, common: set[str]) -> int:
    """Characters of writing on a frame, without the lines most frames share (a channel's watermark)."""
    return sum(len(re.sub(r"\W", "", line)) for line in text.split("\n") if line not in common)


def choose(cands: list[Candidate], duration: float) -> list[float]:
    """Times of the few frames worth showing in the article.

    With OCR, the frames that show writing (slides, charts, quoted articles),
    scored by how much is written times how long the video stays on it; a
    video with no writing on screen (a talk) gets only NO_TEXT_FRAMES frames,
    the most detailed ones it lingers on. At most one per SECONDS_PER_FRAME,
    apart in time and not alike.
    """
    if not cands:
        return []
    budget = max(3, round(duration / SECONDS_PER_FRAME))
    lines = [set(c.text.split("\n")) - {""} for c in cands]
    common = {ln for ln in set().union(*lines) if sum(ln in ls for ls in lines) > max(2, len(cands) * 0.3)}
    scored = [(_text_size(c.text, common) * min(c.hold, HOLD_CAP) ** 0.5, c) for c in cands
              if _text_size(c.text, common) >= TEXT_MIN]
    if not scored:
        budget = min(budget, NO_TEXT_FRAMES)
        scored = [(c.detail * min(c.hold, HOLD_CAP), c) for c in cands]
    spacing = duration / budget / 2
    chosen: list[Candidate] = []
    for _, c in sorted(scored, key=lambda x: -x[0]):
        if len(chosen) >= budget:
            break
        if any(abs(c.time - o.time) < spacing or _diff(c.thumb, o.thumb) <= CHANGE for o in chosen):
            continue
        chosen.append(c)
    return sorted(c.time for c in chosen)


_VISION: dict | None = None
_VISION_LOCK = threading.Lock()


def _vision() -> dict | None:
    """macOS Vision through PyObjC, loaded once. PyObjC resolves framework symbols
    lazily and that is not thread-safe (8 OCR threads raced into
    `KeyError: 'CGImageSourceCreateWithData'`), so every symbol is looked up here,
    under a lock, before any thread uses it."""
    global _VISION
    with _VISION_LOCK:
        if _VISION is None:
            try:
                import Quartz
                import Vision
                from Foundation import NSData
            except ImportError:
                _VISION = {}
            else:
                _VISION = {
                    "data": NSData.dataWithBytes_length_,
                    "source": Quartz.CGImageSourceCreateWithData,
                    "image": Quartz.CGImageSourceCreateImageAtIndex,
                    "request": Vision.VNRecognizeTextRequest,
                    "accurate": Vision.VNRequestTextRecognitionLevelAccurate,
                    "handler": Vision.VNImageRequestHandler,
                }
        return _VISION or None


def ocr(jpg: bytes) -> str | None:
    """The text on a picture, one line per line, by macOS's Vision; None where
    that is not available."""
    v = _vision()
    if v is None:
        return None
    src = v["source"](v["data"](jpg, len(jpg)), None)
    img = v["image"](src, 0, None) if src else None
    if img is None:
        return ""
    req = v["request"].alloc().init()
    req.setRecognitionLevel_(v["accurate"])
    req.setRecognitionLanguages_(["zh-Hans", "en-US"])
    v["handler"].alloc().initWithCGImage_options_(img, None).performRequests_error_([req], None)
    out = []
    for r in req.results() or []:
        top = r.topCandidates_(1)
        if top and top[0].confidence() >= 0.5:
            out.append(top[0].string())
    return "\n".join(out)


def pick_frames(video: Path, samples: list[Sample], duration: float) -> list[tuple[float, bytes]]:
    """[(time, JPEG)] of the key frames of a downloaded video."""
    cands = candidates(samples)
    jpgs = dict(zip((c.time for c in cands), _grab(video, [c.time for c in cands])))
    _vision()  # load Vision before the threads use it
    with ThreadPoolExecutor(8) as ex:
        texts = list(ex.map(lambda c: ocr(jpgs[c.time]) if jpgs.get(c.time) else "", cands))
    if any(t is not None for t in texts):
        cands = [c._replace(text=t or "") for c, t in zip(cands, texts)]
    return [(t, jpgs[t]) for t in choose(cands, duration) if jpgs.get(t)]




def _scan(path: Path, on_progress=None, duration: float = 0) -> list[Sample]:
    import av

    with av.open(str(path)) as c:
        s = c.streams.video[0]
        s.thread_type = "AUTO"
        out, last = [], -SAMPLE_EVERY
        for f in c.decode(s):
            t = float(f.pts * s.time_base) if f.pts is not None else last + SAMPLE_EVERY
            if t - last >= SAMPLE_EVERY:
                last = t
                grey = f.to_image().convert("L").resize(DETAIL_SIZE)
                out.append((t, grey.resize(THUMB), detail(grey)))
                if on_progress and duration:
                    on_progress(t / duration)
        return out


def _grab(path: Path, times: list[float]) -> list[bytes]:
    """JPEGs of the frames at these times (in order), FRAME_WIDTH wide at most."""
    import av

    out = []
    with av.open(str(path)) as c:
        s = c.streams.video[0]
        s.thread_type = "AUTO"
        for t in times:
            c.seek(int(t / s.time_base), stream=s, backward=True)
            im = None
            for f in c.decode(s):
                im = f.to_image()
                if f.pts is not None and float(f.pts * s.time_base) >= t - 0.05:
                    break
            if im is None:
                out.append(b"")
                continue
            if im.width > FRAME_WIDTH:
                im = im.resize((FRAME_WIDTH, round(im.height * FRAME_WIDTH / im.width)), Image.LANCZOS)
            buf = io.BytesIO()
            im.convert("RGB").save(buf, "JPEG", quality=82, optimize=True)
            out.append(buf.getvalue())
    return out


# ---- yt-dlp -----------------------------------------------------------------

def _ydl(comments: bool = False, **extra):
    import warnings

    warnings.filterwarnings("ignore", message="SOCKS support")  # urllib3, when yt-dlp loads it
    import yt_dlp

    # lang: YouTube gives the title and chapters in Chinese where it can.
    return yt_dlp.YoutubeDL({"quiet": True, "no_warnings": True, "noprogress": True,
                             "js_runtimes": {"node": {}},
                             "getcomments": comments,
                             "extractor_args": {"youtube": {"lang": ["zh-CN"], "max_comments": MAX_COMMENTS,
                                                            "comment_sort": ["top"]}}, **extra})


REPLAY_ENV = "JXPLUGIN_YOUTUBE_REPLAY"


def replay(folder: Path, workdir: Path, job=None) -> dict:
    """Tests only: `fetch` from recorded data instead of YouTube. The folder holds
    info.json (yt-dlp's info, caption URLs rewritten to replay://<file>), the
    caption files, and optionally video.mp4 (stands in for the download)."""
    info = json.loads((folder / "info.json").read_text(encoding="utf-8"))
    captions, how, lang = [], None, None
    if track := pick_track(info):
        lang, f, how = track
        data = (folder / f["url"].removeprefix("replay://")).read_bytes()
        captions = parse_json3(data) if f.get("ext") == "json3" else parse_vtt(data)
    frames: list[tuple[float, bytes]] = []
    if (folder / "video.mp4").exists():
        if job is not None:
            job.progress("frames", 0, "挑选关键帧")
        samples = _scan(folder / "video.mp4")
        frames = pick_frames(folder / "video.mp4", samples, info.get("duration") or samples[-1][0])
    return {"info": info, "captions": captions, "how": how, "lang": lang, "frames": frames}


def fetch(url: str, workdir: Path, job=None) -> dict:
    """Page info, caption lines and chosen frames for one video (blocking).

    `job` (optional): progress reports and cancellation (jxplugin_shared.Job)."""
    if os.environ.get(REPLAY_ENV):
        return replay(Path(os.environ[REPLAY_ENV]) / (video_id(url) or ""), workdir, job)
    def stage(name, frac=None, msg=None):
        if job is not None:
            job.check()
            job.progress(name, frac, msg)

    stage("info", None, "读取视频信息和评论")
    with _ydl(comments=True) as y:
        info = y.extract_info(url, download=False)
        captions, how, lang = [], None, None
        track = pick_track(info)
        if track:
            stage("captions", None, "下载字幕")
            lang, f, how = track
            try:
                data = y.urlopen(f["url"]).read()
                captions = parse_json3(data) if f.get("ext") == "json3" else parse_vtt(data)
            except Exception as e:
                log.warning("youtube captions failed for %s: %s", info.get("id"), e)

    frames: list[tuple[float, bytes]] = []
    if not info.get("is_live"):
        height = 480 if (info.get("duration") or 0) > LONG_VIDEO else 720

        def hook(d):
            if job is not None:
                job.check()
                total = d.get("total_bytes") or d.get("total_bytes_estimate")
                if d.get("status") == "downloading" and total:
                    job.progress("download", (d.get("downloaded_bytes") or 0) / total, "下载视频（只用来挑关键帧）")

        opts = {"format": f"bv*[height<={height}][vcodec^=avc1]/bv*[height<={height}]/b[height<={height}]/b",
                "outtmpl": str(workdir / "v.%(ext)s"), "concurrent_fragment_downloads": 8,
                "progress_hooks": [hook]}
        try:
            stage("download", 0, "下载视频（只用来挑关键帧）")
            with _ydl(**opts) as y:
                y.download([info.get("webpage_url") or url])
            video = max((p for p in workdir.glob("v.*") if not p.name.endswith((".part", ".ytdl", ".json"))),
                        key=lambda p: p.stat().st_size)
            stage("frames", 0, "挑选关键帧")
            duration = info.get("duration") or 0
            samples = _scan(video, (lambda x: stage("frames", x * 0.9)) if job else None, duration)
            frames = pick_frames(video, samples, duration or samples[-1][0])
            video.unlink(missing_ok=True)  # the video is never kept
        except Exception as e:  # the transcript alone is still worth keeping
            if job is not None:
                job.check()
            log.warning("youtube frames failed for %s: %s: %s", info.get("id"), type(e).__name__, e)
    return {"info": info, "captions": captions, "how": how, "lang": lang, "frames": frames}


# ---- the clip ---------------------------------------------------------------

END_OF_SENTENCE = re.compile(r"[。！？!?…]$|[.](?:[\"”’)]?)$")


def paragraphs(captions: list[tuple[float, str]], breaks: list[float]) -> list[tuple[float, list[str]]]:
    """[(start, lines)]: caption lines grouped into paragraphs of an article.

    A paragraph always ends at a `breaks` time (chapter starts); otherwise
    once it has PARA_MIN characters, at a line that ends a sentence or before
    a pause, and at the latest past PARA_MAX.
    """
    out: list[tuple[float, list[str]]] = []
    cur: list[str] = []
    start = 0.0
    pending = sorted(breaks)
    for k, (t, text) in enumerate(captions):
        if cur and pending and t + 0.3 >= pending[0]:
            out.append((start, cur))
            cur = []
        while pending and t + 0.3 >= pending[0]:
            pending.pop(0)
        if not cur:
            start = t
        cur.append(text)
        size = sum(len(x) for x in cur)
        nxt = captions[k + 1][0] if k + 1 < len(captions) else None
        pause = nxt is not None and nxt - t > PAUSE + len(text) * 0.25
        if size >= PARA_MAX or (size >= PARA_MIN and (END_OF_SENTENCE.search(text) or pause)):
            out.append((start, cur))
            cur = []
    if cur:
        out.append((start, cur))
    return out


def frame_name(t: float) -> str:
    """The frame's file under the workdir, e.g. files/frame-000064000.jpg (milliseconds)."""
    return f"files/frame-{int(t * 1000):09d}.jpg"


def build(info: dict, captions: list[tuple[float, str]], frames: list[tuple[float, bytes]],
          how: str | None = "uploaded") -> tuple[str, list[dict], dict[str, bytes]]:
    """(Markdown, media, frame bytes by file name): chapters as headings,
    paragraphs with a [mm:ss] link each, each picture before the paragraph
    being spoken while it is on screen."""
    vid = info["id"]
    watch = f"https://www.youtube.com/watch?v={vid}"
    chaps = chapters(info)
    files: dict[str, bytes] = {}
    media = []
    pics: list[tuple[float, str]] = []
    for t, jpg in frames:
        name = frame_name(t)
        files[name] = jpg
        media.append({"path": name, "type": "image", "alt": clock(t)})
        pics.append((t, name))

    paras = paragraphs(captions, [c for c, _ in chaps if c > 0])
    # Blocks in time order: (start, kind, payload); headings before pictures before text.
    blocks: list[tuple[float, int, str]] = [(c, 0, f"## {title}") for c, title in chaps if title]
    starts = [p for p, _ in paras]
    for t, name in pics:
        at = max((p for p in starts if p <= t + 0.3), default=0.0)
        blocks.append((at, 1, f"![{clock(t)}]({name})"))
    for at, lines in paras:
        blocks.append((at, 2, f"[{clock(at)}]({watch}&t={int(at)}s) {join_lines(lines)}"))
    blocks.sort(key=lambda b: (b[0], b[1]))

    parts = []
    if how == "auto":
        parts.append("> 文字稿来自 YouTube 自动识别的字幕，可能有错字。")
    elif how == "translated":
        parts.append("> 文字稿是 YouTube 把原字幕机器翻译成的中文，可能不准。")
    elif not captions:
        parts.append("> 这个视频没有中文字幕，只保存了画面和简介。")
    parts += [b[2] for b in blocks]
    desc = (info.get("description") or "").strip()
    if desc:
        parts.append("## 简介\n\n" + desc)
    return "\n\n".join(parts), media, files


def iso(ts: float | int | None) -> str | None:
    return datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ") if ts else None


def comments(info: dict) -> list[dict]:
    """The video's top comments (and some replies) in the library's comment shape (meta.comments)."""
    raw = [c for c in info.get("comments") or [] if c.get("id")]
    ids = {c["id"] for c in raw}
    out = []
    for c in raw:
        text = (c.get("text") or "").replace("​", "").strip()
        if not text:
            continue
        parent = c.get("parent")
        if parent in (None, "root"):
            parent = None
        elif parent not in ids:  # a reply to a reply we did not get: under its thread
            parent = parent.split(".")[0] if parent.split(".")[0] in ids else None
        author = (c.get("author") or "").removeprefix("@") or None
        out.append({
            "id": c["id"],
            "parent": parent,
            "author": author,
            "author_url": c.get("author_url") or None,
            "avatar_url": c.get("author_thumbnail"),
            "is_op": bool(c.get("author_is_uploader")),
            "time": iso(c.get("timestamp")),
            "text": text,
            "upvotes": c.get("like_count") or 0,
            "reply_to": None,
            "media": [],
        })
    return out


def published(info: dict) -> str | None:
    if info.get("timestamp"):
        return iso(info["timestamp"])
    d = info.get("upload_date")
    return f"{d[:4]}-{d[4:6]}-{d[6:]}T00:00:00Z" if d and len(d) == 8 else None


def transcript_json(info: dict, got: dict) -> dict | None:
    """transcript.json for a video with captions: the paragraphs and the raw caption lines."""
    captions = got["captions"]
    if not captions:
        return None
    paras = paragraphs(captions, [c for c, _ in chapters(info) if c > 0])
    out = []
    for k, (start, lines) in enumerate(paras):
        end = paras[k + 1][0] if k + 1 < len(paras) else float(info.get("duration") or captions[-1][0])
        out.append({"start": round(start, 2), "end": round(end, 2), "speaker": None, "text": join_lines(lines)})
    return {
        "schema_version": 1,
        "kind": "youtube",
        "lang": "zh",
        "source": f"youtube_{got['how']}" if got.get("how") else None,
        "caption_lang": got.get("lang"),
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "paragraphs": out,
        "captions": [[round(t, 2), text] for t, text in captions],
    }


def to_result(got: dict, workdir: Path, draft_author: dict | None = None) -> dict:
    """The ProcessResult (ADR 0007 §4); frame and transcript files are written into workdir."""
    info = got["info"]
    how = got["how"] if got["captions"] else None
    text, media, files = build(info, got["captions"], got["frames"], how)
    for name, data in files.items():
        p = workdir / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    vid = info["id"]
    thumb = info.get("thumbnail")
    if thumb and not media:  # no frames: the cover stands in for them
        media.append({"url": thumb, "type": "image"})
    author = {"name": info.get("channel") or info.get("uploader"),
              "url": info.get("channel_url") or info.get("uploader_url")}
    handle = (info.get("uploader_id") or "").removeprefix("@")
    if handle:
        author["handle"] = handle
    if (draft_author or {}).get("avatar_url"):
        author["avatar_url"] = draft_author["avatar_url"]
    attachments = []
    tr = transcript_json(info, got)
    if tr:
        (workdir / "transcript.json").write_text(json.dumps(tr, ensure_ascii=False, indent=1), encoding="utf-8")
        attachments.append({"name": "transcript.json", "path": "transcript.json"})
    extra = {
        "youtube.video_id": vid,
        "youtube.chapters": [{"start_s": int(t), "title": title} for t, title in chapters(info)],
        "youtube.duration_s": int(info["duration"]) if info.get("duration") else None,
        "youtube.channel_id": info.get("channel_id"),
        "youtube.captions_lang": got.get("lang") if got["captions"] else None,
        "youtube.captions_how": how,
        "youtube.comment_count": info.get("comment_count"),
        "youtube.frames": len(got["frames"]),
    }
    return {
        "title": info.get("title"),
        "text": text,
        "author": author,
        "published_at": published(info),
        "media": media,
        "attachments": attachments,
        "comments": comments(info),
        "extra": extra,
        "parser": "youtube@1",
    }
