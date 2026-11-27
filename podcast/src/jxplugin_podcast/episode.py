"""Podcast episodes: Apple Podcasts / 小宇宙 links, or a direct audio URL.

Ported from the old app's parsers/podcast.py (same rules). In JX Clip the page
adapter saves the clip with the show notes at once; this plugin then finds the
episode again here (page JSON, iTunes, the RSS feed) and makes the transcript
(pipeline.py).

The parser only finds the episode: its audio URL, show notes, show and
publish date (the page first, then the show's RSS feed when we can find it,
for `<podcast:transcript>` and `<podcast:person>`). It returns quickly with
the show notes as the clip text; the transcript is made afterwards by
`pipeline` (the plugin job), because speech recognition
of a two-hour episode takes minutes.

No logins: 小宇宙's own transcripts need an app token, so they are not used.
Paid or private episodes are refused.
"""

from __future__ import annotations

import html as htmlmod
import json
import logging
import re
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from urllib.parse import parse_qs, quote, urlparse

import httpx
from bs4 import BeautifulSoup
from markdownify import markdownify


log = logging.getLogger("jxplugin.podcast")

PARSER = "podcast@1"
UA_DESKTOP = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/142.0.0.0 Safari/537.36"
)
AUDIO_EXT = (".mp3", ".m4a", ".aac", ".wav", ".ogg", ".opus", ".flac", ".mp4a")

# Analytics hops in front of the real audio file (Podtrac, Chartable, …): the
# rest of the URL is the file itself, so skip the hop.
TRACKING_PREFIXES = [
    re.compile(r"^https?://(?:www\.)?dts\.podtrac\.com/redirect\.(?:mp3|m4a|aac)/", re.I),
    re.compile(r"^https?://(?:www\.)?podtrac\.com/pts/redirect\.(?:mp3|m4a|aac)/", re.I),
    re.compile(r"^https?://(?:chrt\.fm|chtbl\.com)/track/[^/]+/", re.I),
    re.compile(r"^https?://pdst\.fm/e/", re.I),
    re.compile(r"^https?://(?:www\.)?op3\.dev/e(?:,[^/]*)?/", re.I),
    re.compile(r"^https?://pfx\.vpixl\.com/[^/]+/", re.I),
    re.compile(r"^https?://prfx\.byspotify\.com/e/", re.I),
    re.compile(r"^https?://mgln\.ai/e/[^/]+/", re.I),
    re.compile(r"^https?://arttrk\.com/p/[^/]+/", re.I),
    re.compile(r"^https?://verifi\.podscribe\.com/rss/p/", re.I),
    re.compile(r"^https?://pscrb\.fm/rss/p/", re.I),
    re.compile(r"^https?://dts-api\.xiaoyuzhoufm\.com/track/[^/]+/[^/]+/", re.I),
]


def strip_tracking(url: str) -> str:
    changed = True
    while changed:
        changed = False
        for rx in TRACKING_PREFIXES:
            m = rx.match(url)
            if m:
                rest = url[m.end():]
                url = rest if rest.startswith("http") else "https://" + rest
                changed = True
    return url


def is_audio_url(url: str) -> bool:
    return urlparse(url).path.lower().endswith(AUDIO_EXT)


def show_key(title: str) -> str:
    """File-name-safe key of a show: one dictionary per show, whatever app the link came from."""
    key = re.sub(r"[\\/:*?\"<>|\s.]+", "_", (title or "").strip()).strip("_")
    return key[:60] or "unknown"


def clock(t: float) -> str:
    t = int(t)
    return f"{t // 3600}:{t % 3600 // 60:02d}:{t % 60:02d}" if t >= 3600 else f"{t // 60:02d}:{t % 60:02d}"


TIME_LINE = re.compile(r"^\s*[\-*•·]?\s*[\[(（]?((?:\d{1,2}:)?\d{1,2}:\d{2})[\])）]?\s*[|｜:：\-–—]?\s*(\S.*?)\s*$", re.M)


def timeline(notes: str) -> list[tuple[float, str]]:
    """Chapters from a show-notes timeline ("07:25 量化交易进化史…"), in order; [] if fewer than 2."""
    out: list[tuple[float, str]] = []
    for m in TIME_LINE.finditer(notes or ""):
        nums = [int(x) for x in m.group(1).split(":")]
        sec = float(sum(n * 60 ** i for i, n in enumerate(reversed(nums))))
        title = re.sub(r"[*_`]+", "", m.group(2)).strip()
        if title and (not out or sec > out[-1][0]):
            out.append((sec, title))
    return out if len(out) >= 2 else []


def notes_markdown(html: str) -> str:
    """Show notes HTML → Markdown, without images (cover art, QR codes)."""
    if not html:
        return ""
    if "<" not in html:
        return html.strip()
    soup = BeautifulSoup(html, "lxml")
    for img in soup.find_all("img"):
        img.decompose()
    md = markdownify(str(soup), heading_style="ATX", bullets="*")
    md = re.sub(r"[ \t]+\n", "\n", md)
    md = re.sub(r"\n{3,}", "\n\n", md)
    return md.strip()


def notes_plain(md: str) -> str:
    s = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", md or "")
    s = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", s)
    return re.sub(r"[*_#>`]+", "", s).strip()


def _iso(s: str | None) -> str | None:
    if not s:
        return None
    try:
        if re.match(r"^\d{4}-\d{2}-\d{2}", s):
            return datetime.fromisoformat(s.replace("Z", "+00:00")).astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        return parsedate_to_datetime(s).astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    except (ValueError, TypeError):
        return None


def _duration(s) -> int | None:
    if s is None or s == "":
        return None
    if isinstance(s, (int, float)):
        return int(s)
    parts = str(s).strip().split(":")
    try:
        return int(sum(float(p) * 60 ** i for i, p in enumerate(reversed(parts))))
    except ValueError:
        return None


# ---- Apple Podcasts -----------------------------------------------------------

APPLE_SHOW_RE = re.compile(r"/id(\d+)")


def apple_ids(url: str) -> tuple[str | None, str | None]:
    """(show id, episode id) of a podcasts.apple.com link."""
    u = urlparse(url)
    show = APPLE_SHOW_RE.search(u.path)
    ep = (parse_qs(u.query).get("i") or [None])[0]
    return (show.group(1) if show else None), ep


def _walk(o, pred):
    if isinstance(o, dict):
        if pred(o):
            yield o
        for v in o.values():
            yield from _walk(v, pred)
    elif isinstance(o, list):
        for v in o:
            yield from _walk(v, pred)


def apple_from_page(html: str) -> dict | None:
    """The episode offer in the page's `serialized-server-data` JSON."""
    m = re.search(r'<script[^>]*id="serialized-server-data"[^>]*>(.*?)</script>', html, re.S)
    if not m:
        return None
    try:
        data = json.loads(m.group(1))
    except json.JSONDecodeError:
        return None
    offer = next(_walk(data, lambda d: d.get("streamUrl") and isinstance(d.get("showOffer"), dict)), None)
    if not offer:
        return None
    summary = next(_walk(data, lambda d: isinstance(d.get("summary"), str) and d.get("title") == offer.get("title")), None)
    show = offer.get("showOffer") or {}
    return {
        "title": offer.get("title"),
        "audio_url": offer.get("streamUrl"),
        "duration": _duration(offer.get("duration")),
        "published_at": _iso(offer.get("releaseDate")),
        "show": show.get("title"),
        "feed_url": show.get("feedUrl"),
        "notes_html": (summary or {}).get("summary") or "",
    }


async def apple_lookup(client: httpx.AsyncClient, show_id: str, ep_id: str) -> dict | None:
    """iTunes Lookup: the show's latest 200 episodes (older ones are not listed)."""
    r = await client.get("https://itunes.apple.com/lookup",
                         params={"id": show_id, "entity": "podcastEpisode", "limit": 200})
    r.raise_for_status()
    results = r.json().get("results") or []
    show = next((x for x in results if x.get("wrapperType") == "track"), {})
    ep = next((x for x in results if str(x.get("trackId")) == str(ep_id)), None)
    if not ep:
        return None
    return {
        "title": ep.get("trackName"),
        "audio_url": ep.get("episodeUrl"),
        "duration": int(ep["trackTimeMillis"] / 1000) if ep.get("trackTimeMillis") else None,
        "published_at": _iso(ep.get("releaseDate")),
        "show": ep.get("collectionName") or show.get("collectionName"),
        "feed_url": ep.get("feedUrl") or show.get("feedUrl"),
        "notes_html": ep.get("description") or ep.get("shortDescription") or "",
        "cover": ep.get("artworkUrl600") or show.get("artworkUrl600"),
    }


async def resolve_apple(url: str, client: httpx.AsyncClient) -> dict:
    show_id, ep_id = apple_ids(url)
    if not ep_id:
        raise ValueError("这是节目主页，不是单集：请在 Apple 播客里分享某一集")
    ep = None
    try:
        r = await client.get(url, headers={"User-Agent": UA_DESKTOP, "Accept-Language": "zh-CN,zh;q=0.9"})
        if r.status_code == 200:
            ep = apple_from_page(r.text)
    except httpx.HTTPError:
        pass
    if (not ep or not ep.get("audio_url")) and show_id:
        ep = await apple_lookup(client, show_id, ep_id) or ep
    if not ep or not ep.get("audio_url"):
        raise ValueError("Apple 播客页面里没有找到这一集的音频")
    ep.update(source="apple", episode_id=ep_id, show_id=show_id)
    return ep


# ---- 小宇宙 -------------------------------------------------------------------

def xyz_from_page(html: str) -> dict | None:
    m = re.search(r'<script id="__NEXT_DATA__"[^>]*>(.*?)</script>', html, re.S)
    ep = None
    if m:
        try:
            ep = json.loads(m.group(1))["props"]["pageProps"].get("episode")
        except (json.JSONDecodeError, KeyError, TypeError):
            ep = None
    if not ep:
        audio = re.search(r'<meta[^>]+property="og:audio"[^>]+content="([^"]+)"', html)
        title = re.search(r'<meta[^>]+property="og:title"[^>]+content="([^"]+)"', html)
        if not audio:
            return None
        return {"title": htmlmod.unescape(title.group(1)) if title else None, "audio_url": htmlmod.unescape(audio.group(1))}
    if ep.get("payType") not in (None, "FREE") or ep.get("isPrivateMedia"):
        raise PermissionError("这是付费或私有单集，不处理")
    pod = ep.get("podcast") or {}
    return {
        "title": ep.get("title"),
        "audio_url": (ep.get("enclosure") or {}).get("url") or (ep.get("media") or {}).get("source", {}).get("url"),
        "duration": _duration(ep.get("duration")),
        "published_at": _iso(ep.get("pubDate")),
        "show": pod.get("title"),
        "show_author": pod.get("author"),
        "notes_html": ep.get("shownotes") or ep.get("description") or "",
        "cover": (ep.get("image") or {}).get("picUrl") or ((pod.get("image") or {}).get("picUrl")),
        "episode_id": ep.get("eid"),
        "show_id": ep.get("pid"),
        "hosts": [p.get("nickname") for p in pod.get("podcasters") or [] if p.get("nickname")],
    }


async def resolve_xyz(url: str, client: httpx.AsyncClient) -> dict:
    if "/episode/" not in urlparse(url).path:
        raise ValueError("这是节目主页，不是单集：请在小宇宙里分享某一集")
    r = await client.get(url, headers={"User-Agent": UA_DESKTOP})
    r.raise_for_status()
    ep = xyz_from_page(r.text)
    if not ep or not ep.get("audio_url"):
        raise ValueError("小宇宙页面里没有找到音频")
    ep["source"] = "xiaoyuzhou"
    if ep.get("show"):
        ep["feed_url"] = await find_feed(client, ep["show"], ep.get("show_author"))
    return ep


async def find_feed(client: httpx.AsyncClient, show: str, author: str | None = None) -> str | None:
    """The show's RSS feed via iTunes Search, if a show of exactly that name is listed."""
    try:
        r = await client.get("https://itunes.apple.com/search",
                             params={"term": show, "media": "podcast", "limit": 10})
        r.raise_for_status()
        for x in r.json().get("results") or []:
            if (x.get("collectionName") or "").strip() == show.strip() and x.get("feedUrl"):
                if "ximalaya.com" in x["feedUrl"]:
                    continue
                return x["feedUrl"]
    except (httpx.HTTPError, ValueError):
        pass
    return None


# ---- RSS ----------------------------------------------------------------------

def _norm_audio(u: str | None) -> str:
    u = strip_tracking(u or "")
    p = urlparse(u)
    return (p.netloc.lower() + p.path).rstrip("/")


def _norm_title(t: str | None) -> str:
    return re.sub(r"\W+", "", (t or "").lower())


def rss_episode(xml: bytes | str, audio_url: str | None = None, title: str | None = None,
                guid: str | None = None) -> dict | None:
    """The feed item for this episode (by guid, audio file, then title), with what the
    Podcasting 2.0 tags add: transcripts, people, chapters."""
    soup = BeautifulSoup(xml, "xml")
    want_audio = _norm_audio(audio_url)
    want_file = want_audio.rsplit("/", 1)[-1] if want_audio else ""
    want_title = _norm_title(title)
    channel = soup.find("channel")
    best = None
    for it in soup.find_all("item"):
        enc = it.find("enclosure")
        a = _norm_audio(enc.get("url") if enc else "")
        g = it.find("guid")
        if guid and g and g.get_text(strip=True) == guid:
            best = it
            break
        if want_audio and a and (a == want_audio or (want_file and a.rsplit("/", 1)[-1] == want_file)):
            best = it
            break
        if want_title and _norm_title(it.find("title").get_text() if it.find("title") else "") == want_title:
            best = best or it
    if best is None:
        return None
    it = best

    def text(tag):
        t = it.find(tag)
        return t.get_text() if t else None

    enc = it.find("enclosure")
    transcripts = [{"url": t.get("url"), "type": (t.get("type") or "").lower(), "lang": t.get("language")}
                   for t in it.find_all("transcript") if t.get("url")]
    persons = [{"name": p.get_text(strip=True), "role": (p.get("role") or "host").lower()}
               for p in it.find_all("person")] or [
        {"name": p.get_text(strip=True), "role": (p.get("role") or "host").lower()}
        for p in (channel.find_all("person", recursive=False) if channel else [])]
    chap = it.find("chapters")
    img = it.find("image") or (channel.find("image") if channel else None)
    cover = img.get("href") if img and img.get("href") else None
    return {
        "title": text("title"),
        "guid": text("guid"),
        "audio_url": enc.get("url") if enc else None,
        "link": text("link"),
        "published_at": _iso(text("pubDate")),
        "duration": _duration(text("duration")),
        "notes_html": text("encoded") or text("description") or "",
        "transcripts": transcripts,
        "persons": [p for p in persons if p["name"]],
        "chapters_url": chap.get("url") if chap else None,
        "cover": cover,
        "show": channel.find("title").get_text(strip=True) if channel and channel.find("title") else None,
    }


TRANSCRIPT_PREF = ("application/json", "application/x-subrip", "application/srt", "text/vtt")


def pick_transcript(transcripts: list[dict]) -> dict | None:
    """A timed transcript from the feed (JSON, SRT or VTT), preferring Chinese."""
    ok = [t for t in transcripts or [] if any(k in t["type"] for k in ("json", "srt", "subrip", "vtt"))
          or t["url"].lower().split("?")[0].endswith((".json", ".srt", ".vtt"))]
    if not ok:
        return None
    ok.sort(key=lambda t: (not (t.get("lang") or "zh").lower().startswith("zh"),
                           next((i for i, k in enumerate(TRANSCRIPT_PREF) if k in t["type"]), 9)))
    return ok[0]


async def enrich_from_feed(ep: dict, client: httpx.AsyncClient) -> None:
    if not ep.get("feed_url"):
        return
    try:
        r = await client.get(ep["feed_url"], headers={"User-Agent": UA_DESKTOP}, timeout=60)
        r.raise_for_status()
        item = rss_episode(r.content, ep.get("audio_url"), ep.get("title"), ep.get("guid"))
    except (httpx.HTTPError, ValueError):
        return
    if not item:
        return
    for k in ("guid", "link", "chapters_url"):
        if item.get(k):
            ep[k] = item[k]
    for k in ("published_at", "duration", "cover", "show", "audio_url"):
        if item.get(k) and not ep.get(k):
            ep[k] = item[k]
    # Apple's page can point at a video stream (HLS) where the feed has the audio file.
    if item.get("audio_url") and not is_audio_url(strip_tracking(ep.get("audio_url") or "")) \
            and is_audio_url(strip_tracking(item["audio_url"])):
        ep["audio_url"] = item["audio_url"]
    if len(item.get("notes_html") or "") > len(ep.get("notes_html") or ""):
        ep["notes_html"] = item["notes_html"]
    ep["persons"] = item.get("persons") or []
    ep["transcript"] = pick_transcript(item.get("transcripts") or [])


async def resolve(url: str, client: httpx.AsyncClient) -> dict:
    host = (urlparse(url).hostname or "").lower()
    if "ximalaya.com" in host:
        raise PermissionError("不处理喜马拉雅的内容")
    if host.endswith("podcasts.apple.com"):
        ep = await resolve_apple(url, client)
    elif host.endswith("xiaoyuzhoufm.com"):
        ep = await resolve_xyz(url, client)
    elif is_audio_url(url):
        ep = {"source": "audio", "audio_url": url, "title": urlparse(url).path.rsplit("/", 1)[-1]}
    else:
        raise ValueError("不认识的播客链接：支持 Apple 播客、小宇宙单集，或音频文件直链")
    await enrich_from_feed(ep, client)
    ep["audio_url"] = strip_tracking(ep["audio_url"])
    return ep


def canonical(url: str) -> str:
    u = urlparse(url)
    if (u.hostname or "").endswith("podcasts.apple.com"):
        show, ep = apple_ids(url)
        if ep:
            return f"https://podcasts.apple.com{u.path}?i={ep}"
    if (u.hostname or "").endswith("xiaoyuzhoufm.com"):
        return f"https://www.xiaoyuzhoufm.com{u.path}"
    return url


def hint_episode(hints: dict | None) -> dict:
    """What the page adapter already found (ClipDraft.extra podcast.*, its notes and title):
    the fallback when the episode cannot be found again over the network, and a filler of
    the gaps when it can."""
    h = hints or {}
    if h.get("podcast.paid"):
        raise PermissionError("这是付费或私有单集，不处理")
    ep = {
        "source": {"web": "audio"}.get(h.get("podcast.source"), h.get("podcast.source") or "audio"),
        "audio_url": h.get("podcast.audio_url"),
        "title": h.get("title"),
        "show": h.get("podcast.show"),
        "show_id": h.get("podcast.show_id"),
        "episode_id": h.get("podcast.episode_id"),
        "feed_url": h.get("podcast.feed_url"),
        "guid": h.get("podcast.guid"),
        "duration": _duration(h.get("podcast.duration_s")),
        "cover": h.get("podcast.cover_url"),
        "hosts": h.get("podcast.hosts") or [],
        "notes_md": h.get("notes_md") or "",
        "published_at": h.get("published_at"),
    }
    return {k: v for k, v in ep.items() if v not in (None, "", [])}


async def parse(url: str, client: httpx.AsyncClient, hints: dict | None = None) -> dict:
    hint = hint_episode(hints)
    try:
        ep = await resolve(url, client)
    except (httpx.HTTPError, ValueError) as e:
        if not hint.get("audio_url"):
            raise
        log.warning("podcast: finding the episode again failed (%s); using what the page gave", e)
        ep = dict(hint)
        await enrich_from_feed(ep, client)
        ep["audio_url"] = strip_tracking(ep["audio_url"])
    for k, v in hint.items():
        ep.setdefault(k, v)
    notes = notes_markdown(ep.get("notes_html") or "") or (ep.get("notes_md") or "").strip()
    chapters = timeline(notes_plain(notes))
    show = ep.get("show") or ""
    podcast = {
        "source": ep["source"],
        "show": show or None,
        "show_key": show_key(show) if show else None,
        "audio_url": ep["audio_url"],
        "duration": ep.get("duration"),
        "feed_url": ep.get("feed_url"),
        "guid": ep.get("guid"),
        "episode_id": ep.get("episode_id"),
        "link": ep.get("link"),
        "persons": ep.get("persons") or [{"name": h, "role": "host"} for h in ep.get("hosts") or []],
        "transcript": ep.get("transcript"),
        "chapters": [[t, title] for t, title in chapters],
        "notes": notes,
    }
    media = [{"url": ep["cover"], "type": "image"}] if ep.get("cover") else []
    return {
        "title": ep.get("title"),
        "text": render_body(podcast, None),
        "author": {"name": show or None, "id": ep.get("show_id"), "url": ep.get("feed_url")},
        "published_at": ep.get("published_at"),
        "media": media,
        "post_id": ep.get("guid") or ep.get("episode_id") or _norm_audio(ep["audio_url"]),
        "canonical_url": canonical(url),
        "tags": [],
        "parser": PARSER,
        "podcast": podcast,
        "raw": {"episode": {k: v for k, v in ep.items() if k not in ("notes_html", "notes_md")},
                "notes_html": ep.get("notes_html")},
    }


# ---- the clip text --------------------------------------------------------------

def time_link(audio_url: str, sec: float) -> str:
    return f"[{clock(sec)}]({audio_url.split('#')[0]}#t={int(sec)})"


def render_body(podcast: dict, paragraphs: list[dict] | None, state: str | None = None) -> str:
    """Show notes, then the transcript: chapter headings, `[mm:ss]` links into the audio,
    the speaker's name where the speaker changes."""
    parts: list[str] = []
    if podcast.get("notes"):
        parts += ["## 节目简介", "", podcast["notes"], ""]
    if not paragraphs:
        if state:
            parts += ["## 文字稿", "", state, ""]
        return "\n".join(parts).strip()
    heads = [tuple(c) for c in podcast.get("chapters") or []]
    if not heads or heads[0][0] > (paragraphs[0].get("start") or 0) + 1:
        parts += ["## 文字稿", ""]
    last = None
    audio = podcast.get("audio_url") or ""
    for p in paragraphs:
        start = p.get("start") or 0
        while heads and heads[0][0] <= start + 1:
            parts += [f"## {heads.pop(0)[1]}", ""]
            last = None
        sp = p.get("speaker")
        label = f"**{sp}：**" if sp and sp != last else ""
        last = sp or last
        parts += [f"{time_link(audio, start)} {label}{p['text'].strip()}", ""]
    return "\n".join(parts).strip()
