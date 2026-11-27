"""`process` for YouTube clips: yt-dlp info + Chinese captions + key frames → ProcessResult."""

from __future__ import annotations

import asyncio
import logging

from jxplugin_shared import Job, PluginError

from . import core

log = logging.getLogger("jxplugin.youtube")


def _video_id(job: Job) -> str | None:
    return (core.video_id(job.url) or core.video_id(job.clip.get("canonical_url") or "")
            or core.video_id(job.draft.get("canonical_url") or "")
            or (job.extra("youtube.video_id") if core.ID_RE.match(str(job.extra("youtube.video_id") or "")) else None))


async def process(job: Job) -> dict:
    vid = _video_id(job)
    if not vid:
        raise PluginError("extract.not_supported", "不是 YouTube 视频链接")
    url = f"https://www.youtube.com/watch?v={vid}"
    try:
        got = await asyncio.to_thread(core.fetch, url, job.workdir, job)
    except PluginError:
        raise
    except Exception as e:  # yt-dlp's DownloadError and friends
        msg = str(e)
        if "Sign in" in msg or "confirm your age" in msg.lower():
            raise PluginError("site.login_required", f"YouTube 要求登录：{msg[:300]}") from e
        if "Private video" in msg or "unavailable" in msg.lower():
            raise PluginError("extract.no_content", f"视频不可用：{msg[:300]}") from e
        if "timed out" in msg.lower():
            raise PluginError("net.timeout", msg[:500]) from e
        raise PluginError("net.failed", f"yt-dlp：{msg[:500]}") from e
    result = core.to_result(got, job.workdir, job.clip.get("author") or job.draft.get("author"))
    job.progress("done", 1.0, f"{len(got['captions'])} 行字幕，{len(got['frames'])} 张关键帧")
    return result
