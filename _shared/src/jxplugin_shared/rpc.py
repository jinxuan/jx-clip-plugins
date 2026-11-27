"""The plugin side of ADR 0007's protocol: newline-delimited JSON-RPC 2.0 over stdio.

    core → plugin   initialize {protocol, core_version}            → {plugin_version, protocol}
                    process {job_id, clip, draft, workdir, media_dir, cache_dir?, options?} → ProcessResult
                    cancel {job_id}                                → {}
    plugin → core   progress {job_id, stage, progress|null, message?}   (notification)

stdout carries protocol messages only: at start the real stdout is moved to a
private file descriptor and fd 1 is pointed at stderr, so a stray print in a
library (or a C extension writing to fd 1) cannot corrupt the stream. stderr
carries JSON log lines {level, msg, plugin, …}.

One process runs one job; the core closes stdin when it is done with us.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
import threading
import time
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

PROTOCOL = 1
MAX_LINE = 64 << 20  # same cap as the core's RPC (docs/rpc.md §1)

# docs/rpc.md §4: JSON-RPC code by category.
CATEGORY_CODE = {"needs_user": -32001, "transient": -32002, "site_changed": -32003,
                 "storage": -32004, "bug": -32005}

log = logging.getLogger("jxplugin")


def category_of(code: str) -> str:
    if code in ("site.login_required", "site.captcha") or code.startswith("ai."):
        return "needs_user"
    if code.startswith(("net.", "job.")):
        return "transient"
    if code.startswith(("extract.", "site.")):
        return "site_changed"
    if code.startswith(("storage.", "media.")):
        return "storage"
    return "bug"


class PluginError(Exception):
    """A failure with one of the core's error codes (`data.code`) and a message for people."""

    def __init__(self, code: str, message: str, retryable: bool | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.retryable = category_of(code) == "transient" if retryable is None else retryable


class _JsonFormatter(logging.Formatter):
    def __init__(self, plugin: str):
        super().__init__()
        self.plugin = plugin

    def format(self, r: logging.LogRecord) -> str:
        d: dict[str, Any] = {"level": r.levelname.lower(), "msg": r.getMessage(), "plugin": self.plugin,
                             "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(r.created))}
        if r.exc_info:
            d["exc"] = self.formatException(r.exc_info)[-4000:]
        return json.dumps(d, ensure_ascii=False)


class _Writer:
    """Thread-safe writer of protocol lines."""

    def __init__(self, f):
        self.f = f
        self.lock = threading.Lock()

    def send(self, msg: dict) -> None:
        line = (json.dumps({"jsonrpc": "2.0", **msg}, ensure_ascii=False) + "\n").encode()
        with self.lock:
            self.f.write(line)
            self.f.flush()

    def result(self, id_, result) -> None:
        self.send({"id": id_, "result": result})

    def error(self, id_, code: str, message: str, retryable: bool = False, rpc_code: int | None = None) -> None:
        cat = category_of(code)
        self.send({"id": id_, "error": {"code": rpc_code or CATEGORY_CODE[cat], "message": message,
                                        "data": {"category": cat, "code": code, "retryable": retryable}}})


class Job:
    """One `process` request: its inputs, progress reporting and cancellation."""

    def __init__(self, params: dict, writer: _Writer | None = None):
        self.id = str(params.get("job_id") or "")
        self.clip: dict = params.get("clip") or {}
        self.draft: dict = params.get("draft") or {}
        self.workdir = Path(params["workdir"])
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.media_dir = Path(params["media_dir"]) if params.get("media_dir") else None
        self.cache_dir = Path(params["cache_dir"]) if params.get("cache_dir") else self.workdir / "cache"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.options: dict = params.get("options") or {}
        self.cancelled = threading.Event()
        self._writer = writer
        self._children: set = set()
        self._last = (None, 0.0)
        self.events: list[dict] = []  # what was reported (tests, and the final stats)

    # -- inputs --
    @property
    def url(self) -> str:
        return self.clip.get("url") or self.draft.get("url") or ""

    def extra(self, key: str, default=None):
        """A key of the clip's extra (the page adapter's ClipDraft.extra lands there too)."""
        for src in (self.clip.get("extra"), self.draft.get("extra")):
            if isinstance(src, dict) and src.get(key) not in (None, "", []):
                return src[key]
        return default

    # -- progress --
    def progress(self, stage: str, progress: float | None = None, message: str | None = None) -> None:
        """Report a stage; repeated reports of one stage are sent at most once a second."""
        now = time.monotonic()
        last_stage, last_at = self._last
        if stage == last_stage and progress is not None and progress < 1 and now - last_at < 1:
            return
        self._last = (stage, now)
        ev = {"job_id": self.id, "stage": stage,
              "progress": None if progress is None else round(max(0.0, min(1.0, float(progress))), 3)}
        if message:
            ev["message"] = message
        self.events.append(ev)
        if self._writer:
            self._writer.send({"method": "progress", "params": ev})

    # -- cancellation --
    def check(self) -> None:
        """Raise if the job was cancelled (for code running in threads)."""
        if self.cancelled.is_set():
            raise PluginError("job.cancelled", "已取消")

    def track(self, proc) -> None:
        self._children.add(proc)

    def untrack(self, proc) -> None:
        self._children.discard(proc)

    def cancel(self) -> None:
        self.cancelled.set()
        for p in list(self._children):
            try:
                p.kill()
            except (ProcessLookupError, OSError):
                pass


Handler = Callable[[Job], Awaitable[dict]]


def _protect_stdout():
    """The real stdout for protocol lines; fd 1 (and sys.stdout) now go to stderr."""
    proto = os.fdopen(os.dup(1), "wb", buffering=0)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    return proto


def setup_logging(plugin: str) -> None:
    h = logging.StreamHandler(sys.stderr)
    h.setFormatter(_JsonFormatter(plugin))
    root = logging.getLogger()
    root.handlers[:] = [h]
    root.setLevel(logging.INFO)
    for noisy in ("httpx", "httpcore", "numba", "urllib3"):  # one line per request is too much
        logging.getLogger(noisy).setLevel(logging.WARNING)


def to_error(e: BaseException) -> PluginError:
    """Any exception → a PluginError with a core error code."""
    if isinstance(e, PluginError):
        return e
    name = type(e).__name__
    mod = type(e).__module__ or ""
    if isinstance(e, TimeoutError) or "Timeout" in name:
        return PluginError("net.timeout", f"{name}: {e}"[:500])
    if mod.startswith(("httpx", "httpcore")) or isinstance(e, ConnectionError):
        return PluginError("net.failed", f"{name}: {e}"[:500])
    return PluginError("bug.internal", f"{name}: {e}"[:500], retryable=True)


def serve(plugin: str, version: int, handler: Handler) -> None:
    """Run the protocol loop until the core closes stdin; then exit the process."""
    proto = _protect_stdout()
    setup_logging(plugin)
    writer = _Writer(proto)
    try:
        asyncio.run(_main(plugin, version, handler, writer))
    finally:
        logging.shutdown()
        # Threads stuck in blocking calls (a download) must not keep us alive.
        os._exit(0)


async def _main(plugin: str, version: int, handler: Handler, writer: _Writer) -> None:
    loop = asyncio.get_running_loop()
    inbox: asyncio.Queue = asyncio.Queue()

    def reader() -> None:
        stdin = sys.stdin.buffer
        while True:
            line = stdin.readline(MAX_LINE + 1)
            if not line:
                loop.call_soon_threadsafe(inbox.put_nowait, None)
                return
            if len(line) > MAX_LINE and not line.endswith(b"\n"):
                while True:  # drop the rest of an over-long line, keep serving
                    rest = stdin.readline(MAX_LINE)
                    if not rest or rest.endswith(b"\n"):
                        break
                line = b"\x00too-long"
            loop.call_soon_threadsafe(inbox.put_nowait, line)

    threading.Thread(target=reader, daemon=True, name="stdin").start()
    running: dict[str, tuple[asyncio.Task, Job]] = {}

    async def run(job: Job, req_id) -> None:
        t0 = time.monotonic()
        try:
            result = await handler(job)
            if job.cancelled.is_set():
                raise asyncio.CancelledError
            writer.result(req_id, result)
            log.info("job %s done in %.1fs", job.id, time.monotonic() - t0)
        except asyncio.CancelledError:
            writer.error(req_id, "job.cancelled", "已取消", retryable=True)
            log.info("job %s cancelled", job.id)
        except BaseException as e:  # noqa: BLE001 — every failure goes back to the core
            pe = to_error(e)
            if pe.code == "job.cancelled":
                writer.error(req_id, pe.code, pe.message, True)
            else:
                log.error("job %s failed: %s", job.id, pe.message, exc_info=not isinstance(e, PluginError))
                writer.error(req_id, pe.code, pe.message, pe.retryable)
        finally:
            job.cancel()  # no child outlives the job
            running.pop(job.id, None)

    while True:
        line = await inbox.get()
        if line is None:
            break
        if line == b"\x00too-long":
            writer.error(None, "rpc.invalid", "line too long", rpc_code=-32600)
            continue
        try:
            msg = json.loads(line)
            if not isinstance(msg, dict):
                raise ValueError("not an object")
        except ValueError as e:
            writer.error(None, "rpc.parse", str(e), rpc_code=-32700)
            continue
        method, req_id, params = msg.get("method"), msg.get("id"), msg.get("params") or {}
        if method == "initialize":
            writer.result(req_id, {"plugin_version": version, "protocol": PROTOCOL})
        elif method == "process":
            if running:
                writer.error(req_id, "rpc.invalid", "a job is already running", rpc_code=-32600)
                continue
            try:
                job = Job(params, writer)
            except (KeyError, TypeError, OSError) as e:
                writer.error(req_id, "rpc.invalid_params", f"bad process params: {e}", rpc_code=-32602)
                continue
            running[job.id] = (asyncio.create_task(run(job, req_id)), job)
        elif method == "cancel":
            entry = running.get(str(params.get("job_id") or ""))
            if entry:
                entry[1].cancel()
                entry[0].cancel()
            if req_id is not None:
                writer.result(req_id, {})
        elif req_id is not None:
            writer.error(req_id, "rpc.method_not_found", f"unknown method {method}", rpc_code=-32601)

    # stdin closed: the core is gone or done with us.
    for task, job in list(running.values()):
        job.cancel()
        task.cancel()
    if running:
        await asyncio.wait([t for t, _ in running.values()], timeout=5)
