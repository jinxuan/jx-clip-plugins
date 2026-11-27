"""Test helper: drive a plugin module through the stdio protocol, as the core does."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path


def process_params(workdir: Path, url: str, platform: str, extra: dict | None = None,
                   options: dict | None = None, cache_dir: Path | None = None, draft: dict | None = None) -> dict:
    extra = {"process": True, **(extra or {})}
    d = draft if draft is not None else {"schema_version": 1, "url": url, "platform": platform,
                                         "parser": "test@1", "markdown": "", "images": [], "extra": extra}
    return {"job_id": "job-1", "workdir": str(workdir), "media_dir": str(workdir / "_media"),
            "cache_dir": str(cache_dir or workdir / "_cache"), "options": options or {},
            "clip": {"id": "c" * 32, "url": url, "platform": platform, "state": "pending", "extra": extra},
            "draft": d}


def run_plugin(module: str, params: dict, env: dict | None = None, timeout: float = 120,
               extra_lines: list[dict] | None = None) -> tuple[list[dict], dict, str]:
    """(progress events, the `process` response, stderr). Sends initialize + process, then closes stdin
    once the response arrives."""
    lines = [{"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocol": 1, "core_version": "test"}},
             {"jsonrpc": "2.0", "id": 2, "method": "process", "params": params}, *(extra_lines or [])]
    p = subprocess.Popen([sys.executable, "-m", module], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE, env={**os.environ, **(env or {})})
    for m in lines:
        p.stdin.write((json.dumps(m, ensure_ascii=False) + "\n").encode())
    p.stdin.flush()
    events, init, resp = [], None, None
    for raw in p.stdout:
        msg = json.loads(raw)  # every stdout line must be protocol JSON
        assert msg.get("jsonrpc") == "2.0", msg
        if msg.get("method") == "progress":
            events.append(msg["params"])
        elif msg.get("id") == 1:
            init = msg
        elif msg.get("id") == 2:
            resp = msg
            break
    p.stdin.close()
    err = p.stderr.read().decode(errors="replace")
    p.wait(timeout=timeout)
    assert init and init["result"]["protocol"] == 1, init
    assert resp is not None, err[-2000:]
    return events, resp, err
