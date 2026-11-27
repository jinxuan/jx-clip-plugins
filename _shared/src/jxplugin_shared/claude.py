"""Stateless calls to the user's own `claude` CLI (ported from the old app's polish.claude).

    claude -p --output-format json --no-session-persistence --strict-mcp-config
           --model <m> --append-system-prompt <system> --tools ""

The prompt goes in on stdin; `--tools` takes a variable number of values, so it
is last, and "" means no tools at all (LESSONS 4.5). The child gets a clean
environment: no CLAUDE* / ANTHROPIC_* / MCP_* / OTEL_* from whatever started us
(LESSONS 4.2.3), so it is never a sub-session of a running Claude Code, and
/opt/homebrew/bin is on PATH.

Every call is recorded in CALLS (model, seconds, cost) for the job's stats.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import tempfile
import time
from pathlib import Path

CALL_TIMEOUT = 600
DROP_PREFIXES = ("CLAUDE", "ANTHROPIC_", "MCP_", "OTEL_")
EXTRA_PATH = ("/opt/homebrew/bin", "/usr/local/bin", str(Path.home() / ".local/bin"))

CALLS: list[dict] = []


class ClaudeError(RuntimeError):
    pass


def claude_bin() -> str | None:
    env = os.environ.get("JXPLUGIN_CLAUDE")
    if env:
        return env
    found = shutil.which("claude", path=clean_env()["PATH"])
    if found:
        return found
    for p in ("/opt/homebrew/bin/claude", str(Path.home() / ".local/bin/claude"), "/usr/local/bin/claude"):
        if os.access(p, os.X_OK):
            return p
    return None


def clean_env() -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith(DROP_PREFIXES)}
    parts = (env.get("PATH") or "/usr/bin:/bin").split(":")
    env["PATH"] = ":".join([p for p in EXTRA_PATH if p not in parts] + parts)
    return env


def usage_summary(calls: list[dict] | None = None) -> dict:
    calls = CALLS if calls is None else calls
    by: dict[str, dict] = {}
    for c in calls:
        m = by.setdefault(c["model"], {"calls": 0, "seconds": 0.0, "cost_usd": 0.0,
                                       "input_tokens": 0, "output_tokens": 0})
        m["calls"] += 1
        m["seconds"] = round(m["seconds"] + c["seconds"], 1)
        m["cost_usd"] = round(m["cost_usd"] + (c.get("cost_usd") or 0), 4)
        m["input_tokens"] += c.get("input_tokens") or 0
        m["output_tokens"] += c.get("output_tokens") or 0
    return by


async def claude(prompt: str, system: str, model: str, timeout: int = CALL_TIMEOUT, job=None) -> str:
    """One stateless `claude -p` call without tools; returns the answer text."""
    exe = claude_bin()
    if not exe:
        raise ClaudeError("没有找到 claude CLI")
    t0 = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="jxplugin-claude-") as cwd:
        p = await asyncio.create_subprocess_exec(
            exe, "-p", "--output-format", "json", "--no-session-persistence", "--strict-mcp-config",
            "--model", model, "--append-system-prompt", system, "--tools", "",
            cwd=cwd, env=clean_env(), stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE)
        if job is not None:
            job.track(p)
        try:
            out, err = await asyncio.wait_for(p.communicate(prompt.encode()), timeout)
        except TimeoutError:
            p.kill()
            raise ClaudeError(f"claude 超时（{timeout}s）")
        except asyncio.CancelledError:
            p.kill()
            raise
        finally:
            if job is not None:
                job.untrack(p)
    text = out.decode(errors="replace")
    for line in [text] + text.splitlines():
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and obj.get("type") == "result":
            usage = obj.get("usage") or {}
            CALLS.append({"model": model, "seconds": round(time.monotonic() - t0, 1),
                          "cost_usd": obj.get("total_cost_usd"),
                          "input_tokens": (usage.get("input_tokens") or 0)
                          + (usage.get("cache_read_input_tokens") or 0)
                          + (usage.get("cache_creation_input_tokens") or 0),
                          "output_tokens": usage.get("output_tokens") or 0})
            if obj.get("is_error"):
                raise ClaudeError(str(obj.get("result"))[:300])
            return obj.get("result") or ""
    raise ClaudeError((err.decode(errors="replace") or "claude 没有输出")[:300])
