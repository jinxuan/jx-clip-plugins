#!/usr/bin/env python3
"""Run one plugin job through the stdio protocol, like the core does (manual dev check).

    python3 plugins/scripts/drive.py <plugin dir> <url> [--platform youtube] [--workdir DIR]
                                     [--cache DIR] [--extra '{"podcast.audio_url": "…"}'] [--redo polish]

Prints progress notifications as they come, then a summary of the ProcessResult;
the full result is saved as <workdir>/result.json. Uses a temp workdir by default.
Standard library only.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("plugin_dir")
    ap.add_argument("url")
    ap.add_argument("--platform")
    ap.add_argument("--workdir")
    ap.add_argument("--cache")
    ap.add_argument("--extra", default="{}")
    ap.add_argument("--redo")
    ap.add_argument("--cancel-after", type=float)
    a = ap.parse_args()

    pdir = Path(a.plugin_dir).resolve()
    manifest = json.loads((pdir / "manifest.json").read_text())
    work = Path(a.workdir or tempfile.mkdtemp(prefix=f"jxplugin-{manifest['id']}-"))
    work.mkdir(parents=True, exist_ok=True)
    cache = Path(a.cache) if a.cache else work.parent / (work.name + "-cache")
    cache.mkdir(parents=True, exist_ok=True)
    platform = a.platform or manifest["platforms"][0]
    extra = {"process": True, **json.loads(a.extra)}
    draft = {"schema_version": 1, "url": a.url, "platform": platform, "parser": "manual@0",
             "markdown": "", "images": [], "extra": extra}
    clip = {"id": "0" * 32, "url": a.url, "platform": platform, "extra": extra, "state": "pending"}
    params = {"job_id": "manual-1", "clip": clip, "draft": draft, "workdir": str(work),
              "media_dir": str(work / "_media"), "cache_dir": str(cache),
              "options": {"redo": a.redo} if a.redo else {}}

    t0 = time.monotonic()
    p = subprocess.Popen(manifest["run"], cwd=pdir, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE, text=True, bufsize=1)
    log_lines: list[str] = []

    def err() -> None:
        for line in p.stderr:
            log_lines.append(line)
            print("  [log]", line.rstrip()[:300], file=sys.stderr)

    threading.Thread(target=err, daemon=True).start()

    def send(msg: dict) -> None:
        p.stdin.write(json.dumps({"jsonrpc": "2.0", **msg}, ensure_ascii=False) + "\n")
        p.stdin.flush()

    send({"id": 1, "method": "initialize", "params": {"protocol": 1, "core_version": "manual"}})
    send({"id": 2, "method": "process", "params": params})
    if a.cancel_after:
        threading.Timer(a.cancel_after, lambda: send({"id": 3, "method": "cancel",
                                                       "params": {"job_id": "manual-1"}})).start()
    result = None
    for line in p.stdout:
        msg = json.loads(line)
        if msg.get("method") == "progress":
            ev = msg["params"]
            print(f"{time.monotonic() - t0:7.1f}s  {ev['stage']:<10} {ev.get('progress')!s:<6} {ev.get('message') or ''}")
        elif msg.get("id") == 1:
            print("initialize →", msg.get("result"))
        elif msg.get("id") == 2:
            result = msg
            break
        else:
            print("other:", msg)
    p.stdin.close()
    p.wait(timeout=30)
    took = time.monotonic() - t0
    (work / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=1))
    if "error" in result:
        print(f"ERROR after {took:.1f}s:", json.dumps(result["error"], ensure_ascii=False))
        return 1
    r = result["result"]
    print(f"\nOK in {took:.1f}s — workdir {work}")
    print("title:", r.get("title"), "| parser:", r.get("parser"))
    print("media:", len(r.get("media") or []), [m.get("path") or m.get("url") for m in (r.get("media") or [])][:12])
    print("attachments:", r.get("attachments"))
    print("comments:", len(r.get("comments") or []))
    print("extra:", json.dumps({k: v for k, v in (r.get("extra") or {}).items()
                                if not isinstance(v, list) or len(v) < 8}, ensure_ascii=False)[:1500])
    print("text chars:", len(r.get("text") or ""))
    print("---- text (first 1500 chars) ----")
    print((r.get("text") or "")[:1500])
    return 0


if __name__ == "__main__":
    sys.exit(main())
