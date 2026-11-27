"""The heavy models, run in a child process so their memory is freed after each episode.

Ported from the old app's podcast/ml.py unchanged (Qwen3-ASR via mlx-qwen3-asr, senko).

    python -m jxplugin_podcast.ml asr WAV OUT.json [--context TEXT] [--language Chinese]
    python -m jxplugin_podcast.ml diarize WAV OUT.json

`asr` prints progress as JSON lines ({"progress": 0.42}); both write their result to OUT.json.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import json
import os
import sys

ASR_MODEL = os.environ.get("JXPLUGIN_ASR_MODEL", "mlx-community/Qwen3-ASR-1.7B-8bit")


def asr(wav: str, out: str, context: str, language: str | None) -> None:
    from mlx_qwen3_asr import transcribe

    out_stream = sys.stdout

    def progress(ev: dict) -> None:
        if "progress" in ev:
            print(json.dumps({"progress": round(float(ev["progress"]), 3)}), file=out_stream, flush=True)

    with contextlib.redirect_stdout(sys.stderr):  # keep stdout for progress lines
        r = transcribe(wav, model=ASR_MODEL, context=context, language=language or None,
                       return_timestamps=True, return_chunks=True, on_progress=progress)
    d = dataclasses.asdict(r) if dataclasses.is_dataclass(r) else dict(r)
    with open(out, "w") as f:  # noqa: SIM117
        json.dump({k: d.get(k) for k in ("text", "language", "segments", "chunks")}, f, ensure_ascii=False)


def diarize(wav: str, out: str) -> None:
    import senko

    with contextlib.redirect_stdout(sys.stderr):
        r = senko.Diarizer(warmup=True, quiet=True).diarize(wav, generate_colors=False)
    segs = (r or {}).get("merged_segments") or []
    with open(out, "w") as f:
        json.dump([{"speaker": s["speaker"], "start": float(s["start"]), "end": float(s["end"])} for s in segs], f)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("asr", "diarize"))
    ap.add_argument("wav")
    ap.add_argument("out")
    ap.add_argument("--context", default="")
    ap.add_argument("--language", default=None)
    a = ap.parse_args()
    if a.cmd == "asr":
        asr(a.wav, a.out, a.context, a.language)
    else:
        diarize(a.wav, a.out)


if __name__ == "__main__":
    main()
