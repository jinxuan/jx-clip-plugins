"""Per-show dictionaries: corrections the user confirmed, used for every later episode.

Ported from the old app's podcast/dictionary.py. The old app stored one JSON file
per show in the library (podcasts/<show_key>.json); here the plugin never
touches the library, so the dictionary comes in with the job
(`process.options.dictionary`, {show, terms: [{wrong, right}], names: []}) once
the core keeps one. Without it the dictionary is empty, as for a new show.

Nothing is learned automatically: entries come only from the user confirming a
suggestion (see `suggestions`, for the review UI).
"""

from __future__ import annotations

from difflib import SequenceMatcher


def load(d: dict | None, show: str | None = None) -> dict:
    d = dict(d or {})
    d.setdefault("show", show)
    d["terms"] = [t for t in d.get("terms") or [] if isinstance(t, dict) and (t.get("right") or "").strip()]
    d["names"] = [n for n in d.get("names") or [] if isinstance(n, str) and n.strip()]
    return d


def apply(text: str, d: dict) -> str:
    """Replace every confirmed wrong spelling (longest first)."""
    for t in sorted((t for t in d.get("terms") or [] if t.get("wrong")), key=lambda t: -len(t["wrong"])):
        text = text.replace(t["wrong"], t["right"])
    return text


def vocabulary(d: dict) -> list[str]:
    """Correct spellings to prime speech recognition and the editor with."""
    out: list[str] = []
    for w in [*(d.get("names") or []), *(t["right"] for t in d.get("terms") or [])]:
        if w and w not in out:
            out.append(w)
    return out


def _content(s: str) -> str:
    import re
    return re.sub(r"[\W_]+", "", s)


def suggestions(old: str, new: str, lang: str) -> list[dict]:
    """What a hand edit corrected, as "wrong → right" pairs worth remembering for the show.
    Only short substitutions count (a word or a name), not rewritten sentences. A one-
    character fix in Chinese takes its neighbour along (陈倩 → 陈茜, not 倩 → 茜)."""
    zh = lang == "zh"
    a, b = (list(old), list(new)) if zh else (old.split(), new.split())
    join = "".join if zh else " ".join
    limit = 12 if zh else 4
    out: list[dict] = []
    for op, i1, i2, j1, j2 in SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if op != "replace" or i2 - i1 > limit or j2 - j1 > limit:
            continue
        if zh and max(i2 - i1, j2 - j1) < 2:
            if i1 > 0 and _content(a[i1 - 1]):
                i1, j1 = i1 - 1, j1 - 1
            elif i2 < len(a) and _content(a[i2]):
                i2, j2 = i2 + 1, j2 + 1
        frm, to = join(a[i1:i2]).strip("，。、,.!?！？ "), join(b[j1:j2]).strip("，。、,.!?！？ ")
        if _content(frm) and _content(to) and frm != to and {"wrong": frm, "right": to} not in out:
            out.append({"wrong": frm, "right": to})
    return out
