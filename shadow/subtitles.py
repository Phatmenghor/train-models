"""Subtitle import/export. Segment dicts: {id, start, end, zh, km, speaker}."""
from __future__ import annotations

from pathlib import Path

import pysubs2

from shadow.text import chinese, khmer


COMMON = set("的一是不了在人有我他这個个们們中来來上大为為和国國地到以说說时時要就出会會可也你对對生能而子那得于着著下")


def decode(data: bytes, name: str) -> str:
    """UTF first. GB18030 also accepts Big5 bytes (as nonsense), so score both by common characters."""
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        pass
    candidates = []
    for encoding in ("gb18030", "big5hkscs"):
        try:
            text = data.decode(encoding)
        except UnicodeDecodeError:
            continue
        candidates.append((sum(c in COMMON for c in text), text))
    if not candidates:
        raise ValueError(f"Could not decode subtitle file {name}")
    return max(candidates, key=lambda c: c[0])[1]


def load(path: Path) -> list[dict]:
    """Import existing Chinese subtitles as transcript segments."""
    subs = pysubs2.SSAFile.from_string(decode(path.read_bytes(), path.name),
                                       format_=path.suffix.lstrip(".").lower() or None)
    segments = []
    for event in sorted(subs, key=lambda e: e.start):
        text = event.plaintext.replace("\n", " ").strip()
        if event.is_comment or not chinese.cjk_count(text):
            continue
        segments.append({"id": len(segments) + 1, "start": event.start / 1000, "end": event.end / 1000,
                         "zh": chinese.normalize(text), "flags": []})
    return segments


def wrap_khmer(text: str, width: int = 42) -> str:
    return "\n".join(khmer.split_long(text, width))


def save(segments: list[dict], path: Path, languages: tuple[str, ...]) -> Path:
    """Write SRT or ASS (chosen by suffix). languages is ('zh',), ('km',) or ('km','zh')."""
    subs = pysubs2.SSAFile()
    subs.styles["Default"].fontname = "Noto Sans Khmer" if "km" in languages else "Noto Sans CJK SC"
    for segment in segments:
        lines = [wrap_khmer(segment[lang]) if lang == "km" else segment[lang]
                 for lang in languages if segment.get(lang)]
        if not lines:
            continue
        event = pysubs2.SSAEvent(start=round(segment["start"] * 1000), end=round(segment["end"] * 1000))
        event.plaintext = "\n".join(lines)
        subs.append(event)
    subs.save(str(path), encoding="utf-8")
    return path
