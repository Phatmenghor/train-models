"""Captions drawn into the picture.

Pillow (with libraqm, which shapes Khmer: vowel placement, stacked consonants) renders each caption to a
transparent strip and ffmpeg overlays it, so this does not depend on ffmpeg being built with libass.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING

from shadow.text import khmer

if TYPE_CHECKING:
    from PIL import ImageFont

# Burned-in choices: which languages each shows, top line first.
LANGUAGES = {"khmer": ("km",), "bilingual": ("km", "zh"), "chinese": ("zh",)}
_FONTS = {
    "km": ("/System/Library/Fonts/Supplemental/Khmer Sangam MN.ttf",
           "/usr/share/fonts/truetype/noto/NotoSansKhmer-Regular.ttf",
           "/usr/share/fonts/truetype/khmeros/KhmerOSbattambang.ttf",
           "C:/Windows/Fonts/LeelawUI.ttf"),
    "zh": ("/System/Library/Fonts/Hiragino Sans GB.ttc", "/System/Library/Fonts/STHeiti Medium.ttc",
           "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "C:/Windows/Fonts/msyh.ttc"),
}
MAX_ROWS = 2


def font_path(language: str) -> str:
    override = os.environ.get("SHADOW_SUBTITLE_FONT") if language == "km" else None
    for candidate in (override, *_FONTS[language]):
        if candidate and Path(candidate).is_file():
            return candidate
    raise RuntimeError(f"No {'Khmer' if language == 'km' else 'Chinese'} font was found for burned-in subtitles; "
                       "install one, set SHADOW_SUBTITLE_FONT, or choose selectable subtitles")


def wrap(text: str, language: str, font: "ImageFont.FreeTypeFont", width: int) -> list[str]:
    """Greedy wrapping: Khmer breaks at its spaces (phrases) or between syllables, never inside one."""
    if language == "km":
        units = []
        for number, phrase in enumerate(text.split()):
            parts = [phrase] if font.getlength(phrase) <= width else khmer.clusters(phrase)
            units += [(" " if number and not index else "") + part for index, part in enumerate(parts)]
    else:
        units = list(text)
    rows, current = [], ""
    for unit in units:
        if current and font.getlength(current + unit) > width:
            rows.append(current)
            current = unit.lstrip()
        else:
            current += unit
    return rows + [current] if current else rows


def _layout(texts: list[tuple[str, str]], width: int, size: int) -> "list[tuple[str, ImageFont.FreeTypeFont]]":
    """Rows for one moment; the type shrinks, down to two thirds, to keep each caption within two rows."""
    from PIL import ImageFont

    for shrink in (1.0, 0.85, 0.72, 0.66):
        rows, fits = [], True
        for language, text in texts:
            font = ImageFont.truetype(font_path(language), max(12, round(size * shrink)))
            wrapped = wrap(text, language, font, round(width * 0.9))
            fits = fits and len(wrapped) <= MAX_ROWS
            rows += [(row, font) for row in wrapped]
        if fits:
            break
    return rows


def render(segments: list[dict], folder: Path, languages: tuple[str, ...], width: int, height: int,
           duration: float) -> Path:
    """Write caption strips and an ffmpeg concat list covering the whole film; returns the list."""
    from PIL import Image, ImageDraw, ImageFont, features  # here, so a missing library cannot disable movie jobs

    if not features.check("raqm"):
        raise RuntimeError("Pillow lacks libraqm, so Khmer would be drawn wrongly; choose selectable subtitles")
    folder.mkdir(parents=True, exist_ok=True)
    size = max(14, round(min(height * 0.058, width * 0.043)))
    strip = min(height, round(size * 1.65 * MAX_ROWS * len(languages) + height * 0.06))
    Image.new("RGBA", (width, strip)).save(folder / "blank.png")
    events = [(max(0.0, s["start"]), min(duration, s["end"]), s) for s in segments
              if any(s.get(language) for language in languages)]
    moments = sorted({0.0, duration, *(t for start, end, _ in events for t in (start, end))})
    lines, name = [], "blank.png"
    for number, (start, end) in enumerate(zip(moments, moments[1:])):
        active = [s for first, last, s in events if first <= start and last >= end]
        name = "blank.png"
        if active:
            rows = _layout([(language, s[language]) for s in active for language in languages if s.get(language)],
                           width, size)
            image = Image.new("RGBA", (width, strip))
            draw = ImageDraw.Draw(image)
            bottom = strip - round(height * 0.05)
            for row, font in reversed(rows):
                draw.text((width / 2, bottom), row, font=font, anchor="md", fill="white",
                          stroke_width=max(1, round(font.size / 13)), stroke_fill="black")
                bottom -= round(font.size * 1.6)
            name = f"{number:05d}.png"
            image.save(folder / name)
        lines.append(f"file '{name}'\nduration {end - start:.3f}")
    target = folder / "captions.txt"
    target.write_text("ffconcat version 1.0\n" + "\n".join(lines) + f"\nfile '{name}'\n", encoding="utf-8")
    return target
