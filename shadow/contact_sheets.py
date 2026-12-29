"""Frames from the middle of each line, tiled into a few numbered pictures for Gemini.

The frame is only a hint: it often shows the listener or a wide shot rather than the speaker."""
from __future__ import annotations

import io
import subprocess
from pathlib import Path

COLUMNS, ROWS = 4, 5
TILE_WIDTH = 384  # four across is about 1500 px: faces stay readable, a sheet stays small


def grab(video: Path, seconds: float, target: Path) -> Path | None:
    """One small JPEG at `seconds`; None when the video gives no picture there."""
    if not target.is_file():
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-ss", f"{max(seconds, 0):.3f}",
                            "-i", str(video), "-frames:v", "1", "-vf", f"scale={TILE_WIDTH}:-2", "-q:v", "5",
                            str(target)], check=True, capture_output=True, timeout=30)
        except (OSError, subprocess.SubprocessError):
            return None
    return target if target.is_file() and target.stat().st_size else None


def sheets(frames: list[tuple[int, Path]]) -> list[bytes]:
    """JPEG contact sheets of [(line id, frame file)], twenty to a sheet, the id in each tile's corner."""
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError:  # without Pillow the request is text only
        return []
    font = ImageFont.load_default(28)
    made = []
    for first in range(0, len(frames), COLUMNS * ROWS):
        tiles = []
        for number, path in frames[first:first + COLUMNS * ROWS]:
            with Image.open(path) as image:
                tiles.append((number, image.convert("RGB")))
        width, height = TILE_WIDTH, max(image.height for _, image in tiles)
        sheet = Image.new("RGB", (width * COLUMNS, height * -(-len(tiles) // COLUMNS)), "black")
        draw = ImageDraw.Draw(sheet)
        for index, (number, image) in enumerate(tiles):
            x, y = index % COLUMNS * width, index // COLUMNS * height
            sheet.paste(image, (x, y))
            box = draw.textbbox((x + 6, y + 4), str(number), font=font)
            draw.rectangle((box[0] - 5, box[1] - 4, box[2] + 5, box[3] + 4), fill="black")
            draw.text((x + 6, y + 4), str(number), fill="yellow", font=font)
        buffer = io.BytesIO()
        sheet.save(buffer, "JPEG", quality=80)
        made.append(buffer.getvalue())
    return made
