"""Copy a finished film into the folder the user chose: one video per episode, in a folder named like its own."""
from __future__ import annotations

import re
import shutil
from pathlib import Path

from shadow import config


def newest(folder: Path, stem: str, suffix: str) -> Path | None:
    """A rerun writes `movie_khmer (2).mp4` beside the first; the latest one counts."""
    found = [p for p in folder.glob(f"{stem}*{suffix}") if p.stem == stem or p.stem.startswith(f"{stem} (")]
    return max(found, key=lambda p: p.stat().st_mtime, default=None)


def relative_folder(params: dict) -> Path:
    """`Folder A` or `Folder A/extras`: the input folder's name, mirrored. Never leaves the output root."""
    wanted = params.get("subfolder") or Path(params.get("group") or "").name
    if not wanted and params.get("source"):
        wanted = Path(params["source"]).parent.name
    return Path(*[part for part in Path(wanted or "").parts if part not in ("..", "/", "\\", ".")])


def target(params: dict, root: str | Path, suffix: str = ".mp4") -> Path:
    name = Path(params.get("source_name") or params.get("input") or "film").stem
    name = re.sub(r" \(\d+\)$", "", name)  # the app's own copy of a second file of the same name
    return Path(root) / relative_folder(params) / f"{name}_khmer{suffix}"


def _copy(source: Path, wanted: Path) -> Path:
    wanted.parent.mkdir(parents=True, exist_ok=True)
    place = config.unique_path(wanted)  # an earlier render is never written over
    partial = place.with_name(place.name + ".part")
    shutil.copyfile(source, partial)
    partial.replace(place)
    return place


def deliver(job_id: str, params: dict, root: str | Path, sidecars: bool = False) -> list[Path]:
    """The film itself (the voice track or subtitles when that is all the job made), plus `.srt` if asked."""
    folder = next(config.OUTPUTS.glob(f"*-{job_id}"), None)
    if folder is None:
        return []
    video = newest(folder, "movie_khmer", ".mp4") or newest(folder, "movie_khmer", ".mkv") \
        or newest(folder, "movie_khmer_audio", ".wav")
    subtitles = newest(folder, "movie_khmer", ".srt")
    main = video or subtitles
    if main is None:
        return []
    made = [_copy(main, target(params, root, main.suffix))]
    if sidecars and video and subtitles:
        made.append(_copy(subtitles, made[0].with_suffix(".srt")))
    return made
