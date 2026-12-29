"""What the queue screen remembers between runs: `<data>/queue_state.json`.

`hidden` jobs were removed from the list (their files stay), `held` stops the next film from starting,
`info` keeps what was read from each video so it is inspected once."""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import threading
from pathlib import Path

from shadow import config, media

DEFAULT = {"hidden": [], "held": False, "paused_by_queue": [], "only_groups": [], "collapsed": [], "series": {}, "skip_finished": True, "keep_subfolders": False, "info": {}, "loudness": {}}


def _path() -> Path:
    return config.DATA / "queue_state.json"


def load() -> dict:
    try:
        stored = json.loads(_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        stored = {}
    return {**json.loads(json.dumps(DEFAULT)), **stored}


_lock = threading.RLock()  # films are imported on another thread while the window saves too


def save(**changes) -> dict:
    with _lock:
        state = {**load(), **changes}
        _path().parent.mkdir(parents=True, exist_ok=True)
        temporary = _path().with_name("queue_state.json.tmp")
        temporary.write_text(json.dumps(state, ensure_ascii=False, indent=1), encoding="utf-8")
        temporary.replace(_path())
        return state


def remember(source: str, info: dict) -> None:
    with _lock:
        save(info={**load()["info"], source: info})


def measured(key: str, level: float | None) -> None:
    with _lock:
        save(loudness={**load()["loudness"], key: level})


def hide(identifiers) -> None:
    save(hidden=sorted({*load()["hidden"], *identifiers}))


def group_of(job: dict) -> str:
    """The folder a film came from, which is what it is grouped and remembered by."""
    params = job["params"]
    return params.get("group") or (str(Path(params["source"]).parent) if params.get("source") else "")


def series_name(group: str) -> str:
    """The series a folder's films belong to: its name, told apart from another folder of that name."""
    with _lock:
        names = load()["series"]
        if group in names:
            return names[group]
        name = re.sub(r"[^\w\- ]+", "-", Path(group).name).strip(" -") or "series"
        if name in names.values():
            name = f"{name}-{hashlib.sha256(group.encode()).hexdigest()[:4]}"
        save(series={**names, group: name})
        return name


def next_job() -> str | None:
    """The waiting job to start now: none while the queue is held, only the chosen groups if some were."""
    from shadow import jobs

    state = load()
    if state["held"]:
        return None
    if not state["only_groups"]:
        return jobs.claim_next()
    waiting = sorted(jobs.list_jobs(jobs.QUEUED, limit=1000), key=lambda j: (j["priority"], j["created_at"]))
    return next((j["id"] for j in waiting if group_of(j) in state["only_groups"]), None)


def video_info(source: Path) -> dict:
    """Length, picture size, file size and whether an earlier job already did the slow steps for this film."""
    found = {"size": source.stat().st_size, "duration": 0.0, "width": 0, "height": 0, "cached": False}
    try:
        probed = media.probe(source)
        found["duration"] = probed["duration"]
        if probed["video"]:
            found.update(width=probed["video"][0].get("width") or 0, height=probed["video"][0].get("height") or 0)
    except (media.MediaError, OSError, ValueError, subprocess.SubprocessError) as error:
        found["problem"] = str(error)[:200]
        return found
    with source.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()[:24]
    found["cached"] = any((config.DATA / "cache" / "stems").glob(f"{digest}-*"))
    return found


def loudness(video: Path) -> float | None:
    """Integrated loudness in LUFS."""
    result = subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-i", str(video), "-vn", "-af", "ebur128",
                             "-f", "null", "-"], capture_output=True, text=True, timeout=900)
    values = re.findall(r"I:\s+(-?\d+(?:\.\d+)?) LUFS", result.stderr)
    return float(values[-1]) if values else None
