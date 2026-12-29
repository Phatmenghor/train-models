"""One file that carries a series: its characters' voices, names and voicing settings (`.shadowref.json`).

The live copy is the series folder in the app's data, which every episode of the series reads and adds to.
The file is a snapshot of it, to keep or to bring to another computer."""
from __future__ import annotations

import base64
import json
import re
import shutil
import time
from pathlib import Path

from shadow import series, voice_bank, voice_memory

SUFFIX = ".shadowref.json"
SETTINGS = ("cfg_value", "inference_timesteps", "style", "voice_style", "mode")
_SAFE = re.compile(r"(voices/)?[\w\-. ]+\.wav")
MAX_BYTES = 200 * 2**20


def active(name: str) -> bool:
    return bool(series.cast(name) or voice_memory.load(name) or (series.folder(name) / "glossary.json").is_file())


def _pack(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def export(name: str, destination: Path, settings: dict | None = None) -> Path:
    folder = series.folder(name)
    memory = voice_memory.load(name)
    used = {voice for entry in memory.values()
            for voice in (entry.get("primary_voice_id"), *(entry.get("emotions") or {}).values()) if voice}
    added = voice_bank._added()
    bundle = {
        "format": "shadowref", "version": 1, "series": name,
        "cast": series.cast(name), "voice_memory": memory,
        "glossary": series._read(folder / "glossary.json", {}),
        "settings": {k: v for k, v in (settings or series._read(folder / "settings.json", {})).items() if k in SETTINGS},
        "voices": {f"voices/{p.name}": _pack(p) for p in sorted((folder / "voices").glob("*.wav"))},
        "bank": {key: {**added[key], "audio": _pack(voice_bank.folder() / added[key]["file"])}
                 for key in sorted(used) if key in added and (voice_bank.folder() / added[key]["file"]).is_file()},
    }
    destination = Path(destination)
    destination.write_text(json.dumps(bundle, ensure_ascii=False), encoding="utf-8")
    return destination


def load(source: Path, name: str) -> dict:
    """Make `name`'s voices, names and settings those in the file. What was there is kept in a backup folder."""
    if Path(source).stat().st_size > MAX_BYTES:
        raise ValueError("The reference file is too large to be one")
    try:
        bundle = json.loads(Path(source).read_text(encoding="utf-8"))
        if bundle.get("format") != "shadowref":
            raise ValueError
        recordings = {key: base64.b64decode(value) for key, value in bundle.get("voices", {}).items()}
        bank = {key: (entry, base64.b64decode(entry["audio"])) for key, entry in bundle.get("bank", {}).items()}
    except (ValueError, KeyError, TypeError, AttributeError):
        raise ValueError("This is not a Shadow reference file") from None
    names = [*recordings, *(entry.get("file", "") for entry, _ in bank.values())]
    if not all(_SAFE.fullmatch(value) and ".." not in value for value in names):
        raise ValueError("The reference file names a recording outside its folder")
    folder = series.folder(name)
    if folder.is_dir() and any(folder.iterdir()):
        backup = folder.with_name(f"{folder.name}.backup-{int(time.time() * 1000)}")
        shutil.copytree(folder, backup)
    (folder / "voices").mkdir(parents=True, exist_ok=True)
    series.save_cast(name, bundle.get("cast") or {})
    voice_memory.save(name, bundle.get("voice_memory") or {})
    for key, part in (("glossary", "glossary.json"), ("settings", "settings.json")):
        if bundle.get(key):
            (folder / part).write_text(json.dumps(bundle[key], ensure_ascii=False, indent=1), encoding="utf-8")
    for relative, data in recordings.items():
        (folder / "voices" / Path(relative).name).write_bytes(data)
    added = voice_bank._added()
    for key, (entry, data) in bank.items():
        if key not in added:  # a voice of the same name on this computer is left as it is
            voice_bank.folder().mkdir(parents=True, exist_ok=True)
            (voice_bank.folder() / entry["file"]).write_bytes(data)
            added[key] = {k: v for k, v in entry.items() if k != "audio"}
    voice_bank._save(added)
    return bundle


def settings(name: str) -> dict:
    return {k: v for k, v in series._read(series.folder(name) / "settings.json", {}).items() if k in SETTINGS}
