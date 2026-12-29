"""Which voice each character of a film or series has, kept so a rerun or next episode sounds the same.

`<data>/series/<project>/voice_memory.json`: {character: {display_name, gender_age, primary_voice_id,
emotions: {angry|excited|warm: voice id}, fx, seed, description}}. `character` is the series character when the
voice was recognised from an earlier episode, otherwise the film's speaker label."""
from __future__ import annotations

import json
from pathlib import Path

from shadow import series

EMOTION_SLOTS = ("angry", "excited", "warm")
FX = ("", "phone", "pa_reverb", "indoor_warm")


def project(params: dict) -> str:
    return params.get("series") or Path(params.get("input") or "film").stem


def _path(name: str) -> Path:
    return series.folder(name) / "voice_memory.json"


def load(name: str) -> dict[str, dict]:
    try:
        return json.loads(_path(name).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def save(name: str, characters: dict) -> None:
    _path(name).parent.mkdir(parents=True, exist_ok=True)
    _path(name).write_text(json.dumps(characters, ensure_ascii=False, indent=1), encoding="utf-8")


def update(name: str, character: str, **values) -> dict:
    """Change some of what is remembered about one character. An empty emotion voice clears that slot."""
    characters = load(name)
    entry = characters.setdefault(character, {})
    for key, value in values.items():
        if key == "emotions":
            slots = {**entry.get("emotions", {}), **value}
            entry["emotions"] = {k: v for k, v in slots.items() if v and k in EMOTION_SLOTS}
        else:
            entry[key] = value
    save(name, characters)
    return entry


def voice_for(entry: dict, emotion: str | None) -> str:
    """The bank voice for a line: the emotion's own when set, otherwise the neutral one."""
    return (entry.get("emotions") or {}).get(emotion or "") or entry.get("primary_voice_id") or ""


def chosen(params: dict) -> list:
    """What the user picked, as part of the voicing fingerprint; automatic records change nothing."""
    picked = [[key, entry.get("primary_voice_id") or "", entry.get("emotions") or {}]
              for key, entry in sorted(load(project(params)).items())
              if entry.get("primary_voice_id") or entry.get("emotions")]
    return [picked] if picked else []


def effects(params: dict) -> list:
    picked = [[key, entry["fx"]] for key, entry in sorted(load(project(params)).items()) if entry.get("fx")]
    return [picked] if picked else []


def revoice(folder: Path, speaker: str | None) -> int:
    """Queue only this character's lines for new audio. Translations stay, and Gemini is not asked again."""
    from shadow import pipeline

    segments = json.loads((folder / "segments.json").read_text(encoding="utf-8"))
    lines = [s for s in segments if speaker is None or s.get("speaker", "S1") == speaker]
    for segment in lines:
        segment["fit_tried"] = True  # no shortening request for a voice change
        if speaker is None:  # a whole re-dub voices even the lines that did not change
            segment.pop("audio", None)
    (folder / "segments.json").write_text(json.dumps(segments, ensure_ascii=False, indent=1), encoding="utf-8")
    pipeline.invalidate(folder, "synthesize")
    return len(lines)
