"""What a drama keeps between episodes: its characters' voices and its Khmer names and terms of address.

`<data>/series/<name>/series_cast.json` holds each main character's voiceprint, role, seed and reference
recordings; `glossary.json` beside it is written by the user:
{"names": {"刘红艳": "លីវ ហុងយាន"}, "pronouns": {"mother -> son": "ម៉ាក់ / កូន"}}
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from shadow import config

MAIN_LINES = 5     # a character with fewer lines in an episode is not worth remembering
SAME_PERSON = 0.72
KEPT = ("role", "gender", "age", "seed", "description", "pitch_offset")


def folder(name: str) -> Path:
    slug = re.sub(r"[^\w\-]+", "-", name.strip()).strip("-")
    if not slug:
        raise ValueError("The series needs a name")
    return config.DATA / "series" / slug


def _read(path: Path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def cast(name: str) -> dict[str, dict]:
    return _read(folder(name) / "series_cast.json", {})


def save_cast(name: str, characters: dict[str, dict]) -> Path:
    path = folder(name) / "series_cast.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(characters, ensure_ascii=False, indent=1), encoding="utf-8")
    return path


def notes(params: dict) -> tuple[dict | None, str | None]:
    """The (glossary, character notes) a translation of this job should be told."""
    glossary, characters = params.get("glossary"), params.get("characters")
    if not params.get("series"):
        return glossary, characters
    stored = _read(folder(params["series"]) / "glossary.json", {})
    glossary = {**stored.get("names", {}), **(glossary or {})} or None
    pronouns = "; ".join(f"{pair} says {words}" for pair, words in stored.get("pronouns", {}).items())
    return glossary, "; ".join(filter(None, [characters, pronouns])) or None


def match(characters: dict[str, dict], embeddings: dict[str, np.ndarray], genders: dict[str, str]
          ) -> dict[str, str]:
    """{speaker in this episode: character id in the series}. Each character is used once, best match first."""
    scores = []
    for speaker, vector in embeddings.items():
        for identifier, known in characters.items():
            if genders.get(speaker) and known.get("gender") and genders[speaker] != known["gender"]:
                continue
            other = np.asarray(known.get("embedding", []), dtype="float32")
            if other.shape != vector.shape:
                continue
            score = float(np.dot(vector, other) / (np.linalg.norm(vector) * np.linalg.norm(other) + 1e-9))
            if score >= SAME_PERSON:
                scores.append((score, speaker, identifier))
    found: dict[str, str] = {}
    for _, speaker, identifier in sorted(scores, reverse=True):
        if speaker not in found and identifier not in found.values():
            found[speaker] = identifier
    return found


def apply(name: str, voices: dict[str, dict], embeddings: dict, profiles: dict, lines: dict[str, int]
          ) -> dict[str, str]:
    """Give returning characters their stored voice and remember new main ones. Edits `voices` in place and
    returns {speaker: character id} for those whose reference recordings live in the series folder."""
    characters = cast(name)
    genders = {speaker: profiles.get(speaker, {}).get("gender") for speaker in voices}
    found = match(characters, embeddings, genders)
    for speaker, identifier in found.items():
        known = characters[identifier]
        voices[speaker].update({key: known[key] for key in ("seed", "description", "pitch_offset") if key in known})
    for speaker, entry in voices.items():
        if speaker in found or speaker not in embeddings or lines.get(speaker, 0) < MAIN_LINES:
            continue
        identifier = f"C{len(characters) + 1:02d}"
        profile = profiles.get(speaker, {})
        characters[identifier] = {**{key: {**profile, **entry}.get(key) for key in KEPT},
                                  "embedding": [round(float(v), 6) for v in embeddings[speaker]]}
        found[speaker] = identifier
    save_cast(name, characters)
    return found
