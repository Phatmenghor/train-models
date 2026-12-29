"""A small set of voices to choose from: eight designed starters and the recordings the user adds.

`<data>/voices/bank/index.json` lists the added ones. A starter's recording is designed by VoxCPM2 the first
time it is needed; an added one is the user's own file, cleaned up, and needs their permission to use."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import soundfile as sf

from shadow import config, media

# id -> (name, age and sex, design, seed)
STARTERS = {
    "female_mature": ("Mature woman", "older_woman",
                      "A woman in her sixties, aged, slightly hoarse, low motherly voice", 4101),
    "female_adult": ("Adult woman", "adult_woman", "An adult woman in her thirties, clear warm low alto voice", 4102),
    "female_young": ("Young woman", "young_woman",
                     "A young woman in her early twenties, bright, light and friendly voice", 4103),
    "male_older": ("Older man", "older_man", "A man in his sixties, aged, husky, gravelly voice", 4104),
    "male_adult": ("Adult man", "adult_man", "An adult man in his thirties, warm mid-low voice, steady", 4105),
    "child_girl": ("Girl", "child_girl", "A little girl about eight years old, very high, light, sweet voice", 4106),
    "child_boy": ("Boy", "child_boy", "A little boy about eight years old, high-pitched, quick voice", 4107),
    "announcer": ("Announcer", "announcer",
                  "A female public-address announcer, crisp, formal and even", 4108),
}
SECONDS = (3.0, 8.0)


def folder() -> Path:
    return config.DATA / "voices" / "bank"


def _added() -> dict[str, dict]:
    try:
        return json.loads((folder() / "index.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _save(added: dict) -> None:
    folder().mkdir(parents=True, exist_ok=True)
    (folder() / "index.json").write_text(json.dumps(added, ensure_ascii=False, indent=1), encoding="utf-8")


def voices() -> dict[str, dict]:
    """{id: voice}. `file` is where its recording is, whether or not it exists yet."""
    found = {key: {"id": key, "name": name, "gender_age": age, "description": design, "seed": seed,
                   "designed": True, "file": folder() / f"{key}.wav", "text": "", "note": ""}
             for key, (name, age, design, seed) in STARTERS.items()}
    for key, entry in _added().items():
        found[key] = {**entry, "id": key, "designed": False, "file": folder() / entry["file"]}
    return found


def get(voice_id: str | None) -> dict | None:
    voice = voices().get(voice_id or "")
    return voice if voice and (voice["designed"] or voice["file"].is_file()) else None


def default_for(gender_age: str) -> str:
    return next((key for key, entry in STARTERS.items() if entry[1] == gender_age), "female_adult")


def add(source: Path, name: str, gender_age: str, *, permission: bool, note: str = "", text: str = "") -> str:
    """Add or replace a voice from a recording. Silence is trimmed; 3 to 8 seconds are kept."""
    from shadow import gemini

    if not permission:
        raise ValueError("Confirm that you may use this person's voice before adding it")
    if gender_age not in gemini.ARCHETYPES:
        raise ValueError(f"Choose an age and sex: {', '.join(gemini.ARCHETYPES)}")
    slug = re.sub(r"[^\w\-]+", "-", name.strip()).strip("-").lower()
    if not slug or slug in STARTERS:
        raise ValueError("Give the voice a name of its own")
    folder().mkdir(parents=True, exist_ok=True)
    cleaned = folder() / f"{slug}.new.wav"
    trim = "silenceremove=start_periods=1:start_threshold=-45dB:start_silence=0.05"
    media.ffmpeg("-i", str(source), "-af", f"{trim},areverse,{trim},areverse", "-ac", "1", "-ar", "48000",
                 "-t", str(SECONDS[1]), "-c:a", "pcm_s16le", str(cleaned))
    try:
        if sf.info(str(cleaned)).duration < SECONDS[0]:
            raise ValueError("The recording has less than 3 seconds of sound")
        digest = hashlib.sha256(cleaned.read_bytes()).hexdigest()[:16]
        added = _added()
        if twin := next((k for k, v in added.items() if v.get("sha") == digest), None):
            return twin  # the same sound is already in the bank
        cleaned.replace(folder() / f"{slug}.wav")
        added[slug] = {"name": name.strip(), "gender_age": gender_age, "note": note.strip(),
                       "text": text.strip(), "file": f"{slug}.wav", "sha": digest}
        _save(added)
        return slug
    finally:
        cleaned.unlink(missing_ok=True)


def remove(voice_id: str) -> None:
    added = _added()
    if entry := added.pop(voice_id, None):
        (folder() / entry["file"]).unlink(missing_ok=True)
        _save(added)
