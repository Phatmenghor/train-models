"""One voice per character: its preset, locked seed and reference clip, written to <job>/voice_cast.json.

Speakers are told apart by a designed voice (description, seed, pitch). The cleanest stretch of each actor's
own speech is saved for listening and comparison; it is only used to clone the actor when the job says the
user has permission (`clone_film_voices`).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

# name -> (gender, age, description). "Father/Mother" follows the detected gender.
PRESETS = {
    "boy": ("male", "child", "A little boy about eight years old, high-pitched, quick and bright voice"),
    "girl": ("female", "child", "A little girl about eight years old, very high, light and sweet voice"),
    "man_lead": ("male", "adult", "A man in his thirties, warm mid-low voice, steady and confident"),
    "woman_lead": ("female", "adult", "A woman in her thirties, clear warm voice, expressive and natural"),
    "parent": ("", "older", "A {person} in their sixties, mature, slightly husky voice, slow and caring"),
    "antagonist": ("male", "adult", "A man with a very deep, rough, cold voice, sharp and deliberate"),
    "narrator": ("", "adult", "A {person} narrator, smooth, even and calm studio voice"),
}
PRESET_LABELS = {"boy": "Boy", "girl": "Girl", "man_lead": "Man Lead", "woman_lead": "Woman Lead",
                 "parent": "Father/Mother", "antagonist": "Antagonist", "narrator": "Narrator"}
# Kept far apart on purpose: close wordings give close voices.
TIMBRES = {"male": ("very deep bass voice", "bright tenor voice", "husky, gravelly voice", "soft, breathy voice",
                    "nasal, thin voice", "full, booming voice"),
           "female": ("low alto voice", "high, bright soprano voice", "husky, smoky voice", "soft, breathy voice",
                      "nasal, thin voice", "round, resonant voice")}
# an older character never gets a bright or light voice
OLDER_TIMBRES = {"male": ("very deep bass voice", "husky, gravelly voice", "full, booming voice"),
                 "female": ("low alto voice", "husky, smoky voice", "round, resonant voice")}
DELIVERIES = ("speaking at a natural, lively pace", "speaking briskly", "with a lilting melody", "in a flat, dry manner")
CLIP_SECONDS = (3.0, 10.0)
MERGE_AT = 0.75     # cosine similarity of two groups' average voices above which they are one character
TINY_LINES = 2      # a cluster this small is noise: it joins the closest real character
SAME_PITCH = 0.06   # median pitches closer than this share count as the same register
SAME_VOICE = 0.72   # cosine similarity of speaker embeddings


# what the speaker check heard in the dialogue -> the base of that character's designed voice
ROLE_VOICES = {"boy": PRESETS["boy"][2], "girl": PRESETS["girl"][2],
               "young_woman": "A young woman in her early twenties", "young_man": "A young man in his early twenties",
               "woman": "An adult woman in her thirties", "man": "An adult man in his thirties",
               "parent_female": "A mother in her sixties, aged, slightly hoarse voice",
               "parent_male": "A father in his sixties, aged, slightly hoarse voice",
               "announcer": "A female public-address announcer, crisp, formal and even"}


def description(profile: dict, variant: int) -> str:
    gender = profile.get("gender") if profile.get("gender") in ("male", "female") else ""
    person = {"male": "man", "female": "woman"}.get(gender, "person")
    if preset := PRESETS.get(profile.get("preset")):
        return preset[2].format(person=person)
    if role := ROLE_VOICES.get(profile.get("role")):
        kind = "female" if "woman" in role or "girl" in role or "mother" in role or "female" in role else "male"
        if profile.get("role") in ("boy", "girl", "announcer"):
            return role
        timbres = (OLDER_TIMBRES if profile["role"].startswith("parent") else TIMBRES)[kind]
        return f"{role}, {timbres[variant % len(timbres)]}"
    age = profile.get("age") or "adult"
    if age == "child":
        return PRESETS["girl" if gender == "female" else "boy"][2]
    timbres = TIMBRES.get(gender, TIMBRES["female"])
    return (f"{'An' if age in ('adult', 'older') else 'A'} {age} {person}, {timbres[variant % len(timbres)]}, "
            f"{DELIVERIES[variant // len(timbres) % len(DELIVERIES)]}")


def _rms(samples: np.ndarray) -> float:
    return float(np.sqrt(np.mean(samples ** 2))) if len(samples) else 0.0


def _spans(segments: list[dict], speaker: str):
    """Runs of one speaker's consecutive, non-overlapping lines, up to the longest clip."""
    run: list[dict] = []
    for segment in [*segments, {}]:
        same = (segment.get("speaker") == speaker and not segment.get("overlapping_speech")
                and segment.get("speaker_confidence", 1) >= 0.8)
        if same and (not run or segment["start"] - run[-1]["end"] < 1.0
                     and segment["end"] - run[0]["start"] <= CLIP_SECONDS[1]):
            run.append(segment)
            continue
        if run:
            yield run
        run = [segment] if same else []


def best_reference(segments: list[dict], speaker: str, voices: Path, background: Path, target: Path) -> dict | None:
    """Save the speaker's cleanest span: little music behind it, little silence in it, long enough to judge."""
    best = None
    with sf.SoundFile(voices) as dry, sf.SoundFile(background) as bed:
        for span in _spans(segments, speaker):
            start, end = span[0]["start"], min(span[-1]["end"], span[0]["start"] + CLIP_SECONDS[1])
            if end - start < CLIP_SECONDS[0]:
                continue
            pieces = []
            for handle in (dry, bed):
                handle.seek(min(int(start * handle.samplerate), handle.frames))
                pieces.append(handle.read(int((end - start) * handle.samplerate), dtype="float32",
                                          always_2d=True).mean(axis=1))
            speech, music = pieces
            step = dry.samplerate // 20
            levels = np.array([_rms(speech[i:i + step]) for i in range(0, len(speech), step)])
            active = float(np.mean(levels > max(levels.max(initial=0) * 0.1, 1e-4)))
            if active < 0.6:
                continue
            snr = 20 * np.log10((_rms(speech) + 1e-6) / (_rms(music) + 1e-6))
            score = min(end - start, 8.0) * 2 + min(float(snr), 30.0) + active * 5
            if best is None or score > best[0]:
                best = (score, speech, dry.samplerate, {"start": round(start, 2), "end": round(end, 2),
                        "snr_db": round(float(snr), 1), "text": "".join(line["zh"] for line in span)})
    if best is None:
        return None
    target.parent.mkdir(parents=True, exist_ok=True)
    sf.write(target, best[1], best[2])
    return {**best[3], "file": target.name}


def merge(embeddings: dict[str, np.ndarray], lines: dict[str, int], genders: dict[str, str]) -> dict[str, str]:
    """{over-split speaker: the character it belongs to}.

    Groups are compared by their average voice, so a chain of look-alikes does not swallow the cast. Voices
    heard as different genders are never joined. Clusters of one or two lines then join the closest group."""
    groups = {name: [name] for name in lines}
    vectors = {name: v / (np.linalg.norm(v) + 1e-9) * lines.get(name, 1) for name, v in embeddings.items()}

    def cosine(a, b):
        return float(np.dot(vectors[a], vectors[b]) / (np.linalg.norm(vectors[a]) * np.linalg.norm(vectors[b]) + 1e-9))

    def join(kept, gone):
        groups[kept] += groups.pop(gone)
        lines[kept] += lines.pop(gone)
        if gone in vectors:
            vectors[kept] = vectors.get(kept, 0) + vectors.pop(gone)

    def allowed(a, b):
        return not (genders.get(a) and genders.get(b) and genders[a] != genders[b])

    lines = dict(lines)
    while True:
        pairs = [(cosine(a, b), a, b) for a in vectors for b in vectors if a < b and allowed(a, b)]
        if not pairs or max(pairs)[0] < MERGE_AT:
            break
        _, a, b = max(pairs)
        join(*((a, b) if lines[a] >= lines[b] else (b, a)))
    for name in sorted(lines, key=lines.get):
        if lines.get(name, 99) > TINY_LINES:
            continue
        others = [o for o in lines if o != name and lines[o] > TINY_LINES and allowed(name, o)]
        if others and name in vectors:
            join(max(others, key=lambda o: cosine(name, o) if o in vectors else -1), name)
    return {member: kept for kept, members in groups.items() for member in members if member != kept}


def speaker_clips(voices: Path, segments: list[dict], folder: Path, seconds: float = 30.0) -> dict[str, Path]:
    """Up to half a minute of each speaker's own lines, for comparing voices. `voices` must be 16 kHz."""
    audio, rate = sf.read(voices, dtype="float32", always_2d=True)
    audio, clips = audio.mean(axis=1), {}
    for name in sorted({s.get("speaker", "S1") for s in segments}):
        lines = sorted((s for s in segments if s.get("speaker", "S1") == name), key=lambda s: s["start"] - s["end"])
        pieces, total = [], 0.0
        for line in [s for s in lines if not s.get("overlapping_speech")] or lines:
            pieces.append(audio[int(line["start"] * rate):int(line["end"] * rate)])
            total += len(pieces[-1]) / rate
            if total >= seconds:
                break
        if total:
            clips[name] = folder / f"{name}.wav"
            sf.write(clips[name], np.concatenate(pieces), rate)
    return clips


def similar(pitches: dict[str, float], embeddings: dict[str, np.ndarray]) -> list[dict]:
    """Pairs of speakers that may be one character (merge them) or need contrasting voices."""
    found = []
    names = sorted(set(pitches) | set(embeddings))
    for index, first in enumerate(names):
        for second in names[index + 1:]:
            if first not in embeddings or second not in embeddings:
                continue
            a, b = embeddings[first], embeddings[second]
            score = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))
            x, y = pitches.get(first), pitches.get(second)
            close = bool(x and y and abs(x - y) / max(x, y) < SAME_PITCH)
            if score >= SAME_VOICE or close and score >= SAME_VOICE - 0.1:
                found.append({"speakers": [first, second], "similarity": round(score, 2), "same_pitch": close})
    return sorted(found, key=lambda item: -item["similarity"])


def embeddings(model_id: str, clips: dict[str, Path]) -> dict[str, np.ndarray]:
    """Speaker embeddings from the diarization model; empty when it is not installed."""
    from shadow import registry

    try:
        import sherpa_onnx

        model = registry.path_of(model_id) / registry.get(model_id)["meta"]["model_files"]["embedding"]
        extractor = sherpa_onnx.SpeakerEmbeddingExtractor(
            sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(model), num_threads=2))
    except (ImportError, KeyError, OSError, ValueError, RuntimeError):
        return {}
    found = {}
    for name, path in clips.items():
        samples, rate = sf.read(path, dtype="float32", always_2d=True)
        stream = extractor.create_stream()
        stream.accept_waveform(rate, samples.mean(axis=1))
        stream.input_finished()
        if extractor.is_ready(stream):
            found[name] = np.array(extractor.compute(stream), dtype="float32")
    return found
