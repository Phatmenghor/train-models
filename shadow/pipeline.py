"""End-to-end movie **evaluation** pipeline with per-stage checkpoints.

It exists to test and benchmark the five models together, not as a production dubbing product.
State lives in data/jobs/<job>/: one JSON/WAV artifact per stage plus state.json. Re-running a job
skips stages that finished with the same parameters; `from_stage` and `segment_ids` redo only part.
"""
from __future__ import annotations

import gc
import hashlib
import json
import shutil
import time
from bisect import bisect_left
from collections.abc import Iterable
from difflib import SequenceMatcher
from contextlib import ExitStack, nullcontext
from pathlib import Path

import numpy as np
import soundfile as sf

from shadow import captions, config, gemini, jobs, media, registry, subtitles
from shadow.components import adapter_name, create
from shadow.components.base import rss_mb
from shadow.evaluation import translation_checks as checks
from shadow.components.voice import VOXCPM_REFERENCE_TEXT, voxcpm_description, voxcpm_style
from shadow.pitch import MALE_BELOW_HZ, speaker_genders
from shadow.text import khmer

MODES = ("subtitle", "dub", "full")
STAGES = ("probe", "extract", "scenes", "separate", "transcribe", "speakers", "translate", "synthesize",
          "mix", "subtitles", "render", "validate")
MODE_STAGES = {
    "subtitle": ("probe", "extract", "scenes", "transcribe", "translate", "subtitles", "validate"),
    "dub": ("probe", "extract", "scenes", "separate", "transcribe", "speakers", "translate", "synthesize",
            "mix", "subtitles", "validate"),
    "full": STAGES,
}
MAX_SPEEDUP = 1.35
# A line that finishes long before the actor stops talking is spoken a little slower, never below this.
MIN_SLOWDOWN = 0.85
SHORT_LINE_SHARE = 0.75
MAX_BOUNDARY_SPEEDUP = 1.45
SAFE_EARLY_SHIFT = 0.24
MAX_BOUNDARY_SHIFT = 0.35
MAX_GAP_ADVANCE = 1.5
LITE_SEPARATOR = "sep-spleeter"
# Far cleaner than Spleeter on the 1948 test film (blind AI listening 7/10 against 3/10), so used when installed.
BEST_SEPARATOR = "sep-uvr-kara2"
# Dual-voice casting speaks everyone with the female Khmer VITS voice and lowers its pitch for men. In
# listening checks that was far clearer (9/10) than the male VITS export (4/10) or MMS on film lines
# (6/10), and it keeps a commercially usable licence.
DUAL_VOICE = "tts-khm-female-vits"
MALE_PROFILE = "low"
TRAILING_SILENCE_MIN_SECONDS = 0.08
TRAILING_SILENCE_DBFS = -45.0
MIN_SPEECH_SECONDS = 0.1
MIN_SPEECH_PEAK_DBFS = -45.0
HEAVY_AI_STAGES = frozenset({"separate", "transcribe", "speakers", "translate", "synthesize"})
RETRY_SETTINGS = ({"num_beams": 4, "no_repeat_ngram_size": 3},
                  {"num_beams": 6, "no_repeat_ngram_size": 2, "repetition_penalty": 1.3})


def _release_memory() -> None:
    """Run garbage collection and release cached CUDA VRAM between heavy AI stages."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def _model_revision(model_id: str | None) -> str | None:
    if not model_id:
        return None
    try:
        return registry.get(model_id)["revision"]
    except registry.ModelNotInstalled:
        return None


def _installed(model_id: str) -> bool:
    """Registered and complete: a half-deleted model must not be picked automatically."""
    try:
        return registry.preflight_models([model_id])["ok"]
    except KeyError:  # an incomplete registry entry
        return False


def _caption(params: dict) -> str:
    """What is drawn into the picture: "khmer" (default), "bilingual", "chinese", "soft" or "none"."""
    value = params.get("caption") or "khmer"
    if value not in (*captions.LANGUAGES, "soft", "none"):
        raise ValueError(f"caption must be one of {(*captions.LANGUAGES, 'soft', 'none')}")
    return value


def _voice_models(run: "Run") -> tuple[str, ...]:
    overrides = run.params.get("speaker_models", {})
    if not isinstance(overrides, dict) or any(not isinstance(v, str) or not v for v in overrides.values()):
        raise ValueError("speaker_models must map speaker IDs to voice model IDs")
    defaults = (DUAL_VOICE,) if run.params.get("dual_voice") else (run.models["voice"],)
    if any(_needs_female_voice(run, speaker) for speaker in read_json(run.path("speakers.json"), {})):
        defaults += (DUAL_VOICE,)
    return tuple(dict.fromkeys((*defaults, *overrides.values())))


def _voxcpm_models(model_ids: Iterable[str]) -> set[str]:
    found = set()
    for model_id in model_ids:
        try:
            if adapter_name(model_id) in ("voxcpm", "voxcpm2-mlx"):
                found.add(model_id)
        except registry.ModelNotInstalled:
            pass
    return found


def _voice_tuning(run: "Run") -> dict:
    return {"cfg_value": max(1.0, min(float(run.params.get("cfg_value") or 2.0), 5.0)),
            "inference_timesteps": max(4, min(int(run.params.get("inference_timesteps") or 10), 50))}


def _voxcpm_edits(run: "Run") -> list:
    models = _voxcpm_models(_voice_models(run))
    if not models:
        return []
    profiles = read_json(run.path("speakers.json"), {})
    edits = []
    for segment in run.segments():
        speaker = segment.get("speaker", "S1")
        if _voice_for(run, speaker) in models:
            profile = profiles.get(speaker, {})
            edits.append([segment["id"], speaker, voxcpm_style(segment.get("emotion")),
                          [profile.get(field) for field in ("gender", "age", "speed", "gain_db", "pitch_offset")]])
    return edits


# Voices that only sound like a man; a woman must not be dubbed with one while a female voice is installed.
MALE_ONLY_VOICES = ("tts-mms-khm", "tts-khm-male-vits")


def _needs_female_voice(run: "Run", speaker: str) -> bool:
    if run.models["voice"] not in MALE_ONLY_VOICES:
        return False
    if read_json(run.path("speakers.json"), {}).get(speaker, {}).get("gender") != "female":
        return False
    try:
        registry.path_of(DUAL_VOICE)
    except registry.ModelNotInstalled:
        return False
    return True


def _voice_for(run: "Run", speaker: str) -> str:
    """An explicit choice, else the dubbing voice."""
    override = run.params.get("speaker_models", {}).get(speaker)
    if override:
        return override
    if run.params.get("dual_voice") or _needs_female_voice(run, speaker):
        return DUAL_VOICE
    return run.models["voice"]


def _cast_profile(run: "Run", speaker: str, profile: dict) -> dict:
    """The profile to voice with: a man's line is lowered unless the user chose a voice or pitch."""
    if (not run.params.get("dual_voice") or speaker in run.params.get("speaker_models", {})
            or profile.get("voice_manual") or profile.get("voice", "neutral") != "neutral"):
        return profile
    gender = profile.get("gender")
    if not gender:  # no measurable pitch: alternate by cluster number
        number = int(speaker[1:]) if speaker.startswith("S") and speaker[1:].isdecimal() else 1
        gender = "male" if number % 2 == 0 else "female"
    return {**profile, "voice": MALE_PROFILE} if gender == "male" else profile


def _required_models(run: "Run", order: tuple[str, ...]) -> list[str]:
    """Return the deduplicated list of model IDs required for the pipeline stages in `order`."""
    stage_model_keys = {
        "separate": "audio",
        "transcribe": "asr",
        "speakers": "speaker",
        "translate": "translate",
        "synthesize": "voice",
    }
    redo = run.params.get("from_stage")
    if run.params.get("segment_ids") and not redo:
        redo = "translate"
    redo_index = order.index(redo) if redo in order else None

    required: list[str] = []
    upstream_invalidated = False
    for index, stage_name in enumerate(order):
        if redo_index is not None and index >= redo_index:
            upstream_invalidated = True
        done = run.state.get("done", {}).get(stage_name)
        if not upstream_invalidated and done and done.get("fingerprint") == fingerprint(run, stage_name):
            continue
        upstream_invalidated = True

        key = stage_model_keys.get(stage_name)
        if not key or (stage_name == "translate" and _translator(run.params) == "gemini"):  # a fallback loads only if used
            continue
        if stage_name == "transcribe" and run.params.get("subtitles"):
            continue
        candidates = _voice_models(run) if key == "voice" else (run.models.get(key),)
        for model_id in candidates:
            if model_id and model_id not in required:
                required.append(model_id)
    return required


def read_json(path: Path, default=None):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def write_json(path: Path, value) -> Path:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)
    return path


class Run:
    def __init__(self, context: jobs.JobContext, params: dict):
        self.context = context
        self.params = params
        self.directory = context.directory
        self.mode = params.get("mode", "full")
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        self.profile = config.get_profile(params.get("profile"))
        self.source = config.safe_path(params["input"], roots=(config.INPUTS, config.DATA))
        self.models = {"asr": self.profile.asr_model, "speaker": "spk-diarization",
                       "audio": self.profile.separation_model, "translate": self.profile.translate_model,
                       "voice": self.profile.voice_model, **params.get("models", {})}
        # Ducking leaves the Mandarin audible under the Khmer. The separator is small, so `lite`
        # uses it whenever it is installed; {"audio": null} in `models` still turns it off.
        if self.profile.name == "lite" and "audio" not in params.get("models", {}) and _installed(LITE_SEPARATOR):
            self.models["audio"] = LITE_SEPARATOR
        if "audio" not in params.get("models", {}) and self.models.get("audio") == LITE_SEPARATOR \
                and _installed(BEST_SEPARATOR):
            self.models["audio"] = BEST_SEPARATOR
        self.state = read_json(self.directory / "state.json", {"done": {}})

    def path(self, name: str) -> Path:
        return self.directory / name

    def component(self, kind: str):
        return create(self.models[kind], threads=self.profile.threads, compute_type=self.profile.compute_type)

    def segments(self) -> list[dict]:
        return read_json(self.path("segments.json"), [])

    def save_segments(self, segments: list[dict]) -> None:
        write_json(self.path("segments.json"), segments)


MANUAL = ("zh_manual", "km_manual", "speaker_manual", "emotion_manual")


def _extract_version(run: Run) -> list[str]:
    """Keep legacy WAV checkpoints whose runtime still matches the media clock."""
    previous = run.state["done"].get("extract")
    if previous and not previous.get("preserves_pts"):
        duration = read_json(run.path("media.json"), {}).get("duration", 0)
        try:
            if all(abs(sf.info(str(run.path(f))).duration - duration) < 0.25
                   for f in ("original.wav", "speech_16k.wav")):
                return []
        except (OSError, RuntimeError):
            pass
    return ["preserve-audio-pts-v2"]


def fingerprint(run: "Run", stage: str) -> str:
    """Digest of everything that changes a stage's result, besides the outputs of earlier stages."""
    params, profile = run.params, run.profile
    inputs: dict = {
        "probe": lambda: [str(run.source), run.source.stat().st_size, run.source.stat().st_mtime_ns,
                          params.get("check_integrity", True)],
        "extract": lambda: _extract_version(run),
        "separate": lambda: [run.models["audio"], _model_revision(run.models["audio"]), "quiet-under-speech-v2"],
        "transcribe": lambda: [run.models["asr"], _model_revision(run.models["asr"]), profile.beam_size,
                               profile.compute_type, params.get("subtitles"),
                               params.get("use_embedded_subtitles", True), params.get("language"), "word-timestamps-v6"],
        "speakers": lambda: [run.models["speaker"], _model_revision(run.models["speaker"]),
                             params.get("num_speakers"), "pitch-gender-v1"],
        "translate": lambda: [_translator(params), _may_use_local(params), "gemini-v2", run.models["translate"], _model_revision(run.models["translate"]), profile.beam_size,
                              profile.context_lines, params.get("glossary"), params.get("characters"), "terse-retry-v1"],
        "synthesize": lambda: [{m: _model_revision(m) for m in _voice_models(run)},
                               params.get("dual_voice"), params.get("speaker_models"), params.get("pronunciations"),
                               *[params[k] for k in ("voice_description", "voice_style", "voice_clip",
                                                     "voice_clip_text", "cfg_value", "inference_timesteps")
                                 if params.get(k) is not None]],
        "mix": lambda: ["steady-gain-v1", "dialogue-fit-v3", "speech-only-bed-v2"],
        "validate": lambda: ["drift-v2"],
        "render": lambda: [params.get("container", "mp4"), _caption(params), "captions-v1"],
    }
    settings = inputs.get(stage, lambda: [])()
    if stage == "synthesize" and (edits := _voxcpm_edits(run)):
        settings.append(edits)
    value = json.dumps(settings, sort_keys=True, default=str)
    return hashlib.sha256(value.encode()).hexdigest()[:16]


def invalidate(folder: Path, stage: str) -> None:
    """Mark `stage` and everything after it as out of date, so a plain retry applies an edit."""
    state = read_json(folder / "state.json")
    if state:
        for name in STAGES[STAGES.index(stage):]:
            state["done"].pop(name, None)
        write_json(folder / "state.json", state)


def keep_corrections(segments: list[dict], previous: list[dict]) -> list[dict]:
    """Carry hand-made fixes over to a new transcript, matching lines by the time they share."""
    for old in (o for o in previous if any(o.get(flag) for flag in MANUAL)):
        shared = lambda s: min(s["end"], old["end"]) - max(s["start"], old["start"])
        alike = lambda s: SequenceMatcher(None, old.get("zh") or "", s.get("zh") or "").ratio() >= 0.6
        best = max((s for s in segments if shared(s) > 0), key=lambda s: (alike(s), shared(s)), default=None)
        # A corrected line the recogniser now splits is joined again, or its text would be said twice.
        pieces = [s for s in segments if shared(s) > 0.5 * (s["end"] - s["start"])]
        adjoining = all(b["start"] - a["end"] < 1.0 for a, b in zip(pieces, pieces[1:]))
        if (len(pieces) > 1 and adjoining and (old.get("zh_manual") or old.get("km_manual"))
                and old["end"] - old["start"] <= 15):
            pieces[0]["end"] = max(s["end"] for s in pieces)
            pieces[0]["words"] = [w for s in pieces for w in s.get("words") or []]
            pieces[0]["zh"] = "".join(s.get("zh") or "" for s in pieces)
            extra = {id(s) for s in pieces[1:]}
            segments[:] = [s for s in segments if id(s) not in extra]
            for number, segment in enumerate(segments, 1):
                segment["id"] = number
        # Half of the shorter line: a re-timed line can be far shorter than the one it replaces.
        if best is None or shared(best) < 0.5 * min(old["end"] - old["start"],
                                                                      best["end"] - best["start"]):
            continue
        for flag, field in zip(MANUAL, ("zh", "km", "speaker", "emotion")):
            if old.get(flag):
                best[field], best[flag] = old[field], True
    return segments


# --- stages -----------------------------------------------------------------

def _require_disk_space(folder: Path, duration: float) -> None:
    """Fail before any work when the working audio and renders would not fit. About 2 MB per second of film."""
    needed = duration * 2_000_000 + 1_000_000_000
    free = shutil.disk_usage(folder).free
    if free < needed:
        raise RuntimeError(f"Not enough free disk space: this film needs about {needed / 1e9:.1f} GB and "
                           f"{free / 1e9:.1f} GB is free. Free some space, then retry the job.")


def probe(run: Run) -> dict:
    info = media.probe(run.source)
    _require_disk_space(run.directory, info["duration"])
    errors = media.check_integrity(run.source) if run.params.get("check_integrity", True) else []
    info["decode_errors"] = errors
    info["tracks"] = media.choose_tracks(info)
    write_json(run.path("media.json"), info)
    return {"duration": info["duration"], "decode_errors": len(errors)}


def extract(run: Run) -> dict:
    info = read_json(run.path("media.json"))
    tracks = info["tracks"]
    media.extract_audio(run.source, run.path("speech_16k.wav"), tracks["dialogue"], 16_000, 1)
    media.extract_audio(run.source, run.path("original.wav"), tracks["dialogue"], media.MIX_RATE, 2)
    return {"tracks": tracks, "preserves_pts": True}


def scenes(run: Run) -> dict:
    info = read_json(run.path("media.json"))
    times = media.detect_scenes(run.source) if info["video"] else [0.0]
    write_json(run.path("scenes.json"), times)
    return {"scenes": len(times)}


def separate(run: Run) -> dict:
    """Choose the background bed, preferring real tracks over model separation."""
    info = read_json(run.path("media.json"))
    tracks, background = info["tracks"], run.path("background.wav")
    if tracks["effects"] is not None:
        media.extract_audio(run.source, background, tracks["effects"], media.MIX_RATE, 2)
        method, duck = "music_and_effects_track", False
    elif tracks["surround"]:
        media.extract_surround_background(run.source, background, tracks["dialogue"])
        method, duck = "surround_minus_centre", True
    elif run.models["audio"]:
        with run.component("audio") as separator:
            separator.separate(run.path("original.wav"), background, run.path("original_dialogue.wav"),
                               check=run.context.check)
        media.quieten_under_speech(background, run.path("original_dialogue.wav"))
        method, duck = f"model:{run.models['audio']}", False
    else:
        shutil.copyfile(run.path("original.wav"), background)
        method, duck = "ducked_original", True
    result = {"method": method, "duck": duck}
    write_json(run.path("separation.json"), result)
    return result


def transcribe(run: Run) -> dict:
    provided = run.params.get("subtitles")
    info = read_json(run.path("media.json"))
    embedded = next((s for s in info["subtitles"] if s["language"] in ("chi", "zho", "zh")
                     and s["codec"] in ("subrip", "ass", "mov_text", "webvtt")), None)
    if provided:
        segments, origin = subtitles.load(config.safe_path(provided, roots=(config.INPUTS, config.DATA))), "file"
    elif embedded and run.params.get("use_embedded_subtitles", True):
        target = media.extract_subtitle(run.source, run.path("embedded.srt"), embedded["index"])
        segments, origin = subtitles.load(target), "embedded"
    else:
        with run.component("asr") as asr:
            segments = asr.transcribe(run.path("speech_16k.wav"), beam_size=run.profile.beam_size,
                                      progress=lambda f: _tick(run, "transcribe", f),
                                      language=run.params.get("language"))
        origin = run.models["asr"]
    if not segments:
        raise RuntimeError("No Chinese speech or subtitles were found")
    run.save_segments(keep_corrections(segments, run.segments()))
    return {"segments": len(segments), "origin": origin,
            "low_confidence": sum(bool(s.get("flags")) for s in segments)}


def speakers(run: Run) -> dict:
    segments = run.segments()
    with run.component("speaker") as diarizer:
        turns = diarizer.diarize(run.path("speech_16k.wav"), run.params.get("num_speakers"))
    labels = sorted({t["speaker"] for t in turns}) or [0]
    names = {label: f"S{index + 1}" for index, label in enumerate(labels)}
    for segment in segments:
        overlap: dict[int, float] = {}
        for turn in turns:
            shared = min(segment["end"], turn["end"]) - max(segment["start"], turn["start"])
            if shared > 0:
                overlap[turn["speaker"]] = overlap.get(turn["speaker"], 0) + shared
        best = max(overlap, key=overlap.get) if overlap else None
        length = max(segment["end"] - segment["start"], 0.01)
        if not segment.get("speaker_manual"):
            label = names[best] if best is not None else "S1"
            if segment.get("speaker") != label:
                segment.pop("audio", None)  # spoken with the previous speaker's voice
            segment["speaker"] = label
        segment["speaker_confidence"] = round(min(overlap.get(best, 0) / length, 1.0), 2)
        segment["overlapping_speech"] = sum(v > 0.3 * length for v in overlap.values()) > 1
    run.save_segments(segments)
    previous = read_json(run.path("speakers.json"), {})
    genders = speaker_genders(run.path("speech_16k.wav"), segments)
    profiles = {}
    for name in sorted({s["speaker"] for s in segments}):
        profile = previous.get(name, {"name": name, "voice": "neutral"}).copy()
        gender, pitch = profile.pop("gender", None), profile.pop("pitch_hz", None)
        measured = None if pitch is None else ("male" if pitch < MALE_BELOW_HZ else "female")
        profile.update(genders.get(name, {}))
        if "voxcpm_variant" in profile or profile.get("gender_manual") or (gender and gender != measured):
            # Keep an explicit choice or the gender already used for a designed reference.
            if gender:
                profile["gender"] = gender
            else:
                profile.pop("gender", None)
        profiles[name] = profile
    write_json(run.path("speakers.json"), profiles)
    write_json(run.path("turns.json"), turns)
    return {"speakers": len(names), "turns": len(turns)}


def _line_context(segments: list[dict], index: int, limit: int) -> list[str]:
    scene = segments[index].get("scene")
    lines = []
    for prev in reversed(segments[max(0, index - limit):index]):
        if prev.get("scene") != scene:
            break
        speaker = f"{prev['speaker']}: " if prev.get("speaker") else ""
        lines.append(f"{speaker}{prev['zh']} -> {prev['km']}" if prev.get("km") else f"{speaker}{prev['zh']}")
    return lines[::-1]


def _character_context(segments: list[dict], profiles: dict[str, dict], notes: str | None = None) -> str | None:
    parts = [str(notes).strip()] if notes else []
    seen: list[str] = []
    for segment in segments:
        speaker = segment.get("speaker")
        if speaker and speaker not in seen:
            seen.append(speaker)
    if seen:
        labels = []
        for speaker in seen:
            display = (profiles.get(speaker) or {}).get("name")
            labels.append(f"{speaker} ({display})" if display and display != speaker else speaker)
        parts.append("Speakers: " + ", ".join(labels))
    return "; ".join(parts) if parts else None


# Semitones given to the second, third... character sharing one voice and gender, so they can be told apart.
CHARACTER_PITCHES = (0.0, -2.5, 2.0, -4.0, 3.5)


def _distinct_pitches(segments: list[dict], profiles: dict[str, dict]) -> None:
    """Give each character a lasting pitch offset, in order of appearance within its voice and gender."""
    used: dict[tuple, int] = {}
    for segment in segments:
        profile = profiles.get(segment.get("speaker", "S1"))
        # A voice the user chose stays exactly as chosen.
        if profile is None or profile.get("_seen") or profile.get("voice", "neutral") != "neutral":
            continue
        profile["_seen"] = True
        group = (profile.get("model_id"), profile.get("gender"))
        number = used.get(group, 0)
        used[group] = number + 1
        profile.setdefault("pitch_offset", CHARACTER_PITCHES[number % len(CHARACTER_PITCHES)])
    for profile in profiles.values():
        profile.pop("_seen", None)


def _dialogue_slot(segments: list[dict], index: int) -> float:
    segment = segments[index]
    next_start = segments[index + 1]["start"] if index + 1 < len(segments) else segment["end"]
    return max(0.01, segment["end"] - segment["start"], next_start - segment["start"] - 0.05)


# A rate limit this short is waited out; a longer one hands the rest to the local translator or stops the job.
GEMINI_MAX_WAITS = 1  # one rate-limit wait, then the job pauses rather than asking again and again
GEMINI_MAX_WAIT = 180.0
GEMINI_MAX_SWITCHES = 4  # other models to try when one is busy or out of its daily quota


def _translator(params: dict) -> str:
    """"gemini" (the default) or "local". "auto", stored by earlier jobs, means Gemini too."""
    value = params.get("translator") or "gemini"
    if value not in ("auto", "gemini", "local"):
        raise ValueError("translator must be gemini or local")
    return "local" if value == "local" else "gemini"


def _may_use_local(params: dict) -> bool:
    """Local translation happens only when the job asks for it, never by itself."""
    return _translator(params) == "local" or bool(params.get("local_fallback"))


def _translate_with_gemini(run: Run, segments: list[dict], pending: list[dict], positions: dict) -> list[dict]:
    """Translate batch by batch, saving each, and return the lines the local translator still has to do."""
    required = not _may_use_local(run.params)
    if required and not gemini.configured():
        raise jobs.JobBlocked("No Gemini account is set up. Add your API key in Tools → Gemini, then resume this job. "
                           "The separated audio and the transcript are kept.")
    profiles = read_json(run.path("speakers.json"), {})
    name = lambda s: profiles.get(s.get("speaker", "S1"), {}).get("name") or s.get("speaker", "S1")
    left, candidates, emotions, waits, switched = [], [], {}, 0, 0
    for offset in range(0, len(pending), gemini.BATCH_LINES):
        batch = pending[offset:offset + gemini.BATCH_LINES]
        first = positions[batch[0]["id"]]
        lines = [{"id": s["id"], "zh": s["zh"], "speaker": name(s),
                  "gender": profiles.get(s.get("speaker", "S1"), {}).get("gender") or "unknown",
                  "seconds": round(_dialogue_slot(segments, positions[s["id"]]), 1)} for s in batch]
        earlier = [{"speaker": name(s), "zh": s["zh"], "km": s.get("km", "")}
                   for s in segments[max(0, first - 6):first]]
        while True:
            run.context.check()
            try:
                candidates = candidates or gemini.ranked_models(gemini.models())
                done = gemini.translate(lines, model=candidates[0], style=run.params.get("style") or "cinematic",
                                        glossary=run.params.get("glossary"),
                                        characters=run.params.get("characters"), context=earlier, emotions=emotions)
                waits = 0
                break
            except gemini.GeminiError as error:
                # retry_after > 0 is a rate limit; 0 means the model is busy or did not answer in time.
                retry_after = getattr(error, "retry_after", None)
                if retry_after and retry_after <= GEMINI_MAX_WAIT and waits < GEMINI_MAX_WAITS:
                    waits += 1
                    run.context.log(f"{error}; waiting {retry_after:.0f} s", "warning")
                    until = time.monotonic() + retry_after + 1
                    while time.monotonic() < until:
                        run.context.check()
                        time.sleep(1)
                    continue
                if (retry_after == 0 or (retry_after or 0) > GEMINI_MAX_WAIT or "HTTP 404" in str(error)) and len(candidates) > 1 and switched < GEMINI_MAX_SWITCHES:
                    switched += 1
                    run.context.log(f"{candidates[0]}: {error}. Trying {candidates[1]}.", "warning")
                    candidates = candidates[1:]
                    continue
                if required:
                    raise jobs.JobBlocked(f"{error}. Finished lines are kept; resume the job to continue.") from None
                run.context.log(f"{error}. The local translator will do the remaining lines.", "warning")
                return left + pending[offset:]
        for segment in batch:
            if segment["id"] not in done:
                left.append(segment)
                continue
            segment["km"] = khmer.normalize(done[segment["id"]])
            segment["translation_flags"] = checks.check(segment["zh"], segment["km"],
                                                        _dialogue_slot(segments, positions[segment["id"]]))
            segment["translated_by"], segment["provider"] = candidates[0], "gemini"
            if segment["id"] in emotions and not segment.get("emotion_manual"):
                segment["emotion"] = emotions[segment["id"]]
            segment.pop("audio", None)
        run.save_segments(segments)
        _tick(run, "translate", (offset + len(batch)) / len(pending))
    if left and required:
        raise jobs.JobBlocked(f"Gemini left {len(left)} lines untranslated; resume the job to continue.")
    return left


def _providers(segments: list[dict]) -> dict[str, int]:
    """How many lines each provider and model wrote, for the job log and the quality report."""
    counts: dict[str, int] = {}
    for segment in segments:
        source = ("manual" if segment.get("km_manual") else
                  f"{segment.get('provider', 'unrecorded')}: {segment.get('translated_by', 'unrecorded')}")
        counts[source] = counts.get(source, 0) + 1
    return counts


def translate(run: Run) -> dict:
    segments = run.segments()
    wanted = set(run.params.get("segment_ids") or [])
    pending = [s for s in segments
               if not s.get("km_manual") and (not s.get("km") or s["id"] in wanted)]
    scene_times = read_json(run.path("scenes.json"), [0.0])
    for segment in segments:
        segment["scene"] = sum(t <= segment["start"] + 0.2 for t in scene_times)
    total = len(pending)
    if pending:
        glossary = run.params.get("glossary") or {}
        speaker_profiles = read_json(run.path("speakers.json"), {})
        character_notes = run.params.get("characters")
        positions = {segment["id"]: index for index, segment in enumerate(segments)}
        if _translator(run.params) == "gemini":
            pending = _translate_with_gemini(run, segments, pending, positions)
        with run.component("translate") if pending else nullcontext() as translator:
            supports_context = bool(getattr(translator, "supports_context", False))
            scene_characters: dict[int, str | None] = {}
            if supports_context:
                scene_segments: dict[int, list[dict]] = {}
                for segment in segments:
                    scene_segments.setdefault(segment["scene"], []).append(segment)
                scene_characters = {scene: _character_context(lines, speaker_profiles, character_notes)
                                    for scene, lines in scene_segments.items()}
            # Context adapters share one prompt context across their input list.
            # Surrounding dialogue can make a context model echo Chinese, so the last retry drops it.
            retry_settings = (({"repetition_penalty": 1.3}, {"context": [], "characters": None},
                               *({"terse_seed": seed} for seed in (0, 7, 11, 29)))
                              if supports_context else RETRY_SETTINGS)
            for offset in range(0, len(pending), 8):
                batch = pending[offset:offset + 8]
                groups = ([segment] for segment in batch) if supports_context else (batch,)
                for group in groups:
                    run.context.check()
                    options = {"glossary": glossary}
                    if supports_context:
                        segment = group[0]
                        index = positions[segment["id"]]
                        slot = _dialogue_slot(segments, index)
                        options["target_seconds"] = round(slot, 2)
                        options["context"] = _line_context(segments, index, run.profile.context_lines)
                        characters = scene_characters[segment["scene"]]
                        if characters:
                            options["characters"] = characters
                    else:
                        options["num_beams"] = run.profile.beam_size
                    outputs = translator.translate([s["zh"] for s in group], **options)
                    if len(outputs) != len(group):
                        raise RuntimeError(f"Translation returned {len(outputs)} results for {len(group)} lines")
                    generation_flags = list(getattr(translator, "last_flags", []) or [[] for _ in outputs])
                    for segment, output, line_flags in zip(group, outputs, generation_flags, strict=True):
                        # Judge length against the time the line really has, including the pause after it.
                        duration = _dialogue_slot(segments, positions[segment["id"]])
                        flags = checks.check(segment["zh"], output, duration) + line_flags
                        for settings in retry_settings:
                            if not flags:
                                break
                            if "context" in settings and not {"untranslated_chinese", "not_khmer"} & set(flags):
                                continue
                            if "terse_seed" in settings and not (
                                    {"too_long_for_timing", "untranslated_chinese", "not_khmer"} & set(flags)):
                                continue
                            retry_options = options | settings
                            if supports_context and "too_long_for_timing" in flags:
                                retry_options["target_seconds"] = round(min(slot, max(0.15, slot * 0.8)), 2)
                            candidates = translator.translate([segment["zh"]], **retry_options)
                            if len(candidates) != 1:
                                raise RuntimeError(f"Translation retry returned {len(candidates)} results for one line")
                            candidate = candidates[0]
                            if not candidate.strip():
                                continue  # silence is never an improvement on a flawed line
                            candidate_flags = checks.check(segment["zh"], candidate, duration)
                            candidate_flags += (getattr(translator, "last_flags", None) or [[]])[0]
                            if set(candidate_flags) - set(flags) - {"too_long_for_timing"}:
                                continue  # never trade a long line for a lost number or another new fault
                            if ((len(candidate_flags), checks.estimated_seconds(candidate))
                                    < (len(flags), checks.estimated_seconds(output))):
                                output, flags = candidate, candidate_flags
                        segment["km"], segment["translation_flags"] = khmer.normalize(output), flags
                        segment["translated_by"], segment["provider"] = run.models["translate"], "local"
                        segment.pop("audio", None)
                run.save_segments(segments)
                _tick(run, "translate", (offset + len(batch)) / len(pending))
    for index in checks.duplicate_neighbours([(s["zh"], s.get("km", "")) for s in segments]):
        segments[index]["translation_flags"] = sorted({*segments[index].get("translation_flags", []), "duplicate"})
    run.save_segments(segments)
    return {"translated": total, "flagged": sum(bool(s.get("translation_flags")) for s in segments),
            "providers": _providers(segments)}


def _trim_trailing_silence(path: Path, *, threshold_dbfs: float = TRAILING_SILENCE_DBFS,
                           min_silence_s: float = TRAILING_SILENCE_MIN_SECONDS,
                           keep_tail_s: float = 0.02) -> bool:
    """Trim leading and trailing near-silence from a WAV clip in place."""
    if not path.is_file():
        return False
    try:
        info = sf.info(str(path))
        data, rate = sf.read(path, dtype="float32", always_2d=False)
    except Exception:
        return False
    if rate <= 0 or data.size == 0:
        return False
    amp = np.abs(data) if data.ndim == 1 else np.max(np.abs(data), axis=1)
    threshold = 10.0 ** (threshold_dbfs / 20.0)
    active = np.flatnonzero(amp >= threshold)
    if active.size == 0:
        return False

    first_active, last_active = int(active[0]), int(active[-1])
    start, end = 0, len(amp)
    if first_active > 0.04 * rate:
        start = max(0, first_active - round(0.015 * rate))
    trailing_samples = end - last_active - 1
    if trailing_samples > min_silence_s * rate:
        end = min(end, last_active + 1 + max(0, round(keep_tail_s * rate)))
    if start == 0 and end == len(amp):
        return False

    trimmed = data[start:end].copy()
    fade = min(round(0.005 * rate), len(trimmed) // 4)
    if fade > 1:
        ramp = np.linspace(0.0, 1.0, fade, dtype="float32")
        if trimmed.ndim > 1:
            ramp = ramp[:, None]
        if start:
            trimmed[:fade] *= ramp
        if end < len(amp):
            trimmed[-fade:] *= ramp[::-1]
    temporary = path.with_name(f"{path.stem}.trim{path.suffix}")
    try:
        sf.write(temporary, trimmed, rate, subtype=info.subtype)
        temporary.replace(path)
        return True
    except Exception:
        temporary.unlink(missing_ok=True)
        return False


def synthesize(run: Run) -> dict:
    segments, profiles = run.segments(), read_json(run.path("speakers.json"), {})
    media_duration = float((read_json(run.path("media.json"), {}) or {}).get("duration") or 0.0)
    wanted = set(run.params.get("segment_ids") or [])
    folder = run.path("clips")
    folder.mkdir(exist_ok=True)
    failed = []
    last_voxcpm_error = None
    revisions = {m: _model_revision(m) for m in _voice_models(run)}
    voxcpm = _voxcpm_models(revisions)
    next_variant = 1 + max((p.get("voxcpm_variant", -1) for p in profiles.values()), default=-1)
    job_seed = int.from_bytes(hashlib.sha256(run.directory.name.encode()).digest()[:4], "big")
    for segment in segments:
        speaker = segment.get("speaker", "S1")
        profile = profiles.setdefault(speaker, {"name": speaker, "voice": "neutral"})
        profile["model_id"] = _voice_for(run, speaker)
        if profile["model_id"] in voxcpm and "voxcpm_variant" not in profile:
            profile["voxcpm_variant"] = next_variant
            next_variant += 1
    _distinct_pitches(segments, profiles)
    write_json(run.path("speakers.json"), profiles)
    # Group clips so that even a large cast needs just one loaded voice at a time.
    def model_at(index):
        return profiles[segments[index].get("speaker", "S1")]["model_id"]

    active_model = None
    with ExitStack() as stack:
        for count, index in enumerate(sorted(range(len(segments)), key=model_at), 1):
            segment = segments[index]
            run.context.check()
            target = folder / f"{segment['id']:05d}.wav"
            speaker = segment.get("speaker", "S1")
            profile = _cast_profile(run, speaker, profiles[speaker])
            model_id = profile["model_id"]
            inputs = [model_id, revisions[model_id], profile, segment.get("km"), run.params.get("pronunciations")]
            options = {}
            if model_id in voxcpm:
                gender = profile.get("gender") or "unspecified"
                variant = profile["voxcpm_variant"]
                description = voxcpm_description(gender, profile.get("age") or "adult", variant)
                seed = (job_seed + variant) % (2 ** 32)
                identity = [speaker, model_id, revisions[model_id], description, seed, VOXCPM_REFERENCE_TEXT]
                key = hashlib.sha256(json.dumps(identity).encode()).hexdigest()[:24]
                reference = run.path("voice_references") / f"{key}.wav"
                custom = run.params.get("voice_description")
                description = custom or description
                if custom:
                    identity[3] = custom
                    key = hashlib.sha256(json.dumps(identity).encode()).hexdigest()[:24]
                    reference = run.path("voice_references") / f"{key}.wav"
                style = voxcpm_style(segment.get("emotion")) or run.params.get("voice_style") or ""
                options = {"description": description, "seed": seed, "reference": reference, "style": style}
                if clip := run.params.get("voice_clip"):
                    options.update(clip=config.safe_path(clip, roots=(config.INPUTS,)),
                                   clip_text=run.params.get("voice_clip_text") or "")
                inputs.extend([identity, style, "tag-not-spoken-v1", _voice_tuning(run), run.params.get("voice_clip"),
                               run.params.get("voice_clip_text")])
            if "ៗ" in (segment.get("km") or ""):
                inputs.append("spoken-repetition-v1")  # re-voice clips made before the sign was expanded
            inputs.append("slow-short-lines-v1")
            signature = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()[:16]
            if (target.exists() and segment.get("audio", {}).get("signature") == signature
                    and segment["id"] not in wanted and (not options or "clip" in options or reference.is_file())):
                continue
            segment.pop("audio", None)
            if not segment.get("km"):
                failed.append(segment["id"])
                continue
            if active_model != model_id:
                stack.close()
                voice = stack.enter_context(create(model_id, threads=run.profile.threads,
                                                   compute_type=run.profile.compute_type))
                if model_id in voxcpm:
                    voice.settings = _voice_tuning(run)
                active_model = model_id
            raw = folder / f"{segment['id']:05d}.raw.wav"
            try:
                voice.synthesize(segment["km"], raw, pronunciations=run.params.get("pronunciations"), **options)
                _trim_trailing_silence(raw)
                # The next line's start is the real deadline: a line may use the pause after it.
                slot = _dialogue_slot(segments, index)
                natural = sf.info(str(raw)).duration
                base_speed = max(0.5, min(float(profile.get("speed", 1.0)), MAX_SPEEDUP))
                speed = max(base_speed, min(natural / max(slot, 0.3), MAX_SPEEDUP))
                if speed == base_speed and natural < slot * SHORT_LINE_SHARE:
                    speed = base_speed * max(MIN_SLOWDOWN, natural / (slot * SHORT_LINE_SHARE))
                if media_duration > 0 and segment["start"] + (natural / max(speed, 0.1)) > media_duration:
                    remaining = max(media_duration - segment["start"] - 0.02, 0.1)
                    speed = max(speed, min(natural / remaining, MAX_BOUNDARY_SPEEDUP))
                media.shape_speech(raw, target, speed=speed,
                                   semitones=voice.pitch_of(profile) + (float(profile.get("pitch_offset", 0)) if profile.get("voice", "neutral") == "neutral" else 0),
                                   gain_db=float(profile.get("gain_db", 0)))
                _trim_trailing_silence(target)
                length = sf.info(str(target)).duration
                if length < MIN_SPEECH_SECONDS or media.audio_stats(target)["peak_dbfs"] < MIN_SPEECH_PEAK_DBFS:
                    raise RuntimeError("synthesized audio is empty or silent")
                segment["audio"] = {"file": f"clips/{target.name}", "seconds": round(length, 3),
                                    "model": model_id, "signature": signature,
                                    "speed": round(speed, 3), "overrun_seconds": round(max(0, length - slot), 3)}
            except Exception as error:
                if options:
                    last_voxcpm_error = error
                run.context.log(f"Segment {segment['id']}: speech failed: {error}", "warning")
                failed.append(segment["id"])
                segment.pop("audio", None)
                target.unlink(missing_ok=True)
            finally:
                raw.unlink(missing_ok=True)
            run.save_segments(segments)
            _tick(run, "synthesize", count / len(segments))
    run.save_segments(segments)
    if failed and len(failed) == len(segments):
        if last_voxcpm_error is not None:
            raise RuntimeError(f"Speech synthesis failed for every line: {last_voxcpm_error}") from last_voxcpm_error
        raise RuntimeError("Speech synthesis failed for every line")
    return {"failed_segments": failed, "speaker_models": {s: p.get("model_id") for s, p in profiles.items()}}


def schedule(segments: list[dict]) -> list[tuple[float, str]]:
    """Start time for every clip. A line that runs long pushes the next one back instead of being
    mixed on top of it; lines that already overlapped in the original stay overlapped."""
    starts, spoken_until, original_until = [], 0.0, 0.0
    for segment in segments:
        audio = segment.get("audio")
        if not audio:
            continue
        start = segment["start"]
        if start >= original_until:
            start = max(start, spoken_until)
        audio["delay_seconds"] = round(start - segment["start"], 3)
        spoken_until = max(spoken_until, start + audio["seconds"])
        original_until = max(original_until, segment["end"])
        starts.append((start, audio["file"]))
    return starts


def _fit_clip_tempo(path: Path, audio: dict, available: float, speed_limit: float) -> None:
    length = float(audio["seconds"])
    speed = max(float(audio.get("speed", 1.0)), 0.5)
    factor = min(length / max(available - 0.01, MIN_SPEECH_SECONDS), speed_limit / speed)
    if factor <= 1.005 or not path.is_file():
        return

    temporary = path.with_name(f"{path.stem}.fit{path.suffix}")
    try:
        media.shape_speech(path, temporary, speed=factor, rate=sf.info(str(path)).samplerate)
        _trim_trailing_silence(temporary)
        new_length = round(sf.info(str(temporary)).duration, 3)
        if MIN_SPEECH_SECONDS <= new_length < length:
            temporary.replace(path)
            audio["seconds"] = new_length
            audio["speed"] = round(speed * factor, 3)
    except (RuntimeError, OSError, ValueError) as exc:
        audio["fit_error"] = str(exc)
    finally:
        temporary.unlink(missing_ok=True)


def fit_boundary_clips(segments: list[dict], base_dir: Path, media_duration: float) -> list[tuple[float, Path]]:
    """Redistribute pauses within each non-overlapping run, then fit bounded tempo tiers."""
    media_end = media_duration if media_duration > 0 else float("inf")
    audible = [segment for segment in segments if segment.get("audio")]
    source_starts = [segment["start"] for segment in audible]
    paths = [base_dir / segment["audio"]["file"] for segment in audible]
    old_lengths = [float(segment["audio"]["seconds"]) for segment in audible]
    original_ends, overlaps, deadlines = [], [], []
    original_until = 0.0
    for index, segment in enumerate(audible):
        original_ends.append(original_until)
        overlaps.append(segment["start"] < original_until)
        original_until = max(original_until, segment["end"])
        following = bisect_left(source_starts, original_until, lo=index + 1)
        deadlines.append(min(media_end, source_starts[following]) if following < len(audible) else media_end)

    def trim(index: int) -> None:
        if _trim_trailing_silence(paths[index]):
            audible[index]["audio"]["seconds"] = round(sf.info(str(paths[index])).duration, 3)

    def redistribute_pauses(*, trim_overflow: bool) -> list[float]:
        preferred = source_starts.copy()
        for index in range(len(audible) - 1, -1, -1):
            deadline = deadlines[index]
            if index + 1 < len(audible) and not overlaps[index + 1]:
                deadline = min(deadline, preferred[index + 1])
            audio = audible[index]["audio"]
            if trim_overflow and source_starts[index] + float(audio["seconds"]) > deadline:
                trim(index)
            if not overlaps[index]:
                # Never pull dialogue earlier across a scene cut boundary.
                scene_changed = (index > 0 and audible[index].get("scene") is not None
                                 and audible[index - 1].get("scene") is not None
                                 and audible[index].get("scene") != audible[index - 1].get("scene"))
                earliest_start = source_starts[index] if scene_changed else max(
                    original_ends[index], source_starts[index] - SAFE_EARLY_SHIFT
                )
                # An advance at the end of a run can unlock space earlier in the same run.
                preferred[index] = max(earliest_start, min(source_starts[index], deadline - float(audio["seconds"])))
        return preferred

    preferred = redistribute_pauses(trim_overflow=True)
    for speed_limit in (MAX_SPEEDUP, MAX_BOUNDARY_SPEEDUP):
        spoken_until = 0.0
        clips = []
        for index, (segment, path) in enumerate(zip(audible, paths)):
            audio = segment["audio"]
            source_start = source_starts[index]
            start = source_start if overlaps[index] else max(preferred[index], spoken_until)
            deadline = deadlines[index]
            if speed_limit == MAX_SPEEDUP and start + float(audio["seconds"]) > deadline:
                trim(index)
            length = float(audio["seconds"])
            # Use the normal tier to fit the cue's slot. Reserve the higher tier for
            # a late following cue or an actual media boundary overrun.
            tolerance = 0.25 if speed_limit == MAX_BOUNDARY_SPEEDUP and deadline < media_end else 0.0
            if start + length > deadline + tolerance:
                _fit_clip_tempo(path, audio, deadline - start, speed_limit)
                length = float(audio["seconds"])

            if speed_limit == MAX_BOUNDARY_SPEEDUP and deadline == media_end and start + length > media_end:
                for shift_limit in (MAX_BOUNDARY_SHIFT, MAX_GAP_ADVANCE):
                    candidate = max(spoken_until, original_ends[index], source_start - shift_limit,
                                    media_end - length - 0.002)
                    if candidate + length <= media_end:
                        start = candidate
                        break

            spoken_until = max(spoken_until, start + length)
            clips.append((start, path))
        if speed_limit == MAX_SPEEDUP:
            preferred = redistribute_pauses(trim_overflow=False)

    for segment, old_length, (start, _) in zip(audible, old_lengths, clips):
        audio = segment["audio"]
        audio["delay_seconds"] = round(start - segment["start"], 3)
        shortened_by = old_length - float(audio["seconds"])
        if shortened_by > 0 and "overrun_seconds" in audio:
            audio["overrun_seconds"] = round(max(0.0, float(audio["overrun_seconds"]) - shortened_by), 3)
    return clips


def _speech_spans(run: Run, segments: list[dict]) -> list[tuple[float, float]]:
    """Where the original soundtrack has speech: every subtitle line, plus what a sensitive voice detector
    hears in the separated dialogue or in the recording itself. Shouted calls the recogniser missed must
    stay separated, or the Mandarin comes back."""
    from shadow.components.asr import RATE, quiet_speech_regions

    spans = [(s["start"], s["end"]) for s in segments]
    for name in ("original_dialogue.wav", "original.wav"):
        mono = run.path("detect_16k.wav")
        media.ffmpeg("-i", str(run.path(name)), "-ar", str(RATE), "-ac", "1", str(mono))
        audio = sf.read(mono, dtype="float32")[0]
        mono.unlink()
        spans += [(a / RATE, b / RATE) for a, b in quiet_speech_regions(audio, threshold=0.25)]
    return spans


def mix(run: Run) -> dict:
    info, separation = read_json(run.path("media.json")), read_json(run.path("separation.json"))
    segments = run.segments()
    clips = fit_boundary_clips(segments, run.directory, float(info["duration"]))
    run.save_segments(segments)
    dialogue = media.place_clips(run.path("khmer_dialogue.wav"), clips, info["duration"])
    bed, original_share = run.path("background.wav"), None
    if separation["method"].startswith("model:") and run.path("original_dialogue.wav").exists():
        bed = run.path("background_mix.wav")
        original_share = media.speech_only_bed(run.path("original.wav"), run.path("background.wav"),
                                               _speech_spans(run, segments), bed)
    media.mix(dialogue, bed, run.path("movie_khmer_audio.wav"), duck=separation["duck"])
    delays = [s["audio"]["delay_seconds"] for s in segments if s.get("audio")]
    return {"lines": len(clips), "delayed_lines": sum(d > 0.05 for d in delays),
            "max_delay_seconds": max([0.0, *delays]),
            **({} if original_share is None else {"untouched_background_share": round(original_share, 3)})}


def write_subtitles(run: Run) -> dict:
    segments = run.segments()
    for name, languages in (("movie_chinese.srt", ("zh",)), ("movie_khmer.srt", ("km",)),
                            ("movie_bilingual.srt", ("km", "zh")), ("movie_khmer.ass", ("km",))):
        subtitles.save(segments, run.path(name), languages)
    return {"files": 4}


def render(run: Run) -> dict:
    info = read_json(run.path("media.json"))
    if not info["video"]:
        return {"skipped": "the input has no video stream"}
    container = run.params.get("container", "mp4")
    if container not in ("mp4", "mkv"):
        raise ValueError("container must be mp4 or mkv")
    caption, burn = _caption(run.params), None
    if caption in captions.LANGUAGES:
        picture = info["video"][0]
        burn = captions.render(run.segments(), run.path("captions"), captions.LANGUAGES[caption],
                               int(picture["width"]), int(picture["height"]), info["duration"])
    # A burned-in language needs no second, selectable copy drawn over it.
    tracks = [] if caption == "none" else [(run.path("movie_khmer.srt"), "khm"),
                                           (run.path("movie_chinese.srt"), "chi")]
    media.render_movie(run.source, run.path("movie_khmer_audio.wav"), run.path(f"movie_khmer.{container}"),
                       tracks, burn=burn)
    return {"file": f"movie_khmer.{container}", "caption": caption}


def _has_speech(run: Run, audio: dict | None) -> bool:
    if not audio or not audio.get("file"):
        return False
    try:
        path = config.safe_path(run.path(audio["file"]), roots=(run.context.directory,))
        return (sf.info(str(path)).duration >= MIN_SPEECH_SECONDS
                and media.audio_stats(path)["peak_dbfs"] >= MIN_SPEECH_PEAK_DBFS)
    except (OSError, RuntimeError, ValueError):
        return False


def validate(run: Run) -> dict:
    """Automatic checks only. Meaning, naturalness and pronunciation still need a Khmer speaker."""
    info, segments = read_json(run.path("media.json")), run.segments()
    problems = []
    report: dict = {"kind": "automatic_checks", "human_reviewed": False, "segments": len(segments)}
    report["invalid_timestamps"] = [s["id"] for i, s in enumerate(segments)
                                    if not 0 <= s["start"] < s["end"] <= info["duration"] + 0.001
                                    or (i and s["start"] < segments[i - 1]["start"])]
    seen = set()
    report["duplicate_subtitles"] = []
    for line in segments:
        key = (line["start"], line["end"], line.get("zh"), line.get("km"))
        if key in seen:
            report["duplicate_subtitles"].append(line["id"])
        seen.add(key)
    if report["invalid_timestamps"]:
        problems.append("subtitle timestamps are invalid or outside the recording")
    if report["duplicate_subtitles"]:
        problems.append("duplicate subtitle cues")
    report["translation_providers"] = _providers(segments)
    report["missing_translation"] = [s["id"] for s in segments if not s.get("km")]
    report["ai_edited_lines"] = [s["id"] for s in segments if str(s.get("editorial_source", "")).startswith("ai-edit")]
    report["flagged_translation"] = {s["id"]: s["translation_flags"] for s in segments if s.get("translation_flags")}
    report["flagged_transcription"] = {s["id"]: s["flags"] for s in segments if s.get("flags")}
    if run.mode != "subtitle":
        report["missing_speech"] = [s["id"] for s in segments if not _has_speech(run, s.get("audio"))]
        report["timing_overruns"] = [s["id"] for s in segments if s.get("audio", {}).get("overrun_seconds", 0) > 0.25]
        report["delayed_lines"] = {s["id"]: s["audio"]["delay_seconds"] for s in segments
                                   if s.get("audio", {}).get("delay_seconds", 0) > 0.25}
        report["early_lines"] = {s["id"]: s["audio"]["delay_seconds"] for s in segments
                                 if s.get("audio", {}).get("delay_seconds", 0) < -0.25}
        report["accelerated_lines"] = [s["id"] for s in segments if s.get("audio", {}).get("speed", 1) > MAX_SPEEDUP]
        report["voice_mismatches"] = [s["id"] for s in segments if s.get("audio") and
                                      s["audio"].get("model") != _voice_for(run, s.get("speaker", "S1"))]
        if report["voice_mismatches"]:
            problems.append("voice model differs from assignment or is unrecorded")
        report["cut_off_lines"] = [s["id"] for s in segments if s.get("audio")
                                   and s["start"] + s["audio"].get("delay_seconds", 0) + s["audio"]["seconds"]
                                   > info["duration"] + 0.002]
        report["audio"] = media.audio_stats(run.path("movie_khmer_audio.wav"))
        report["dialogue"] = media.audio_stats(run.path("khmer_dialogue.wav"))
        if min(report["audio"]["peak_dbfs"], report["dialogue"]["peak_dbfs"]) < -60:
            problems.append("empty or silent audio")
        if max(report["audio"]["clipped_ratio"], report["dialogue"]["clipped_ratio"]) > 0.001:
            problems.append("output audio is clipping")
        report["background_method"] = read_json(run.path("separation.json"), {}).get("method")
        report["original_speech_review"] = "original retained" if report["background_method"] == "ducked_original" else "listen for residual speech"
    if report.get("cut_off_lines"):
        problems.append("speech is cut off at the end of the recording")
    if report.get("missing_speech"):
        problems.append("some lines have no speech")
    if run.mode == "full" and info["video"]:
        movie = run.path(f"movie_khmer.{run.params.get('container', 'mp4')}")
        try:
            result = media.probe(movie)
            if abs(result["duration"] - info["duration"]) > 0.25:
                problems.append("rendered duration differs from the source")
            if not result["video"]:
                problems.append("rendered movie has no video")
            else:
                video, audio = result["video"][0], result["audio"][0]
                for field in ("start_time", "duration"):
                    if video.get(field) is not None and audio.get(field) is not None:
                        delta = round(float(audio[field]) - float(video[field]), 4)
                        report[f"av_{field}_delta"] = delta
                        if abs(delta) > 0.25:
                            problems.append(f"audio/video {field} differs by {delta}s")
            problems += media.check_integrity(movie)
        except media.MediaError as exc:
            problems.append(f"invalid render: {exc}")
    if report["missing_translation"]:
        problems.append("some lines have no translation")
    report["problems"] = problems
    report["review_counts"] = {key: len(report[key]) for key in (
        "flagged_translation", "flagged_transcription", "timing_overruns", "delayed_lines",
        "early_lines", "accelerated_lines") if report.get(key)}
    write_json(run.path("quality_report.json"), report)
    _log_problem_lines(run, segments, report)
    return {"problems": problems, "review_counts": report["review_counts"]}


_LINE_PROBLEMS = {
    "missing_translation": "no translation", "flagged_translation": "translation needs review",
    "flagged_transcription": "recognition needs review", "missing_speech": "no voice",
    "timing_overruns": "too long for its time", "delayed_lines": "starts late", "early_lines": "starts early",
    "accelerated_lines": "sped up", "cut_off_lines": "cut off",
    "duplicate_subtitles": "duplicate subtitle", "invalid_timestamps": "invalid time",
}


def _log_problem_lines(run: Run, segments: list[dict], report: dict, limit: int = 200) -> None:
    """One job-log entry per problem line, so each can be found and fixed from the Logs view."""
    log = getattr(run.context, "log", None)
    if not log:
        return
    found: dict[int, list[str]] = {}
    for key, label in _LINE_PROBLEMS.items():
        for number in report.get(key) or []:
            found.setdefault(int(number), []).append(label)
    by_id = {s["id"]: s for s in segments}
    for number in sorted(found)[:limit]:
        line = by_id.get(number, {})
        minutes, seconds = divmod(int(line.get("start", 0)), 60)
        log(f"Line {number} at {minutes:02d}:{seconds:02d}: {', '.join(found[number])} | "
            f"{line.get('zh', '')} | {line.get('km', '')}", "warning")
    if len(found) > limit:
        log(f"{len(found) - limit} more problem lines are listed in quality_report.json", "warning")
    log(f"Quality check: {len(found)} of {len(segments)} lines need attention" if found else
        f"Quality check: all {len(segments)} lines passed the automatic checks", "warning" if found else "info")


FUNCTIONS = {"probe": probe, "extract": extract, "scenes": scenes, "separate": separate, "transcribe": transcribe,
             "speakers": speakers, "translate": translate, "synthesize": synthesize, "mix": mix,
             "subtitles": write_subtitles, "render": render, "validate": validate}


def _tick(run: Run, stage: str, fraction: float) -> None:
    order = MODE_STAGES[run.mode]
    run.context.progress((order.index(stage) + min(fraction, 1.0)) / len(order), stage, f"{stage} {fraction:.0%}")
    run.context.check()


@jobs.handler("movie")
def movie(context: jobs.JobContext, params: dict) -> dict:
    run = Run(context, params)
    order = MODE_STAGES[run.mode]
    required_models = _required_models(run, order)
    if required_models:
        registry.preflight_models(required_models, strict=True)
    redo = params.get("from_stage")
    if params.get("segment_ids") and not redo:
        redo = "translate"
    if redo:
        if redo not in order:
            raise ValueError(f"from_stage must be one of {order}")
        for name in STAGES[STAGES.index(redo):]:
            run.state["done"].pop(name, None)
        wanted = set(params.get("segment_ids") or [])
        segments = run.segments()
        for segment in segments:
            if not wanted or segment["id"] in wanted:
                if redo == "translate" and not segment.get("km_manual"):
                    segment.pop("km", None)
                if redo in ("translate", "synthesize"):
                    segment.pop("audio", None)
        if segments:
            run.save_segments(segments)
        write_json(run.path("state.json"), run.state)
        # A redo request applies once; a later plain retry or crash recovery must not repeat it.
        jobs.forget_params(context.job_id, jobs.ONE_SHOT)
    for position, name in enumerate(order):
        digest = fingerprint(run, name)
        done = run.state["done"].get(name)
        if done and done.get("fingerprint") == digest:
            continue
        # This stage's result will change, so everything after it is out of date.
        for later in STAGES[STAGES.index(name):]:
            run.state["done"].pop(later, None)
        # Redo per-line results only when this stage's own settings changed; after a manual edit
        # or an upstream rerun, the lines that are still valid are kept.
        fingerprints = run.state.setdefault("fingerprints", {})
        # Synthesis checks each line's signature so changing one voice preserves other clips.
        if name == "translate" and fingerprints.get(name) not in (None, digest):
            segments = run.segments()
            for segment in segments:
                if name == "translate" and not segment.get("km_manual"):
                    segment.pop("km", None)
                segment.pop("audio", None)
            run.save_segments(segments)
            # Recorded now: a translation that pauses half way must keep its finished batches on resume.
            fingerprints[name] = digest
            write_json(run.path("state.json"), run.state)
        context.check()
        context.progress(position / len(order), name, f"Running {name}")
        started = time.perf_counter()
        try:
            summary = FUNCTIONS[name](run)
        finally:
            if name in HEAVY_AI_STAGES:
                _release_memory()
        fingerprints[name] = digest
        run.state["done"][name] = {"seconds": round(time.perf_counter() - started, 2), "rss_mb": rss_mb(),
                                   "fingerprint": digest, **(summary or {})}
        write_json(run.path("state.json"), run.state)
        context.log(f"{name}: {json.dumps(summary, ensure_ascii=False, default=str)}")

    info = read_json(run.path("media.json"))
    total = sum(stage["seconds"] for stage in run.state["done"].values())
    write_json(run.path("processing_report.json"), {
        "mode": run.mode, "profile": run.profile.name, "models": run.models, "stages": run.state["done"],
        "media_seconds": info["duration"], "processing_seconds": round(total, 2),
        "real_time_factor": round(total / info["duration"], 3)})
    return {"outputs": publish(run)}


def publish(run: Run) -> list[str]:
    """Copy deliverables to data/outputs/<name>-<job>/ without overwriting earlier runs."""
    target = config.OUTPUTS / f"{run.source.stem[:60]}-{run.context.job_id}"
    target.mkdir(parents=True, exist_ok=True)
    names = ["movie_chinese.srt", "movie_khmer.srt", "movie_bilingual.srt", "movie_khmer.ass",
             "quality_report.json", "processing_report.json", "scenes.json", "speakers.json"]
    if run.mode != "subtitle":
        names += ["movie_khmer_audio.wav", "khmer_dialogue.wav"]
        names += ["background.wav", "original_dialogue.wav"] if run.params.get("keep_stems") else []
        names += ["movie_khmer.mp4", "movie_khmer.mkv"]
    published = []
    for name in names:
        if run.path(name).exists():
            destination = config.unique_path(target / name)
            shutil.copy2(run.path(name), destination)
            published.append(destination.relative_to(config.DATA).as_posix())
    translation = write_json(config.unique_path(target / "translation.json"), run.segments())
    return published + [translation.relative_to(config.DATA).as_posix()]
