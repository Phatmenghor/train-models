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
from difflib import SequenceMatcher
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf

from shadow import voice_bank, voice_memory
from shadow import contact_sheets
from shadow import captions, config, gemini, jobs, media, registry, subtitles, translation, voice_cast
from shadow.components import adapter_name, create
from shadow.components.base import rss_mb
from shadow.evaluation import translation_checks as checks
from shadow.components.asr import mlx_runtime
from shadow.components.voice import MOODS, VOXCPM_REFERENCE_TEXT, voxcpm_style
from shadow import series, spatial, speaker_check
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
MAX_SPEEDUP = 1.12
# A line that finishes long before the actor stops talking is spoken a little slower, never below this.
MIN_SLOWDOWN = 0.97  # slowing further is heard as a drawl
SHORT_LINE_SHARE = 0.75
MAX_BOUNDARY_SPEEDUP = 1.12
SAFE_EARLY_SHIFT = 0.24
MAX_BOUNDARY_SHIFT = 0.35
MAX_GAP_ADVANCE = 1.5
LITE_SEPARATOR = "sep-spleeter"
# Far cleaner than Spleeter on the 1948 test film (blind AI listening 7/10 against 3/10), so used when installed.
BEST_SEPARATOR = "sep-uvr-kara2"
# The only engines: VoxCPM2 speaks every line and Gemini (text only) translates it.
VOICE_MODEL = config.VOICE_MODEL
TRAILING_SILENCE_MIN_SECONDS = 0.08
TRAILING_SILENCE_DBFS = -45.0
MIN_SPEECH_SECONDS = 0.1
MIN_SPEECH_PEAK_DBFS = -45.0
HEAVY_AI_STAGES = frozenset({"separate", "transcribe", "speakers", "translate", "synthesize"})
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
    value = params.get("caption") or "soft"  # soft subtitles keep -c:v copy
    if value not in (*captions.LANGUAGES, "soft", "none"):
        raise ValueError(f"caption must be one of {(*captions.LANGUAGES, 'soft', 'none')}")
    return value


def _voice_model(requested: str | None) -> str:
    """VoxCPM2, or another VoxCPM build the job names; any other engine in an old job is replaced."""
    try:
        if requested and adapter_name(requested) in ("voxcpm", "voxcpm2-mlx"):
            return requested
    except registry.ModelNotInstalled:
        pass
    return VOICE_MODEL


def _voice_tuning(run: "Run") -> dict:
    return {"cfg_value": max(1.0, min(float(run.params.get("cfg_value") or 2.0), 5.0)),
            "inference_timesteps": max(4, min(int(run.params.get("inference_timesteps") or 24), 50))}


def _voxcpm_edits(run: "Run") -> list:
    profiles = read_json(run.path("speakers.json"), {})
    edits = []
    for segment in run.segments():
        speaker = segment.get("speaker", "S1")
        profile = profiles.get(speaker, {})
        edits.append([segment["id"], speaker, voxcpm_style(segment.get("emotion")),
                      [profile.get(field) for field in ("gender", "age", "speed", "gain_db", "pitch_offset", "description")]])
    return edits


def _required_models(run: "Run", order: tuple[str, ...]) -> list[str]:
    """Return the deduplicated list of model IDs required for the pipeline stages in `order`."""
    stage_model_keys = {
        "separate": "audio",
        "transcribe": "asr",
        "speakers": "speaker",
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
        if not key:
            continue
        if stage_name == "transcribe" and run.params.get("subtitles"):
            continue
        model_id = run.models.get(key)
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
                       "audio": self.profile.separation_model, **params.get("models", {})}
        self.models.pop("translate", None)  # jobs stored by older versions may still name one
        self.models["voice"] = _voice_model(self.models.get("voice"))
        # The larger Whisper is the default wherever the Apple GPU can run it; `asr_lightweight` keeps small.
        if "asr" not in params.get("models", {}) and not params.get("asr_lightweight") \
                and _installed("asr-whisper-large-v3-turbo") and mlx_runtime("asr-whisper-large-v3-turbo"):
            self.models["asr"] = "asr-whisper-large-v3-turbo"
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


def fingerprint_of_translation(params: dict) -> str:
    """`fingerprint(run, "translate")` from a job's parameters alone, for edits made outside a running job."""
    settings = ["gemini-v3", *series.notes(params)]
    return hashlib.sha256(json.dumps(settings, sort_keys=True, default=str).encode()).hexdigest()[:16]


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
        "synthesize": lambda: [{run.models["voice"]: _model_revision(run.models["voice"])}, params.get("pronunciations"),
                               *[params[k] for k in ("voice_description", "voice_style", "voice_clip",
                                                     "voice_clip_text", "cfg_value", "inference_timesteps")
                                 if params.get(k) is not None],
                               *voice_memory.chosen(params)],
        "mix": lambda: ["steady-gain-v1", "dialogue-fit-v3", "speech-only-bed-v2", "line-loudness-duck-v1",
                        "room-sound-v1", "voice-polish-v1", params.get("room_sound", True), *voice_memory.effects(params)],
        "validate": lambda: ["drift-v2"],
        "render": lambda: [params.get("container", "mp4"), _caption(params), "captions-v1"],
    }
    if stage == "translate":
        return fingerprint_of_translation(params)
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


def _source_digest(run: Run) -> str:
    """Content hash of the input film, so a copy or a renamed file is still recognised as the same one."""
    with run.source.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()[:24]


def _reusable(run: Run, stage: str, names: tuple[str, ...], produce) -> bool:
    """Run `produce` to write `names` in the job folder, or copy them from an earlier job on the same film.

    The key covers the film and the stage's own settings. An explicit redo always computes again and
    replaces the stored copy. Returns whether the stored copy was used."""
    key = f"{_source_digest(run)}-{stage}-{fingerprint(run, stage)}"
    stored = config.DATA / "cache" / "stems" / key
    redo = run.params.get("from_stage")
    forced = redo in STAGES and STAGES.index(stage) >= STAGES.index(redo)
    if not forced and all((stored / name).is_file() for name in names):
        for name in names:
            shutil.copyfile(stored / name, run.path(name))
        run.context.log(f"{stage}: reused the result of an earlier job on this film")
        return True
    produce()
    stored.mkdir(parents=True, exist_ok=True)
    for name in names:
        temporary = stored / (name + ".tmp")
        shutil.copyfile(run.path(name), temporary)
        temporary.replace(stored / name)
    return False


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
        def model_separation():
            with run.component("audio") as separator:
                separator.separate(run.path("original.wav"), background, run.path("original_dialogue.wav"),
                                   check=run.context.check)
            media.quieten_under_speech(background, run.path("original_dialogue.wav"))

        _reusable(run, "separate", ("background.wav", "original_dialogue.wav"), model_separation)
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
        def recognise():
            with run.component("asr") as asr:
                found = asr.transcribe(run.path("speech_16k.wav"), beam_size=run.profile.beam_size,
                                       progress=lambda f: _tick(run, "transcribe", f),
                                       language=run.params.get("language"))
            write_json(run.path("transcript.json"), found)

        _reusable(run, "transcribe", ("transcript.json",), recognise)
        segments = read_json(run.path("transcript.json"))
        origin = run.models["asr"]
    if not segments:
        raise RuntimeError("No Chinese speech or subtitles were found")
    run.save_segments(keep_corrections(segments, run.segments()))
    return {"segments": len(segments), "origin": origin,
            "low_confidence": sum(bool(s.get("flags")) for s in segments)}


def speakers(run: Run) -> dict:
    segments = run.segments()
    def diarize():
        with run.component("speaker") as diarizer:
            write_json(run.path("turns.json"),
                       diarizer.diarize(run.path("speech_16k.wav"), run.params.get("num_speakers")))

    _reusable(run, "speakers", ("turns.json",), diarize)
    turns = read_json(run.path("turns.json"))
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
    voices = run.path("speech_16k.wav")
    if run.path("original_dialogue.wav").exists():  # pitch and timbre are clearer without the music
        try:
            media.ffmpeg("-i", str(run.path("original_dialogue.wav")), "-ar", "16000", "-ac", "1",
                         str(run.path("voices_16k.wav")))
            voices = run.path("voices_16k.wav")
        except media.MediaError as error:
            run.context.log(f"The separated voices could not be read: {str(error)[:200]}", "warning")
    merged = _merge_speakers(run, voices, segments)
    run.save_segments(segments)
    previous = read_json(run.path("speakers.json"), {})
    genders = speaker_genders(voices, segments)
    judged = _judge_characters(run, segments, genders)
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
        if name in judged and not profile.get("gender_manual"):
            gender, age = judged[name]
            pitch = profile.get("pitch_hz")
            if pitch is None or 150 <= pitch <= 190:  # where pitch alone cannot tell
                profile["gender"] = gender
            profile["age"] = age
        profiles[name] = profile
    write_json(run.path("speakers.json"), profiles)
    voices.unlink(missing_ok=True) if voices.name == "voices_16k.wav" else None
    return {"speakers": len(profiles), "turns": len(turns), "merged": len(merged)}


def _merge_speakers(run: Run, voices: Path, segments: list[dict]) -> dict[str, str]:
    """Join the clusters that diarization split off one character."""
    if run.params.get("num_speakers") or len({s["speaker"] for s in segments}) < 2:
        return {}  # the user said how many there are, or there is nothing to join
    with TemporaryDirectory(dir=run.directory) as folder:
        clips = voice_cast.speaker_clips(voices, segments, Path(folder))
        embeddings = voice_cast.embeddings(run.models["speaker"], clips)
    if not embeddings:
        return {}
    counts: dict[str, int] = {}
    for segment in segments:
        counts[segment["speaker"]] = counts.get(segment["speaker"], 0) + 1
    genders = {name: info["gender"] for name, info in speaker_genders(voices, segments).items()}
    merged = voice_cast.merge(embeddings, counts, genders)
    for segment in segments:
        if segment["speaker"] in merged and not segment.get("speaker_manual"):
            segment["speaker"] = merged[segment["speaker"]]
            segment.pop("audio", None)
    if merged:
        run.context.log(f"Merged {len(merged)} over-split speakers: "
                        + ", ".join(f"{a}->{b}" for a, b in sorted(merged.items())))
    return merged


def _judge_characters(run: Run, segments: list[dict], genders: dict) -> dict:
    """Age and gender from the dialogue, when Gemini is available; pitch alone cannot tell a parent from a child."""
    if not run.params.get("judge_characters") or not gemini.configured() \
            or run.params.get("translate_mode") == "web":
        return {}
    samples = {}
    for segment in segments:
        entry = samples.setdefault(segment["speaker"], {"pitch": genders.get(segment["speaker"], {}).get("pitch_hz"),
                                                        "lines": []})
        if len(entry["lines"]) < 8 and len(segment["zh"]) > 3:
            entry["lines"].append(segment["zh"])
    try:
        with gemini.optional("character ages", run.context.log):
            return gemini.describe_characters(samples)
    except gemini.GeminiError as error:
        run.context.log(f"Character ages were not judged: {error}", "warning")
        return {}


def _cast_voices(run: Run, segments: list[dict], profiles: dict[str, dict], job_seed: int) -> dict[str, dict]:
    """Fix every character's voice before any line is spoken, and record it in voice_cast.json."""
    stems = run.path("original_dialogue.wav"), run.path("background.wav")
    cast, clips, used = {}, {}, set()
    counts: dict[str, int] = {}
    for segment in segments:
        counts[segment.get("speaker", "S1")] = counts.get(segment.get("speaker", "S1"), 0) + 1
    for name in sorted(counts, key=lambda n: (-counts[n], n)):  # main characters choose first
        profile = profiles[name]
        variant = profile["voxcpm_variant"]
        chosen = profile.get("description") or run.params.get("voice_description")
        if not chosen:
            options = [voice_cast.description(profile, variant + step) for step in range(24)]
            chosen = next((text for text in options if text not in used), options[0])
        used.add(chosen)
        entry = {"preset": profile.get("preset"), "seed": (job_seed + variant) % (2 ** 32), "description": chosen,
                 "pitch_offset": profile.get("pitch_offset", 0), "reference": None}
        if all(path.is_file() for path in stems):
            entry["reference"] = voice_cast.best_reference(segments, name, *stems,
                                                           run.path("voice_cast") / f"{name}.wav")
        if entry["reference"]:
            clips[name] = run.path("voice_cast") / entry["reference"]["file"]
            if run.params.get("clone_film_voices"):  # only with the user's confirmation of permission
                entry["clone"] = {"file": entry["reference"]["file"], "text": entry["reference"]["text"]}
        cast[name] = entry
    pitches = {name: profiles[name]["pitch_hz"] for name in cast if profiles[name].get("pitch_hz")}
    prints = voice_cast.embeddings(run.models["speaker"], clips)
    if run.params.get("series"):
        _series_voices(run, segments, cast, profiles, counts)
    alike = voice_cast.similar(pitches, prints)
    write_json(run.path("voice_cast.json"), {"speakers": cast, "similar": alike})
    if alike:
        run.context.log("Voices that sound alike (merge them or give them different presets): "
                        + ", ".join("+".join(item["speakers"]) for item in alike[:10]), "warning")
    return cast


def _remember_voices(run: Run, profiles: dict, cast: dict) -> dict:
    """Keep every character's voice for reruns and later episodes; a remembered designed voice comes back as it was."""
    project = voice_memory.project(run.params)
    memory = voice_memory.load(project)
    for speaker, entry in cast.items():
        identifier = entry["memory_id"] = entry.get("series_id") or speaker
        profile = profiles.get(speaker, {})
        known = memory.get(identifier)
        basis = [profile.get(key) for key in ("preset", "role", "gender", "age", "gender_age")]
        same = known and known.get("basis") == basis
        if same:
            entry.update(seed=known["seed"], description=known["description"])
        else:  # new, or the character is now understood differently
            memory[identifier] = {**(known or {}), "display_name": (known or {}).get("display_name")
                                  or profile.get("name") or speaker, "gender_age": profile.get("gender_age"),
                                  "basis": basis, "seed": entry["seed"], "description": entry["description"]}
        entry["bank"] = memory[identifier].get("primary_voice_id") or ""
    voice_memory.save(project, memory)
    stored = read_json(run.path("voice_cast.json"), {"similar": []})
    write_json(run.path("voice_cast.json"), {**stored, "speakers": cast})
    return memory


def _series_voices(run: Run, segments: list[dict], cast: dict, profiles: dict, counts: dict) -> None:
    """Returning characters of the series keep the voice they had in earlier episodes."""
    source = run.path("original_dialogue.wav")
    if not source.is_file():
        return
    with TemporaryDirectory(dir=run.directory) as folder:
        clips = voice_cast.speaker_clips(source, segments, Path(folder))
        prints = voice_cast.embeddings(run.models["speaker"], clips)
    found = series.apply(run.params["series"], cast, prints, profiles, counts)
    for speaker, identifier in found.items():
        cast[speaker]["series_id"] = identifier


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


def _polish_translation(run: Run, segments: list[dict], size: int = 40) -> None:
    """Let Gemini edit its own drafts with the whole scene in view. A busy service only costs the polish."""
    if not run.params.get("translate_polish", False) or run.params.get("translate_mode") == "web" \
            or not gemini.configured():
        return
    profiles = read_json(run.path("speakers.json"), {})
    lines = [{"id": s["id"], "zh": s["zh"], "km": s["km"], "speaker": s.get("speaker", "S1"),
              "gender": profiles.get(s.get("speaker", "S1"), {}).get("gender"),
              "seconds": round(_dialogue_slot(segments, i), 1)}
             for i, s in enumerate(segments) if s.get("km") and not s.get("km_manual") and not s.get("polished")]
    by_id = {s["id"]: (i, s) for i, s in enumerate(segments)}
    digest, changed = fingerprint(run, "translate"), 0
    for first in range(0, len(lines), size):
        run.context.check()
        chunk = lines[first:first + size]
        try:
            glossary, characters = series.notes(run.params)
            terms = "; ".join(f"{k} = {v}" for k, v in (glossary or {}).items())
            with gemini.optional("polish", run.context.log):
                better = gemini.polish(chunk, characters="; ".join(filter(None, [characters, terms])) or None)
        except gemini.GeminiError as error:
            run.context.log(f"Polish skipped: {error}", "warning")
            break
        for identifier, text in better.items():
            index, segment = by_id[identifier]
            segment["polished"] = True
            if khmer.normalize(text) != segment["km"]:
                segment.setdefault("km_draft", segment["km"])
                translation.apply(segment, {"km": text, "emotion": segment.get("emotion"),
                                            "translated_by": segment.get("translated_by"),
                                            "provider": segment.get("provider")}, _dialogue_slot(segments, index))
                changed += 1
        translation.save_batch(run.directory, 900 + first // size, digest, [by_id[i][1] for i in better])
        run.save_segments(segments)
    if changed:
        run.context.log(f"Polished {changed}/{len(lines)} lines")


def _check_speakers(run: Run, segments: list[dict]) -> list[dict]:
    """Let the dialogue correct who speaks, how they feel and which lines are one sentence."""
    if not run.params.get("speaker_check", False) or run.params.get("translate_mode") == "web" \
            or run.mode == "subtitle" or not gemini.configured() or any(s.get("speaker_checked") for s in segments):
        return segments
    try:
        glossary, characters = series.notes(run.params)
        with gemini.optional("speaker check", run.context.log):
            answers = speaker_check.ask(segments, notes="; ".join(filter(None, [
                characters, *(f"{k} = {v}" for k, v in (glossary or {}).items())])))
    except gemini.GeminiError as error:
        run.context.log(f"Speaker check skipped: {error}", "warning")
        return segments
    roles, changed = speaker_check.apply(segments, answers)
    run.context.log(f"Speaker check: {changed} lines given to another character")
    return _settle_characters(run, segments, roles)


def _settle_characters(run: Run, segments: list[dict], roles: dict[str, str]) -> list[dict]:
    """After the speakers are decided: join cut sentences and give every character a profile."""
    segments, joined = speaker_check.join_sentences(segments)
    for segment in segments:
        segment["speaker_checked"] = segment["settled"] = True
    profiles = read_json(run.path("speakers.json"), {})
    kept = {}
    for name in sorted({s.get("speaker", "S1") for s in segments}):
        profile = profiles.get(name)
        if not profile:  # a character the dialogue revealed: the sex diarization heard is the best hint
            heard = next((s.get("speaker_heard") for s in segments if s.get("speaker") == name), None)
            profile = {"name": name, "voice": "neutral"}
            if gender := profiles.get(heard, {}).get("gender"):
                profile["gender"] = gender
            if name.startswith("ANNOUNCER"):
                profile.update(role="announcer", gender="female", age="adult")
            elif name.startswith("CHILD"):
                profile["age"] = "child"
        votes = [s["gender_age"] for s in segments if s.get("speaker", "S1") == name and s.get("gender_age")]
        seen = max(votes, key=votes.count) if votes else None
        if seen:
            profile["gender_age"] = seen
        if (role := gemini.ARCHETYPES.get(seen) or roles.get(name)) and not profile.get("gender_manual"):
            gender, age = speaker_check.ROLES[role]
            measured = profile.get("pitch_hz")
            if seen or (role != "announcer" and (measured is None or age == "child" or 150 <= measured <= 190)):
                profile["gender"] = gender
            profile.setdefault("gender", gender)
            profile.update(age=age, role=role)
        kept[name] = profile
    write_json(run.path("speakers.json"), kept)
    run.save_segments(segments)
    run.context.log(f"{len(kept)} characters, {joined} cut sentences joined")
    return segments


def _add_frames(run: Run, segments: list[dict], positions: dict, lines: list[dict]) -> None:
    """Give each line to translate a small frame from its middle; the request tiles them into contact sheets."""
    run.context.log("Taking one frame per line for Gemini to judge age and sex")
    found = 0
    for line in lines:
        run.context.check()
        segment = segments[positions[line["id"]]]
        frame = contact_sheets.grab(run.source, (segment["start"] + segment["end"]) / 2,
                                    run.path(f"frames/{line['id']}-{round(segment['start'] * 1000)}.jpg"))
        if frame:
            line["frame"] = str(frame)
            found += 1
    run.context.log(f"Frames: {found}/{len(lines)} lines; {-(-found // 20)} contact sheets go to Gemini with the text")


def _translate_with_gemini(run: Run, segments: list[dict], positions: dict, wanted: set) -> None:
    """Translate the lines still missing, batch by batch; there is no other translator to fall back to."""
    size, workers = translation.settings(run.params)
    groups = translation.batches(segments, size)
    profiles = read_json(run.path("speakers.json"), {})
    name = lambda s: profiles.get(s.get("speaker", "S1"), {}).get("name") or s.get("speaker", "S1")
    open_line = lambda s: not s.get("km_manual") and (not s.get("km") or s["id"] in wanted)
    todo = []
    for number, group in enumerate(groups, 1):
        lines = [{"id": segments[i]["id"], "zh": segments[i]["zh"], "speaker": name(segments[i]),
                  "gender": profiles.get(segments[i].get("speaker", "S1"), {}).get("gender") or "unknown",
                  "seconds": round(_dialogue_slot(segments, i), 1), "start_ms": round(segments[i]["start"] * 1000),
                  "end_ms": round((segments[i]["start"] + _dialogue_slot(segments, i)) * 1000)}
                 for i in group if open_line(segments[i])]
        if lines:
            todo.append((number, lines, translation.context(segments, group[0], name)))
    if not todo:
        return
    untranslated = lambda: sum(open_line(s) and not s.get("km") for s in segments)
    if run.params.get("translate_mode") != "web" and run.params.get("visual_hints", True) and gemini.configured():
        _add_frames(run, segments, positions, [line for _, lines, _ in todo for line in lines])
    if run.params.get("translate_mode") == "web":
        raise jobs.JobBlocked(f"Waiting for Gemini Web: {untranslated()} lines to translate. Open the Gemini "
                           "Translate node, copy each batch, import the replies, then press RESUME.")
    if not gemini.configured():
        raise jobs.JobBlocked("No Gemini account is set up. Add your API key in Tools → Gemini, then resume this job. "
                           "The separated audio and the transcript are kept.")
    finished = len(groups) - len(todo)
    order = MODE_STAGES[run.mode]
    digest = fingerprint(run, "translate")

    def status(note: str = "") -> None:
        fraction = finished / len(groups)
        run.context.progress((order.index("translate") + fraction) / len(order), "translate",
                             f"batch {finished}/{len(groups)} · {workers}x" + (f" · {note}" if note else ""))

    def report(message: str) -> None:
        run.context.log(message, "warning")
        status(message)

    left = []

    def done(number: int, translated: dict, emotions: dict, model: str) -> None:
        nonlocal finished
        lines, asked_for, missing = [], 0, []
        for identifier in (segments[i]["id"] for i in groups[number - 1]):
            index = positions[identifier]
            asked_for += identifier in translated or open_line(segments[index])
            if identifier in translated:
                translation.apply(segments[index], {"km": translated[identifier], "emotion": emotions.get(identifier),
                                                    "translated_by": model, "provider": "gemini"},
                                  _dialogue_slot(segments, index))
                if heard := emotions.get(("speaker", identifier)):
                    speaker_check.take(segments[index], *heard)
                wanted.discard(identifier)
                lines.append(segments[index])
            elif open_line(segments[index]):
                missing.append(identifier)
        left.extend(missing)
        translation.save_batch(run.directory, number, digest, lines)
        run.save_segments(segments)
        finished += not missing
        run.context.log(f"Translation {number}/{len(groups)}: matched {len(lines)}/{asked_for} lines by {model}"
                        + (f"; missing ids {missing[:20]}" if missing else ""))
        status()

    status()
    glossary, characters = series.notes(run.params)
    options = {"style": run.params.get("style") or "cinematic", "glossary": glossary, "characters": characters}
    failure = translation.run(segments, todo, workers=workers, options=options, check=run.context.check,
                              report=report, done=done)
    if failure:
        raise jobs.JobBlocked(f"{failure}. {finished}/{len(groups)} batches are saved; resume the job, or finish the "
                           f"{untranslated()} remaining lines with Gemini Web: in the Gemini Translate drawer use "
                           "Copy Compact Prompt, then Paste Reply & Merge.") from None
    if left:
        raise jobs.JobBlocked(f"Gemini left {len(left)} lines untranslated; resume the job to continue.")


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
    positions = {segment["id"]: index for index, segment in enumerate(segments)}
    scene_times = read_json(run.path("scenes.json"), [0.0])
    for segment in segments:
        segment["scene"] = sum(t <= segment["start"] + 0.2 for t in scene_times)
    translation.restore(run.directory, segments, fingerprint(run, "translate"),
                        lambda index: _dialogue_slot(segments, index))
    total = sum(not s.get("km_manual") and (not s.get("km") or s["id"] in wanted) for s in segments)
    run.save_segments(segments)
    _translate_with_gemini(run, segments, positions, wanted)
    _polish_translation(run, segments)
    segments = _check_speakers(run, segments)
    if any(s.get("one_shot") and not s.get("settled") for s in segments):
        segments = _settle_characters(run, segments, {})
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
    model_id = run.models["voice"]
    revision = _model_revision(model_id)
    next_variant = 1 + max((p.get("voxcpm_variant", -1) for p in profiles.values()), default=-1)
    job_seed = int.from_bytes(hashlib.sha256(run.directory.name.encode()).digest()[:4], "big")
    for segment in segments:
        speaker = segment.get("speaker", "S1")
        profile = profiles.setdefault(speaker, {"name": speaker, "voice": "neutral"})
        profile["model_id"] = model_id
        if "voxcpm_variant" not in profile:
            profile["voxcpm_variant"] = next_variant
            next_variant += 1
    _distinct_pitches(segments, profiles)
    write_json(run.path("speakers.json"), profiles)
    cast = _cast_voices(run, segments, profiles, job_seed)
    memory = _remember_voices(run, profiles, cast)
    voice = None
    with ExitStack() as stack:
        for count, segment in enumerate(segments, 1):
            index = count - 1
            run.context.check()
            target = folder / f"{segment['id']:05d}.wav"
            speaker = segment.get("speaker", "S1")
            profile = profiles[speaker]
            gender = profile.get("gender") or "unspecified"
            variant = profile["voxcpm_variant"]
            description, seed = cast[speaker]["description"], cast[speaker]["seed"]
            identity = [speaker, model_id, revision, description, seed, VOXCPM_REFERENCE_TEXT]
            character = cast[speaker].get("series_id")
            key = hashlib.sha256(json.dumps(identity).encode()).hexdigest()[:24]
            # A preset's anchor is designed once and shared by every film; other voices belong to their film.
            anchors = config.DATA / "voices" / "presets" if profile.get("preset") else run.path("voice_references")
            reference = anchors / f"{key}.wav"
            if character:  # one recording for the whole series, with its emotion variants beside it
                reference = series.folder(run.params["series"]) / "voices" / f"{character}.wav"
            style = voxcpm_style(segment.get("emotion")) or run.params.get("voice_style") or ""
            mood = segment.get("emotion") if segment.get("emotion") in MOODS else ""
            remembered = memory.get(cast[speaker]["memory_id"], {})
            slot_voice = (remembered.get("emotions") or {}).get(segment.get("emotion") or "")
            chosen = voice_bank.get(voice_memory.voice_for(remembered, segment.get("emotion")))
            if chosen and chosen["designed"]:  # a bank voice replaces the character's own
                description, seed, reference = chosen["description"], chosen["seed"], chosen["file"]
                identity = [speaker, model_id, revision, description, seed, VOXCPM_REFERENCE_TEXT]
                mood = "" if slot_voice else mood  # an emotion's own voice already performs it
            options = {"description": description, "seed": seed, "reference": reference, "style": style,
                       "mood": mood}
            if chosen and not chosen["designed"]:
                options.update(clip=chosen["file"], clip_text=chosen["text"])
            elif clip := run.params.get("voice_clip"):
                options.update(clip=config.safe_path(clip, roots=(config.INPUTS,)),
                               clip_text=run.params.get("voice_clip_text") or "")
            elif not chosen and (own := cast[speaker].get("clone")):
                options.update(clip=run.path("voice_cast") / own["file"], clip_text=own["text"])
            inputs = [model_id, revision, profile, segment.get("km"), run.params.get("pronunciations"), identity, style,
                      "tag-not-spoken-v1", _voice_tuning(run), run.params.get("voice_clip"), cast[speaker].get("clone"),
                      run.params.get("voice_clip_text")]
            if "ៗ" in (segment.get("km") or ""):
                inputs.append("spoken-repetition-v1")  # re-voice clips made before the sign was expanded
            inputs.append("slow-short-lines-v1")
            if character:
                inputs.append(["series", run.params["series"], character])
            if mood:
                inputs.append(["mood-reference-v1", mood])
            if chosen:
                inputs.append(["bank", chosen["id"], chosen.get("sha") or chosen.get("seed")])
            signature = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()[:16]
            if (target.exists() and segment.get("audio", {}).get("signature") == signature
                    and segment["id"] not in wanted and ("clip" in options or reference.is_file())):
                continue
            segment.pop("audio", None)
            if not segment.get("km"):
                failed.append(segment["id"])
                continue
            if voice is None:  # loaded once, for every line of the film
                voice = stack.enter_context(create(model_id, threads=run.profile.threads,
                                                   compute_type=run.profile.compute_type))
                voice.settings = _voice_tuning(run)
            raw = folder / f"{segment['id']:05d}.raw.wav"
            try:
                began = time.monotonic()
                voice.synthesize(segment["km"], raw, pronunciations=run.params.get("pronunciations"), **options)
                took = time.monotonic() - began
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
                                    "speed": round(speed, 3), "overrun_seconds": round(max(0, length - slot), 3),
                                    "generation_seconds": round(took, 2), "natural_seconds": round(natural, 3),
                                    "rtf": round(took / max(natural, 0.01), 2)}
                run.context.log(f"Line {segment['id']} ({speaker}, {model_id}): generated in {took:.1f} s, "
                                f"audio {natural:.1f} s, RTF {took / max(natural, 0.01):.2f}")
            except Exception as error:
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
    if _shorten_long_lines(run, segments):
        return synthesize(run)  # only the rewritten lines are voiced again
    voiced = [s["audio"] for s in segments if s.get("audio", {}).get("generation_seconds") is not None]
    spoken, took = sum(a["natural_seconds"] for a in voiced), sum(a["generation_seconds"] for a in voiced)
    return {"failed_segments": failed, "speaker_models": {s: p.get("model_id") for s, p in profiles.items()},
            "generation_seconds": round(took, 1), "speech_seconds": round(spoken, 1),
            "rtf": round(took / spoken, 2) if spoken else None,
            "voice_peak_memory_mb": getattr(voice, "peak_memory_mb", None)}


def _shorten_long_lines(run: Run, segments: list[dict]) -> int:
    """Once per line: ask for shorter Khmer where the voice needs more than the speed limit to fit."""
    if not run.params.get("fit_to_slot", True) or run.params.get("translate_mode") == "web" \
            or not gemini.configured():
        return 0
    lines = []
    for index, segment in enumerate(segments):
        audio, slot = segment.get("audio") or {}, _dialogue_slot(segments, index)
        if (audio.get("natural_seconds", 0) > slot * MAX_SPEEDUP and not segment.get("km_manual")
                and not segment.get("fit_tried")):
            lines.append({"id": segment["id"], "zh": segment["zh"], "km": segment["km"],
                          "speaker": segment.get("speaker", "S1"), "seconds": round(slot, 1),
                          "spoken": round(audio["natural_seconds"], 1), "index": index})
    if not lines:
        return 0
    shorter: dict[int, str] = {}
    try:
        with gemini.optional("fit-to-time", run.context.log):
            for first in range(0, len(lines), 100):  # one request for any clip
                shorter.update(gemini.fit(lines[first:first + 100]))
    except gemini.GeminiError as error:
        run.context.log(f"Fit-to-time skipped: {error}", "warning")
    if not shorter:
        return 0
    changed = 0
    for line in lines:
        segment = segments[line["index"]]
        segment["fit_tried"] = True
        text = khmer.normalize(shorter.get(line["id"], ""))
        if text and len(text) < len(segment["km"]):
            segment.setdefault("km_draft", segment["km"])
            segment["km"] = text
            segment["translation_flags"] = checks.check(segment["zh"], text, line["seconds"])
            segment.pop("audio", None)
            changed += 1
    run.save_segments(segments)
    run.context.log(f"Fit to time: {len(lines)} lines too long, {changed} rewritten shorter")
    return changed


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
    if run.params.get("room_sound", True):
        cast = (read_json(run.path("voice_cast.json"), {}) or {}).get("speakers", {})
        memory = voice_memory.load(voice_memory.project(run.params))
        effects = {speaker: memory.get(entry.get("memory_id"), {}).get("fx") for speaker, entry in cast.items()}
        clips = spatial.place_in_room(clips, segments, read_json(run.path("speakers.json"), {}),
                                      run.path("spatial"), effects)
    dialogue = media.place_clips(run.path("khmer_dialogue.wav"), clips, info["duration"],
                                 level=media.LINE_LOUDNESS)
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
                                      s["audio"].get("model") != run.models["voice"]]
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
    gemini.new_run()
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
        if redo in order[:order.index("translate") + 1] if "translate" in order else False:
            shutil.rmtree(run.path(translation.CACHE_DIR), ignore_errors=True)  # asked to translate again
        write_json(run.path("state.json"), run.state)
        # A redo request applies once; a later plain retry or crash recovery must not repeat it.
        jobs.forget_params(context.job_id, jobs.ONE_SHOT)
    _run_stages(run, order)
    return _finish(run, context, params)


# Local work on the film itself: nothing here asks Gemini or speaks.
PREPARE_STAGES = ("probe", "extract", "scenes", "separate", "transcribe", "speakers")


def prepare(job_id: str) -> None:
    """Do a waiting film's local preparation ahead of its turn. Its job stays queued."""
    job = jobs.get(job_id)
    if job["status"] != jobs.QUEUED or job["type"] != "movie" or job["params"].get("from_stage"):
        return
    run = Run(jobs.JobContext(job_id), job["params"])
    _run_stages(run, tuple(name for name in MODE_STAGES[run.mode] if name in PREPARE_STAGES))


def _run_stages(run: Run, order) -> None:
    context = run.context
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


def _finish(run: Run, context: jobs.JobContext, params: dict) -> dict:
    info = read_json(run.path("media.json"))
    total = sum(stage["seconds"] for stage in run.state["done"].values())
    peak = max(max(stage.get("rss_mb") or 0, stage.get("voice_peak_memory_mb") or 0)
               for stage in run.state["done"].values())
    context.log(f"Film finished: {total:.1f} s of processing for {info['duration']:.1f} s of film, "
                f"peak memory {peak:.0f} MB")
    write_json(run.path("processing_report.json"), {
        "peak_memory_mb": peak,
        "mode": run.mode, "profile": run.profile.name, "models": run.models, "stages": run.state["done"],
        "media_seconds": info["duration"], "processing_seconds": round(total, 2),
        "real_time_factor": round(total / info["duration"], 3)})
    outputs = publish(run)
    if root := params.get("output_root"):
        try:
            made = deliver.deliver(context.job_id, params, root, bool(params.get("sidecars")))
            context.log("Saved to " + ", ".join(str(path) for path in made))
        except OSError as error:  # a missing disk must not lose the finished film
            context.log(f"Could not save to the output folder: {error}", "warning")
    return {"outputs": outputs}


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
