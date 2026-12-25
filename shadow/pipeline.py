"""End-to-end movie **evaluation** pipeline with per-stage checkpoints.

It exists to test and benchmark the five models together, not as a production dubbing product.
State lives in data/jobs/<job>/: one JSON/WAV artifact per stage plus state.json. Re-running a job
skips stages that finished with the same parameters; `from_stage` and `segment_ids` redo only part.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import time
from pathlib import Path

import soundfile as sf

from shadow import config, jobs, media, subtitles
from shadow.components import create
from shadow.components.base import rss_mb
from shadow.evaluation import translation_checks as checks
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
RETRY_SETTINGS = ({"num_beams": 4, "no_repeat_ngram_size": 3},
                  {"num_beams": 6, "no_repeat_ngram_size": 2, "repetition_penalty": 1.3})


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
        self.state = read_json(self.directory / "state.json", {"done": {}})

    def path(self, name: str) -> Path:
        return self.directory / name

    def component(self, kind: str):
        return create(self.models[kind], threads=self.profile.threads, compute_type=self.profile.compute_type)

    def segments(self) -> list[dict]:
        return read_json(self.path("segments.json"), [])

    def save_segments(self, segments: list[dict]) -> None:
        write_json(self.path("segments.json"), segments)


MANUAL = ("zh_manual", "km_manual", "speaker_manual")


def fingerprint(run: "Run", stage: str) -> str:
    """Digest of everything that changes a stage's result, besides the outputs of earlier stages."""
    params, profile = run.params, run.profile
    inputs: dict = {
        "probe": lambda: [str(run.source), run.source.stat().st_size, run.source.stat().st_mtime_ns,
                          params.get("check_integrity", True)],
        "separate": lambda: [run.models["audio"]],
        "transcribe": lambda: [run.models["asr"], profile.beam_size, profile.compute_type, params.get("subtitles"),
                               params.get("use_embedded_subtitles", True)],
        "speakers": lambda: [run.models["speaker"], params.get("num_speakers")],
        "translate": lambda: [run.models["translate"], profile.beam_size, params.get("glossary")],
        "synthesize": lambda: [run.models["voice"], params.get("pronunciations")],
        "render": lambda: [params.get("container", "mp4")],
    }
    value = json.dumps(inputs.get(stage, lambda: [])(), sort_keys=True, default=str)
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
        best = max(segments, key=shared, default=None)
        if best is None or shared(best) < 0.5 * (old["end"] - old["start"]):
            continue
        for flag, field in zip(MANUAL, ("zh", "km", "speaker")):
            if old.get(flag):
                best[field], best[flag] = old[field], True
    return segments


# --- stages -----------------------------------------------------------------

def probe(run: Run) -> dict:
    info = media.probe(run.source)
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
    return {"tracks": tracks}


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
                                      progress=lambda f: _tick(run, "transcribe", f))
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
    write_json(run.path("speakers.json"), {
        name: previous.get(name, {"name": name, "voice": "neutral"})
        for name in sorted({s["speaker"] for s in segments})})
    write_json(run.path("turns.json"), turns)
    return {"speakers": len(names), "turns": len(turns)}


def translate(run: Run) -> dict:
    segments = run.segments()
    wanted = set(run.params.get("segment_ids") or [])
    pending = [s for s in segments
               if not s.get("km_manual") and (not s.get("km") or s["id"] in wanted)]
    glossary = run.params.get("glossary") or {}
    scene_times = read_json(run.path("scenes.json"), [0.0])
    for segment in segments:
        segment["scene"] = sum(t <= segment["start"] + 0.2 for t in scene_times)
    with run.component("translate") as translator:
        for offset in range(0, len(pending), 8):
            run.context.check()
            batch = pending[offset:offset + 8]
            outputs = translator.translate([s["zh"] for s in batch], glossary=glossary,
                                           num_beams=run.profile.beam_size)
            for segment, output in zip(batch, outputs):
                duration = segment["end"] - segment["start"]
                flags = checks.check(segment["zh"], output, duration)
                for settings in RETRY_SETTINGS:
                    if not flags:
                        break
                    candidate = translator.translate([segment["zh"]], glossary=glossary, **settings)[0]
                    candidate_flags = checks.check(segment["zh"], candidate, duration)
                    if len(candidate_flags) < len(flags):
                        output, flags = candidate, candidate_flags
                segment["km"], segment["translation_flags"] = khmer.normalize(output), flags
                segment.pop("audio", None)
            run.save_segments(segments)
            _tick(run, "translate", (offset + len(batch)) / len(pending))
    for index in checks.duplicate_neighbours([(s["zh"], s.get("km", "")) for s in segments]):
        segments[index]["translation_flags"] = sorted({*segments[index].get("translation_flags", []), "duplicate"})
    run.save_segments(segments)
    return {"translated": len(pending), "flagged": sum(bool(s.get("translation_flags")) for s in segments)}


def synthesize(run: Run) -> dict:
    segments, profiles = run.segments(), read_json(run.path("speakers.json"), {})
    wanted = set(run.params.get("segment_ids") or [])
    folder = run.path("clips")
    folder.mkdir(exist_ok=True)
    failed = []
    with run.component("voice") as voice:
        for index, segment in enumerate(segments):
            run.context.check()
            target = folder / f"{segment['id']:05d}.wav"
            if target.exists() and segment.get("audio") and segment["id"] not in wanted:
                continue
            if not segment.get("km"):
                failed.append(segment["id"])
                continue
            profile = profiles.get(segment.get("speaker", "S1"), {})
            raw = folder / f"{segment['id']:05d}.raw.wav"
            try:
                voice.synthesize(segment["km"], raw, pronunciations=run.params.get("pronunciations"))
                # The next line's start is the real deadline: a line may use the pause after it.
                following = segments[index + 1]["start"] if index + 1 < len(segments) else None
                slot = max(segment["end"] - segment["start"], (following or segment["end"]) - segment["start"] - 0.05)
                natural = sf.info(str(raw)).duration
                base_speed = float(profile.get("speed", 1.0))
                speed = max(base_speed, min(natural / max(slot, 0.3), MAX_SPEEDUP))
                media.shape_speech(raw, target, speed=speed, semitones=voice.pitch_of(profile),
                                   gain_db=float(profile.get("gain_db", 0)))
                length = sf.info(str(target)).duration
                if length < 0.1 or media.audio_stats(target)["peak_dbfs"] < -45:
                    raise RuntimeError("synthesized audio is empty or silent")
                segment["audio"] = {"file": f"clips/{target.name}", "seconds": round(length, 3),
                                    "speed": round(speed, 3), "overrun_seconds": round(max(0, length - slot), 3)}
            except Exception as error:
                run.context.log(f"Segment {segment['id']}: speech failed: {error}", "warning")
                failed.append(segment["id"])
                segment.pop("audio", None)
                target.unlink(missing_ok=True)
            finally:
                raw.unlink(missing_ok=True)
            run.save_segments(segments)
            _tick(run, "synthesize", (index + 1) / len(segments))
    if failed and len(failed) == len(segments):
        raise RuntimeError("Speech synthesis failed for every line")
    return {"failed_segments": failed}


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


def mix(run: Run) -> dict:
    info, separation = read_json(run.path("media.json")), read_json(run.path("separation.json"))
    segments = run.segments()
    clips = [(start, run.path(file)) for start, file in schedule(segments)]
    run.save_segments(segments)
    dialogue = media.place_clips(run.path("khmer_dialogue.wav"), clips, info["duration"])
    media.mix(dialogue, run.path("background.wav"), run.path("movie_khmer_audio.wav"), duck=separation["duck"])
    delays = [s["audio"]["delay_seconds"] for s in segments if s.get("audio")]
    return {"lines": len(clips), "delayed_lines": sum(d > 0.05 for d in delays), "max_delay_seconds": max(delays, default=0)}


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
    media.render_movie(run.source, run.path("movie_khmer_audio.wav"), run.path(f"movie_khmer.{container}"),
                       [(run.path("movie_khmer.srt"), "khm"), (run.path("movie_chinese.srt"), "chi")])
    return {"file": f"movie_khmer.{container}"}


def validate(run: Run) -> dict:
    """Automatic checks only. Meaning, naturalness and pronunciation still need a Khmer speaker."""
    info, segments = read_json(run.path("media.json")), run.segments()
    problems = []
    report: dict = {"kind": "automatic_checks", "human_reviewed": False, "segments": len(segments)}
    report["missing_translation"] = [s["id"] for s in segments if not s.get("km")]
    report["flagged_translation"] = {s["id"]: s["translation_flags"] for s in segments if s.get("translation_flags")}
    report["flagged_transcription"] = {s["id"]: s["flags"] for s in segments if s.get("flags")}
    if run.mode != "subtitle":
        report["missing_speech"] = [s["id"] for s in segments if not s.get("audio")]
        report["timing_overruns"] = [s["id"] for s in segments if s.get("audio", {}).get("overrun_seconds", 0) > 0.25]
        report["delayed_lines"] = {s["id"]: s["audio"]["delay_seconds"] for s in segments
                                   if s.get("audio", {}).get("delay_seconds", 0) > 0.25}
        report["cut_off_lines"] = [s["id"] for s in segments if s.get("audio")
                                   and s["start"] + s["audio"].get("delay_seconds", 0) + s["audio"]["seconds"]
                                   > info["duration"] + 0.05]
        report["audio"] = media.audio_stats(run.path("movie_khmer_audio.wav"))
        if report["audio"]["clipped_ratio"] > 0.001:
            problems.append("output audio is clipping")
    if report.get("cut_off_lines"):
        problems.append("speech is cut off at the end of the recording")
    if report.get("missing_speech"):
        problems.append("some lines have no speech")
    movie = next(iter(run.directory.glob("movie_khmer.m??")), None)
    if movie:
        result = media.probe(movie)
        if abs(result["duration"] - info["duration"]) > 1.0:
            problems.append("rendered duration differs from the source")
        problems += media.check_integrity(movie)
    if report["missing_translation"]:
        problems.append("some lines have no translation")
    report["problems"] = problems
    write_json(run.path("quality_report.json"), report)
    return {"problems": problems}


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
        if name in ("translate", "synthesize") and fingerprints.get(name) not in (None, digest):
            segments = run.segments()
            for segment in segments:
                if name == "translate" and not segment.get("km_manual"):
                    segment.pop("km", None)
                segment.pop("audio", None)
            run.save_segments(segments)
        context.check()
        context.progress(position / len(order), name, f"Running {name}")
        started = time.perf_counter()
        summary = FUNCTIONS[name](run)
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
