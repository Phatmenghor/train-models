"""Single-component test jobs: the lab benches for each of the five models."""
from __future__ import annotations

import time

from shadow import config, jobs, media
from shadow.components import create
from shadow.components.base import rss_mb
from shadow.evaluation import translation_checks as checks
from shadow.text import chinese


def _input(params: dict):
    return config.safe_path(params["input"], roots=(config.INPUTS, config.DATA))


def _wav(context: jobs.JobContext, params: dict, rate: int, channels: int):
    source = _input(params)
    stream = media.choose_tracks(media.probe(source))["dialogue"]
    return media.extract_audio(source, context.directory / f"input_{rate}.wav", stream, rate, channels)


@jobs.handler("translate_text")
def translate_text(context: jobs.JobContext, params: dict) -> dict:
    """Run the same lines through one or more models for side-by-side comparison."""
    lines = [chinese.normalize(line) for line in params["text"].splitlines() if line.strip()]
    if not lines:
        raise ValueError("Enter at least one line of Chinese text")
    model_ids = params.get("models")
    if not model_ids:
        raise ValueError("Choose at least one translation model to compare")
    results = []
    for index, model_id in enumerate(model_ids):
        context.check()
        context.progress(index / len(model_ids), "translate", model_id)
        with create(model_id, threads=config.get_profile(params.get("profile")).threads) as translator:
            started = time.perf_counter()
            outputs = translator.translate(lines, glossary=params.get("glossary"),
                                           num_beams=int(params.get("num_beams", 4)),
                                           context=params.get("context"))
            seconds = time.perf_counter() - started
            results.append({"model_id": model_id, "load_seconds": translator.load_seconds,
                            "seconds": round(seconds, 3), "rss_mb": rss_mb(),
                            "lines": [{"zh": zh, "km": km, "flags": checks.check(zh, km)}
                                      for zh, km in zip(lines, outputs)]})
    return {"results": results}


@jobs.handler("voice_preview")
def voice_preview(context: jobs.JobContext, params: dict) -> dict:
    model_id = params.get("model_id") or config.VOICE_MODEL
    raw, final = context.directory / "raw.wav", context.directory / "preview.wav"
    with create(model_id) as voice:
        voice.synthesize(params["text"], raw, pronunciations=params.get("pronunciations"))
        profile = {"voice": params.get("voice", "neutral")}
        media.shape_speech(raw, final, speed=float(params.get("speed", 1.0)),
                           semitones=voice.pitch_of(profile) + float(params.get("semitones", 0)),
                           gain_db=float(params.get("gain_db", 0)))
    return {"file": final.relative_to(config.DATA).as_posix(), "audio": media.audio_stats(final)}


@jobs.handler("transcribe_audio")
def transcribe_audio(context: jobs.JobContext, params: dict) -> dict:
    profile = config.get_profile(params.get("profile"))
    wav = _wav(context, params, 16_000, 1)
    with create(params.get("model_id") or profile.asr_model, threads=profile.threads,
                compute_type=profile.compute_type) as asr:
        segments = asr.transcribe(wav, beam_size=int(params.get("beam_size", profile.beam_size)),
                                  progress=lambda f: context.progress(f, "transcribe"))
    return {"segments": segments}


@jobs.handler("diarize_audio")
def diarize_audio(context: jobs.JobContext, params: dict) -> dict:
    wav = _wav(context, params, 16_000, 1)
    with create("spk-diarization") as diarizer:
        turns = diarizer.diarize(wav, params.get("num_speakers"))
    return {"turns": turns, "speakers": len({t["speaker"] for t in turns})}


@jobs.handler("separate_audio")
def separate_audio(context: jobs.JobContext, params: dict) -> dict:
    wav = _wav(context, params, media.MIX_RATE, 2)
    background, dialogue = context.directory / "background.wav", context.directory / "dialogue.wav"
    with create(params.get("model_id", "sep-spleeter")) as separator:
        separator.separate(wav, background, dialogue, check=context.check)
    return {"files": [p.relative_to(config.DATA).as_posix() for p in (background, dialogue)],
            "background": media.audio_stats(background), "dialogue": media.audio_stats(dialogue)}
