"""Review and correction routes for test runs: transcript, translation, speakers and voices."""
from __future__ import annotations

from functools import wraps
from typing import Literal

from fastapi import APIRouter
from pydantic import BaseModel, ConfigDict, Field

from shadow import config, db, jobs, voice_cast, web_bridge
from shadow.components.voice import VOICE_PROFILES
from shadow.evaluation import translation_checks
from shadow.pipeline import invalidate, read_json, write_json
from shadow.text import khmer

router = APIRouter(prefix="/movie")


def _exclusive_edit(function):
    """Serialize read-modify-write with other edits and queue transitions."""
    @wraps(function)
    def locked(*args, **kwargs):
        with db.session() as connection:
            connection.execute("BEGIN IMMEDIATE")
            return function(*args, **kwargs)
    return locked


def _folder(job_id: str):
    job = jobs.get(job_id)
    if job["type"] != "movie":
        raise ValueError(f"Job {job_id} is not a movie test run")
    if job["status"] in (jobs.QUEUED, jobs.RESUMING, jobs.PREPARING, jobs.RUNNING, jobs.PAUSING, jobs.CANCELLING):
        raise RuntimeError("Wait for the job to stop before editing it")
    return config.JOBS / job["id"]


@router.get("/{job_id}")
def details(job_id: str):
    if jobs.get(job_id)["type"] != "movie":
        raise ValueError(f"Job {job_id} is not a movie test run")
    folder = config.JOBS / job_id
    state = read_json(folder / "state.json")
    stale = state is not None and "validate" not in state.get("done", {})
    return {"segments": read_json(folder / "segments.json", []), "speakers": read_json(folder / "speakers.json", {}),
            "quality": None if stale else read_json(folder / "quality_report.json"),
            "processing": None if stale else read_json(folder / "processing_report.json")}


class SegmentEdit(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    zh: str | None = Field(None, min_length=1)
    km: str | None = Field(None, min_length=1)
    speaker: str | None = Field(None, min_length=1, max_length=100, pattern=r"^[^/\\]+$")
    emotion: str | None = Field(None, max_length=100)
    fx: Literal["", "phone", "pa_reverb", "indoor_warm"] | None = None  # this line's sound; "" is automatic
    editor: str | None = Field(None, min_length=1, max_length=100)  # who wrote a Khmer edit, if not a person


@router.patch("/{job_id}/segments/{segment_id}")
@_exclusive_edit
def edit_segment(job_id: str, segment_id: int, edit: SegmentEdit):
    if not edit.model_dump(exclude_none=True):
        raise ValueError("Provide Chinese, Khmer, a speaker ID or an emotion")
    folder = _folder(job_id)
    segments = read_json(folder / "segments.json", [])
    segment = next((s for s in segments if s["id"] == segment_id), None)
    if segment is None:
        raise KeyError(f"No segment {segment_id}")
    if edit.zh is not None:
        segment["zh"], segment["zh_manual"] = edit.zh.strip(), True
        if edit.km is None:
            segment.pop("km", None)
            segment.pop("km_manual", None)
    if edit.km is not None:
        segment["km"], segment["km_manual"] = khmer.normalize(edit.km), True
        segment["translation_flags"] = translation_checks.check(
            segment["zh"], segment["km"], segment["end"] - segment["start"])
        segment.pop("editorial_source", None)
        if edit.editor:
            segment["editorial_source"] = f"ai-edit: {edit.editor}"
    if edit.emotion is not None:
        segment["emotion"], segment["emotion_manual"] = edit.emotion, True
    if edit.fx is not None:
        segment["fx"] = edit.fx
    if edit.speaker is not None:
        segment["speaker"], segment["speaker_manual"] = edit.speaker, True
        profiles = read_json(folder / "speakers.json", {})
        profiles.setdefault(edit.speaker, {"name": edit.speaker, "voice": "neutral"})
        write_json(folder / "speakers.json", profiles)
    segment.pop("audio", None)
    write_json(folder / "segments.json", segments)
    invalidate(folder, "translate" if edit.zh is not None else "synthesize")
    return segment


class SpeakerEdit(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid", allow_inf_nan=False)
    name: str | None = Field(None, min_length=1)
    voice: str | None = None
    speed: float | None = Field(None, ge=0.5, le=1.35)
    gender: Literal["male", "female", "unspecified"] | None = None
    age: Literal["young", "adult", "older"] | None = None
    gain_db: float | None = Field(None, ge=-60, le=24)
    merge_into: str | None = Field(None, min_length=1)
    preset: str | None = None  # a voice_cast preset; "" returns to the automatic voice


@router.patch("/{job_id}/speakers/{speaker_id}")
@_exclusive_edit
def edit_speaker(job_id: str, speaker_id: str, edit: SpeakerEdit):
    """Rename, re-voice or merge a detected speaker. Splitting is done per segment."""
    folder = _folder(job_id)
    fields = edit.model_dump(exclude_none=True)
    if not fields or (edit.merge_into and len(fields) > 1):
        raise ValueError("Provide profile changes or a single merge target")
    profiles = read_json(folder / "speakers.json", {})
    if speaker_id not in profiles:
        raise KeyError(f"No speaker {speaker_id}")
    segments = read_json(folder / "segments.json", [])
    if edit.merge_into:
        if edit.merge_into == speaker_id or edit.merge_into not in profiles:
            raise ValueError("merge_into must name a different existing speaker")
        for segment in segments:
            if segment.get("speaker") == speaker_id:
                segment["speaker"], segment["speaker_manual"] = edit.merge_into, True
                segment.pop("audio", None)
        del profiles[speaker_id]
    else:
        if edit.voice is not None and edit.voice not in VOICE_PROFILES:
            raise ValueError(f"Unknown voice {edit.voice!r}. Choose one of {sorted(VOICE_PROFILES)}")
        if edit.preset and edit.preset not in voice_cast.PRESETS:
            raise ValueError(f"Unknown preset {edit.preset!r}. Choose one of {sorted(voice_cast.PRESETS)}")
        profiles[speaker_id].update(edit.model_dump(exclude_none=True, exclude={"merge_into", "preset"}))
        if edit.preset is not None:
            profiles[speaker_id].pop("preset", None)
            if edit.preset:
                profiles[speaker_id]["preset"] = edit.preset
        if edit.gender is not None:
            profiles[speaker_id]["gender_manual"] = True
        if edit.voice is not None:
            profiles[speaker_id]["voice_manual"] = True  # "neutral" chosen by hand means no automatic lowering
        for segment in segments:
            if segment.get("speaker") == speaker_id:
                segment.pop("audio", None)
    write_json(folder / "segments.json", segments)
    write_json(folder / "speakers.json", profiles)
    invalidate(folder, "synthesize")
    return profiles


@router.post("/{job_id}/web/export")
def web_export(job_id: str, body: dict | None = None):
    """Prompts to paste into the Gemini web app: text only, one per unfinished batch."""
    folder = _folder(job_id)
    return {"prompts": web_bridge.export(folder, {**jobs.get(job_id)["params"], **(body or {})}), "url": web_bridge.URL}


@router.post("/{job_id}/web/import")
@_exclusive_edit
def web_import(job_id: str, body: dict):
    folder = _folder(job_id)
    params = {**jobs.get(job_id)["params"], **{k: v for k, v in body.items() if k == "translate_batch"}}
    return web_bridge.import_reply(folder, params, str(body.get("reply") or ""))
