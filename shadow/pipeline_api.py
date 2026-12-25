"""Review and correction routes for test runs: transcript, translation, speakers and voices."""
from __future__ import annotations

from fastapi import APIRouter
from pydantic import BaseModel

from shadow import config, jobs
from shadow.components.voice import VOICE_PROFILES
from shadow.pipeline import invalidate, read_json, write_json
from shadow.text import khmer

router = APIRouter(prefix="/movie")


def _folder(job_id: str):
    job = jobs.get(job_id)
    if job["type"] != "movie":
        raise ValueError(f"Job {job_id} is not a movie test run")
    if job["status"] in (jobs.QUEUED, jobs.RESUMING, jobs.PREPARING, jobs.RUNNING, jobs.PAUSING, jobs.CANCELLING):
        raise RuntimeError("Wait for the job to stop before editing it")
    return config.JOBS / job["id"]


@router.get("/{job_id}")
def details(job_id: str):
    jobs.get(job_id)
    folder = config.JOBS / job_id
    return {"segments": read_json(folder / "segments.json", []), "speakers": read_json(folder / "speakers.json", {}),
            "quality": read_json(folder / "quality_report.json"),
            "processing": read_json(folder / "processing_report.json")}


class SegmentEdit(BaseModel):
    zh: str | None = None
    km: str | None = None
    speaker: str | None = None


@router.patch("/{job_id}/segments/{segment_id}")
def edit_segment(job_id: str, segment_id: int, edit: SegmentEdit):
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
        segment["translation_flags"] = []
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
    name: str | None = None
    voice: str | None = None
    speed: float | None = None
    gain_db: float | None = None
    merge_into: str | None = None


@router.patch("/{job_id}/speakers/{speaker_id}")
def edit_speaker(job_id: str, speaker_id: str, edit: SpeakerEdit):
    """Rename, re-voice or merge a detected speaker. Splitting is done per segment."""
    folder = _folder(job_id)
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
        profiles[speaker_id].update(edit.model_dump(exclude_none=True, exclude={"merge_into"}))
        for segment in segments:
            if segment.get("speaker") == speaker_id:
                segment.pop("audio", None)
    write_json(folder / "segments.json", segments)
    write_json(folder / "speakers.json", profiles)
    invalidate(folder, "synthesize")
    return profiles
