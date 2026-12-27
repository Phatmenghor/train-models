"""Workflow Readiness Manager & Hardware GPU Reconciliation for Shadow AI Studio.

Pure Python standard library only (zero ``shadow/`` imports, zero Qt dependency)
so it stays decoupled from the backend and can be called from both headless unit
tests and the PySide6 desktop UI.
"""
from __future__ import annotations

import json
import re
import time
import shutil
from pathlib import Path
from typing import Any

from desktop.i18n import tr

PROJECT_ROOT = Path(__file__).resolve().parent.parent

VALID_STATUSES = frozenset({
    "completed",
    "running",
    "queued",
    "pending",
    "failed",
    "blocked",
    "requires_review",
    "optional",
    "not_started",
    "unavailable",
})

_CORE_COMPONENTS: tuple[tuple[str, str], ...] = (
    ("asr", "Shadow ASR"),
    ("speaker", "Shadow Speaker"),
    ("audio", "Shadow Audio"),
    ("translate", "Shadow Translate"),
    ("voice", "Shadow Voice"),
)

_MOVIE_TIERS: tuple[dict[str, Any], ...] = (
    {
        "id": "06_movie_30s",
        "no": "06.1",
        "title": "30s Real Movie Clip",
        "required": True,
        "min_s": 15.0,
        "max_s": 60.0,
        "tokens": ("_30s", "30s", "real30s"),
    },
    {
        "id": "06_movie_2m",
        "no": "06.2",
        "title": "2m Real Movie Clip",
        "required": True,
        "min_s": 60.01,
        "max_s": 180.0,
        "tokens": ("_120s", "120s", "2m", "2min", "real120s"),
    },
    {
        "id": "06_movie_5m",
        "no": "06.3",
        "title": "5m Real Movie Clip",
        "required": True,
        "min_s": 180.01,
        "max_s": 480.0,
        "tokens": ("_300s", "300s", "5m", "5min", "real300s"),
    },
    {
        "id": "06_movie_15m",
        "no": "06.4",
        "title": "15m Real Movie Clip",
        "required": True,
        "min_s": 480.01,
        "max_s": 1200.0,
        "tokens": ("_900s", "900s", "15m", "15min"),
    },
    {
        "id": "06_movie_full",
        "no": "06.5",
        "title": "30m / 60m / Full / Modern Movie",
        "required": False,
        "min_s": 1200.01,
        "max_s": float("inf"),
        "tokens": ("30m", "30min", "60m", "60min", "full", "modern"),
    },
)


def _to_int(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        return int(round(float(value)))
    except (TypeError, ValueError):
        return None


def _to_float(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _format_vram_gb(vram_mb: int | None) -> str:
    if not vram_mb or vram_mb <= 0:
        return ""
    gb = vram_mb / 1024.0
    nearest = round(gb)
    if abs(gb - nearest) <= 0.15:
        return f"{int(nearest)} GB"
    return f"{gb:.1f} GB"


def _short_gpu_name(name: str) -> str:
    cleaned = name.strip()
    for prefix in ("NVIDIA GeForce ", "NVIDIA Tesla ", "NVIDIA Quadro ", "NVIDIA "):
        if cleaned.startswith(prefix):
            return cleaned[len(prefix):].strip()
    return cleaned


def _format_size_mb(size_bytes: Any = None, size_mb: Any = None) -> str:
    mb = _to_float(size_mb)
    if mb is None:
        b = _to_float(size_bytes)
        if b is not None and b > 0:
            mb = b / (1024.0 ** 2)
    if mb is None or mb <= 0:
        return ""
    if mb >= 1024.0:
        return f"{mb / 1024.0:.2f} GB"
    return f"{mb:.0f} MB" if mb >= 10 else f"{mb:.1f} MB"


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    records: list[dict[str, Any]] = []
    try:
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
                if isinstance(item, dict):
                    records.append(item)
            except json.JSONDecodeError:
                continue
    except OSError:
        return []
    return records


def _extract_first_gpu(payload: Any) -> dict[str, Any] | None:
    if not isinstance(payload, dict):
        return None
    gpus = payload.get("gpus")
    if isinstance(gpus, list):
        for item in gpus:
            if isinstance(item, dict) and (item.get("name") or item.get("vram_total_mb") is not None):
                return item
    return None


def reconcile_gpu_status(
    api_hardware: dict[str, Any] | None,
    api_usage: dict[str, Any] | None,
    host_docker: dict[str, Any] | None,
) -> dict[str, Any]:
    """Reconcile host physical GPU hardware with container/worker GPU runtime.

    Never reports ``No NVIDIA GPU detected`` when ``host_docker["gpu"]`` detects
    a physical NVIDIA GPU on the host.
    """
    hw_inner = (
        api_hardware.get("hardware")
        if isinstance(api_hardware, dict) and isinstance(api_hardware.get("hardware"), dict)
        else (api_hardware if isinstance(api_hardware, dict) else {})
    )
    usage_dict = api_usage if isinstance(api_usage, dict) else {}
    docker_dict = host_docker if isinstance(host_docker, dict) else {}

    usage_gpu = _extract_first_gpu(usage_dict)
    hw_gpu = _extract_first_gpu(hw_inner)
    container_gpu = usage_gpu or hw_gpu

    host_gpu_raw = docker_dict.get("gpu") if isinstance(docker_dict.get("gpu"), dict) else {}
    host_gpu: dict[str, Any] | None = None
    if host_gpu_raw:
        if host_gpu_raw.get("available") or host_gpu_raw.get("name"):
            host_gpu = host_gpu_raw
        else:
            nested = _extract_first_gpu(host_gpu_raw)
            if nested:
                host_gpu = nested

    cuda_flag = bool(hw_inner.get("cuda_available") or hw_inner.get("cuda")) or str(hw_inner.get("device", "")).lower() == "cuda"
    gpu_worker = any(isinstance(c, dict) and "worker-gpu" in str(c.get("name", ""))
                     and c.get("state") == "running" for c in docker_dict.get("containers", []))
    container_is_nvidia = container_gpu is not None and str(container_gpu.get("vendor", "")).lower() != "apple"
    container_is_apple = container_gpu is not None and str(container_gpu.get("vendor", "")).lower() == "apple"
    container_has_gpu = container_is_nvidia or cuda_flag or gpu_worker

    physical_gpu: str | None = None
    if host_gpu and host_gpu.get("name"):
        physical_gpu = str(host_gpu["name"]).strip()
    elif container_gpu and container_gpu.get("name"):
        physical_gpu = str(container_gpu["name"]).strip()

    def _pick(*sources: tuple[dict[str, Any] | None, tuple[str, ...]]) -> Any:
        for src, keys in sources:
            if not isinstance(src, dict):
                continue
            for key in keys:
                val = src.get(key)
                if val is not None and val != "":
                    return val
        return None

    vram_total_mb = _to_int(_pick(
        (container_gpu, ("vram_total_mb", "memory_total_mb")),
        (host_gpu, ("vram_total_mb", "memory_total_mb")),
    ))
    vram_used_mb = _to_int(_pick(
        (usage_gpu, ("vram_used_mb", "memory_used_mb")),
        (hw_gpu, ("vram_used_mb", "memory_used_mb")),
        (host_gpu, ("vram_used_mb", "memory_used_mb")),
    ))
    gpu_util = _to_float(_pick(
        (usage_gpu, ("utilization", "utilization_pct", "gpu_util")),
        (hw_gpu, ("utilization", "utilization_pct", "gpu_util")),
        (host_gpu, ("utilization_pct", "utilization", "gpu_util")),
    ))
    gpu_temp = _to_float(_pick(
        (usage_gpu, ("temp_c", "temperature_c", "temperature")),
        (hw_gpu, ("temp_c", "temperature_c", "temperature")),
        (host_gpu, ("temp_c", "temperature_c", "temperature")),
    ))
    driver_raw = _pick(
        (host_gpu, ("driver", "driver_version")),
        (container_gpu, ("driver", "driver_version")),
        (hw_inner, ("nvidia_driver", "driver")),
    )
    driver = str(driver_raw).strip() if driver_raw is not None else None

    if container_has_gpu:
        worker_device = "cuda"
        gpu_runtime_status = "active"
    elif container_is_apple:
        worker_device = "apple"
        apple_accel = bool(hw_inner.get("mps") or hw_inner.get("metal_llama"))
        gpu_runtime_status = "active" if apple_accel else "unavailable"
    elif host_gpu and host_gpu.get("vendor") == "apple":
        worker_device = "cpu"
        gpu_runtime_status = "unavailable"
    elif physical_gpu:
        worker_device = "cpu"
        gpu_runtime_status = "pending"
    else:
        worker_device = "cpu"
        gpu_runtime_status = "unavailable"

    if physical_gpu:
        short = _short_gpu_name(physical_gpu)
        vram_label = _format_vram_gb(vram_total_mb)
        headline = f"{short} ({vram_label})" if vram_label else short
    else:
        headline = "Unavailable"

    if gpu_runtime_status == "active" and worker_device == "apple":
        parts = ["Worker: Native Apple Silicon", "GPU Runtime: Metal/MPS Available"]
    elif gpu_runtime_status == "active":
        parts = ["Worker: CUDA", "GPU Runtime: Active"]
    elif gpu_runtime_status == "pending":
        parts = ["Worker: CPU", "GPU Runtime: Pending"]
    else:
        parts = ["Worker: CPU", "GPU Runtime: Unavailable"]

    if driver:
        parts.append(f"Driver {driver}")

    return {
        "physical_gpu": physical_gpu,
        "vram_total_mb": vram_total_mb,
        "vram_used_mb": vram_used_mb,
        "gpu_util": gpu_util,
        "gpu_temp": gpu_temp,
        "driver": driver,
        "worker_device": worker_device,
        "gpu_runtime_status": gpu_runtime_status,
        "headline": headline,
        "detail": " · ".join(parts),
    }


def _make_item(
    *,
    item_id: str,
    no: str,
    title: str,
    status: str,
    required: bool,
    progress: int | None,
    activity: str,
    result: str,
    duration: str = "",
    action_key: str = "setup",
) -> dict[str, Any]:
    safe_status = status if status in VALID_STATUSES else "pending"
    return {
        "id": item_id,
        "no": no,
        "title": title,
        "status": safe_status,
        "required": bool(required),
        "progress": progress,
        "activity": activity,
        "result": result,
        "duration": duration,
        "action_key": action_key,
    }


def _normalize_list(value: Any, key: str) -> list[dict[str, Any]]:
    if isinstance(value, list):
        return [item for item in value if isinstance(item, dict)]
    if isinstance(value, dict) and isinstance(value.get(key), list):
        return [item for item in value[key] if isinstance(item, dict)]
    return []


def _job_state(job: dict[str, Any]) -> str:
    return str(job.get("status") or job.get("state") or "").lower()


def _job_progress(job: dict[str, Any]) -> int | None:
    p = _to_float(job.get("progress"))
    if p is None:
        return None
    if 0.0 < p <= 1.0:
        return int(round(p * 100))
    return max(0, min(100, int(round(p))))


def _match_jobs(
    jobs: list[dict[str, Any]],
    types: tuple[str, ...],
    keyword: str | None = None,
) -> list[dict[str, Any]]:
    matched: list[dict[str, Any]] = []
    kw = keyword.lower() if keyword else None
    for job in jobs:
        jtype = str(job.get("type") or job.get("job_type") or "").lower()
        if jtype not in types:
            continue
        if kw:
            blob = json.dumps(job, ensure_ascii=False, default=str).lower()
            if kw not in blob:
                continue
        matched.append(job)
    return matched


def _active_job(jobs: list[dict[str, Any]]) -> dict[str, Any] | None:
    for wanted in ("running", "queued"):
        for job in jobs:
            if _job_state(job) == wanted:
                return job
    return None


def _rollup_group(
    *,
    group_id: str,
    no: str,
    title: str,
    action_key: str,
    steps: list[dict[str, Any]],
) -> dict[str, Any]:
    req_steps = [s for s in steps if s["required"]]
    basis = req_steps if req_steps else steps
    required_flag = bool(req_steps)

    # Progress strictly from required steps (never counts optional/blocked as completed)
    if basis:
        score = 0
        for step in basis:
            if step["status"] == "completed":
                score += 100
            elif step["status"] == "running" and isinstance(step["progress"], int):
                score += max(0, min(99, step["progress"]))
        progress: int | None = int(round(score / len(basis)))
    else:
        progress = 0

    all_statuses = {s["status"] for s in steps}
    req_statuses = {s["status"] for s in basis}

    if "running" in all_statuses:
        status = "running"
    elif "failed" in req_statuses:
        status = "failed"
    elif "queued" in all_statuses:
        status = "queued"
    elif basis and all(s["status"] == "completed" for s in basis):
        status = "completed"
    elif "blocked" in req_statuses and "pending" not in req_statuses:
        status = "blocked"
    elif "requires_review" in req_statuses and not (req_statuses & {"pending", "blocked", "failed", "not_started"}):
        status = "requires_review"
    elif "pending" in req_statuses:
        status = "pending"
    elif "blocked" in req_statuses:
        status = "blocked"
    elif "requires_review" in req_statuses:
        status = "requires_review"
    elif req_statuses == {"optional"}:
        status = "optional"
    else:
        status = "not_started"

    done_req = sum(1 for s in basis if s["status"] == "completed")
    running_step = next((s for s in steps if s["status"] == "running"), None)
    if running_step:
        activity = f"Running: {running_step['title']}"
    elif status == "completed":
        activity = "Verified"
    elif status == "blocked":
        activity = next(s["result"] for s in basis if s["status"] == "blocked")
    elif status == "requires_review":
        activity = next(s["title"] for s in basis if s["status"] == "requires_review")
    elif status == "failed":
        activity = next(s["result"] for s in basis if s["status"] == "failed")
    else:
        activity = f"{done_req}/{len(basis)} required steps completed"

    result_parts = [f"{done_req}/{len(basis)} required complete"]
    blocked_n = sum(1 for s in basis if s["status"] == "blocked")
    review_n = sum(1 for s in basis if s["status"] == "requires_review")
    pending_n = sum(1 for s in basis if s["status"] == "pending")
    if blocked_n:
        result_parts.append(f"{blocked_n} blocked")
    if review_n:
        result_parts.append(f"{review_n} needs review")
    if pending_n and status != "completed":
        result_parts.append(f"{pending_n} pending")

    durations = [s["duration"] for s in steps if s.get("duration")]
    group_duration = durations[0] if len(durations) == 1 else (f"{len(durations)} timed" if durations else "")

    group = _make_item(
        item_id=group_id,
        no=no,
        title=title,
        status=status,
        required=required_flag,
        progress=progress,
        activity=activity,
        result=" · ".join(result_parts),
        duration=group_duration,
        action_key=action_key,
    )
    group["steps"] = steps
    return group


def _classify_movie_tier(name: str, media_seconds: float | None = None) -> str | None:
    if media_seconds is not None and media_seconds > 0:
        for tier in _MOVIE_TIERS:
            if tier["min_s"] <= media_seconds <= tier["max_s"]:
                return tier["id"]
        return None
    # Match duration tokens at boundaries. "15min" contains "5min", and
    # the parent film name often precedes the extracted clip length.
    low = Path(name).stem.lower()
    for tier in _MOVIE_TIERS:
        if any(re.search(r"(?<![a-z0-9])" + re.escape(tok) + r"(?![a-z0-9])", low)
               for tok in tier["tokens"]):
            return tier["id"]
    return None


NOT_EVIDENCE_MARKER = "NOT_PIPELINE_EVIDENCE"
# Same pattern as shadow.text.chinese, repeated because this module stays free of shadow imports.
_SUBTITLE_CREDIT = re.compile(r"^字幕\s*(?:by|[::：]|志愿者|由.{0,30}(?:提供|制作|社区|字幕组|amara))", re.IGNORECASE)


def latest_output(folder: Path, filename: str) -> Path:
    """Resolve the latest numbered retry without confusing (10) with (2)."""
    original = folder / filename
    pattern = re.compile(re.escape(original.stem) + r" \((\d+)\)" + re.escape(original.suffix))
    matches = [(int(m.group(1)), candidate) for candidate in folder.glob(f"{original.stem} (*){original.suffix}")
               if (m := pattern.fullmatch(candidate.name)) and candidate.is_file()]
    return max(matches, default=(1, original))[1]


def latest_movie_output(folder: Path) -> Path | None:
    """Return the highest-attempt non-empty movie_khmer.{mp4,mkv} in folder, or None."""
    best: tuple[int, int, Path] | None = None
    pattern = re.compile(r"movie_khmer(?: \((\d+)\))?\.(mp4|mkv)$", re.IGNORECASE)
    try:
        for candidate in folder.iterdir():
            if not candidate.is_file() or candidate.stat().st_size == 0:
                continue
            match = pattern.fullmatch(candidate.name)
            if not match:
                continue
            attempt = int(match.group(1)) if match.group(1) else 1
            ext_rank = 1 if match.group(2).lower() == "mp4" else 0
            key = (attempt, ext_rank, candidate)
            if best is None or key[:2] > best[:2]:
                best = key
    except OSError:
        return None
    return best[2] if best else None


def movie_attempt_artifact(movie: Path, filename: str) -> Path:
    """Resolve the companion report/translation/subtitle matching movie's exact attempt suffix."""
    suffix = movie.stem.removeprefix("movie_khmer")
    base = Path(filename)
    return movie.parent / f"{base.stem}{suffix}{base.suffix}"


_MOVIE_WARNING_LABELS = {
    "delayed_lines": "delayed",
    "early_lines": "early",
    "timing_overruns": "overruns",
    "accelerated_lines": "accelerated",
    "flagged_translation": "translation flags",
    "flagged_transcription": "transcription flags",
    "missing_speech": "missing speech",
    "cut_off_lines": "cut off",
    "voice_mismatches": "voice mismatches",
    "missing_translation": "missing translations",
}


def _movie_artifact_record(video: Path) -> dict[str, Any]:
    report = _read_json(movie_attempt_artifact(video, "processing_report.json")) or {}
    media_s = _to_float(report.get("media_seconds"))
    proc_s = _to_float(report.get("processing_seconds"))
    rtf = _to_float(report.get("real_time_factor"))
    if rtf is None and media_s and proc_s and media_s > 0:
        rtf = proc_s / media_s

    # Older retries sometimes only published the quality report. Use the original
    # duration for tier classification, but never borrow its processing or quality evidence.
    legacy_media_s = None
    if not report and video.stem != "movie_khmer":
        original = _read_json(video.parent / "processing_report.json") or {}
        legacy_media_s = _to_float(original.get("media_seconds"))

    quality = _read_json(movie_attempt_artifact(video, "quality_report.json")) or {}
    stages = report.get("stages")
    validation = stages.get("validate") if isinstance(stages, dict) else None
    validation = validation if isinstance(validation, dict) else {}
    review_counts = [source["review_counts"] for source in (quality, validation)
                     if isinstance(source.get("review_counts"), dict)]
    warnings = []
    if not quality or quality.get("ok") is False:
        warnings.append("Missing or failed quality report")
    for source in (quality, validation):
        declared = source.get("warnings") or []
        warnings.extend(map(str, declared) if isinstance(declared, list) else [str(declared)])

    # Renders made before credit lines were dropped can pass every check yet dub an invented subtitle credit.
    try:
        lines = json.loads(movie_attempt_artifact(video, "translation.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        lines = None
    credits = [line.get("id") for line in lines if isinstance(line, dict)
               and _SUBTITLE_CREDIT.match(str(line.get("zh") or "").strip())] if isinstance(lines, list) else []
    if credits:
        warnings.append(f"invented subtitle credit dubbed ({', '.join(f'#{i}' for i in credits[:5])})")

    warning_counts = {}
    for field, label in _MOVIE_WARNING_LABELS.items():
        rows = quality.get(field)
        ids = list(rows) if isinstance(rows, (list, dict)) else []
        count = len(ids) if isinstance(rows, (list, dict)) else max(0, _to_int(rows) or 0)
        for counts in review_counts:
            count = max(count, _to_int(counts.get(field)) or 0)
        warning_counts[field] = count
        if count or rows:
            detail = ", ".join(f"#{key}" for key in ids[:5])
            warning = f"{count} {label}" if count else label
            warnings.append(f"{warning} ({detail})" if detail else warning)

    return {
        "dir": video.parent.name,
        "media_seconds": media_s if report else legacy_media_s,
        "processing_seconds": proc_s,
        "rtf": rtf,
        "modified": video.stat().st_mtime_ns,
        "problems": quality.get("problems") or validation.get("problems") or [],
        "warnings": warnings,
        "warning_counts": warning_counts,
        "has_quality": bool(quality),
        "ai_edited": len(quality.get("ai_edited_lines") or []),
        "legacy_report": bool(report or legacy_media_s),
        "processing_completed": bool(video.suffix.lower() == ".mp4" and media_s and 0 < media_s < float("inf")),
    }


def _scan_movie_artifacts(
    data: Path,
) -> tuple[dict[str, dict[str, Any]], dict[str, Path], dict[str, dict[str, Any]]]:
    """Read legacy movie evidence and the latest render per tier for readiness."""
    completed: dict[str, dict[str, Any]] = {}
    rendered: dict[str, dict[str, Any]] = {}
    outputs_dir = data / "outputs"
    if outputs_dir.is_dir():
        for child in sorted(outputs_dir.iterdir()):
            if not child.is_dir() or child.name in ("packages", "verification", "component_tests"):
                continue
            # A folder marked as hand-edited is for review, not evidence of what the pipeline produces.
            if (child / NOT_EVIDENCE_MARKER).exists():
                continue
            if any(token in child.name.lower() for token in ("synthetic", "zh-four-speakers")):
                continue
            video = latest_output(child, "movie_khmer.mp4")
            if not video.is_file():
                video = latest_output(child, "movie_khmer.mkv")
            latest_render = latest_movie_output(child)
            records = {}
            for candidate, target in ((video, completed), (latest_render, rendered)):
                if candidate is None or not candidate.is_file() or candidate.stat().st_size == 0:
                    continue
                if candidate not in records:
                    records[candidate] = _movie_artifact_record(candidate)
                record = records[candidate]
                if target is completed and not record["legacy_report"]:
                    continue
                tier_id = _classify_movie_tier(child.name, record["media_seconds"])
                if tier_id and (tier_id not in target or record["modified"] > target[tier_id]["modified"]):
                    target[tier_id] = record

    clips: dict[str, Path] = {}
    clips_dir = data / "inputs" / "test_media" / "clips"
    if clips_dir.is_dir():
        for f in sorted(clips_dir.iterdir()):
            if not f.is_file() or f.name.startswith(".") or ".tmp." in f.name.lower():
                continue
            if f.suffix.lower() not in (".mp4", ".mkv", ".mov", ".avi", ".webm"):
                continue
            tier_id = _classify_movie_tier(f.name)
            if tier_id and tier_id not in clips:
                clips[tier_id] = f

    originals_dir = data / "inputs" / "test_media" / "originals"
    if originals_dir.is_dir():
        for f in sorted(originals_dir.iterdir()):
            if not f.is_file() or f.name.startswith(".") or ".tmp." in f.name.lower():
                continue
            if f.suffix.lower() not in (".mp4", ".mkv", ".mov", ".avi", ".webm"):
                continue
            tier_id = _classify_movie_tier(f.name)
            if tier_id and tier_id not in clips:
                clips[tier_id] = f

    return completed, clips, rendered


_MOVIE_WARNING_TOTALS = {
    "total_delayed": "delayed_lines",
    "total_early": "early_lines",
    "total_overruns": "timing_overruns",
    "total_accelerated": "accelerated_lines",
    "total_flagged_translation": "flagged_translation",
    "total_flagged_transcription": "flagged_transcription",
}


def _summarize_movies(rendered: dict[str, dict[str, Any]], human_approved: bool) -> dict[str, Any]:
    required_ids = [tier["id"] for tier in _MOVIE_TIERS if tier["required"]]
    movies = [rendered[tier_id] for tier_id in required_ids if tier_id in rendered]
    needs_review = sum(bool(movie["warnings"] or movie["problems"]) for movie in movies)
    return {
        "processing_completed": sum(movie["processing_completed"] for movie in movies),
        "processing_total": len(required_ids),
        "quality_clean": len(movies) - needs_review,
        "quality_requires_review": needs_review,
        "quality_pending": len(required_ids) - len(movies),
        **{total: sum(movie["warning_counts"][field] for movie in movies)
           for total, field in _MOVIE_WARNING_TOTALS.items()},
        "human_approval": "approved" if human_approved else "pending",
    }


def build_workflow_snapshot(
    health: dict[str, Any] | None = None,
    hardware: dict[str, Any] | None = None,
    usage: dict[str, Any] | None = None,
    models: list[dict[str, Any]] | dict[str, Any] | None = None,
    datasets: list[dict[str, Any]] | dict[str, Any] | None = None,
    jobs: list[dict[str, Any]] | dict[str, Any] | None = None,
    docker_info: dict[str, Any] | None = None,
    project_root: str | Path | None = None,
    data_root: str | Path | None = None,
    use_historical_tests: bool = True,
) -> dict[str, Any]:
    """Build real, honest readiness state across all 10 Shadow AI Studio workflow groups."""
    root = Path(project_root).resolve() if project_root is not None else PROJECT_ROOT
    data = Path(data_root) if data_root is not None else root / "data"
    health_dict = health if isinstance(health, dict) else {}
    hw_outer = hardware if isinstance(hardware, dict) else {}
    hw_inner = hw_outer.get("hardware") if isinstance(hw_outer.get("hardware"), dict) else hw_outer
    usage_dict = usage if isinstance(usage, dict) else {}
    docker_dict = docker_info if isinstance(docker_info, dict) else {}
    model_list = _normalize_list(models, "models")
    dataset_list = _normalize_list(datasets, "datasets")
    job_list = _normalize_list(jobs, "jobs")

    gpu = reconcile_gpu_status(hw_outer, usage_dict, docker_dict)
    summary_json = _read_json(root / "reports" / "final" / "summary.json") or {}

    # ------------------------------------------------------------------
    # 01. Environment Setup
    # ------------------------------------------------------------------
    env_steps: list[dict[str, Any]] = []

    cpu_cores = _to_int(hw_inner.get("cpu_cores") or hw_inner.get("cpu_count") or hw_inner.get("cpus"))
    ram_total = _to_float(hw_inner.get("ram_total_gb"))
    os_name = hw_inner.get("os") or hw_inner.get("platform")
    if cpu_cores or ram_total or os_name:
        parts = [str(os_name)] if os_name else []
        if cpu_cores:
            parts.append(f"{cpu_cores} cores")
        if ram_total:
            parts.append(f"{ram_total:.1f} GB RAM")
        env_steps.append(_make_item(
            item_id="01_os_cpu_ram",
            no="01.1",
            title="OS / CPU / RAM",
            status="completed",
            required=True,
            progress=100,
            activity="Detected",
            result=" · ".join(parts),
            action_key="setup",
        ))
    else:
        env_steps.append(_make_item(
            item_id="01_os_cpu_ram",
            no="01.1",
            title="OS / CPU / RAM",
            status="pending",
            required=True,
            progress=0,
            activity="Waiting for telemetry",
            result="Hardware info not loaded yet",
            action_key="setup",
        ))

    if gpu["physical_gpu"]:
        gpu_res = gpu["headline"]
        if gpu["driver"]:
            gpu_res = f"{gpu_res} · Driver {gpu['driver']}"
        env_steps.append(_make_item(
            item_id="01_physical_gpu",
            no="01.2",
            title="Physical GPU",
            status="completed",
            required=False,
            progress=100,
            activity="Detected on host",
            result=gpu_res,
            action_key="gpu_setup",
        ))
    else:
        env_steps.append(_make_item(
            item_id="01_physical_gpu",
            no="01.2",
            title="Physical GPU",
            status="unavailable",
            required=False,
            progress=None,
            activity="Not detected",
            result="CPU-only host (no NVIDIA GPU detected)",
            action_key="gpu_setup",
        ))

    disk_free = _to_float(usage_dict.get("disk_free_gb"))
    if disk_free is None:
        disk_free = _to_float(hw_inner.get("disk_free_gb"))
    if disk_free is None and root.exists():
        try:
            disk_free = shutil.disk_usage(root).free / (1024.0 ** 3)
        except OSError:
            disk_free = None
    if disk_free is None:
        env_steps.append(_make_item(
            item_id="01_storage",
            no="01.3",
            title="Storage Space",
            status="pending",
            required=True,
            progress=0,
            activity="Checking disk",
            result="Disk free space unavailable",
            action_key="setup",
        ))
    elif disk_free < 1.0:
        env_steps.append(_make_item(
            item_id="01_storage",
            no="01.3",
            title="Storage Space",
            status="failed",
            required=True,
            progress=0,
            activity="Critically low",
            result=f"{disk_free:.2f} GB free (< 1 GB)",
            action_key="setup",
        ))
    elif disk_free < 10.0:
        env_steps.append(_make_item(
            item_id="01_storage",
            no="01.3",
            title="Storage Space",
            status="requires_review",
            required=True,
            progress=50,
            activity="Low disk space",
            result=f"{disk_free:.1f} GB free (10+ GB recommended)",
            action_key="setup",
        ))
    else:
        env_steps.append(_make_item(
            item_id="01_storage",
            no="01.3",
            title="Storage Space",
            status="completed",
            required=True,
            progress=100,
            activity="Healthy",
            result=f"{disk_free:.1f} GB free",
            action_key="setup",
        ))

    if docker_dict:
        if docker_dict.get("running"):
            containers = docker_dict.get("containers") or []
            running_c = sum(1 for c in containers if isinstance(c, dict) and str(c.get("state", "")).lower() == "running")
            ver = docker_dict.get("docker_version") or "Docker Engine"
            env_steps.append(_make_item(
                item_id="01_docker",
                no="01.4",
                title="Docker Engine",
                status="completed",
                required=True,
                progress=100,
                activity="Running",
                result=f"{ver} · {running_c} running container(s)",
                action_key="setup",
            ))
        elif docker_dict.get("installed"):
            env_steps.append(_make_item(
                item_id="01_docker",
                no="01.4",
                title="Docker Engine",
                status="failed",
                required=True,
                progress=0,
                activity="Daemon stopped",
                result=str(docker_dict.get("error") or "Docker daemon is not running"),
                action_key="setup",
            ))
        else:
            env_steps.append(_make_item(
                item_id="01_docker",
                no="01.4",
                title="Docker Engine",
                status="failed",
                required=True,
                progress=0,
                activity="Not installed",
                result=str(docker_dict.get("error") or "Docker CLI not found"),
                action_key="setup",
            ))
    elif health_dict.get("status") == "ok":
        env_steps.append(_make_item(
            item_id="01_docker",
            no="01.4",
            title="Docker Engine",
            status="completed",
            required=True,
            progress=100,
            activity="Service reachable",
            result="Backend API responding",
            action_key="setup",
        ))
    else:
        env_steps.append(_make_item(
            item_id="01_docker",
            no="01.4",
            title="Docker Engine",
            status="pending",
            required=True,
            progress=0,
            activity="Not checked",
            result="Docker status not inspected yet",
            action_key="setup",
        ))

    api_ok = health_dict.get("status") == "ok"
    if api_ok:
        mode = "Offline inference" if health_dict.get("offline_inference", health_dict.get("offline")) else "Offline inference not enforced"
        mode += " · downloads disabled" if health_dict.get("offline") else " · downloads allowed"
        env_steps.append(_make_item(
            item_id="01_api_health",
            no="01.5",
            title="API Health",
            status="completed",
            required=True,
            progress=100,
            activity="Healthy",
            result=f"API OK · {mode}",
            action_key="setup",
        ))
    else:
        env_steps.append(_make_item(
            item_id="01_api_health",
            no="01.5",
            title="API Health",
            status="failed" if health_dict else "pending",
            required=True,
            progress=0,
            activity="Unreachable",
            result="API /health not responding",
            action_key="setup",
        ))

    worker_alive = bool(health_dict.get("worker_alive"))
    if worker_alive:
        env_steps.append(_make_item(
            item_id="01_worker_heartbeat",
            no="01.6",
            title="Worker Heartbeat",
            status="completed",
            required=True,
            progress=100,
            activity="Active",
            result=f"Worker alive ({gpu['worker_device'].upper()})",
            action_key="setup",
        ))
    else:
        env_steps.append(_make_item(
            item_id="01_worker_heartbeat",
            no="01.6",
            title="Worker Heartbeat",
            status="failed" if api_ok else "pending",
            required=True,
            progress=0,
            activity="Inactive",
            result="Worker heartbeat not detected",
            action_key="setup",
        ))

    if gpu["gpu_runtime_status"] == "active":
        env_steps.append(_make_item(
            item_id="01_gpu_runtime",
            no="01.7",
            title="GPU Runtime",
            status="completed",
            required=False,
            progress=100,
            activity="Apple Metal/MPS active" if gpu["worker_device"] == "apple" else "CUDA active",
            result=gpu["detail"],
            action_key="gpu_setup",
        ))
    elif gpu["gpu_runtime_status"] == "pending":
        env_steps.append(_make_item(
            item_id="01_gpu_runtime",
            no="01.7",
            title="GPU Runtime",
            status="pending",
            required=False,
            progress=0,
            activity="Pending CUDA worker",
            result=gpu["detail"],
            action_key="gpu_setup",
        ))
    else:
        env_steps.append(_make_item(
            item_id="01_gpu_runtime",
            no="01.7",
            title="GPU Runtime",
            status="optional",
            required=False,
            progress=None,
            activity="CPU mode",
            result=gpu["detail"],
            action_key="gpu_setup",
        ))

    group_01 = _rollup_group(
        group_id="01_environment",
        no="01",
        title="Environment Setup",
        action_key="setup",
        steps=env_steps,
    )

    # ------------------------------------------------------------------
    # 02. Model Management
    # ------------------------------------------------------------------
    model_steps: list[dict[str, Any]] = []
    dl_jobs = _match_jobs(job_list, ("model_download",))
    for idx, (comp, label) in enumerate(_CORE_COMPONENTS, start=1):
        comp_models = [m for m in model_list if str(m.get("component", "")).lower() == comp]
        installed = [
            m for m in comp_models
            if m.get("installed") or str(m.get("status", "")).lower() in ("installed", "ready", "verified")
        ]
        comp_dl = _active_job([j for j in dl_jobs if comp in json.dumps(j, default=str).lower()])
        if comp_dl:
            st = _job_state(comp_dl)
            model_steps.append(_make_item(
                item_id=f"02_model_{comp}",
                no=f"02.{idx}",
                title=label,
                status=st,
                required=True,
                progress=_job_progress(comp_dl),
                activity="Downloading model",
                result=str(comp_dl.get("id") or "Download in progress"),
                action_key="open_models",
            ))
        elif installed:
            # Prefer commercial-safe production candidate
            installed.sort(
                key=lambda m: (
                    bool(m.get("commercial_use", True)),
                    "production_candidate" in (m.get("roles") or []),
                    str(m.get("id", "")),
                ),
                reverse=True,
            )
            primary = installed[0]
            mid = str(primary.get("id") or primary.get("name") or comp)
            size_str = _format_size_mb(primary.get("size_bytes"), primary.get("size_mb"))
            lic = str(primary.get("license") or "Unknown license")
            comm_val = primary.get("commercial_use")
            comm_str = "Commercial OK" if comm_val is True else ("Research only" if comm_val is False else "Check license")
            details = [mid]
            if size_str:
                details.append(size_str)
            details.append(lic)
            details.append(comm_str)
            if len(installed) > 1:
                details.append(f"+{len(installed) - 1} more")
            model_steps.append(_make_item(
                item_id=f"02_model_{comp}",
                no=f"02.{idx}",
                title=label,
                status="completed",
                required=True,
                progress=100,
                activity="Installed",
                result=" · ".join(details),
                action_key="open_models",
            ))
        else:
            model_steps.append(_make_item(
                item_id=f"02_model_{comp}",
                no=f"02.{idx}",
                title=label,
                status="pending",
                required=True,
                progress=0,
                activity="Missing model",
                result=f"No {label} model installed",
                action_key="download_models",
            ))

    group_02 = _rollup_group(
        group_id="02_models",
        no="02",
        title="Model Management",
        action_key="open_models" if all(s["status"] == "completed" for s in model_steps) else "download_models",
        steps=model_steps,
    )

    # ------------------------------------------------------------------
    # 03. Dataset Preparation
    # ------------------------------------------------------------------
    ds_steps: list[dict[str, Any]] = []
    ds_names: list[str] = [
        str(d.get("id") or d.get("name") or "")
        for d in dataset_list
        if (d.get("id") or d.get("name")) and d.get("records", 1)
    ]
    if not ds_names:
        ds_dir = data / "datasets"
        if ds_dir.is_dir():
            ds_names = sorted(p.name for p in ds_dir.iterdir() if p.is_dir() and any(p.glob("*/test.jsonl")))

    ds_active = _active_job(_match_jobs(job_list, ("dataset_download", "dataset_import", "dataset_clean", "dataset_validate")))
    if ds_active:
        ds_steps.append(_make_item(
            item_id="03_eval_datasets",
            no="03.1",
            title="Evaluation & Smoke Datasets",
            status=_job_state(ds_active),
            required=True,
            progress=_job_progress(ds_active),
            activity="Preparing dataset",
            result=str(ds_active.get("id") or "Dataset job active"),
            action_key="open_datasets",
        ))
    elif ds_names:
        preview = ", ".join(ds_names[:4]) + (f" (+{len(ds_names) - 4})" if len(ds_names) > 4 else "")
        ds_steps.append(_make_item(
            item_id="03_eval_datasets",
            no="03.1",
            title="Evaluation & Smoke Datasets",
            status="completed",
            required=True,
            progress=100,
            activity="Prepared",
            result=f"{len(ds_names)} dataset(s): {preview}",
            action_key="open_datasets",
        ))
    else:
        ds_steps.append(_make_item(
            item_id="03_eval_datasets",
            no="03.1",
            title="Evaluation & Smoke Datasets",
            status="pending",
            required=True,
            progress=0,
            activity="Not prepared",
            result="No evaluation datasets found",
            action_key="open_datasets",
        ))

    def _has_commercial_corpus(kind: str) -> dict[str, Any] | None:
        for d in dataset_list:
            if d.get("commercial_use") is not True:
                continue
            # Neither a corpus name nor a large row count grants training rights.
            if d.get("training_allowed") is not True or d.get("evaluation_only") or d.get("validated") is not True:
                continue
            task = d.get("kind") or d.get("task")
            rows = _to_int(d.get("train_rows")) or 0
            if kind == "translate" and task in ("translation", "translate") and rows > 0 and d.get("language_pair") == "zh-km":
                return d
            if kind == "voice" and task == "voice" and rows > 0 and d.get("language") == "km" and d.get("consent"):
                return d
        return None

    comm_mt = _has_commercial_corpus("translate")
    if comm_mt:
        ds_steps.append(_make_item(
            item_id="03_commercial_dialogue",
            no="03.2",
            title="Commercial Dialogue Corpus (zh→km)",
            status="completed",
            required=True,
            progress=100,
            activity="Verified",
            result=str(comm_mt.get("id") or comm_mt.get("name")),
            action_key="open_datasets",
        ))
    else:
        ds_steps.append(_make_item(
            item_id="03_commercial_dialogue",
            no="03.2",
            title="Commercial Dialogue Corpus (zh→km)",
            status="blocked",
            required=True,
            progress=0,
            activity="Blocked",
            result="Import licensed zh→km dialogue and verify training rights, language pair and train split",
            action_key="open_datasets",
        ))

    comm_voice = _has_commercial_corpus("voice")
    if comm_voice:
        ds_steps.append(_make_item(
            item_id="03_commercial_voice",
            no="03.3",
            title="Commercial Khmer Voice Corpus",
            status="completed",
            required=True,
            progress=100,
            activity="Verified",
            result=str(comm_voice.get("id") or comm_voice.get("name")),
            action_key="open_datasets",
        ))
    else:
        ds_steps.append(_make_item(
            item_id="03_commercial_voice",
            no="03.3",
            title="Commercial Khmer Voice Corpus",
            status="blocked",
            required=True,
            progress=0,
            activity="Blocked",
            result="Import Khmer recordings with speaker consent, training rights and a validated train split",
            action_key="open_datasets",
        ))

    group_03 = _rollup_group(
        group_id="03_datasets",
        no="03",
        title="Dataset Preparation",
        action_key="open_datasets",
        steps=ds_steps,
    )

    # ------------------------------------------------------------------
    # 04. Automated Testing
    # ------------------------------------------------------------------
    test_steps: list[dict[str, Any]] = []
    test_jobs = _match_jobs(job_list, ("test", "pytest", "automated_test"))
    active_test = _active_job(test_jobs)
    tests_meta = summary_json.get("tests") if use_historical_tests else {}
    tests_meta = tests_meta if isinstance(tests_meta, dict) else {}
    passed_cnt = _to_int(tests_meta.get("docker_pytest_passed"))
    failed_cnt = _to_int(tests_meta.get("docker_pytest_failed"))
    summary_date = str(summary_json.get("date") or "")

    current_tests = _read_json(data / "reports" / "pytest.json")
    if not current_tests and use_historical_tests:
        current_tests = _read_json(root / "reports" / "recovery" / "pytest.json")
    if current_tests:
        passed_cnt = _to_int(current_tests.get("passed"))
        failed_cnt = _to_int(current_tests.get("failed"))
        summary_date = current_tests.get("date")
    if active_test:
        test_steps.append(_make_item(
            item_id="04_pytest_suite",
            no="04.1",
            title="Automated Test Suite (pytest)",
            status=_job_state(active_test),
            required=True,
            progress=_job_progress(active_test),
            activity="Running tests",
            result="pytest execution in progress",
            action_key="run_tests",
        ))
    elif passed_cnt and passed_cnt > 0 and failed_cnt == 0 and (not current_tests or current_tests.get("ok") is True):
        date_suffix = f" ({summary_date})" if summary_date else ""
        test_steps.append(_make_item(
            item_id="04_pytest_suite",
            no="04.1",
            title="Automated Test Suite (pytest)",
            status="completed",
            required=True,
            progress=100,
            activity="Passed" if current_tests else "Previous report",
            result=f"{passed_cnt} passed, 0 failed{date_suffix}",
            action_key="run_tests",
        ))
    elif (failed_cnt is not None and failed_cnt > 0) or (current_tests and not current_tests.get("ok")):
        test_steps.append(_make_item(
            item_id="04_pytest_suite",
            no="04.1",
            title="Automated Test Suite (pytest)",
            status="failed",
            required=True,
            progress=0,
            activity="Failures detected",
            result=f"{passed_cnt or 0} passed, {failed_cnt} failed",
            action_key="run_tests",
        ))
    else:
        test_steps.append(_make_item(
            item_id="04_pytest_suite",
            no="04.1",
            title="Automated Test Suite (pytest)",
            status="pending",
            required=True,
            progress=0,
            activity="Not run",
            result="No verified pytest report found",
            action_key="run_tests",
        ))

    group_04 = _rollup_group(
        group_id="04_automated_tests",
        no="04",
        title="Automated Testing",
        action_key="run_tests",
        steps=test_steps,
    )

    # ------------------------------------------------------------------
    # 05. AI Model Testing
    # ------------------------------------------------------------------
    asr_evals = _read_jsonl(data / "reports" / "asr_eval.jsonl")
    comp_evals = _read_jsonl(data / "reports" / "component_eval.jsonl")
    eval_by_comp: dict[str, dict[str, Any]] = {}
    if asr_evals:
        eval_by_comp["asr"] = asr_evals[-1]
    for rec in comp_evals:
        tname = str(rec.get("test") or "").lower()
        if tname in ("speaker", "audio", "translate", "voice", "asr"):
            eval_by_comp[tname] = rec

    eval_jobs = _match_jobs(
        job_list,
        ("evaluate", "benchmark", "transcribe_audio", "diarize_audio", "separate_audio", "translate_text", "voice_preview"),
    )

    ai_test_steps: list[dict[str, Any]] = []
    for idx, (comp, label) in enumerate(_CORE_COMPONENTS, start=1):
        rec = eval_by_comp.get(comp)
        active_ev = _active_job([j for j in eval_jobs if comp in json.dumps(j, default=str).lower()])
        if active_ev:
            ai_test_steps.append(_make_item(
                item_id=f"05_eval_{comp}",
                no=f"05.{idx}",
                title=f"{label} Evaluation",
                status=_job_state(active_ev),
                required=True,
                progress=_job_progress(active_ev),
                activity="Evaluating",
                result="Evaluation job active",
                action_key="open_evaluation",
            ))
        elif rec:
            model_id = str(rec.get("model") or comp)
            dur = ""
            if comp == "asr":
                cer = _to_float(rec.get("cer_percent"))
                rtf = _to_float(rec.get("rtf"))
                secs = _to_float(rec.get("seconds"))
                dur = f"{secs:.1f}s" if secs else ""
                res = f"{model_id} · CER {cer:.2f}% · RTF {rtf:.2f}" if cer is not None and rtf is not None else model_id
            elif comp == "speaker":
                cases = rec.get("cases") if isinstance(rec.get("cases"), list) else []
                res = f"{model_id} · {len(cases)} multi-speaker case(s) verified" if cases else f"{model_id} verified"
            elif comp == "audio":
                sdr = _to_float(rec.get("dialogue_si_sdr_db"))
                rtf = _to_float(rec.get("rtf"))
                res = f"{model_id} · SI-SDR {sdr:.2f} dB · RTF {rtf:.2f}" if sdr is not None and rtf is not None else model_id
            elif comp == "translate":
                chrf = _to_float(rec.get("chrf"))
                lps = _to_float(rec.get("lines_per_second"))
                res = f"{model_id} · chrF {chrf:.2f} · {lps:.2f} lines/s" if chrf is not None and lps is not None else model_id
            else:
                rtf = _to_float(rec.get("rtf"))
                res = f"{model_id} · RTF {rtf:.3f}" if rtf is not None else model_id

            ai_test_steps.append(_make_item(
                item_id=f"05_eval_{comp}",
                no=f"05.{idx}",
                title=f"{label} Evaluation",
                status="completed",
                required=True,
                progress=100,
                activity="Verified",
                result=res,
                duration=dur,
                action_key="open_evaluation",
            ))
        else:
            ai_test_steps.append(_make_item(
                item_id=f"05_eval_{comp}",
                no=f"05.{idx}",
                title=f"{label} Evaluation",
                status="pending",
                required=True,
                progress=0,
                activity="Not evaluated",
                result=f"No verified {label} benchmark report found",
                action_key="open_evaluation",
            ))

    group_05 = _rollup_group(
        group_id="05_ai_model_testing",
        no="05",
        title="AI Model Testing",
        action_key="open_evaluation",
        steps=ai_test_steps,
    )

    # ------------------------------------------------------------------
    # 06. Real Movie Testing
    # ------------------------------------------------------------------
    movie_completed, movie_clips, movie_rendered = _scan_movie_artifacts(data)
    movie_jobs = _match_jobs(job_list, ("movie",))
    active_movie = _active_job(movie_jobs)

    movie_steps: list[dict[str, Any]] = []
    for tier in _MOVIE_TIERS:
        tid = tier["id"]
        done = movie_completed.get(tid)
        clip = movie_clips.get(tid)
        is_req = bool(tier["required"])

        tier_running = None
        if active_movie:
            source = str((active_movie.get("params") or {}).get("input", ""))
            if _classify_movie_tier(source) == tid:
                tier_running = active_movie

        if tier_running:
            movie_steps.append(_make_item(
                item_id=tid,
                no=tier["no"],
                title=tier["title"],
                status=_job_state(tier_running),
                required=is_req,
                progress=_job_progress(tier_running),
                activity="Processing movie",
                result=str(tier_running.get("id") or "Movie job active"),
                action_key="test_movie",
            ))
        elif done:
            media_s = done.get("media_seconds")
            proc_s = done.get("processing_seconds")
            rtf = done.get("rtf")
            dur = f"{proc_s:.1f}s" if proc_s is not None else ""
            parts = []
            if media_s is not None:
                parts.append(f"{media_s:.1f}s media")
            if proc_s is not None:
                parts.append(f"{proc_s:.1f}s")
            if rtf is not None:
                parts.append(f"RTF {rtf:.2f}")
            issues = done["problems"]
            if issues:
                parts.append(str(issues[0]))
            if done.get("ai_edited"):
                parts.append(tr("lines_ai_edited", count=done["ai_edited"]))
            parts.extend(done["warnings"])
            needs_review = bool(issues or done["warnings"])
            movie_steps.append(_make_item(
                item_id=tid,
                no=tier["no"],
                title=tier["title"],
                status="requires_review" if needs_review else "completed",
                required=is_req,
                progress=0 if needs_review else 100,
                activity="Check output" if needs_review else "Rendered",
                result=" · ".join(parts) if parts else str(done["dir"]),
                duration=dur,
                action_key="review_movie:" + done["dir"],
            ))
        elif clip is not None:
            movie_steps.append(_make_item(
                item_id=tid,
                no=tier["no"],
                title=tier["title"],
                status="pending",
                required=is_req,
                progress=0,
                activity="Clip extracted",
                result=f"Clip ready ({clip.name}) · not processed yet",
                action_key="test_movie",
            ))
        elif tid == "06_movie_full":
            movie_steps.append(_make_item(
                item_id=tid,
                no=tier["no"],
                title=tier["title"],
                status="blocked",
                required=False,
                progress=None,
                activity="Source unavailable",
                result="Import an authorized modern Mandarin film to test longer durations.",
                action_key="import_modern_movie",
            ))
        elif not is_req:
            movie_steps.append(_make_item(
                item_id=tid,
                no=tier["no"],
                title=tier["title"],
                status="optional",
                required=False,
                progress=None,
                activity="Optional",
                result="Clip not extracted yet",
                action_key="test_movie",
            ))
        else:
            movie_steps.append(_make_item(
                item_id=tid,
                no=tier["no"],
                title=tier["title"],
                status="pending",
                required=True,
                progress=0,
                activity="Pending",
                result="Test clip not extracted yet",
                action_key="test_movie",
            ))

    group_06 = _rollup_group(
        group_id="06_real_movie_testing",
        no="06",
        title="Real Movie Testing",
        action_key="test_movie",
        steps=movie_steps,
    )

    # ------------------------------------------------------------------
    # 07. Model Training
    # ------------------------------------------------------------------
    train_jobs = _match_jobs(job_list, ("train", "distill"))

    def _training_step(
        item_id: str,
        no: str,
        title: str,
        keywords: tuple[str, ...],
        required: bool,
        corpus_ready: bool,
        blocked_msg: str,
    ) -> dict[str, Any]:
        matching = [
            j for j in train_jobs
            if "smoke" not in json.dumps(j.get("params"), default=str).lower()
            and any(k in json.dumps(j.get("params"), default=str).lower() for k in keywords)
        ]
        active = _active_job(matching)
        if active:
            return _make_item(
                item_id=item_id,
                no=no,
                title=title,
                status=_job_state(active),
                required=required,
                progress=_job_progress(active),
                activity="Training active",
                result=str(active.get("id") or "Training job running"),
                action_key="open_training",
            )
        completed_j = next((j for j in matching if _job_state(j) == "completed"), None)
        if completed_j:
            return _make_item(
                item_id=item_id,
                no=no,
                title=title,
                status="completed",
                required=required,
                progress=100,
                activity="Completed",
                result=str(completed_j.get("id") or "Training completed"),
                action_key="open_training",
            )
        failed_j = next((j for j in matching if _job_state(j) == "failed"), None)
        if failed_j:
            return _make_item(
                item_id=item_id,
                no=no,
                title=title,
                status="failed",
                required=required,
                progress=0,
                activity="Failed",
                result=str(failed_j.get("error") or "Training job failed"),
                action_key="open_training",
            )
        if not required:
            return _make_item(
                item_id=item_id,
                no=no,
                title=title,
                status="optional",
                required=False,
                progress=None,
                activity="Optional",
                result="Use existing baselines for testing. Verify licenses before distribution.",
                action_key="open_training",
            )
        if not corpus_ready:
            return _make_item(
                item_id=item_id,
                no=no,
                title=title,
                status="blocked",
                required=True,
                progress=0,
                activity="Blocked",
                result=blocked_msg,
                action_key="open_training",
            )
        return _make_item(
            item_id=item_id,
            no=no,
            title=title,
            status="not_started",
            required=True,
            progress=0,
            activity="Awaiting user start",
            result="Ready for explicit user training launch",
            action_key="open_training",
        )

    train_steps = [
        _training_step(
            item_id="07_train_translate",
            no="07.1",
            title="Translation Model Training",
            keywords=("translate", "mt-", "nllb", "m2m", "hymt"),
            required=True,
            corpus_ready=comm_mt is not None,
            blocked_msg="Validate a licensed zh→km dialogue training split in Datasets.",
        ),
        _training_step(
            item_id="07_train_voice",
            no="07.2",
            title="Voice Model Training",
            keywords=("voice", "tts", "vits"),
            required=True,
            corpus_ready=comm_voice is not None,
            blocked_msg="Add licensed Khmer recordings and verify speaker consent in Datasets.",
        ),
        _training_step(
            item_id="07_train_optional",
            no="07.3",
            title="Optional ASR / Speaker / Audio Training",
            keywords=("asr", "whisper", "speaker", "diar", "audio", "spleeter", "demucs"),
            required=False,
            corpus_ready=False,
            blocked_msg="",
        ),
    ]

    smoke = _read_json(data / "reports" / "training_smoke.json") or _read_json(root / "reports" / "recovery" / "training.json") or {}
    smoke_ok = smoke.get("verified") is True
    train_steps.insert(0, _make_item(
        item_id="07_framework", no="07.0", title="Training framework smoke test",
        status="completed" if smoke_ok else "pending", required=True,
        progress=100 if smoke_ok else 0, activity="Smoke test only" if smoke_ok else "Verify training",
        result=str(smoke.get("detail") or "Run a local smoke test and record parameter updates and checkpoint recovery."),
        action_key="open_training",
    ))

    group_07 = _rollup_group(
        group_id="07_model_training",
        no="07",
        title="Model Training",
        action_key="open_training",
        steps=train_steps,
    )

    # ------------------------------------------------------------------
    # 08. Model Optimization
    # ------------------------------------------------------------------
    opt_steps: list[dict[str, Any]] = []
    opt_jobs = _match_jobs(job_list, ("optimize",))

    onnx_candidates = [p for p in (data / "outputs").glob("verification/*/model.onnx") if p.stat().st_size and any(t in p.parent.name for t in ("tts", "vits"))]
    vits_onnx_mb = _to_float((summary_json.get("models") or {}).get("vits_onnx_mb") if isinstance(summary_json.get("models"), dict) else None)
    if onnx_candidates:
        onnx_file = onnx_candidates[0]
        try:
            mb = onnx_file.stat().st_size / (1024.0 ** 2)
            size_txt = f"{mb:.1f} MB"
        except OSError:
            size_txt = f"{vits_onnx_mb:.1f} MB" if vits_onnx_mb else "verified"
        opt_steps.append(_make_item(
            item_id="08_vits_onnx",
            no="08.1",
            title="VITS ONNX Export (vits-onnx)",
            status="completed",
            required=True,
            progress=100,
            activity="Exported",
            result=f"{onnx_file.parent.name}/model.onnx ({size_txt})",
            action_key="open_models",
        ))
    else:
        opt_steps.append(_make_item(
            item_id="08_vits_onnx",
            no="08.1",
            title="VITS ONNX Export (vits-onnx)",
            status="pending",
            required=True,
            progress=0,
            activity="Not exported",
            result="ONNX voice model not exported yet",
            action_key="open_models",
        ))

    verified_int8 = {
        r["model"]
        for r in asr_evals + comp_evals
        if r.get("model") and re.match(r"^int8(?:_|$)", str(r.get("compute_type", "")).lower())
    }
    if verified_int8:
        res = "INT8 benchmark · " + ", ".join(sorted(verified_int8))
        opt_steps.append(_make_item(
            item_id="08_ct2_int8",
            no="08.2",
            title="CTranslate2 INT8 Quantization",
            status="completed",
            required=True,
            progress=100,
            activity="Verified",
            result=res,
            action_key="open_models",
        ))
    else:
        opt_steps.append(_make_item(
            item_id="08_ct2_int8",
            no="08.2",
            title="CTranslate2 INT8 Quantization",
            status="pending",
            required=True,
            progress=0,
            activity="Not verified",
            result="No CT2 INT8 models verified yet",
            action_key="open_models",
        ))

    gpu_opt_done = any(_job_state(j) == "completed" and "cuda" in json.dumps(j, default=str).lower() for j in opt_jobs)
    if gpu["gpu_runtime_status"] == "active" and gpu_opt_done:
        opt_steps.append(_make_item(
            item_id="08_gpu_opt",
            no="08.3",
            title="GPU Runtime Optimization",
            status="completed",
            required=False,
            progress=100,
            activity="Optimized",
            result="CUDA FP16 optimization verified",
            action_key="gpu_setup",
        ))
    elif gpu["gpu_runtime_status"] == "pending":
        opt_steps.append(_make_item(
            item_id="08_gpu_opt",
            no="08.3",
            title="GPU Runtime Optimization",
            status="pending",
            required=False,
            progress=0,
            activity="Waiting for GPU runtime",
            result=f"Pending CUDA activation for {gpu['headline']}",
            action_key="gpu_setup",
        ))
    elif gpu["gpu_runtime_status"] == "active":
        opt_steps.append(_make_item(
            item_id="08_gpu_opt",
            no="08.3",
            title="GPU Runtime Optimization",
            status="pending",
            required=False,
            progress=0,
            activity="Ready to optimize",
            result="Benchmark FP16 on a supported GPU and check output quality.",
            action_key="gpu_setup",
        ))
    else:
        opt_steps.append(_make_item(
            item_id="08_gpu_opt",
            no="08.3",
            title="GPU Runtime Optimization",
            status="optional",
            required=False,
            progress=None,
            activity="Optional",
            result="CPU-only environment",
            action_key="gpu_setup",
        ))

    for step in opt_steps:
        if step["action_key"] == "open_models":
            step["action_key"] = "open_optimization"
    group_08 = _rollup_group(
        group_id="08_model_optimization",
        no="08",
        title="Baseline Optimization",
        action_key="open_optimization",
        steps=opt_steps,
    )

    # ------------------------------------------------------------------
    # 09. Quality Evaluation
    # ------------------------------------------------------------------
    qual_steps: list[dict[str, Any]] = []
    quality_reports = (
        [r for r in movie_completed.values() if r["has_quality"]]
        if (data / "outputs").is_dir()
        else []
    )
    all_quality_files = (
        [
            p
            for p in (data / "outputs").glob("*/quality_report*.json")
            if isinstance((doc := _read_json(p)), dict) and doc.get("kind") == "automatic_checks"
        ]
        if (data / "outputs").is_dir()
        else []
    )
    if quality_reports or all_quality_files or eval_by_comp:
        q_count = max(len(quality_reports), len({p.parent for p in all_quality_files}))
        qual_steps.append(_make_item(
            item_id="09_auto_quality",
            no="09.1",
            title="Automatic Quality Checks",
            status="completed",
            required=True,
            progress=100,
            activity="Verified",
            result=f"{q_count} movie quality report(s) · {len(eval_by_comp)}/5 component evals",
            action_key="open_evaluation",
        ))
    else:
        qual_steps.append(_make_item(
            item_id="09_auto_quality",
            no="09.1",
            title="Automatic Quality Checks",
            status="pending",
            required=True,
            progress=0,
            activity="Pending",
            result="No automatic quality reports generated yet",
            action_key="open_evaluation",
        ))

    human_review = _read_json(data / "reports" / "human_review.json")
    human_approved = bool(human_review and human_review.get("approved") is True)
    if human_approved:
        reviewer = str(human_review.get("reviewer") or "Native Khmer reviewer")
        qual_steps.append(_make_item(
            item_id="09_human_review",
            no="09.2",
            title="Native Khmer Human Evaluation",
            status="completed",
            required=True,
            progress=100,
            activity="Approved",
            result=f"Approved by {reviewer}",
            action_key="review_results",
        ))
    else:
        qual_steps.append(_make_item(
            item_id="09_human_review",
            no="09.2",
            title="Native Khmer Human Evaluation",
            status="requires_review",
            required=True,
            progress=0,
            activity="Requires human review",
            result="Ask a native Khmer reviewer to check meaning, voice and timing.",
            action_key="review_results",
        ))

    group_09 = _rollup_group(
        group_id="09_quality_evaluation",
        no="09",
        title="Quality Evaluation",
        action_key="review_results",
        steps=qual_steps,
    )

    # ------------------------------------------------------------------
    # 10. Final Export
    # ------------------------------------------------------------------
    export_steps: list[dict[str, Any]] = []
    pkg_dir = data / "outputs" / "packages"
    zip_files = sorted(pkg_dir.glob("*.zip")) if pkg_dir.is_dir() else []
    comp_zips = [z for z in zip_files if not z.name.startswith("shadow-bundle")]
    bundle_zip = pkg_dir / "shadow-bundle-lite.zip"

    present_comp_pkgs: set[str] = set()
    for z in comp_zips:
        low = z.name.lower()
        for comp, _ in _CORE_COMPONENTS:
            if f"shadow-{comp}-" in low or f"shadow-{comp}." in low:
                present_comp_pkgs.add(comp)

    export_jobs = _match_jobs(job_list, ("export_package",))
    active_export = _active_job(export_jobs)

    if active_export:
        export_steps.append(_make_item(
            item_id="10_component_packages",
            no="10.1",
            title="Component Export Packages",
            status=_job_state(active_export),
            required=True,
            progress=_job_progress(active_export),
            activity="Exporting",
            result="Package export in progress",
            action_key="open_export",
        ))
    elif len(present_comp_pkgs) >= 5:
        total_bytes = sum(z.stat().st_size for z in comp_zips if z.is_file())
        export_steps.append(_make_item(
            item_id="10_component_packages",
            no="10.1",
            title="Component Export Packages",
            status="completed",
            required=True,
            progress=100,
            activity="Exported",
            result=f"5/5 component packages ({_format_size_mb(size_bytes=total_bytes)})",
            action_key="open_export",
        ))
    elif present_comp_pkgs:
        export_steps.append(_make_item(
            item_id="10_component_packages",
            no="10.1",
            title="Component Export Packages",
            status="pending",
            required=True,
            progress=int(round(len(present_comp_pkgs) / 5 * 100)),
            activity="Partial export",
            result=f"{len(present_comp_pkgs)}/5 component packages exported",
            action_key="open_export",
        ))
    else:
        export_steps.append(_make_item(
            item_id="10_component_packages",
            no="10.1",
            title="Component Export Packages",
            status="pending",
            required=True,
            progress=0,
            activity="Not exported",
            result="No component packages found in data/outputs/packages",
            action_key="open_export",
        ))

    if bundle_zip.is_file() and bundle_zip.stat().st_size > 0:
        b_size = _format_size_mb(size_bytes=bundle_zip.stat().st_size)
        export_steps.append(_make_item(
            item_id="10_bundle_lite",
            no="10.2",
            title="Portable Lite Bundle (shadow-bundle-lite.zip)",
            status="completed",
            required=True,
            progress=100,
            activity="Ready",
            result=f"shadow-bundle-lite.zip ({b_size})",
            action_key="open_export",
        ))
    else:
        export_steps.append(_make_item(
            item_id="10_bundle_lite",
            no="10.2",
            title="Portable Lite Bundle (shadow-bundle-lite.zip)",
            status="pending",
            required=True,
            progress=0,
            activity="Not built",
            result="shadow-bundle-lite.zip not created yet",
            action_key="open_export",
        ))

    group_10 = _rollup_group(
        group_id="10_final_export",
        no="10",
        title="Baseline Export",
        action_key="open_export",
        steps=export_steps,
    )

    groups = [
        group_01,
        group_02,
        group_03,
        group_04,
        group_05,
        group_06,
        group_07,
        group_08,
        group_09,
        group_10,
    ]

    # ------------------------------------------------------------------
    # Readiness Flags, Counts, Overall Progress, Headline & Next Action
    # ------------------------------------------------------------------
    all_steps = [s for g in groups for s in g["steps"]]
    req_steps = [s for s in all_steps if s["required"]]
    total_required = len(req_steps)
    completed_required = sum(1 for s in req_steps if s["status"] == "completed")
    overall_progress = int(round((completed_required / total_required) * 100)) if total_required else 0

    counts = {
        "total_required": total_required,
        "completed": completed_required,
        "running": sum(1 for s in all_steps if s["status"] == "running"),
        "queued": sum(1 for s in all_steps if s["status"] == "queued"),
        "pending": sum(1 for s in req_steps if s["status"] == "pending"),
        "failed": sum(1 for s in req_steps if s["status"] == "failed"),
        "blocked": sum(1 for s in req_steps if s["status"] == "blocked"),
        "optional": sum(1 for s in all_steps if (not s["required"]) or s["status"] == "optional"),
        "requires_review": sum(1 for s in req_steps if s["status"] == "requires_review"),
    }

    blocked_steps = [s for s in req_steps if s["status"] == "blocked"]
    review_steps = [s for s in req_steps if s["status"] == "requires_review"]
    pending_steps = [s for s in req_steps if s["status"] in ("pending", "not_started")]
    failed_steps = [s for s in req_steps if s["status"] == "failed"]

    blocked_items = [
        {
            "id": s["id"],
            "title": s["title"],
            "reason": s["result"] or s["activity"],
            "action_key": s["action_key"],
        }
        for s in blocked_steps
    ]

    def _summarize_titles(items: list[dict[str, Any]], limit: int = 4) -> str:
        names = [s["title"] for s in items[:limit]]
        text = ", ".join(names)
        if len(items) > limit:
            text += f" (+{len(items) - limit} more)"
        return text

    expl_parts = [
        f"{completed_required}/{total_required} required tasks verified ({overall_progress}%)."
    ]
    if failed_steps:
        expl_parts.append(f"Failed ({len(failed_steps)}): {_summarize_titles(failed_steps)}.")
    if blocked_steps:
        expl_parts.append(f"Blocked ({len(blocked_steps)}): {_summarize_titles(blocked_steps)}.")
    if review_steps:
        expl_parts.append(f"Pending review ({len(review_steps)}): {_summarize_titles(review_steps)}.")
    if pending_steps:
        expl_parts.append(f"Pending ({len(pending_steps)}): {_summarize_titles(pending_steps)}.")
    readiness_explanation = " ".join(expl_parts)

    environment_ready = group_01["status"] == "completed"
    models_ready = group_02["status"] == "completed"
    eval_datasets_ready = ds_steps[0]["status"] == "completed"
    testing_ready = environment_ready and models_ready and eval_datasets_ready
    training_ready = environment_ready and (comm_mt is not None) and (comm_voice is not None)
    export_ready = models_ready and group_10["status"] == "completed"

    readiness = {
        "datasets_ready": group_03["status"] == "completed",
        "training_framework_verified": smoke_ok,
        "training_completed": all(s["status"] == "completed" for s in train_steps if s["required"] and s["id"] != "07_framework"),
        "optimization_ready": group_08["status"] == "completed",
        "human_reviewed": qual_steps[1]["status"] == "completed",
        "environment_ready": environment_ready,
        "models_ready": models_ready,
        "testing_ready": testing_ready,
        "training_ready": training_ready,
        "export_ready": export_ready,
    }

    # Headline status
    running_step = next((s for s in all_steps if s["status"] == "running"), None)
    if running_step:
        headline_status = f"Running · {running_step['title']}"
    elif not environment_ready:
        headline_status = "Environment setup required"
    elif not models_ready:
        headline_status = "Models required · Download core models"
    elif gpu["gpu_runtime_status"] == "pending" and not counts["failed"]:
        headline_status = "Ready for CPU testing · GPU runtime pending"
    elif counts["failed"] > 0:
        headline_status = f"Attention required · {counts['failed']} failed step(s)"
    elif counts["pending"] > 0:
        headline_status = f"Ready for verification · {counts['pending']} pending step(s)"
    elif counts["requires_review"] > 0:
        headline_status = "Ask a native Khmer speaker to review the dub"
    elif counts["blocked"] > 0:
        headline_status = "Training needs licensed dialogue and voice data"
    else:
        headline_status = "All workflow stages verified"

    # Next action for Continue Workflow button
    pending_movie = next((s for s in movie_steps if s["required"] and s["status"] == "pending"), None)
    pending_eval = next((s for s in ai_test_steps if s["required"] and s["status"] == "pending"), None)

    active = _active_job(job_list)
    if active:
        next_action = {"key": "open_jobs", "label": "Monitor active job", "detail": f"Monitor {active.get('type')} · {active.get('id')}"}
    elif not environment_ready:
        next_action = {
            "key": "setup",
            "label": "Run Environment Setup",
            "detail": "Verify Docker Engine, API health, and worker heartbeat.",
        }
    elif not models_ready:
        next_action = {
            "key": "download_models",
            "label": "Download Required Models",
            "detail": "Install missing core models for ASR, Speaker, Audio, Translate, and Voice.",
        }
    elif test_steps[0]["status"] != "completed":
        next_action = {
            "key": "run_tests",
            "label": "Run Automated Tests",
            "detail": "Verify core runtime integrity with the pytest test suite.",
        }
    elif pending_movie is not None:
        next_action = {
            "key": "test_movie",
            "label": f"Test {pending_movie['title']}",
            "detail": pending_movie["result"],
        }
    elif pending_eval is not None:
        next_action = {
            "key": "open_evaluation",
            "label": f"Run {pending_eval['title']}",
            "detail": pending_eval["result"],
        }
    elif any(step["status"] == "requires_review" for step in movie_steps):
        issue = max((step for step in movie_steps if step["status"] == "requires_review"),
                    key=lambda step: movie_completed[step["id"]]["modified"])
        next_action = {"key": issue["action_key"], "label": issue["title"],
                       "detail": f"Review {issue['title']} · {issue['result']}"}
        headline_status = "Check speech and timing before approval"
    elif qual_steps[1]["status"] == "requires_review":
        next_action = {
            "key": "review_results",
            "label": "Review Dubbed Results",
            "detail": "Complete native Khmer human evaluation of generated movie outputs.",
        }
    elif not export_ready:
        next_action = {
            "key": "open_export",
            "label": "Build Export Packages",
            "detail": "Export component packages and shadow-bundle-lite.zip.",
        }
    elif not smoke_ok:
        next_action = {"key": "open_training", "label": "Check training framework", "detail": train_steps[0]["result"]}
    elif not training_ready:
        next_action = {
            "key": "open_datasets",
            "label": "Prepare Commercial Datasets",
            "detail": "Provide commercial zh→km dialogue and Khmer voice corpora to unlock training.",
        }
    else:
        next_action = {
            "key": "open_export",
            "label": "Open Export Packages",
            "detail": "Inspect baseline package contents and licensing before use.",
        }

    movie_summary = _summarize_movies(movie_rendered, human_approved)
    processing_done = movie_summary["processing_completed"]
    processing_total = movie_summary["processing_total"]
    processing_status = "completed" if processing_done == processing_total else "pending"
    movie_review_count = movie_summary["quality_requires_review"]
    warning_detail = " · ".join(
        f"{movie_summary[total]} {_MOVIE_WARNING_LABELS[field]}"
        for total, field in _MOVIE_WARNING_TOTALS.items()
    )
    component_review = [
        label for component, label in _CORE_COMPONENTS
        if (record := eval_by_comp.get(component))
        and (record.get("warnings") or record.get("problems") or record.get("ok") is False)
    ]
    if movie_review_count or component_review:
        automated_quality_status = "requires_review"
    elif movie_summary["quality_pending"]:
        automated_quality_status = "pending"
    else:
        automated_quality_status = group_05["status"]
    component_detail = f"{len(eval_by_comp)}/{len(_CORE_COMPONENTS)} component evaluation reports"
    if component_review:
        component_detail += f" · requires review: {', '.join(component_review)}"
    quality_detail = [
        f"{movie_summary['quality_clean']} clean · {movie_summary['quality_pending']} pending",
        warning_detail,
        component_detail,
    ]
    for tier in _MOVIE_TIERS:
        movie = movie_rendered.get(tier["id"])
        if tier["required"] and movie and (movie["warnings"] or movie["problems"]):
            problems = movie["problems"]
            if not isinstance(problems, list):
                problems = [problems] if problems else []
            issues = ", ".join([*map(str, problems), *movie["warnings"]])
            quality_detail.append(f"{tier['title']}: {issues}")

    runtime_steps = [s for s in env_steps if s["id"] in ("01_api_health", "01_worker_heartbeat")]
    runtime_status = "completed" if api_ok and worker_alive else ("failed" if health_dict else "pending")
    runtime_detail = " · ".join(s["result"] for s in runtime_steps)
    if worker_alive:
        runtime_detail += f" · {gpu['detail']}"

    rights_verified = comm_mt is not None and comm_voice is not None
    if not rights_verified:
        commercial_status = "blocked"
    elif export_ready:
        commercial_status = "completed"
    else:
        commercial_status = group_10["status"] if group_10["status"] != "completed" else "pending"
    training_status = (
        "blocked" if not rights_verified
        else group_07["status"] if group_07["status"] in ("completed", "failed", "running")
        else ("not_started" if smoke_ok and training_ready else "pending")
    )
    readiness_dimensions = [
        {
            "id": dimension_id, "title": title, "title_km": title_km, "status": status,
            "summary": summary, "detail": detail, "action_key": action,
        }
        for dimension_id, title, title_km, status, summary, detail, action in (
            ("engineering", "Engineering", "វិស្វកម្ម", group_04["status"],
             test_steps[0]["activity"], test_steps[0]["result"], "run_tests"),
            ("runtime", "Runtime", "ប្រព័ន្ធដំណើរការ", runtime_status,
             "API and worker active" if runtime_status == "completed" else "Check API and worker",
             runtime_detail, "setup"),
            ("processing", "Movie Processing", "ដំណើរការភាពយន្ត", processing_status,
             f"{processing_done}/{processing_total} completed",
             "Required tiers with a rendered MP4 and matching processing report", "test_movie"),
            ("automated_quality", "Automated Movie & Component Quality", "គុណភាពស្វ័យប្រវត្តិនៃភាពយន្ត និងសមាសភាគ",
             automated_quality_status, f"{movie_review_count} requires review",
             " · ".join(quality_detail), "review_results"),
            ("human_quality", "Khmer Listening Review", "ការស្តាប់ពិនិត្យដោយអ្នកនិយាយភាសាខ្មែរ",
             movie_summary["human_approval"], movie_summary["human_approval"], qual_steps[1]["result"], "review_results"),
            ("training", "Training", "ការបណ្តុះបណ្តាល", training_status,
             "Framework smoke verified" if smoke_ok else "Framework smoke pending",
             f"Full training readiness: {training_status} · {train_steps[0]['result']}", "open_training"),
            ("commercial", "Commercial Readiness", "ភាពរួចរាល់សម្រាប់ពាណិជ្ជកម្ម", commercial_status,
             "Corpus rights verified" if rights_verified else "Corpus rights evidence missing",
             f"zh→km dialogue: {ds_steps[1]['result']} · Khmer voice: {ds_steps[2]['result']} · "
             f"Baseline export: {group_10['result']}", "open_export" if rights_verified else "open_datasets"),
        )
    ]

    return {
        "groups": groups,
        "movie_summary": movie_summary,
        "readiness_dimensions": readiness_dimensions,
        "gpu": gpu,
        "overall_progress": overall_progress,
        "counts": counts,
        "readiness": readiness,
        "environment_ready": environment_ready,
        "models_ready": models_ready,
        "testing_ready": testing_ready,
        "training_ready": training_ready,
        "export_ready": export_ready,
        "headline_status": headline_status,
        "readiness_explanation": readiness_explanation,
        "blocked_items": blocked_items,
        "next_action": next_action,
    }


# Existing callers use the workflow state entry point.
build_workflow_state = build_workflow_snapshot


_NEXT_STEPS = (
    # (step id prefix, status or "", English, Khmer)
    ("06_movie_long", "", "Import an authorized modern Mandarin film with Import Modern Movie.",
     "នាំចូលភាពយន្តចិនទំនើបដែលមានការអនុញ្ញាត ដោយប្រើប៊ូតុងនាំចូលភាពយន្ត។"),
    ("06_movie", "requires_review", "Open Review, correct the listed lines, then Regenerate & render.",
     "បើកការពិនិត្យ កែឃ្លាដែលបានរាយ រួចបង្កើតសំឡេង និងវីដេអូឡើងវិញ។"),
    ("07_train_translate", "blocked",
     "Needs you: Chinese-Khmer dialogue with training rights. Import it in Datasets and record the rights review.",
     "ត្រូវការអ្នក៖ សន្ទនាចិន-ខ្មែរដែលមានសិទ្ធិបណ្តុះបណ្តាល។ នាំចូលក្នុងសំណុំទិន្នន័យ ហើយកត់ត្រាការពិនិត្យសិទ្ធិ។"),
    ("07_train_voice", "blocked",
     "Needs you: Khmer recordings with the speaker's consent and training rights. Import them in Datasets.",
     "ត្រូវការអ្នក៖ សំឡេងខ្មែរដែលអ្នកនិយាយយល់ព្រម និងមានសិទ្ធិបណ្តុះបណ្តាល។ នាំចូលក្នុងសំណុំទិន្នន័យ។"),
    ("03_", "blocked",
     "Needs you: a dataset with written training rights (and consent for voices). Import it in Datasets.",
     "ត្រូវការអ្នក៖ ទិន្នន័យដែលមានសិទ្ធិបណ្តុះបណ្តាលជាលាយលក្ខណ៍អក្សរ (និងការយល់ព្រមសម្រាប់សំឡេង)។"),
    ("07_train", "not_started", "Press Start Training when you are ready.", "ចុចចាប់ផ្តើមបណ្តុះបណ្តាល ពេលអ្នកត្រៀមរួច។"),
    ("09_", "requires_review", "Needs you: a Khmer speaker must listen to the dub and approve it.",
     "ត្រូវការអ្នក៖ អ្នកនិយាយភាសាខ្មែរត្រូវស្តាប់ និងអនុម័តសំឡេង។"),
)


def _steps(snapshot: dict[str, Any]) -> list[dict[str, Any]]:
    """Steps of a raw snapshot ("steps", "no") or of the dashboard's normalised one ("children", "number")."""
    return [s for g in snapshot.get("groups") or [] for s in g.get("steps") or g.get("children") or []]


def open_items(snapshot: dict[str, Any], khmer: bool = False) -> list[dict[str, str]]:
    """Every required task that is not completed, with why and what to do next."""
    items = []
    for step in _steps(snapshot):
        status = str(step.get("status") or "")
        if not step.get("required", True) or status in ("completed", "optional"):
            continue
        action = next((km if khmer else en for prefix, wanted, en, km in _NEXT_STEPS
                       if str(step.get("id")).startswith(prefix) and wanted in ("", status)), "")
        items.append({"id": str(step.get("id")), "no": str(step.get("no") or step.get("number") or ""),
                      "title": str(step.get("title") or ""), "status": status,
                      "reason": str(step.get("result") or step.get("activity") or ""), "next": action})
    return items


def record_status_changes(snapshot: dict[str, Any], folder: Path) -> list[str]:
    """Append task status changes to folder/status_history.log and return its latest lines."""
    history, state = folder / "status_history.log", folder / "status_state.json"
    # Keyed by id, not title, so switching language does not look like a change.
    # "pending" means telemetry has not arrived yet, so it neither replaces nor records anything.
    previous = _read_json(state) or {}
    current = {**previous, **{str(s.get("id")): str(s.get("status")) for s in _steps(snapshot)
                              if s.get("status") != "pending"}}
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    changes = [f"{stamp}  {name}: {previous.get(name, 'new')} -> {status}" for name, status in current.items()
               if previous.get(name) != status and (name in previous or status != "completed")]
    try:
        if current and current != previous:
            folder.mkdir(parents=True, exist_ok=True)
            # Baseline first: if it cannot be saved, the same change must not be appended on every refresh.
            state.write_text(json.dumps(current, ensure_ascii=False), encoding="utf-8")
            with history.open("a", encoding="utf-8") as handle:
                handle.writelines(line + "\n" for line in changes)
        return history.read_text(encoding="utf-8").splitlines()[-50:]
    except OSError:
        return changes[-50:]
