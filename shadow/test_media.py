"""Test Media Manager: manifest, deduplicated local import, integrity checks, and FFmpeg clip extraction."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from shadow import config

try:
    from shadow import media as _media
except ImportError:  # Optional numpy/soundfile deps may not be installed in minimal envs
    _media = None

MANIFEST_VERSION = 1
STANDARD_CLIP_DURATIONS: tuple[int, ...] = (30, 120, 300, 900)
CATEGORIES = ("historical_drama", "modern_movie", "dialogue", "interview", "general")

_MEDIA_SUFFIXES = (
    _media.MEDIA_SUFFIXES
    if _media is not None
    else {".mp4", ".mkv", ".mov", ".avi", ".webm", ".ts", ".m4v", ".wav", ".mp3", ".flac", ".m4a"}
)
_MP4_COPY_SUFFIXES = {".mp4", ".m4v", ".mov"}
_MP4_COPY_VIDEO_CODECS = {"h264", "hevc", "mpeg4"}
_MP4_COPY_AUDIO_CODECS = {"aac", "mp3"}


class StorageLimitError(RuntimeError):
    """Raised when an operation would exceed SHADOW_TEST_MEDIA_MAX_GB."""


def _run_cmd(args: list[str], timeout: float | None = None) -> subprocess.CompletedProcess:
    if _media is not None:
        return _media.run(args, timeout=timeout)
    result = subprocess.run(
        args,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )
    if result.returncode:
        raise RuntimeError(f"{args[0]} failed ({result.returncode}): {result.stderr.strip()[-1500:]}")
    return result


def _run_ffmpeg(*args: str) -> subprocess.CompletedProcess:
    if _media is not None:
        return _media.ffmpeg(*args)
    return _run_cmd(
        ["ffmpeg", "-nostdin", "-hide_banner", "-y", "-protocol_whitelist", "file,pipe,crypto,data", *args]
    )


def _test_media_dir() -> Path:
    return config.INPUTS / "test_media"


def _manifest_path() -> Path:
    return _test_media_dir() / "manifest.json"


def _originals_dir() -> Path:
    return _test_media_dir() / "originals"


def _clips_dir() -> Path:
    return _test_media_dir() / "clips"


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _max_bytes_limit() -> int | None:
    raw = os.environ.get("SHADOW_TEST_MEDIA_MAX_GB", "").strip()
    if not raw:
        return None
    try:
        gb = float(raw)
    except ValueError as exc:
        raise ValueError(f"Invalid SHADOW_TEST_MEDIA_MAX_GB value: {raw!r}") from exc
    if gb <= 0:
        return None
    return int(gb * (1024 ** 3))


def _sanitize_filename(name: str, fallback: str = "media") -> str:
    stem = Path(name).stem
    suffix = Path(name).suffix.lower()
    clean = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._-")
    if not clean:
        clean = fallback
    clean = clean[:80]
    return f"{clean}{suffix}"


def _make_media_id(name: str, sha256: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")[:32]
    if not slug:
        slug = "media"
    return f"{slug}_{sha256[:8]}"


def _to_manifest_path(path: Path) -> str:
    resolved = path.resolve()
    data_root = config.DATA.resolve()
    if resolved.is_relative_to(data_root):
        return resolved.relative_to(data_root).as_posix()
    return str(resolved)


def _resolve_manifest_path(stored: str) -> Path:
    candidate = Path(stored)
    if candidate.is_absolute():
        return candidate
    return (config.DATA / candidate).resolve()


def _load_manifest() -> dict[str, Any]:
    path = _manifest_path()
    if not path.exists():
        return {"version": MANIFEST_VERSION, "items": []}
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict) or not isinstance(data.get("items"), list):
        raise ValueError(f"Malformed test media manifest: {path}")
    return data


def _save_manifest(manifest: dict[str, Any]) -> Path:
    path = _manifest_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".manifest.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(manifest, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return path


def _probe_metadata(path: Path) -> dict[str, Any]:
    """Probe media using shadow.media.probe (or ffprobe fallback) and return normalized stream metadata."""
    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")
    if path.suffix.lower() not in _MEDIA_SUFFIXES:
        raise ValueError(f"Unsupported file type: {path.suffix or '(none)'}")

    if _media is not None:
        info = _media.probe(path)
        video = info["video"][0] if info["video"] else {}
        audio = info["audio"][0] if info["audio"] else {}
        duration = float(info["duration"])
        sample_rate: int | None = None
        try:
            raw = json.loads(
                _run_cmd(
                    [
                        "ffprobe",
                        "-v",
                        "error",
                        "-protocol_whitelist",
                        "file,pipe,crypto,data",
                        "-select_streams",
                        "a:0",
                        "-show_entries",
                        "stream=sample_rate",
                        "-of",
                        "json",
                        str(path),
                    ]
                ).stdout
            )
            streams = raw.get("streams", [])
            if streams and streams[0].get("sample_rate"):
                sample_rate = int(streams[0]["sample_rate"])
        except Exception:
            sample_rate = None
        return {
            "duration": round(duration, 3),
            "video_codec": video.get("codec"),
            "audio_codec": audio.get("codec"),
            "width": video.get("width"),
            "height": video.get("height"),
            "sample_rate": sample_rate,
            "channels": audio.get("channels"),
        }

    raw = json.loads(
        _run_cmd(
            [
                "ffprobe",
                "-v",
                "error",
                "-protocol_whitelist",
                "file,pipe,crypto,data",
                "-show_format",
                "-show_streams",
                "-of",
                "json",
                str(path),
            ]
        ).stdout
    )
    streams = raw.get("streams", [])
    duration = float(raw.get("format", {}).get("duration", 0) or 0)
    video_streams = [
        s for s in streams if s.get("codec_type") == "video" and not s.get("disposition", {}).get("attached_pic")
    ]
    audio_streams = [s for s in streams if s.get("codec_type") == "audio"]
    if not audio_streams:
        raise RuntimeError("The file has no audio track")
    if duration <= 0:
        raise RuntimeError("Could not read a duration; the file may be damaged")
    video = video_streams[0] if video_streams else {}
    audio = audio_streams[0]
    sr = audio.get("sample_rate")
    return {
        "duration": round(duration, 3),
        "video_codec": video.get("codec_name"),
        "audio_codec": audio.get("codec_name"),
        "width": video.get("width"),
        "height": video.get("height"),
        "sample_rate": int(sr) if sr else None,
        "channels": audio.get("channels"),
    }


def _dir_size(directory: Path) -> int:
    if not directory.exists():
        return 0
    total = 0
    for item in directory.rglob("*"):
        if item.is_file():
            try:
                total += item.stat().st_size
            except OSError:
                pass
    return total


def storage_usage() -> dict[str, Any]:
    """Return total bytes, item/clip counts, and optional SHADOW_TEST_MEDIA_MAX_GB limit check."""
    manifest = _load_manifest()
    items = manifest["items"]
    originals_bytes = _dir_size(_originals_dir())
    clips_bytes = _dir_size(_clips_dir())
    total_bytes = originals_bytes + clips_bytes
    clip_count = sum(len(item.get("clips") or {}) for item in items)
    max_bytes = _max_bytes_limit()
    within_limit = max_bytes is None or total_bytes <= max_bytes
    remaining_bytes = None if max_bytes is None else max(0, max_bytes - total_bytes)
    return {
        "total_bytes": total_bytes,
        "originals_bytes": originals_bytes,
        "clips_bytes": clips_bytes,
        "item_count": len(items),
        "clip_count": clip_count,
        "max_bytes": max_bytes,
        "within_limit": within_limit,
        "remaining_bytes": remaining_bytes,
    }


def _check_storage_limit(additional_bytes: int = 0) -> None:
    usage = storage_usage()
    max_bytes = usage["max_bytes"]
    if max_bytes is not None and usage["total_bytes"] + additional_bytes > max_bytes:
        raise StorageLimitError(
            f"Test media storage limit exceeded: current {usage['total_bytes']} bytes + "
            f"{additional_bytes} bytes > limit {max_bytes} bytes (SHADOW_TEST_MEDIA_MAX_GB)."
        )


def list_media(category: str | None = None) -> list[dict[str, Any]]:
    """Return all registered test media items, optionally filtered by category."""
    items = _load_manifest()["items"]
    if category is None:
        return [dict(item) for item in items]
    return [dict(item) for item in items if item.get("category") == category]


def get_media(media_id: str) -> dict[str, Any]:
    """Return a single registered test media item by ID."""
    for item in _load_manifest()["items"]:
        if item.get("id") == media_id:
            return dict(item)
    raise KeyError(f"Unknown test media id: {media_id!r}")


def import_local(
    source: Path | str,
    *,
    name: str | None = None,
    source_url: str = "local",
    license: str = "unknown",
    attribution: str = "",
    category: str = "general",
    language: str = "zh",
    copy_file: bool = True,
) -> dict[str, Any]:
    """Register a local media file in the Test Media Manager without modifying the source."""
    source_path = Path(source).resolve()
    if not source_path.is_file():
        raise FileNotFoundError(f"Source media file not found: {source_path}")

    digest = config.sha256_file(source_path)
    manifest = _load_manifest()
    for existing in manifest["items"]:
        if existing.get("sha256") == digest:
            return {**existing, "duplicate": True}

    size_bytes = source_path.stat().st_size
    if copy_file:
        _check_storage_limit(size_bytes)

    display_name = name or source_path.stem
    copied_path: Path | None = None
    if copy_file:
        originals = _originals_dir()
        originals.mkdir(parents=True, exist_ok=True)
        safe_name = _sanitize_filename(f"{display_name}{source_path.suffix}" if name else source_path.name)
        target_path = config.unique_path(originals / safe_name)
        shutil.copy2(source_path, target_path)
        copied_path = target_path
    else:
        target_path = source_path

    try:
        metadata = _probe_metadata(target_path)
    except Exception:
        if copied_path is not None and copied_path.exists():
            try:
                copied_path.unlink()
            except OSError:
                pass
        raise

    media_id = _make_media_id(display_name, digest)
    existing_ids = {item.get("id") for item in manifest["items"]}
    if media_id in existing_ids:
        media_id = f"{media_id}_{digest[8:12]}"

    entry: dict[str, Any] = {
        "id": media_id,
        "name": display_name,
        "path": _to_manifest_path(target_path),
        "source_url": source_url,
        "license": license,
        "attribution": attribution,
        "category": category,
        "language": language,
        "added_at": _now_iso(),
        "size_bytes": target_path.stat().st_size,
        "sha256": digest,
        "metadata": metadata,
        "clips": {},
    }
    manifest["items"].append(entry)
    _save_manifest(manifest)
    return {**entry, "duplicate": False}


def verify_integrity(media_id: str) -> dict[str, Any]:
    """Re-hash a registered media file and compare against its stored SHA-256."""
    item = get_media(media_id)
    path = _resolve_manifest_path(item["path"])
    exists = path.is_file()
    actual = config.sha256_file(path) if exists else None
    expected = item["sha256"]
    return {
        "id": media_id,
        "path": item["path"],
        "exists": exists,
        "expected_sha256": expected,
        "actual_sha256": actual,
        "ok": exists and actual == expected,
    }


def find_speech_offset(path: Path, clip_seconds: int, total_duration: float) -> float:
    """Find an offset where audio activity starts using FFmpeg silencedetect, with a safe fallback."""
    if total_duration <= clip_seconds:
        return 0.0
    max_start = max(0.0, total_duration - clip_seconds)
    fallback = round(min(max_start, min(60.0, total_duration * 0.1)), 3)

    scan_limit = min(total_duration, 600.0)
    try:
        result = _run_cmd(
            [
                "ffmpeg",
                "-nostdin",
                "-hide_banner",
                "-protocol_whitelist",
                "file,pipe,crypto,data",
                "-t",
                f"{scan_limit:.3f}",
                "-i",
                str(path),
                "-vn",
                "-af",
                "silencedetect=noise=-35dB:d=0.5",
                "-f",
                "null",
                "-",
            ],
            timeout=60.0,
        )
    except Exception:
        return fallback

    starts = [float(v) for v in re.findall(r"silence_start:\s*([0-9.]+)", result.stderr)]
    ends = [float(v) for v in re.findall(r"silence_end:\s*([0-9.]+)", result.stderr)]

    if not starts:
        return 0.0

    # If the file starts with silence (e.g. silent intro/logo), jump to the end of that silence.
    if starts[0] < 1.0 and ends:
        candidate = ends[0]
        if candidate <= max_start:
            return round(candidate, 3)
        return fallback

    # Otherwise audio is already active near the beginning.
    return 0.0


def _can_stream_copy_to_mp4(source: Path, metadata: dict[str, Any]) -> bool:
    if source.suffix.lower() not in _MP4_COPY_SUFFIXES:
        return False
    video_codec = metadata.get("video_codec")
    audio_codec = metadata.get("audio_codec")
    if video_codec and video_codec not in _MP4_COPY_VIDEO_CODECS:
        return False
    if audio_codec and audio_codec not in _MP4_COPY_AUDIO_CODECS:
        return False
    return True


def extract_clip(
    media_id: str,
    duration_seconds: int,
    start_seconds: float | None = None,
) -> dict[str, Any]:
    """Extract a playable .mp4 test clip without modifying the original and record it in manifest.json."""
    if duration_seconds <= 0:
        raise ValueError(f"duration_seconds must be positive, got {duration_seconds}")

    manifest = _load_manifest()
    item = next((entry for entry in manifest["items"] if entry.get("id") == media_id), None)
    if item is None:
        raise KeyError(f"Unknown test media id: {media_id!r}")

    total_duration = float(item["metadata"]["duration"])
    if duration_seconds > total_duration:
        return {
            "skipped": True,
            "reason": "media shorter than requested clip",
            "media_id": media_id,
            "duration_seconds": duration_seconds,
            "total_duration": total_duration,
        }

    source_path = _resolve_manifest_path(item["path"])
    if not source_path.is_file():
        raise FileNotFoundError(f"Registered media file missing on disk: {source_path}")

    _check_storage_limit(0)

    max_start = max(0.0, total_duration - duration_seconds)
    if start_seconds is None:
        offset = find_speech_offset(source_path, duration_seconds, total_duration)
    else:
        offset = max(0.0, min(float(start_seconds), max_start))

    clips_dir = _clips_dir()
    clips_dir.mkdir(parents=True, exist_ok=True)
    label = f"{duration_seconds}s"
    target_path = clips_dir / f"{media_id}_{label}.mp4"
    tmp_path = clips_dir / f".{media_id}_{label}.tmp.mp4"

    has_video = bool(item["metadata"].get("video_codec"))
    base_args = [
        "-ss",
        f"{offset:.3f}",
        "-i",
        str(source_path),
        "-t",
        f"{duration_seconds:.3f}",
    ]

    try:
        if _can_stream_copy_to_mp4(source_path, item["metadata"]):
            args = [*base_args, "-c", "copy", "-movflags", "+faststart", str(tmp_path)]
        elif has_video:
            args = [
                *base_args,
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "23",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-movflags",
                "+faststart",
                str(tmp_path),
            ]
        else:
            args = [
                *base_args,
                "-vn",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-movflags",
                "+faststart",
                str(tmp_path),
            ]
        _run_ffmpeg(*args)
        os.replace(tmp_path, target_path)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise

    clip_meta = _probe_metadata(target_path)
    clip_record: dict[str, Any] = {
        "skipped": False,
        "label": label,
        "path": _to_manifest_path(target_path),
        "duration_seconds": duration_seconds,
        "actual_duration": clip_meta["duration"],
        "start_seconds": round(offset, 3),
        "size_bytes": target_path.stat().st_size,
        "sha256": config.sha256_file(target_path),
        "created_at": _now_iso(),
    }

    item.setdefault("clips", {})[label] = clip_record
    _save_manifest(manifest)
    return dict(clip_record)


def extract_standard_clips(
    media_id: str,
    durations: tuple[int, ...] = STANDARD_CLIP_DURATIONS,
) -> list[dict[str, Any]]:
    """Extract standard test clip durations (30s, 120s, 300s, 900s by default)."""
    return [extract_clip(media_id, duration) for duration in durations]
