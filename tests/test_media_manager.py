"""Unit tests for shadow.test_media (Test Media Manager)."""
from __future__ import annotations

import importlib
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

from shadow import config, test_media


def _configure_shadow_data(data_dir: Path) -> tuple[Path, Path]:
    """Point shadow.config.DATA and INPUTS at an isolated temp directory without reloading config/DB_PATH."""
    prev = (config.DATA, config.INPUTS)
    config.DATA = data_dir
    config.INPUTS = data_dir / "inputs"
    config.INPUTS.mkdir(parents=True, exist_ok=True)
    return prev


def _restore_shadow_data(prev: tuple[Path, Path]) -> None:
    config.DATA, config.INPUTS = prev


def _ffmpeg(*args: str) -> None:
    result = subprocess.run(
        ["ffmpeg", "-nostdin", "-hide_banner", "-y", *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
    )
    if result.returncode:
        raise RuntimeError(f"ffmpeg failed ({result.returncode}): {result.stderr.strip()[-1000:]}")


def _make_synthetic_mp4(target: Path, duration: float = 4.0) -> Path:
    """Create a tiny synthetic MP4 with 1s silence followed by audible tone and test video."""
    rate = 16000
    samples = np.arange(round(duration * rate))
    audio = 0.125 * np.sin(2 * np.pi * 440 * samples / rate)
    audio[:rate] = 0
    source_audio = target.with_suffix(".wav")
    sf.write(source_audio, audio, rate)
    _ffmpeg(
        "-f", "lavfi", "-i", f"color=c=black:s=160x120:r=10:d={duration}",
        "-i", str(source_audio),
        "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "32k",
        str(target),
    )
    return target


def _make_synthetic_wav(target: Path, duration: float = 4.0) -> Path:
    """Create a tiny synthetic 4-second WAV file via FFmpeg."""
    _ffmpeg(
        "-f", "lavfi", "-i", f"sine=frequency=523.25:sample_rate=16000:duration={duration}",
        "-c:a", "pcm_s16le",
        str(target),
    )
    return target


def test_import_dedup_integrity_usage_and_clips(tmp_path: Path) -> None:
    prev_max = os.environ.get("SHADOW_TEST_MEDIA_MAX_GB")
    prev_cfg = None
    try:
        os.environ.pop("SHADOW_TEST_MEDIA_MAX_GB", None)
        data_dir = tmp_path / "shadow_data"
        prev_cfg = _configure_shadow_data(data_dir)

        src_mp4 = _make_synthetic_mp4(tmp_path / "sample_drama.mp4", duration=4.0)
        original_sha = config.sha256_file(src_mp4)
        original_mtime = src_mp4.stat().st_mtime_ns

        # 1. Import local file
        entry = test_media.import_local(
            src_mp4,
            name="Sample Historical Clip",
            source_url="https://example.org/sample",
            license="CC-BY-4.0",
            attribution="Test Creator",
            category="historical_drama",
            language="zh",
        )
        assert entry["duplicate"] is False
        assert entry["sha256"] == original_sha
        assert entry["category"] == "historical_drama"
        assert entry["language"] == "zh"
        assert not Path(entry["path"]).is_absolute()
        assert (config.DATA / entry["path"]).is_file()
        # Original file untouched
        assert src_mp4.is_file()
        assert config.sha256_file(src_mp4) == original_sha
        assert src_mp4.stat().st_mtime_ns == original_mtime

        meta = entry["metadata"]
        assert 3.5 <= meta["duration"] <= 4.5
        assert meta["video_codec"] == "h264"
        assert meta["audio_codec"] == "aac"
        assert meta["width"] == 160
        assert meta["height"] == 120
        assert meta["sample_rate"] == 16000
        assert meta["channels"] == 1

        # 2. Duplicate SHA-256 detection
        dup = test_media.import_local(src_mp4, name="Duplicate Name")
        assert dup["duplicate"] is True
        assert dup["id"] == entry["id"]
        assert len(test_media.list_media()) == 1
        assert len(test_media.list_media(category="historical_drama")) == 1
        assert len(test_media.list_media(category="interview")) == 0
        assert test_media.get_media(entry["id"])["id"] == entry["id"]

        # 3. Integrity verification
        check = test_media.verify_integrity(entry["id"])
        assert check["ok"] is True
        assert check["exists"] is True
        assert check["actual_sha256"] == original_sha

        # 4. Storage usage
        usage = test_media.storage_usage()
        assert usage["item_count"] == 1
        assert usage["clip_count"] == 0
        assert usage["total_bytes"] >= entry["size_bytes"]
        assert usage["max_bytes"] is None
        assert usage["within_limit"] is True

        # 5. Extract 2-second clip (uses find_speech_offset past the 1s silent intro)
        clip = test_media.extract_clip(entry["id"], 2)
        assert clip["skipped"] is False
        assert clip["label"] == "2s"
        assert clip["duration_seconds"] == 2
        assert clip["start_seconds"] >= 0.8  # jumped past ~1s silent intro
        clip_path = config.DATA / clip["path"]
        assert clip_path.is_file()
        assert clip_path.name == f"{entry['id']}_2s.mp4"
        assert 1.5 <= clip["actual_duration"] <= 2.5

        refreshed = test_media.get_media(entry["id"])
        assert "2s" in refreshed["clips"]
        assert test_media.storage_usage()["clip_count"] == 1

        # 6. Skip behavior when requested duration > total_duration
        skipped = test_media.extract_clip(entry["id"], 30)
        assert skipped["skipped"] is True
        assert skipped["reason"] == "media shorter than requested clip"

        std_results = test_media.extract_standard_clips(entry["id"])
        assert len(std_results) == 4
        assert all(r["skipped"] is True for r in std_results)

        # 7. Tampering detection in verify_integrity
        stored_copy = config.DATA / entry["path"]
        stored_copy.write_bytes(stored_copy.read_bytes() + b"\x00")
        tampered = test_media.verify_integrity(entry["id"])
        assert tampered["ok"] is False
        assert tampered["actual_sha256"] != tampered["expected_sha256"]
    finally:
        if prev_cfg is not None:
            _restore_shadow_data(prev_cfg)
        if prev_max is not None:
            os.environ["SHADOW_TEST_MEDIA_MAX_GB"] = prev_max
        else:
            os.environ.pop("SHADOW_TEST_MEDIA_MAX_GB", None)


def test_wav_import_clip_and_storage_limit(tmp_path: Path) -> None:
    prev_max = os.environ.get("SHADOW_TEST_MEDIA_MAX_GB")
    prev_cfg = None
    try:
        os.environ.pop("SHADOW_TEST_MEDIA_MAX_GB", None)
        data_dir = tmp_path / "shadow_data_wav"
        prev_cfg = _configure_shadow_data(data_dir)

        src_wav = _make_synthetic_wav(tmp_path / "dialogue.wav", duration=4.0)
        entry = test_media.import_local(src_wav, category="dialogue")
        assert entry["duplicate"] is False
        assert entry["metadata"]["video_codec"] is None
        assert entry["metadata"]["audio_codec"] == "pcm_s16le"
        assert entry["metadata"]["sample_rate"] == 16000

        # Audio-only WAV extracts cleanly into playable AAC MP4
        clip = test_media.extract_clip(entry["id"], 2, start_seconds=0.5)
        assert clip["skipped"] is False
        clip_path = config.DATA / clip["path"]
        assert clip_path.is_file()
        assert clip_path.suffix == ".mp4"

        # Storage limit enforcement via SHADOW_TEST_MEDIA_MAX_GB
        os.environ["SHADOW_TEST_MEDIA_MAX_GB"] = "0.000001"  # ~1 KB
        usage = test_media.storage_usage()
        assert usage["max_bytes"] is not None
        assert usage["within_limit"] is False

        src_wav2 = _make_synthetic_wav(tmp_path / "dialogue2.wav", duration=3.0)
        try:
            test_media.import_local(src_wav2, category="dialogue")
            raise AssertionError("Expected StorageLimitError")
        except test_media.StorageLimitError:
            pass
    finally:
        if prev_cfg is not None:
            _restore_shadow_data(prev_cfg)
        if prev_max is not None:
            os.environ["SHADOW_TEST_MEDIA_MAX_GB"] = prev_max
        else:
            os.environ.pop("SHADOW_TEST_MEDIA_MAX_GB", None)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="shadow-test-media-") as td:
        root = Path(td)
        t1, t2 = root / "t1", root / "t2"
        t1.mkdir()
        t2.mkdir()
        test_import_dedup_integrity_usage_and_clips(t1)
        test_wav_import_clip_and_storage_limit(t2)
    print("ALL TESTS PASSED")
