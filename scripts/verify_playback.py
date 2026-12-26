"""Run an automated media check on a completed movie in the native review player."""

import argparse
from array import array
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from desktop.app import MainWindow, configure
from desktop.client import Api
from desktop.docker_ctrl import configured_api_url, local_data_root, project_setting
from desktop.review import Review

VIDEO_EXTENSIONS = {".mp4", ".mkv", ".mov", ".webm", ".avi"}
AV_TOLERANCE_SECONDS = 0.25
MIN_RMS_DBFS = -60.0


def wait_until(condition, timeout_ms=5000):
    deadline = time.monotonic() + timeout_ms / 1000
    while not condition() and time.monotonic() < deadline:
        QTest.qWait(50)
    return bool(condition())


def run_media_command(args):
    result = subprocess.run(args, capture_output=True, check=False)
    if result.returncode:
        raise RuntimeError(result.stderr.decode(errors="replace").strip())
    return result.stdout


def number(value):
    try:
        parsed = float(value)
        return parsed if math.isfinite(parsed) else None
    except (ValueError, TypeError):
        return None


def packet_spans(path, indexes):
    """Use packet timestamps when a container omits stream duration (e.g. MKV)."""
    spans = {}
    args = [
        "ffprobe", "-v", "error", "-show_packets", "-show_entries",
        "packet=stream_index,pts_time,duration_time", "-of", "compact", str(path),
    ]
    with subprocess.Popen(args, stdout=subprocess.PIPE, text=True) as probe:
        for line in probe.stdout:
            fields = dict(field.split("=", 1) for field in line.strip().split("|") if "=" in field)
            index = fields.get("stream_index")
            pts = number(fields.get("pts_time"))
            if index not in indexes or pts is None:
                continue
            end = pts + (number(fields.get("duration_time")) or 0)
            low, high = spans.get(index, (pts, end))
            spans[index] = min(low, pts), max(high, end)
        if probe.wait():
            raise RuntimeError(f"ffprobe could not read packet timestamps for {path}")
    return spans


def stream_info(path, streams):
    missing = {
        str(stream["index"]) for stream in streams
        if number(stream.get("start_time")) is None or number(stream.get("duration")) is None
    }
    spans = packet_spans(path, missing) if missing else {}
    info = []
    for stream in streams:
        index = str(stream["index"])
        if index in missing:
            start, end = spans.get(index, (None, None))
        else:
            start = number(stream["start_time"])
            end = start + number(stream["duration"])
        info.append({
            "index": stream["index"],
            "codec": stream.get("codec_name"),
            "start_seconds": start,
            "end_seconds": end,
            "duration_seconds": None if start is None else end - start,
        })
    return info


def audio_rms(path, stream_index, start, duration):
    samples = array("f")
    samples.frombytes(run_media_command([
        "ffmpeg", "-nostdin", "-v", "error", "-ss", str(start), "-i", str(path),
        "-map", f"0:{stream_index}", "-t", str(duration), "-c:a", "pcm_f32le",
        "-f", "f32le", "pipe:1",
    ]))
    if sys.byteorder != "little":
        samples.byteswap()
    mean_square = math.fsum(sample * sample for sample in samples) / len(samples) if samples else 0
    return 10 * math.log10(mean_square) if mean_square > 0 and math.isfinite(mean_square) else None


def media_metadata(path):
    metadata = json.loads(run_media_command([
        "ffprobe", "-v", "error", "-show_format", "-show_streams", "-of", "json", str(path),
    ]))
    streams = metadata.get("streams", [])
    videos = [
        stream for stream in streams
        if stream.get("codec_type") == "video" and not stream.get("disposition", {}).get("attached_pic")
    ]
    audios = [stream for stream in streams if stream.get("codec_type") == "audio"]
    duration = number(metadata.get("format", {}).get("duration"))
    if not videos or not audios or duration is None or duration <= 0:
        raise RuntimeError("Expected a positive movie duration and both video and audio streams")
    video_stream = max(videos, key=lambda stream: stream.get("disposition", {}).get("default", 0))
    audio_stream = max(audios, key=lambda stream: stream.get("disposition", {}).get("default", 0))
    video, audio = stream_info(path, [video_stream, audio_stream])
    audio["channels"] = audio_stream.get("channels")
    if any(not stream["duration_seconds"] or stream["duration_seconds"] <= 0 for stream in (video, audio)):
        raise RuntimeError("Could not determine positive video and audio stream durations")

    # Compare stream boundaries on the container timeline.
    start_offset = audio["start_seconds"] - video["start_seconds"]
    end_offset = audio["end_seconds"] - video["end_seconds"]
    covered = max(audio["end_seconds"], video["end_seconds"]) - min(audio["start_seconds"], video["start_seconds"])
    sync_ok = max(abs(start_offset), abs(end_offset), abs(covered - duration)) <= AV_TOLERANCE_SECONDS
    window = min(2.0, duration / 3)
    windows = []
    for label, start in (("start", 0), ("middle", (duration - window) / 2), ("end", duration - window)):
        rms = audio_rms(path, audio_stream["index"], start, window)
        windows.append({
            "window": label, "start_seconds": start, "duration_seconds": window,
            "rms_dbfs": rms, "passed": rms is not None and rms >= MIN_RMS_DBFS,
        })
    return {
        "duration_seconds": duration,
        "video": video,
        "audio": audio,
        "av_stream_timing": {
            "audio_minus_video_start_seconds": start_offset,
            "audio_minus_video_end_seconds": end_offset,
            "stream_coverage_seconds": covered,
            "tolerance_seconds": AV_TOLERANCE_SECONDS,
            "passed": sync_ok,
        },
        "minimum_rms_dbfs": MIN_RMS_DBFS,
        "audio_windows": windows,
        "passed": bool(sync_ok and audio["codec"] and audio["channels"] and all(w["passed"] for w in windows)),
    }


def check_positions(dialog, is_video):
    player = dialog.player
    duration = player.duration()
    sample_ms = min(700, max(1, duration // 5))
    # Leave room for the backend's position update interval at the end.
    targets = (("start", 0), ("middle", duration // 2), ("end", duration - 2 * sample_ms))
    checks = []
    for label, target in targets:
        dialog.video.clear()
        player.setPosition(target)
        seek_ok = wait_until(lambda: abs(player.position() - target) <= 250)
        start = player.position()
        player.play()
        advanced = wait_until(lambda: player.position() >= start + sample_ms or bool(player.errorString()))
        end = player.position()
        player.pause()
        pixmap = dialog.video.pixmap()
        frame_ok = not is_video or (pixmap is not None and not pixmap.isNull())
        checks.append({
            "window": label, "target_ms": target, "start_ms": start, "end_ms": end,
            "passed": seek_ok and advanced and end >= start + sample_ms and frame_ok and not player.errorString(),
        })
    return checks


def check_sources(dialog, screenshot_path):
    results = []
    for index in range(dialog.sources.count()):
        dialog.sources.setCurrentIndex(index)
        path = dialog.sources.currentData()
        player = dialog.player
        is_video = path.suffix.lower() in VIDEO_EXTENSIONS
        result = {"track": dialog.sources.itemText(index), "file": str(path), "passed": False}
        results.append(result)
        loaded = wait_until(lambda: (
            player.duration() > 0 and player.isSeekable() and player.hasAudio()
            and (not is_video or player.hasVideo()) and dialog.pending_seek is None
        ) or bool(player.errorString()), timeout_ms=10000)
        if not loaded or player.errorString():
            result["error"] = player.errorString() or "Timed out waiting for seekable media with expected streams"
            continue
        result["player_duration_ms"] = player.duration()
        result["playback_positions"] = check_positions(dialog, is_video)
        result["error"] = player.errorString()
        result["passed"] = not result["error"] and all(check["passed"] for check in result["playback_positions"])
        if index == 0:
            dialog.grab().save(str(screenshot_path))
        if is_video:
            try:
                result["metadata"] = media_metadata(path)
                duration_delta = abs(result["player_duration_ms"] / 1000 - result["metadata"]["duration_seconds"])
                result["player_duration_delta_seconds"] = duration_delta
                result["passed"] &= result["metadata"]["passed"] and duration_delta <= AV_TOLERANCE_SECONDS
            except (OSError, ValueError, RuntimeError) as exc:
                result["error"] = str(exc)
                result["passed"] = False
    return results


def is_dub(filename):
    path = Path(filename)
    return path.suffix.lower() in VIDEO_EXTENSIONS and bool(
        re.fullmatch(r"movie_khmer(?: \(\d+\))?", path.stem)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-id", help="Completed job to open. Defaults to the latest dashboard result.")
    parser.add_argument("--out", type=Path, default=local_data_root() / "reports" / "desktop")
    parser.add_argument("--mute", action="store_true", help="Mute audio during the native playback checks.")
    args = parser.parse_args()
    os.environ["SHADOW_NO_CLOSE_PROMPT"] = "1"
    app = QApplication([])
    configure(app)
    window = MainWindow(Api(configured_api_url(), project_setting("SHADOW_API_TOKEN")))
    window.showMaximized()
    window.set_refresh_interval(5000)
    window.set_auto_refresh(True)
    args.out.mkdir(parents=True, exist_ok=True)
    QTest.qWait(4200)
    if args.job_id:
        job = window.api.request("GET", f"/jobs/{args.job_id}")
        if job["type"] != "movie" or job["status"] != "completed":
            raise SystemExit("--job-id must identify a completed movie job")
        window.dashboard.open_result_review(job)
    else:
        window.dashboard.btn_review_results.click()

    def review_ready():
        dialog = window.findChild(Review)
        return dialog and dialog.isVisible() and dialog.rows

    if not wait_until(review_ready, timeout_ms=12000):
        raise SystemExit("Could not open a populated movie review dialog")
    dialog = window.findChild(Review)
    if args.mute:
        dialog.audio.setMuted(True)
    line = min(1, len(dialog.rows) - 1)
    dialog.lines.setCurrentRow(line)
    dialog.search.setText(dialog.rows[line]["zh"])
    search_passed = not dialog.lines.item(line).isHidden()
    dialog.search.clear()
    job_id = dialog.job["id"]
    tracks = check_sources(dialog, args.out / f"review-{job_id}.png")
    has_dub = any(is_dub(track["file"]) for track in tracks)
    report = {
        "check": "automated_media_check",
        "mute_requested": args.mute,
        "translation_search_passed": search_passed,
        "dub_present": has_dub,
        "tracks": tracks,
        "passed": bool(search_passed and has_dub and all(track["passed"] for track in tracks)),
    }
    result_path = args.out / f"playback-{job_id}.json"
    result_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    dialog.close()
    window.close()
    print(f"automated_media_check: {'passed' if report['passed'] else 'failed'} ({result_path})")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
