"""FFmpeg/FFprobe wrappers and streaming audio assembly. Arguments are always passed as lists."""
from __future__ import annotations

import json
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

MEDIA_SUFFIXES = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".ts", ".m4v", ".wav", ".mp3", ".flac", ".m4a"}
MIX_RATE = 48_000
LINE_LOUDNESS = -16.0  # LUFS of every dubbed line, and of the finished mix
PEAK_CEILING_DB = -1.5
DUCK_DB, DUCK_ATTACK, DUCK_RELEASE = 7.0, 0.06, 0.2


class MediaError(RuntimeError):
    pass


def run(args: list[str], timeout: float | None = None) -> subprocess.CompletedProcess:
    result = subprocess.run(args, capture_output=True, text=True, encoding="utf-8", errors="replace",
                            timeout=timeout)
    if result.returncode:
        raise MediaError(f"{args[0]} failed ({result.returncode}): {result.stderr.strip()[-1500:]}")
    return result


def ffmpeg(*args: str) -> subprocess.CompletedProcess:
    # protocol_whitelist stops a crafted playlist from making ffmpeg open network resources.
    return run(["ffmpeg", "-nostdin", "-hide_banner", "-y", "-protocol_whitelist", "file,pipe,crypto,data", *args])


def probe(path: Path) -> dict:
    if not path.is_file():
        raise MediaError(f"File not found: {path}")
    if path.suffix.lower() not in MEDIA_SUFFIXES:
        raise MediaError(f"Unsupported file type: {path.suffix or '(none)'}")
    raw = json.loads(run(["ffprobe", "-v", "error", "-protocol_whitelist", "file,pipe,crypto,data",
                          "-show_format", "-show_streams", "-of", "json", str(path)]).stdout)
    streams = raw.get("streams", [])
    info = {
        "duration": float(raw.get("format", {}).get("duration", 0) or 0),
        "size_bytes": path.stat().st_size,
        "video": [{"index": s["index"], "codec": s.get("codec_name"), "width": s.get("width"),
                   "height": s.get("height"), "duration": s.get("duration"),
                   "start_time": s.get("start_time")} for s in streams
                  if s.get("codec_type") == "video" and not s.get("disposition", {}).get("attached_pic")],
        "audio": [{"index": s["index"], "codec": s.get("codec_name"), "channels": s.get("channels", 0),
                   "layout": s.get("channel_layout", ""), "language": s.get("tags", {}).get("language", ""),
                   "title": s.get("tags", {}).get("title", ""), "duration": s.get("duration"),
                   "start_time": s.get("start_time")} for s in streams if s.get("codec_type") == "audio"],
        "subtitles": [{"index": s["index"], "codec": s.get("codec_name"),
                       "language": s.get("tags", {}).get("language", "")}
                      for s in streams if s.get("codec_type") == "subtitle"],
    }
    if not info["audio"]:
        raise MediaError("The file has no audio track")
    if info["duration"] <= 0:
        raise MediaError("Could not read a duration; the file may be damaged")
    return info


def check_integrity(path: Path) -> list[str]:
    """Decode the whole file and return decoder errors (empty list: clean)."""
    result = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-protocol_whitelist", "file,pipe,crypto,data",
                             "-i", str(path), "-map", "0:v?", "-map", "0:a?", "-f", "null", "-"],
                            capture_output=True, text=True, errors="replace")
    errors = [line for line in result.stderr.splitlines() if line.strip()]
    if result.returncode and not errors:
        errors = [f"ffmpeg exited with {result.returncode}"]
    return errors[:20]


def choose_tracks(info: dict) -> dict:
    """Pick the Chinese dialogue track and any ready-made music-and-effects track."""
    audio = info["audio"]
    effects = next((a for a in audio if re.search(r"m\s*&\s*e|music\s*(and|&)\s*effects", a["title"], re.I)), None)
    candidates = [a for a in audio if a is not effects] or audio
    chinese = next((a for a in candidates if a["language"] in ("chi", "zho", "cmn", "zh")), candidates[0])
    return {"dialogue": chinese["index"], "effects": effects["index"] if effects else None,
            "surround": chinese["channels"] >= 6}


def extract_audio(source: Path, target: Path, stream: int, rate: int, channels: int) -> Path:
    # WAV has no packet timestamps. Preserve initial delays and discontinuities as PCM silence.
    ffmpeg("-i", str(source), "-map", f"0:{stream}", "-vn", "-af", "aresample=async=1:first_pts=0",
           "-ac", str(channels), "-ar", str(rate),
           "-c:a", "pcm_s16le", str(target))
    return target


def extract_surround_background(source: Path, target: Path, stream: int) -> Path:
    """Downmix 5.1+ without the centre channel, where film dialogue is normally mixed."""
    ffmpeg("-i", str(source), "-map", f"0:{stream}", "-af",
           # aformat first: 5.1(side) and 7.1 name their surrounds differently from 5.1(back).
           "aresample=async=1:first_pts=0,aformat=channel_layouts=5.1,"
           "pan=stereo|FL=FL+0.7*BL+0.5*LFE|FR=FR+0.7*BR+0.5*LFE", "-ar", str(MIX_RATE),
           "-c:a", "pcm_s16le", str(target))
    return target


def extract_subtitle(source: Path, target: Path, stream: int) -> Path:
    ffmpeg("-i", str(source), "-map", f"0:{stream}", str(target))
    return target


def detect_scenes(source: Path, threshold: float = 0.35) -> list[float]:
    """Scene-change times in seconds (first scene starts at 0)."""
    result = ffmpeg("-i", str(source), "-an", "-sn", "-vf",
                    f"scale=320:-2,select='gt(scene,{threshold})',showinfo", "-f", "null", "-")
    return [0.0] + [float(t) for t in re.findall(r"pts_time:([\d.]+)", result.stderr)]


def atempo_chain(factor: float) -> str:
    """atempo only accepts 0.5-2.0 per instance, so chain them for larger changes."""
    if not np.isfinite(factor) or factor <= 0:
        raise ValueError("Tempo must be positive and finite")
    parts = []
    while factor > 2.0:
        parts.append("atempo=2.0")
        factor /= 2.0
    while factor < 0.5:
        parts.append("atempo=0.5")
        factor /= 0.5
    parts.append(f"atempo={factor:.4f}")
    return ",".join(parts)


def shape_speech(source: Path, target: Path, *, speed: float = 1.0, semitones: float = 0.0,
                 gain_db: float = 0.0, rate: int = MIX_RATE) -> Path:
    """Change tempo, pitch and level of a synthesized line; also resamples to the mix rate."""
    input_rate = sf.info(str(source)).samplerate
    ratio = 2 ** (semitones / 12)
    filters = []
    if semitones:
        filters += [f"asetrate={round(input_rate * ratio)}", f"aresample={rate}"]
    filters.append(atempo_chain(speed / ratio))
    if gain_db:
        filters.append(f"volume={gain_db}dB")
    ffmpeg("-i", str(source), "-af", ",".join(filters), "-ac", "1", "-ar", str(rate), "-c:a", "pcm_s16le",
           str(target))
    return target


def quieten_under_speech(background: Path, voice: Path, reduce_db: float = 3.0) -> None:
    """Lower `background` in place while the separated `voice` stem is speaking.

    Separation leaves a faint copy of the actors in the background; it is only audible while they speak,
    so the bed is turned down there and left alone everywhere else. Both files are read in blocks.
    """
    info, stem = sf.info(str(background)), sf.info(str(voice))
    if info.samplerate != stem.samplerate or not info.frames:
        return
    hop = max(1, info.samplerate // 20)
    frames = -(-info.frames // hop)

    def level(path):
        result = np.zeros(frames, dtype="float32")
        # Mean square over every channel: averaging the channels first would cancel out-of-phase audio.
        for index, block in enumerate(sf.blocks(str(path), blocksize=hop, dtype="float32", always_2d=True,
                                                frames=min(sf.info(str(path)).frames, info.frames))):
            result[index] = np.sqrt(np.sum(block ** 2) / (hop * block.shape[1]))
        return result

    def spread(values, width):
        """Sum over a centred window, keeping the input's length however short it is."""
        return np.convolve(values, np.ones(width), "full")[width // 2:width // 2 + len(values)]

    voice_level = level(voice)
    speaking = (voice_level > 10 ** (-42 / 20)) & (voice_level > level(background))
    # Stay down through pauses under a second (a bed that keeps resurfacing sounds like pumping), keep
    # 150 ms around the speech for breaths, and fade over about half a second.
    # Padded so speech at the very start or end of the file is widened and narrowed like any other.
    joined = spread(np.pad(speaking.astype("float32"), 20), 21) > 0.5
    joined = spread(joined.astype("float32"), 15) > 14.5
    gain = 10 ** (-reduce_db * (spread(joined.astype("float32"), 9) / 9)[20:20 + frames] / 20)
    centres = np.arange(frames) * hop + hop / 2
    temporary = background.with_name(f"{background.stem}.quiet{background.suffix}")
    position = 0
    with sf.SoundFile(temporary, "w", info.samplerate, info.channels, info.subtype) as writer:
        for block in sf.blocks(str(background), blocksize=info.samplerate * 10, dtype="float32", always_2d=True):
            samples = np.arange(position, position + len(block))
            writer.write(block * np.interp(samples, centres, gain).astype("float32")[:, None])
            position += len(block)
    temporary.replace(background)


def speech_only_bed(original: Path, separated: Path, speech: list[tuple[float, float]], target: Path, *,
                    pad: float = 0.35, fade: float = 0.8, join: float = 1.0) -> float:
    """Use the separated background only where someone speaks; keep the untouched recording everywhere else.

    Separation damages music and effects, so it should not run over scenes without dialogue. `speech` is
    (start, end) in seconds. Returns the share of the recording that stays original.
    """
    info = sf.info(str(separated))
    matched = target.with_name(f"{target.stem}.original.wav")
    ffmpeg("-i", str(original), "-ar", str(info.samplerate), "-ac", str(info.channels), "-c:a", "pcm_s16le",
           str(matched))
    spans: list[list[float]] = []
    for start, end in sorted((max(0.0, a - pad), b + pad) for a, b in speech if b > a):
        if spans and start - spans[-1][1] < join + 2 * fade:  # a bed that keeps switching sounds like pumping
            spans[-1][1] = max(spans[-1][1], end)
        else:
            spans.append([start, end])
    # Weight of the separated track over time: fully on across each span, ramping outside it.
    times, weights = [-1.0], [0.0]
    for start, end in spans:
        times += [start - fade, start, end, end + fade]
        weights += [0.0, 1.0, 1.0, 0.0]
    position = used = 0
    try:
        with sf.SoundFile(matched) as dry, sf.SoundFile(separated) as wet, \
                sf.SoundFile(target, "w", info.samplerate, info.channels, "PCM_16") as out:
            while True:
                block = wet.read(info.samplerate * 10, dtype="float32", always_2d=True)
                if not len(block):
                    break
                untouched = dry.read(len(block), dtype="float32", always_2d=True, fill_value=0.0)
                weight = np.interp((position + np.arange(len(block))) / info.samplerate, times, weights)
                weight = weight.astype("float32")[:, None]
                out.write(np.clip(block * weight + untouched * (1 - weight), -1, 1))
                position += len(block)
                used += float(weight.sum())
    finally:
        matched.unlink(missing_ok=True)
    return 1.0 - used / max(position, 1)


def line_gain(data: np.ndarray, rate: int, level: float) -> float:
    """The gain that brings one line to `level` LUFS without its peak passing the ceiling."""
    peak = float(np.max(np.abs(data), initial=0.0))
    if peak <= 1e-4:
        return 1.0
    with tempfile.TemporaryDirectory() as folder:
        sample = Path(folder) / "line.wav"
        # A meter needs a few seconds: a short line is repeated for the measurement only.
        sf.write(sample, np.tile(data, max(1, -(-3 * rate // len(data)))), rate)
        measured = integrated_loudness(sample)
    if measured is None:
        return 1.0
    return min(10 ** ((level - measured) / 20), 10 ** (PEAK_CEILING_DB / 20) / peak)


def place_clips(target: Path, clips: list[tuple[float, Path]], duration: float, rate: int = MIX_RATE,
                level: float | None = None) -> Path:
    """Write each clip at its start time into a silent mono track, one clip in memory at a time."""
    total = round(duration * rate)
    with sf.SoundFile(target, "w", rate, 1, "PCM_16") as out:
        block = np.zeros(rate * 10, dtype="int16")
        for offset in range(0, total, len(block)):
            out.write(block[: min(len(block), total - offset)])
    with sf.SoundFile(target, "r+") as out:
        for start, clip in clips:
            data, clip_rate = sf.read(clip, dtype="float32", always_2d=False)
            if clip_rate != rate:
                raise MediaError(f"{clip.name} is {clip_rate} Hz, expected {rate}")
            position = max(0, int(start * rate))
            data = data[: max(0, total - position)]
            if not len(data):
                continue
            if level is not None:
                data = data * line_gain(data, rate, level)
            fade = min(int(0.020 * rate), len(data) // 2)
            if fade:
                data[:fade] *= np.linspace(0, 1, fade, dtype="float32")
                data[-fade:] *= np.linspace(1, 0, fade, dtype="float32")
            out.seek(position)
            existing = out.read(len(data), dtype="float32")
            out.seek(position)
            mixed = existing + data[: len(existing)]
            peak = float(np.max(np.abs(mixed)))
            out.write(mixed / max(1.0, peak / 0.97))
    return target


def duck_under(background: Path, voice: Path, target: Path, reduce_db: float = DUCK_DB) -> Path:
    """Copy `background`, lowered by `reduce_db` while `voice` speaks, with a smooth attack and release."""
    info = sf.info(str(background))
    hop = max(1, info.samplerate // 100)
    stem = sf.info(str(voice))
    levels = [float(np.max(np.abs(block), initial=0.0))
              for block in sf.blocks(str(voice), blocksize=max(1, stem.samplerate // 100), dtype="float32")]
    frames = -(-info.frames // hop)
    speaking = np.zeros(frames, dtype="float32")
    speaking[:min(frames, len(levels))] = np.array(levels[:frames]) > 10 ** (-40 / 20)
    attack, release = np.exp(-0.01 / DUCK_ATTACK), np.exp(-0.01 / DUCK_RELEASE)
    envelope, now = np.empty(frames, dtype="float32"), 0.0
    for index, wanted in enumerate(speaking):
        keep = attack if wanted > now else release
        envelope[index] = now = keep * now + (1 - keep) * wanted
    gain = 10 ** (-reduce_db * envelope / 20)
    centres = np.arange(frames) * hop + hop / 2
    position = 0
    with sf.SoundFile(target, "w", info.samplerate, info.channels, "FLOAT") as out:
        for block in sf.blocks(str(background), blocksize=info.samplerate * 10, dtype="float32", always_2d=True):
            out.write(block * np.interp(position + np.arange(len(block)), centres, gain).astype("float32")[:, None])
            position += len(block)
    return target


def mix(dialogue: Path, background: Path, target: Path, *, duck: bool, loudness: float = LINE_LOUDNESS) -> Path:
    """Lay dubbed speech over the background. `duck` lowers an unseparated original while lines play."""
    if duck:
        graph = ("[0:a]aformat=channel_layouts=stereo,asplit=2[voice][key];"
                 "[1:a]aformat=channel_layouts=stereo,volume=0.6[bed];"
                 "[bed][key]sidechaincompress=threshold=0.015:ratio=20:attack=15:release=250:level_sc=3[ducked];"
                 "[ducked][voice]amix=inputs=2:duration=longest:normalize=0[mixed];")
    else:
        graph = ("[0:a]aformat=channel_layouts=stereo[voice];[1:a]aformat=channel_layouts=stereo[bed];"
                 "[bed][voice]amix=inputs=2:duration=longest:normalize=0[mixed];")
    # A short soundtrack (or a separator dropping tail samples) must never truncate the dub.
    seconds = sf.info(str(dialogue)).duration
    mixed = target.with_name(f"{target.stem}.mixed.wav")
    lowered = target.with_name(f"{target.stem}.ducked.wav")
    if not duck:  # a separated bed only needs to make room for the words
        background = duck_under(background, dialogue, lowered)
    try:
        ffmpeg("-i", str(dialogue), "-i", str(background), "-filter_complex",
               graph + f"[mixed]atrim=duration={seconds:.6f}[out]", "-map", "[out]", "-ar", str(MIX_RATE),
               "-c:a", "pcm_f32le", str(mixed))
        # One gain for the whole film. Normalising while it plays (single-pass loudnorm) turns the music
        # up in every pause and down under every line.
        measured = integrated_loudness(mixed)
        gain = 0.0 if measured is None else loudness - measured
        ffmpeg("-i", str(mixed), "-af", f"volume={gain:.2f}dB,alimiter=limit=0.84:level=false", "-ar",
               str(MIX_RATE), "-c:a", "pcm_s16le", str(target))
    finally:
        mixed.unlink(missing_ok=True)
        lowered.unlink(missing_ok=True)
    return target


def integrated_loudness(path: Path) -> float | None:
    """EBU R128 loudness of the whole file in LUFS; None when it is silent."""
    result = subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-i", str(path), "-af", "ebur128", "-f",
                             "null", "-"], capture_output=True, text=True, errors="replace")
    found = re.findall(r"I:\s+(-?\d+(?:\.\d+)?) LUFS", result.stderr)
    return float(found[-1]) if found and float(found[-1]) > -69 else None


def render_movie(source: Path, audio: Path, target: Path, subtitles: list[tuple[Path, str]] = (),
                 burn: Path | None = None) -> Path:
    """Replace the audio with the Khmer mix and embed soft subtitles.

    The video stream is copied untouched unless `burn` names a caption list (see shadow.captions) to overlay.
    """
    args = ["-i", str(source), "-i", str(audio)]
    for path, _ in subtitles:
        args += ["-i", str(path)]
    if burn:
        args += ["-f", "concat", "-safe", "0", "-i", str(burn),
                 "-filter_complex", f"[0:v:0][{len(subtitles) + 2}:v]overlay=0:H-h:eof_action=pass[picture]"]
    args += ["-map", "[picture]" if burn else "0:v:0", "-map", "1:a:0"]
    for index in range(len(subtitles)):
        args += ["-map", f"{index + 2}:s:0"]
    video = (["-c:v", "libx264", "-preset", "medium", "-crf", "18",
              "-pix_fmt", "yuv420p"] if burn else ["-c:v", "copy"])
    args += [*video, "-c:a", "aac", "-b:a", "192k", "-metadata:s:a:0", "language=khm"]
    if subtitles:
        args += ["-c:s", "mov_text" if target.suffix == ".mp4" else "srt"]
        for index, (_, language) in enumerate(subtitles):
            args += [f"-metadata:s:s:{index}", f"language={language}"]
    ffmpeg(*args, str(target))
    return target


def audio_stats(path: Path) -> dict:
    """Peak, RMS and clipped-sample share, computed block by block."""
    peak, squares, clipped, count = 0.0, 0.0, 0, 0
    with sf.SoundFile(path) as handle:
        for block in handle.blocks(blocksize=handle.samplerate * 10, dtype="float32"):
            absolute = np.abs(block)
            peak = max(peak, float(absolute.max(initial=0)))
            squares += float(np.sum(block.astype("float64") ** 2))
            clipped += int(np.sum(absolute >= 0.999))
            count += block.size
    rms = (squares / count) ** 0.5 if count else 0.0
    to_db = lambda value: round(float(20 * np.log10(max(value, 1e-6))), 2)
    return {"peak_dbfs": to_db(peak), "rms_dbfs": to_db(rms), "clipped_ratio": clipped / count if count else 0.0}
