"""Rough speaker pitch, used only to cast a male or female dubbing voice."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

MALE_BELOW_HZ = 165.0
_LOW_HZ, _HIGH_HZ = 70, 400
_MIN_VOICED_FRAMES = 15
_MAX_SECONDS = 60.0


def median_pitch(audio: np.ndarray, rate: int) -> float | None:
    """Median fundamental frequency of the clearly periodic 40 ms frames; None if too few."""
    size, step = int(rate * 0.04), int(rate * 0.02)
    low, high = rate // _HIGH_HZ, rate // _LOW_HZ
    found = []
    for start in range(0, len(audio) - size, step):
        frame = audio[start:start + size] - np.mean(audio[start:start + size])
        if np.sqrt(np.mean(frame ** 2)) < 0.01:
            continue
        spectrum = np.fft.rfft(frame, 2 * size)
        correlation = np.fft.irfft(spectrum * np.conj(spectrum))[:size]
        # Undo the shrinking overlap at long lags, which would otherwise favour high pitches.
        correlation = correlation / (size - np.arange(size))
        window = correlation[low:high]
        peak = float(window.max())
        if peak < 0.45 * correlation[0]:
            continue
        # The first strong lag, not the strongest, avoids reporting half the true pitch.
        lag = low + int(np.argmax(window >= 0.95 * peak))
        while lag + 1 < high and correlation[lag + 1] > correlation[lag]:
            lag += 1
        found.append(rate / lag)
    return float(np.median(found)) if len(found) >= _MIN_VOICED_FRAMES else None


def speaker_genders(path: Path, segments: list[dict]) -> dict[str, dict]:
    """{speaker: {"gender", "pitch_hz"}} from each speaker's original lines; unknown speakers are omitted."""
    spans: dict[str, list[tuple[float, float]]] = {}
    for segment in segments:
        spans.setdefault(segment.get("speaker", "S1"), []).append((segment["start"], segment["end"]))
    result = {}
    with sf.SoundFile(path) as handle:
        rate = handle.samplerate
        for speaker, lines in spans.items():
            pieces, total = [], 0.0
            for start, end in sorted(lines, key=lambda s: s[0] - s[1]):  # longest lines first
                start, end = max(0.0, start), max(0.0, end)
                if end <= start:  # imported subtitles can carry reversed or negative times
                    continue
                handle.seek(min(int(start * rate), handle.frames))
                pieces.append(handle.read(int(min(end - start, 8.0) * rate), dtype="float32", always_2d=True)[:, 0])
                total += len(pieces[-1]) / rate
                if total >= _MAX_SECONDS:
                    break
            pitch = median_pitch(np.concatenate(pieces), rate) if pieces else None
            if pitch:
                result[speaker] = {"gender": "male" if pitch < MALE_BELOW_HZ else "female",
                                   "pitch_hz": round(pitch, 1)}
    return result
