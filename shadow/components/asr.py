"""Mandarin speech recognition with faster-whisper (CTranslate2), chunked for long recordings."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from shadow import registry
from shadow.components.base import Component
from shadow.text import chinese

RATE = 16_000
CHUNK_SECONDS = 600
PROMPT = "以下是普通话的电影对白。"


def chunk_bounds(path: Path) -> list[tuple[int, int]]:
    """Split into ~10 minute pieces, cutting at the quietest half second near each boundary."""
    with sf.SoundFile(path) as handle:
        total, rate = handle.frames, handle.samplerate
        bounds, start = [], 0
        while total - start > CHUNK_SECONDS * rate:
            search = start + (CHUNK_SECONDS - 30) * rate
            handle.seek(search)
            window = handle.read(30 * rate, dtype="float32")
            step = rate // 2
            energies = [float(np.mean(window[i:i + step] ** 2)) for i in range(0, len(window) - step + 1, step)]
            cut = search + int(np.argmin(energies)) * step + step // 2
            bounds.append((start, cut))
            start = cut
        bounds.append((start, total))
    return bounds


class WhisperASR(Component):
    def __init__(self, model_id: str, *, language: str | None = None, **options):
        super().__init__(model_id, **options)
        self.language = language

    def _resolve_language(self, language: str | None = None) -> str:
        if language is not None:
            return language
        if self.language is not None:
            return self.language
        try:
            meta = registry.get(self.model_id)["meta"]
            if meta.get("language"):
                return str(meta["language"])
            languages = meta.get("languages")
            if isinstance(languages, list) and len(languages) == 1 and languages[0]:
                return str(languages[0])
        except Exception:
            pass
        return "zh"

    def _load(self):
        from faster_whisper import WhisperModel

        return WhisperModel(str(registry.path_of(self.model_id)), device=self.device,
                            compute_type=self.compute_type, cpu_threads=self.threads, local_files_only=True)

    def _decode(self, audio: np.ndarray, offset: float, beam_size: int, language: str = "zh", **options):
        settings = {"language": language, "task": "transcribe", "beam_size": beam_size, "word_timestamps": True,
                    "vad_filter": True, "vad_parameters": {"min_silence_duration_ms": 400},
                    "condition_on_previous_text": False,
                    "initial_prompt": PROMPT if language == "zh" else None, **options}
        segments, _ = self.model.transcribe(audio, **settings)
        for item in segments:
            text = chinese.normalize(item.text) if language == "zh" else item.text.strip()
            words = [{"word": w.word, "start": round(offset + w.start, 3), "end": round(offset + w.end, 3),
                      "probability": round(float(w.probability), 3)} for w in item.words or []]
            start = words[0]["start"] if words else offset + item.start
            end = words[-1]["end"] if words else offset + item.end
            if not text or end <= start:
                continue
            flags = (chinese.screen(text, end - start, item.avg_logprob, item.no_speech_prob,
                                    item.compression_ratio)
                     if language == "zh" else [])
            yield {"start": round(start, 3), "end": round(end, 3), "zh": text, "words": words,
                   "confidence": round(float(np.exp(item.avg_logprob)), 3),
                   "flags": flags}

    def _retry(self, audio: np.ndarray, segment: dict, offset: float, beam_size: int, language: str = "zh") -> dict:
        """Decode a doubtful span again on its own; keep whichever result has fewer flags."""
        first = max(0, int((segment["start"] - offset - 0.2) * RATE))
        last = int((segment["end"] - offset + 0.2) * RATE)
        again = list(self._decode(audio[first:last], offset + first / RATE, beam_size + 2, language=language,
                                  temperature=[0.2, 0.4], vad_filter=False, initial_prompt=None))
        if not again:
            return {**segment, "retried": True}
        flags = sorted({flag for item in again for flag in item["flags"]})
        if len(flags) >= len(segment["flags"]):
            return {**segment, "retried": True}
        return {"start": again[0]["start"], "end": again[-1]["end"], "zh": "".join(i["zh"] for i in again),
                "words": [w for i in again for w in i["words"]], "flags": flags,
                "confidence": min(i["confidence"] for i in again), "retried": True}

    def transcribe(self, path: Path, beam_size: int = 2, progress=None, language: str | None = None) -> list[dict]:
        lang = self._resolve_language(language)
        results: list[dict] = []
        bounds = chunk_bounds(path)
        for index, (first, last) in enumerate(bounds):
            audio, rate = sf.read(path, start=first, stop=last, dtype="float32")
            if rate != RATE or audio.ndim != 1:
                raise ValueError("ASR input must be 16 kHz mono")
            offset = first / RATE
            for segment in self._decode(audio, offset, beam_size, language=lang):
                if segment["flags"]:
                    segment = self._retry(audio, segment, offset, beam_size, language=lang)
                results.append(segment)
                if progress:
                    progress((index + min(1.0, (segment["end"] - offset) / (len(audio) / RATE))) / len(bounds))
            results.extend(self._missed_speech(audio, offset, beam_size, results, language=lang))
        results.sort(key=lambda s: s["start"])
        for number, segment in enumerate(results, 1):
            segment["id"] = number
        return results

    def _missed_speech(self, audio: np.ndarray, offset: float, beam_size: int, found: list[dict],
                       language: str = "zh") -> list[dict]:
        """VAD regions of a second or more that no segment covers get one more attempt."""
        from faster_whisper.vad import VadOptions, get_speech_timestamps

        recovered = []
        for region in get_speech_timestamps(audio, VadOptions(min_silence_duration_ms=400)):
            start, end = offset + region["start"] / RATE, offset + region["end"] / RATE
            covered = sum(max(0.0, min(end, s["end"]) - max(start, s["start"])) for s in found)
            if end - start >= 1.0 and covered < 0.25 * (end - start):
                piece = audio[region["start"]:region["end"]]
                for segment in self._decode(piece, start, beam_size, language=language,
                                            vad_filter=False, initial_prompt=None):
                    if not segment["flags"]:
                        recovered.append({**segment, "recovered": True})
        return recovered
