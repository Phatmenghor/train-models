"""Mandarin speech recognition with faster-whisper (CTranslate2), chunked for long recordings."""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import soundfile as sf

from shadow import config, registry
from shadow.components.base import Component
from shadow.text import chinese

RATE = 16_000
CHUNK_SECONDS = 600
PROMPT = "以下是普通话的电影对白。"
# Word-timestamp repair: Whisper can pin a line's first word to the end of the previous speech.
DISPLACED_GAP_SECONDS = 1.0
DISPLACED_MAX_WORDS = 2
DISPLACED_MAX_SPEECH = 0.5
DISPLACED_MAX_SECONDS = 0.35
MAX_LINE_SECONDS = 7.0
MIN_LINE_SECONDS = 1.0
SPLIT_PAUSE_SECONDS = 0.5
SILENT_GAP_SECONDS = 3.0


def speech_regions(audio: np.ndarray, offset: float) -> list[tuple[float, float]]:
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    options = VadOptions(min_silence_duration_ms=300, speech_pad_ms=100)
    return [(offset + r["start"] / RATE, offset + r["end"] / RATE)
            for r in get_speech_timestamps(audio, options)]


def quiet_speech_regions(audio: np.ndarray, window: float = 20.0, step: float = 15.0,
                         threshold: float = 0.5) -> list[tuple[int, int]]:
    """Speech found by voice detection run over short windows, as merged (start, end) sample ranges.

    Over a whole film the detector's running state can miss quiet or overlapping dialogue that it finds
    when the same passage is examined on its own.
    """
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    options = VadOptions(threshold=threshold, neg_threshold=max(threshold - 0.15, 0.01), min_silence_duration_ms=400)
    found = []
    for begin in range(0, len(audio), int(step * RATE)):
        piece = audio[begin:begin + int(window * RATE)]
        found += [(begin + r["start"], begin + r["end"]) for r in get_speech_timestamps(piece, options)]
    return merge_ranges(found, int(0.4 * RATE))


def merge_ranges(ranges: list[tuple[int, int]], gap: int) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    for start, end in sorted(ranges):
        if merged and start - merged[-1][1] <= gap:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


# Models that have an MLX copy beside them (`<id>-mlx`), best first.
MLX_MODELS = ("asr-whisper-large-v3-turbo", "asr-whisper-small")


def mlx_runtime(model_id: str) -> tuple[str, Path] | None:
    """(interpreter, model folder) when this Mac can run Whisper on its GPU, else None and faster-whisper runs.

    SHADOW_ASR_BACKEND=faster forces the CPU engine."""
    if os.environ.get("SHADOW_ASR_BACKEND") == "faster" or model_id not in MLX_MODELS:
        return None
    python = Path(os.environ.get("SHADOW_MLX_WHISPER_PYTHON")
                  or config.ROOT / "data" / "experiments" / "asr" / "venv-mlx-whisper" / "bin" / "python")
    model = config.MODELS / f"{model_id}-mlx"
    weights = any((model / name).is_file() for name in ("weights.safetensors", "weights.npz"))
    return (str(python), model) if python.is_file() and weights else None


class MlxWhisper:
    """The faster-whisper calls used here, answered by a worker on the Apple GPU.

    MLX Whisper has no voice detection or beam search: silence is cut out with the same detector
    faster-whisper uses, and decoding is greedy."""

    def __init__(self, python: str, model: Path):
        worker = Path(__file__).with_name("whisper_mlx_worker.py")
        self.child = subprocess.Popen([python, "-I", "-u", str(worker), str(model.resolve())], text=True,
                                      encoding="utf-8", stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                      env={**os.environ, "HF_HUB_OFFLINE": "1"})
        try:
            self._reply()
        except BaseException:
            self.close()
            raise

    def _reply(self) -> dict:
        line = self.child.stdout.readline()
        reply = json.loads(line) if line else {"error": f"worker exited with status {self.child.poll()}"}
        if not reply.get("ok"):
            raise RuntimeError(f"MLX Whisper failed: {reply.get('error')}")
        return reply

    def transcribe(self, audio: np.ndarray, *, language, task, word_timestamps, vad_filter, vad_parameters=None,
                   condition_on_previous_text, initial_prompt, temperature=None, beam_size=None):
        from faster_whisper.vad import VadOptions, collect_chunks, get_speech_timestamps

        original = None
        if vad_filter:
            speech = get_speech_timestamps(audio, VadOptions(**(vad_parameters or {})))
            if not speech:
                return [], None
            original = speech
            audio = np.concatenate(collect_chunks(audio, speech)[0])
        options = {"language": language, "task": task, "word_timestamps": word_timestamps,
                   "condition_on_previous_text": condition_on_previous_text, "initial_prompt": initial_prompt}
        if temperature is not None:
            options["temperature"] = list(temperature)
        with tempfile.TemporaryDirectory() as folder:
            np.save(Path(folder) / "audio.npy", audio.astype("float32"))
            self.child.stdin.write(json.dumps({"audio": str(Path(folder) / "audio.npy"), "options": options}) + "\n")
            self.child.stdin.flush()
            segments = self._reply()["segments"]
        if original is not None:
            restore_times(segments, original)
        return [SimpleNamespace(**{**s, "words": [SimpleNamespace(**w) for w in s["words"]]}) for s in segments], None

    def close(self) -> None:
        try:
            self.child.stdin.close()
            self.child.wait(timeout=10)
        except (OSError, subprocess.TimeoutExpired):
            self.child.kill()
            self.child.wait()
        finally:
            self.child.stdout.close()


def restore_times(segments: list[dict], speech: list[dict]) -> None:
    """Turn times in the silence-free audio back into times in the original."""
    pieces, position = [], 0
    for region in speech:
        length = region["end"] - region["start"]
        pieces.append((position / RATE, (position + length) / RATE, (region["start"] - position) / RATE))
        position += length

    def moved(time: float, end: bool) -> float:
        for first, last, shift in pieces:
            if time < last or (end and time <= last):
                return time + shift
        return time + pieces[-1][2]

    for segment in segments:
        for item in (segment, *segment["words"]):
            # A word belongs to the piece its middle is in; both ends move by that piece's shift.
            middle = (item["start"] + item["end"]) / 2
            shift = moved(middle, False) - middle
            item["start"], item["end"] = item["start"] + shift, item["end"] + shift


def _speech_share(start: float, end: float, speech: list[tuple[float, float]]) -> float:
    covered = sum(max(0.0, min(end, b) - max(start, a)) for a, b in speech)
    return covered / max(end - start, 0.001)


def move_displaced_words(segment: dict, speech: list[tuple[float, float]]) -> dict:
    """Move leading words that sit in silence, far before the rest of their line, next to the line."""
    words = segment.get("words") or []
    for count in range(min(DISPLACED_MAX_WORDS, len(words) - 1), 0, -1):
        head, following = words[:count], words[count]
        if following["start"] - head[-1]["end"] <= DISPLACED_GAP_SECONDS:
            continue
        spoken = sum(w["end"] - w["start"] for w in head)
        if any(_speech_share(w["start"], w["end"], speech) >= DISPLACED_MAX_SPEECH for w in head):
            continue
        length = min(spoken, DISPLACED_MAX_SECONDS * count)
        new_start = following["start"] - length
        new_start = max(new_start, head[-1]["end"])
        step = (following["start"] - new_start) / count
        moved = [{**w, "start": round(new_start + i * step, 3), "end": round(new_start + (i + 1) * step, 3)}
                 for i, w in enumerate(head)]
        return {**segment, "start": moved[0]["start"], "words": moved + words[count:],
                "timing_repaired_from": segment["start"]}
    return segment


def _bare(text: str) -> str:
    return "".join(ch for ch in text if ch.isalnum())


def _break_rank(word: dict, following: dict) -> int:
    """How natural a cut after `word` is: sentence end, then a pause, then a comma; 0 means none."""
    text = word["word"].strip()
    if text.endswith(("。", "？", "！", "?", "!", ".")):
        return 3
    if following["start"] - word["end"] >= SPLIT_PAUSE_SECONDS:
        return 2
    return 1 if text.endswith(("，", ",", "；", ";")) else 0


def split_long_segment(segment: dict) -> list[dict]:
    """Cut a monologue into dubbable lines at its own word timestamps; without a natural break it stays whole."""
    words = segment.get("words") or []
    if segment["end"] - segment["start"] <= MAX_LINE_SECONDS or len(words) < 2:
        return [segment]
    middle = (segment["start"] + segment["end"]) / 2
    cuts = [(rank, -abs(words[i]["end"] - middle), i + 1) for i in range(len(words) - 1)
            if (rank := _break_rank(words[i], words[i + 1]))
            and words[i]["end"] - segment["start"] >= MIN_LINE_SECONDS
            and segment["end"] - words[i + 1]["start"] >= MIN_LINE_SECONDS]
    if not cuts:
        return [segment]
    index = max(cuts)[2]
    parts = []
    for part in (words[:index], words[index:]):
        text = chinese.normalize("".join(w["word"] for w in part))
        parts.append({**segment, "start": part[0]["start"], "end": part[-1]["end"], "words": part, "zh": text})
    return [line for part in parts for line in split_long_segment(part)]


def split_at_silences(segment: dict) -> list[dict]:
    """Two utterances joined across seconds of silence are two lines, however short either one is.

    Left joined, the line also hides any speech in the gap from the missed-speech pass.
    """
    words = segment.get("words") or []
    cuts = [i + 1 for i in range(len(words) - 1) if words[i + 1]["start"] - words[i]["end"] >= SILENT_GAP_SECONDS]
    if not cuts:
        return [segment]
    parts = [words[a:b] for a, b in zip([0, *cuts], [*cuts, len(words)])]
    return [{**segment, "start": part[0]["start"], "end": part[-1]["end"], "words": part,
             "zh": chinese.normalize("".join(w["word"] for w in part))} for part in parts]


def merge_degenerate_repeats(segments: list[dict], speech: list[tuple[float, float]]) -> list[dict]:
    """Fold Whisper's repetition artifacts (zero-length words, near-zero probability, same text as the
    line just before) into that line. Repeats with real timing and confidence are left alone."""
    merged: list[dict] = []
    for segment in segments:
        words = segment.get("words") or []
        previous = merged[-1] if merged else None
        if (previous and words and _bare(segment["zh"]) == _bare(previous["zh"])
                and segment["start"] - previous["end"] < 0.3 and words[0]["probability"] < 0.05
                and segment["end"] - segment["start"] < 0.5
                and any(w["end"] - w["start"] <= 0.01 for w in words)):
            voiced = [b for a, b in speech if a < segment["end"] and b > segment["start"]]
            end = max(previous["end"], min(segment["end"], max(voiced, default=previous["end"])))
            merged[-1] = {**previous, "end": round(end, 3),
                          "merged_repeats": previous.get("merged_repeats", 0) + 1}
            continue
        merged.append(segment)
    return merged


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
        if runtime := mlx_runtime(self.model_id):
            return MlxWhisper(*runtime)
        from faster_whisper import WhisperModel

        return WhisperModel(str(registry.path_of(self.model_id)), device=self.device,
                            compute_type=self.compute_type, cpu_threads=self.threads, local_files_only=True)

    def unload(self) -> None:
        if isinstance(self._model, MlxWhisper):
            self._model.close()
        super().unload()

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
            speech = speech_regions(audio, offset)
            chunk: list[dict] = []
            for segment in self._decode(audio, offset, beam_size, language=lang):
                if segment["flags"]:
                    segment = self._retry(audio, segment, offset, beam_size, language=lang)
                # Repaired before the missed-speech pass: a stretched line would hide untranscribed speech.
                segment = move_displaced_words(segment, speech)
                chunk.append(segment)
                if progress:
                    progress((index + min(1.0, (segment["end"] - offset) / (len(audio) / RATE))) / len(bounds))
            chunk = merge_degenerate_repeats(chunk, speech)
            if lang == "zh":
                chunk = [line for s in chunk for line in split_at_silences(s)]
            results.extend(chunk)
            results.extend(self._missed_speech(audio, offset, beam_size, results, language=lang))
        results = [line for s in results if not chinese.is_subtitle_credit(s["zh"])
                   for line in (split_long_segment(s) if lang == "zh" else [s])]
        results.sort(key=lambda s: s["start"])
        for number, segment in enumerate(results, 1):
            segment["id"] = number
        return results

    def _missed_speech(self, audio: np.ndarray, offset: float, beam_size: int, found: list[dict],
                       language: str = "zh") -> list[dict]:
        """Speech of a second or more that no segment covers gets one more attempt."""
        recovered: list[dict] = []
        for first, last in quiet_speech_regions(audio):
            start, end = offset + first / RATE, offset + last / RATE
            covered = sum(max(0.0, min(end, s["end"]) - max(start, s["start"])) for s in found)
            if end - start >= 1.0 and covered < 0.25 * (end - start):
                piece = audio[first:last]
                for segment in self._decode(piece, start, beam_size, language=language,
                                            vad_filter=False, initial_prompt=None):
                    segment = move_displaced_words(segment, speech_regions(piece, start))
                    if not segment["flags"]:
                        recovered.append({**segment, "recovered": True})
        return recovered
