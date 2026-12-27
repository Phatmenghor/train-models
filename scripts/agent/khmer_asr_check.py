#!/usr/bin/env python3
"""Listen back to Khmer speech with two Khmer recognisers and report the character error rate (CER).

Evidence about pronunciation and missing words only: a recogniser's own errors are in the number, so run it on
real recordings first (that is the floor), and do not treat a low rate as natural speech.
Usage: khmer_asr_check.py list.jsonl   (each line {"audio": path, "text": Khmer}); paths relative to the file.
Models are looked for under data/experiments/voices (SHADOW_VOICES overrides).
"""
import json
import os
import statistics
import sys
import unicodedata
from pathlib import Path

import numpy as np
import soundfile as sf

VOICES = Path(os.environ.get("SHADOW_VOICES", Path(__file__).resolve().parents[2] / "data/experiments/voices"))


def letters(text: str) -> str:
    """Only what is pronounced: Khmer letters and signs, digits and Latin letters; no spaces or punctuation."""
    kept = (c for c in unicodedata.normalize("NFC", text) if unicodedata.category(c)[0] in "LMN")
    return "".join(kept).lower()


def cer(truth: str, heard: str) -> float:
    truth, heard = letters(truth), letters(heard)
    row = list(range(len(heard) + 1))
    for i, a in enumerate(truth, 1):
        previous, row[0] = row[0], i
        for j, b in enumerate(heard, 1):
            previous, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, previous + (a != b))
    return row[-1] / max(1, len(truth))


def load(path) -> "np.ndarray":
    """16 kHz mono. Read directly: the installed PyAV does not match faster-whisper's own decoder."""
    from scipy.signal import resample_poly

    audio, rate = sf.read(path, dtype="float32", always_2d=True)
    return resample_poly(audio.mean(axis=1), 16000, rate).astype(np.float32)


def phanith(paths):
    from faster_whisper import WhisperModel

    model = WhisperModel(str(VOICES / "asr-phanith-small-km"), device="cpu", compute_type="int8", cpu_threads=8)
    for path in paths:
        yield "".join(s.text for s in model.transcribe(load(path), language="km", beam_size=1, temperature=0.0,
                                                       without_timestamps=True, max_new_tokens=200,
                                                       condition_on_previous_text=False)[0])


def sengtha(paths):
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    folder = VOICES / "asr-sengtha-base-km"
    processor = WhisperProcessor.from_pretrained(folder, local_files_only=True)
    model = WhisperForConditionalGeneration.from_pretrained(folder, local_files_only=True).eval()
    for path in paths:
        audio = load(path)
        features = processor(audio, sampling_rate=16000, return_tensors="pt").input_features
        with torch.no_grad():
            tokens = model.generate(features, max_new_tokens=220)
        yield processor.batch_decode(tokens, skip_special_tokens=True)[0]


def main(listing: str) -> dict:
    os.environ["HF_HUB_OFFLINE"] = "1"
    base = Path(listing).resolve().parent
    items = [json.loads(line) for line in Path(listing).read_text(encoding="utf-8").splitlines() if line.strip()]
    paths = [base / item["audio"] for item in items]
    report = {}
    for name, listen in (("phanith-small", phanith), ("sengtha-base", sengtha)):
        rates = [cer(item["text"], heard) for item, heard in zip(items, listen(paths))]
        report[name] = {"clips": len(rates), "median_cer": round(statistics.median(rates), 3),
                        "mean_cer": round(statistics.mean(rates), 3), "worse_than_30_percent": sum(r > 0.3 for r in rates),
                        "per_clip": [round(r, 3) for r in rates]}
    return report


if __name__ == "__main__":
    print(json.dumps(main(sys.argv[1]), ensure_ascii=False))
