"""Automatic metrics. Each needs real references or real audio; nothing is estimated in their absence."""
from __future__ import annotations

import unicodedata
from pathlib import Path

import soundfile as sf

from shadow import media
from shadow.datasets.validate import noise_estimate
from shadow.text import khmer


def translation_metrics(hypotheses: list[str], references: list[str]) -> dict:
    """chrF and BLEU over characters: Khmer has no reliable word spacing, so word BLEU would be meaningless."""
    if not references or len(hypotheses) != len(references):
        raise ValueError("Need the same non-zero number of hypotheses and references")
    from sacrebleu.metrics import BLEU, CHRF

    hyp = [khmer.normalize(t) for t in hypotheses]
    ref = [khmer.normalize(t) for t in references]
    return {"chrf": round(CHRF().corpus_score(hyp, [ref]).score, 2),
            "bleu_char": round(BLEU(tokenize="char").corpus_score(hyp, [ref]).score, 2), "lines": len(ref)}


def character_error_rate(hypotheses: list[str], references: list[str]) -> float:
    """CER ignoring spaces, punctuation, case, width and invisible characters (Khmer text often holds
    zero-width spaces); works for Chinese and Khmer ASR."""
    if not references or len(hypotheses) != len(references):
        raise ValueError("Need the same non-zero number of hypotheses and references")
    import jiwer

    def strip(text: str) -> str:
        text = unicodedata.normalize("NFKC", text).lower()
        return "".join(c for c in text if unicodedata.category(c)[0] not in "PZC")

    pairs = [(strip(r), strip(h)) for h, r in zip(hypotheses, references)]
    pairs = [p for p in pairs if p[0]]
    if not pairs:
        raise ValueError("Every reference is empty")
    return round(jiwer.cer([r for r, _ in pairs], [h for _, h in pairs]), 4)


def _best_mapping(overlap: dict[tuple[str, str], float]) -> float:
    """Largest total overlap over one-to-one speaker mappings (bitmask search over the smaller side)."""
    refs, hyps = sorted({r for r, _ in overlap}), sorted({h for _, h in overlap})
    swap = len(hyps) > len(refs)
    rows, columns = (hyps, refs) if swap else (refs, hyps)
    if len(columns) > 18:
        raise ValueError("Diarization scoring supports at most 18 speakers on the smaller side")
    best = {0: 0.0}
    for row in rows:
        step = dict(best)
        for mask, total in best.items():
            for index, column in enumerate(columns):
                if mask >> index & 1:
                    continue
                gain = total + overlap.get((column, row) if swap else (row, column), 0.0)
                key = mask | 1 << index
                if gain > step.get(key, -1.0):
                    step[key] = gain
        best = step
    return max(best.values())


def diarization_error_rate(reference: list[dict], hypothesis: list[dict]) -> dict:
    """NIST-style DER = (missed + false alarm + confusion) / reference speech, no forgiveness collar.

    Segments are {start, end, speaker}; overlapping speech is counted per speaker.
    """
    edges = sorted({t for s in [*reference, *hypothesis] for t in (float(s["start"]), float(s["end"]))})
    speech = missed = false_alarm = paired = 0.0
    overlap: dict[tuple[str, str], float] = {}
    for start, end in zip(edges, edges[1:]):
        middle, length = (start + end) / 2, end - start
        ref, hyp = ({str(s["speaker"]) for s in segments if float(s["start"]) <= middle < float(s["end"])}
                    for segments in (reference, hypothesis))
        speech += len(ref) * length
        missed += max(0, len(ref) - len(hyp)) * length
        false_alarm += max(0, len(hyp) - len(ref)) * length
        paired += min(len(ref), len(hyp)) * length
        for r in ref:
            for h in hyp:
                overlap[r, h] = overlap.get((r, h), 0.0) + length
    if not speech:
        raise ValueError("The reference has no speech")
    confusion = max(0.0, paired - (_best_mapping(overlap) if overlap else 0.0))
    return {"der": round((missed + false_alarm + confusion) / speech, 4), "missed_s": round(missed, 3),
            "false_alarm_s": round(false_alarm, 3), "confusion_s": round(confusion, 3),
            "reference_speech_s": round(speech, 3)}


def audio_metrics(path: Path) -> dict:
    info = sf.info(str(path))
    return {"seconds": round(info.frames / info.samplerate, 3), "sample_rate": info.samplerate,
            **media.audio_stats(path), **noise_estimate(path)}
