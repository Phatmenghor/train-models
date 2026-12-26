"""Record checks, quality score, duplicate detection and cleaning.

The quality score is a rule-based heuristic (100, minus 40 per error and 10 per warning). It finds broken
data; it does not measure translation quality.
"""
from __future__ import annotations

import hashlib
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf

from shadow import config, media
from shadow.datasets import store
from shadow.evaluation import translation_checks
from shadow.text import chinese, khmer

ERRORS = {"missing_zh", "missing_km", "missing_text", "missing_audio", "missing_source", "missing_license",
          "missing_consent", "missing_speaker", "audio_unreadable", "audio_empty", "not_chinese", "not_khmer",
          "unsupported_language"}
# Khmer orthographic clusters per Chinese character; far outside this usually means misaligned pairs.
LENGTH_RATIO = (0.5, 6.0)
MIN_KHMER = 0.2  # below this share of Khmer letters the text is in another language
MIN_SECONDS, MAX_SECONDS, MIN_RATE = 0.5, 20.0, 16_000


def noise_estimate(path: Path) -> dict:
    """Noise floor and SNR estimate from 20 ms frames (10th and 95th percentile levels)."""
    levels = []
    with sf.SoundFile(path) as handle:
        rate = handle.samplerate
        for block in handle.blocks(blocksize=max(1, rate // 50), dtype="float32", always_2d=True):
            rms = float(np.sqrt(np.mean(block.astype("float64") ** 2)))
            levels.append(20 * np.log10(max(rms, 1e-6)))
    if not levels:
        return {"noise_floor_dbfs": None, "snr_db": None}
    floor, loud = np.percentile(levels, [10, 95])
    return {"noise_floor_dbfs": round(float(floor), 1), "snr_db": round(float(loud - floor), 1)}


def check_audio(path: Path) -> tuple[list[str], float | None]:
    if not path.is_file():
        return ["missing_audio"], None
    try:
        info = sf.info(str(path))
        stats = media.audio_stats(path)  # decodes every block, so truncated or corrupt data fails here
        noise = noise_estimate(path)
    except (RuntimeError, OSError, ValueError):
        return ["audio_unreadable"], None
    if not info.frames:
        return ["audio_empty"], 0.0
    issues = []
    duration = info.frames / info.samplerate
    if duration < MIN_SECONDS:
        issues.append("too_short")
    if duration > MAX_SECONDS:
        issues.append("too_long")
    if info.samplerate < MIN_RATE:
        issues.append("low_sample_rate")
    if stats["clipped_ratio"] > 0.001:
        issues.append("clipping")
    if stats["peak_dbfs"] < -30:
        issues.append("very_quiet")
    if noise["noise_floor_dbfs"] > -45 and noise["snr_db"] < 20:
        issues.append("noisy")
    return issues, round(duration, 3)


def check_record(item: dict, kind: str, root: Path) -> dict:
    """Return the fields to store: issues, score and (for audio) duration."""
    issues: list[str] = []
    duration = None
    for key in ("source", "license"):
        if not item[key].strip():
            issues.append(f"missing_{key}")
    text = item["km"].strip()
    if text and (share := khmer.khmer_ratio(text)) < 0.6:
        if kind == "asr":
            if not chinese.cjk_count(text):
                issues.append("unsupported_language")
        else:
            # Real Khmer news lines full of Latin names fall below 0.6, so those are only flagged.
            issues.append("not_khmer" if share < MIN_KHMER else "much_non_khmer")
    if kind != "translation":
        if kind == "voice":
            issues += [f"missing_{k}" for k in ("consent", "speaker") if not item[k].strip()]
        if not text:
            issues.append("missing_text")
        if item["audio"]:
            found, duration = check_audio(root / item["audio"])
            issues += found
        else:
            issues.append("missing_audio")
    else:
        zh = item["zh"].strip()
        issues += [f"missing_{k}" for k, v in (("zh", zh), ("km", text)) if not v]
        if zh and not chinese.cjk_count(zh):
            issues.append("not_chinese")
        if zh and text and chinese.cjk_count(zh):
            ratio = len(khmer.clusters(text.replace(" ", ""))) / chinese.cjk_count(zh)
            # Very short lines ("好" -> a polite phrase) swing widely, so only judge longer ones.
            if chinese.cjk_count(zh) >= 4 and not LENGTH_RATIO[0] <= ratio <= LENGTH_RATIO[1]:
                issues.append("length_ratio")
            issues += [flag for flag in translation_checks.check(zh, text) if flag not in issues and flag not in ("missing", "not_khmer")]  # judged above
    if any(i.startswith("near_duplicate") for i in item["issues"]):
        issues += [i for i in item["issues"] if i.startswith("near_duplicate")]
    errors = sum(i in ERRORS for i in issues)
    score = max(0, 100 - 40 * errors - 10 * (len(issues) - errors))
    result = {"issues": issues, "score": score}
    if duration is not None:
        result["duration"] = duration
    return result


def blocking(item: dict) -> bool:
    return any(issue in ERRORS for issue in item["issues"])


def revalidate(record_id: int) -> None:
    item = store.record(record_id)
    kind = store.get(item["dataset"])["kind"]
    store.update(record_id, **check_record(item, kind, store.directory(item["dataset"])))


def _strip(text: str) -> str:
    """Ignore spacing, case and punctuation. An explicit list, because \\W would also drop Khmer vowel signs."""
    return re.sub(r"[\s。，、！？!?,.;:\-\"'“”‘’…()（）។៕៖]+", "", text).lower()


def _grams(text: str, size: int) -> set[str]:
    return {text[i:i + size] for i in range(max(1, len(text) - size + 1))} if text else set()


def _jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a or b else 1.0


def find_duplicates(name: str, threshold: float = 0.8, check=lambda: None) -> dict:
    """Mark exact duplicates (`dup_of`, excluded from versions) and flag near duplicates for review.

    Near duplicates: character n-gram Jaccard >= threshold on both sides. Candidates come from prefix
    filtering on the Khmer trigrams (two sets that similar must share one of their rarest grams), so none
    are missed on that side. Lines with fewer than 8 trigrams are too short to judge.
    """
    kind = store.get(name)["kind"]
    seen: dict[str, int] = {}
    kept: dict[int, tuple[str, str, int]] = {}  # text only: gram sets for every line would not fit in RAM
    index: dict[str, list[int]] = defaultdict(list)
    frequency: dict[str, int] = defaultdict(int)
    for item in store.iter_records(name):
        for gram in _grams(_strip(item["km"]), 3):
            frequency[gram] += 1
    exact = near = 0
    changes: list[tuple[int, dict]] = []
    for count, item in enumerate(store.iter_records(name)):
        if count % 1000 == 0:
            check()
        first = _strip(item["zh"]) if kind == "translation" else (item["audio_sha"] or item["audio"])
        second = _strip(item["km"])
        key = hashlib.sha256(f"{first}\x00{second}".encode()).hexdigest()
        issues = [i for i in item["issues"] if not i.startswith("near_duplicate")]
        dup_of = seen.get(key) if item["status"] != "rejected" else None
        if dup_of:
            exact += 1
        elif item["status"] != "rejected":
            seen[key] = item["id"]
            grams = _grams(second, 3) if kind == "translation" else set()
            size = len(grams)
            if size >= 8:
                prefix = sorted(grams, key=lambda g: (frequency[g], g))[:size - math.ceil(threshold * size) + 1]
                candidates = {o for g in prefix for o in index.get(g, ())
                              if threshold * size <= kept[o][2] <= size / threshold}
                for other in sorted(candidates):
                    if (_jaccard(grams, _grams(kept[other][1], 3)) >= threshold
                            and _jaccard(_grams(first, 2), _grams(kept[other][0], 2)) >= threshold):
                        issues.append(f"near_duplicate:{other}")
                        near += 1
                        break
                kept[item["id"]] = (first, second, size)
                for gram in prefix:
                    index[gram].append(item["id"])
        if dup_of != item["dup_of"] or issues != item["issues"]:
            changes.append((item["id"], {"dup_of": dup_of, "issues": issues}))
    store.update_many(changes)
    return {"exact_duplicates": exact, "near_duplicates": near}


def clean_record(item: dict, kind: str) -> dict:
    """Unicode and punctuation normalization; returns only the changed fields."""
    changes = {}
    # A Chinese ASR transcript is left as published: rewriting it would change the reference.
    km = item["km"] if kind == "asr" and chinese.cjk_count(item["km"]) else khmer.normalize(item["km"])
    zh = chinese.normalize(item["zh"]) if kind == "translation" and item["zh"].strip() else item["zh"]
    if km != item["km"]:
        changes["km"] = km
    if zh != item["zh"]:
        changes["zh"] = zh
    if changes and item["original"] is None:
        changes["original"] = {"zh": item["zh"], "km": item["km"]}
    return changes


def file_sha(path: Path) -> str:
    return config.sha256_file(path)
