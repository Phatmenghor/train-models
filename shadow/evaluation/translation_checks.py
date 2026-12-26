"""Rule-based checks on a Khmer translation. These catch broken output, not bad meaning."""
from __future__ import annotations

import re

from shadow.text import chinese, khmer

_DIGITS = str.maketrans("០១២៣៤៥៦៧៨៩", "0123456789")
# Spoken rate of the local Khmer voices, used before any audio exists: median of 160 synthesized movie
# lines on 2026-12-26 was 5.8 clusters a second (9.0, assumed before, under-estimated length by 1.5x).
CLUSTERS_PER_SECOND = 6.0


def estimated_seconds(text: str) -> float:
    return len(khmer.clusters(text.replace(" ", ""))) / CLUSTERS_PER_SECOND


def _numbers_lost(source: str, target: str) -> bool:
    """Compare digits, skipping figures that are legitimately rewritten in another unit."""
    # 1100万 is "11 million", 20世纪30年代 is "the 1930s": the digits change, the value does not.
    source = re.sub(r"[\d.,]+\s*(?:多|余)?(?:亿|万|世纪|年代)", " ", source)
    joined = re.sub(r"(?<=\d),(?=\d{3}\b)", "", target.translate(_DIGITS))
    got = re.findall(r"\d+", joined)
    wanted = re.findall(r"\d+", re.sub(r"(?<=\d),(?=\d{3}\b)", "", source))
    return any(number not in got and khmer.number_to_words(int(number)) not in target for number in wanted)


def check(source: str, target: str, duration: float | None = None) -> list[str]:
    """Return problem flags for one line; empty means no rule was broken."""
    if not target.strip():
        return ["missing"]
    flags = []
    if chinese.cjk_count(target):
        flags.append("untranslated_chinese")
    if re.search(r"[\u0E00-\u0E7F]", target):
        flags.append("foreign_script")
    if khmer.khmer_ratio(target) < 0.6:
        flags.append("not_khmer")
    units = khmer.clusters(target.replace(" ", ""))
    if re.search(r"(.{2,12}?)\1{3,}", target.replace(" ", "")):
        flags.append("repetition")
    if len(units) > max(30, 6 * max(1, chinese.cjk_count(source))):
        flags.append("suspiciously_long")
    if _numbers_lost(source, target):
        flags.append("number_lost")
    if duration and estimated_seconds(target) > duration * 1.35 + 0.4:
        flags.append("too_long_for_timing")
    return flags


def duplicate_neighbours(pairs: list[tuple[str, str]]) -> list[int]:
    """Indexes whose translation repeats the previous line although the source differs."""
    return [i for i in range(1, len(pairs))
            if pairs[i][1] and pairs[i][1] == pairs[i - 1][1] and pairs[i][0] != pairs[i - 1][0]]
