"""Mandarin transcript cleanup and ASR hallucination screening (no model needed)."""
from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

# Phrases Whisper commonly emits over silence or music: subtitle-site credits and channel outros.
KNOWN_HALLUCINATIONS = (
    "字幕由", "字幕提供", "字幕志愿者", "请不吝点赞", "订阅转发", "打赏支持", "明镜与点点栏目",
    "谢谢观看", "感谢观看", "下集再见", "中文字幕", "Amara.org", "优优独播剧场",
)
# A subtitle-credit watermark ("字幕by…") is never dialogue, so these lines are dropped, not just flagged.
_SUBTITLE_CREDIT = re.compile(r"^字幕\s*(?:by|[::：]|志愿者|由.{0,30}(?:提供|制作|社区|字幕组|amara))", re.IGNORECASE)
_CJK = re.compile(r"[㐀-䶿一-鿿]")


@lru_cache(maxsize=1)
def _converter():
    from opencc import OpenCC

    return OpenCC("t2s")


def cjk_count(text: str) -> int:
    return len(_CJK.findall(text))


def normalize(text: str) -> str:
    """NFKC, traditional -> simplified, full-width punctuation between Chinese characters."""
    text = unicodedata.normalize("NFKC", text).strip()
    text = _converter().convert(text)
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"(?<=[一-鿿])\s+(?=[一-鿿])", "，", text)
    if cjk_count(text):
        text = text.translate(str.maketrans({",": "，", "?": "？", "!": "！", ":": "：", ";": "；"}))
        text = re.sub(r"(?<=[一-鿿])\.(?!\d)", "。", text)
        text = re.sub(r"[，、]+(?=[。？！])", "", text).rstrip("，、")  # never "，。"
        if text[-1:] not in tuple("。？！…”」"):
            text += "。"
    return text


def is_subtitle_credit(text: str) -> bool:
    return bool(_SUBTITLE_CREDIT.match(text.strip()))


def is_repetitive(text: str, min_repeats: int = 4) -> bool:
    compact = re.sub(r"[\s，。！？、,.!?]", "", text)
    return bool(re.search(r"(.{1,8}?)\1{%d,}" % (min_repeats - 1), compact)) and len(compact) >= 8


def screen(text: str, duration: float, avg_logprob: float | None = None,
           no_speech_prob: float | None = None, compression_ratio: float | None = None) -> list[str]:
    """Return reasons to distrust a transcribed segment; empty means it passed."""
    flags = []
    if not text.strip():
        return ["empty"]
    if any(phrase in text for phrase in KNOWN_HALLUCINATIONS):
        flags.append("known_hallucination_phrase")
    if is_repetitive(text) or (compression_ratio or 0) > 2.4:
        flags.append("repetition")
    if (no_speech_prob or 0) > 0.6 and (avg_logprob or 0) < -0.8:
        flags.append("probably_no_speech")
    elif avg_logprob is not None and avg_logprob < -1.0:
        flags.append("low_confidence")
    if duration > 0 and cjk_count(text) / duration > 9:
        flags.append("impossible_speaking_rate")
    return flags
