"""Khmer normalization, number/date verbalization and safe line/sentence splitting."""
from __future__ import annotations

import json
import os
import re
import unicodedata
from pathlib import Path

_KHMER = re.compile(r"[ក-៿]")
_DIGITS = str.maketrans("០១២៣៤៥៦៧៨៩", "0123456789")
_ONES = ["សូន្យ", "មួយ", "ពីរ", "បី", "បួន", "ប្រាំ", "ប្រាំមួយ", "ប្រាំពីរ", "ប្រាំបី", "ប្រាំបួន"]
_TENS = {1: "ដប់", 2: "ម្ភៃ", 3: "សាមសិប", 4: "សែសិប", 5: "ហាសិប", 6: "ហុកសិប", 7: "ចិតសិប",
         8: "ប៉ែតសិប", 9: "កៅសិប"}
_PLACES = ((100_000, "សែន"), (10_000, "ម៉ឺន"), (1_000, "ពាន់"), (100, "រយ"))
_MONTHS = ["មករា", "កុម្ភៈ", "មីនា", "មេសា", "ឧសភា", "មិថុនា", "កក្កដា", "សីហា", "កញ្ញា", "តុលា",
           "វិច្ឆិកា", "ធ្នូ"]
# One orthographic cluster: base + any subscripts, vowels and signs. Splitting inside one corrupts the script.
_CLUSTER = re.compile(r"[ក-ឳ](?:្[ក-ឳ]|[឴-៑៝])*|.", re.DOTALL)
_AMOUNT = r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?"
_CURRENCY_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(rf"(?<!\w)(?:USD|\$)\s*({_AMOUNT})"), r"\1 ដុល្លារ"),
    (re.compile(rf"({_AMOUNT})\s*(?:\$|USD\b)"), r"\1 ដុល្លារ"),
    (re.compile(rf"¥\s*({_AMOUNT})"), r"\1 យន់"),
    (re.compile(rf"({_AMOUNT})\s*¥"), r"\1 យន់"),
    (re.compile(rf"៛\s*({_AMOUNT})"), r"\1 រៀល"),
    (re.compile(rf"({_AMOUNT})\s*៛"), r"\1 រៀល"),
    (re.compile(r"\bUSD\b"), "ដុល្លារ"),
    (re.compile(r"\$"), "ដុល្លារ"),
    (re.compile(r"¥"), "យន់"),
    (re.compile(r"៛"), "រៀល"),
)


# Words commonly doubled with the repetition sign ៗ; voices cannot pronounce the sign itself.
_REPEATED_WORDS = ("ម្តង", "ម្ដង", "ខ្លះ", "ថ្ងៃ", "ផ្សេង", "តូច", "ធំ", "យូរ", "ញឹក", "ខ្លាំង", "ល្អ", "យឺត",
                   "ច្រើន", "ឆាប់", "ស្រាល", "ដដែល", "រាល់", "បន្តិច")


def expand_repetition(text: str) -> str:
    """Say the doubled word twice. A word this cannot identify is said once: a short token is repeated,
    a long unspaced phrase just loses the sign."""
    def expand(match: re.Match) -> str:
        phrase = match[1]
        for word in _REPEATED_WORDS:
            if phrase.endswith(word):
                return phrase + word
        return phrase + phrase if len(_CLUSTER.findall(phrase)) <= 3 else phrase

    return re.sub(r"([ក-៓]+)\s*ៗ", expand, text).replace("ៗ", "")


def khmer_ratio(text: str) -> float:
    letters = [c for c in text if c.isalpha() or _KHMER.match(c)]
    return sum(1 for c in letters if _KHMER.match(c)) / len(letters) if letters else 0.0


def clusters(text: str) -> list[str]:
    return _CLUSTER.findall(text)


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = text.replace("​", "").replace("‌", "")
    text = text.replace("េី", "ើ").replace("េា", "ោ")  # typed as two vowel signs
    text = re.sub(r"(។)\1+", r"\1", text)
    text = re.sub(r"\s+", " ", text)
    return re.sub(r"\s+([។៕?!,])", r"\1", text).strip()


def number_to_words(value: int) -> str:
    if value < 0:
        return "ដក" + number_to_words(-value)
    if value >= 1_000_000:
        millions, rest = divmod(value, 1_000_000)
        return number_to_words(millions) + "លាន" + (number_to_words(rest) if rest else "")
    for size, word in _PLACES:
        if value >= size:
            count, rest = divmod(value, size)
            return number_to_words(count) + word + (number_to_words(rest) if rest else "")
    if value >= 10:
        tens, ones = divmod(value, 10)
        return _TENS[tens] + (_ONES[ones] if ones else "")
    return _ONES[value]


def _date(match: re.Match) -> str:
    day, month, year = int(match[1]), int(match[2]), int(match[3])
    if not (1 <= day <= 31 and 1 <= month <= 12):
        return match[0]
    return f"ថ្ងៃទី{number_to_words(day)} ខែ{_MONTHS[month - 1]} ឆ្នាំ{number_to_words(year)}"


def _number(match: re.Match) -> str:
    whole, _, fraction = match[0].replace(",", "").partition(".")
    words = number_to_words(int(whole))
    if fraction:
        words += "ក្បៀស" + "".join(_ONES[int(d)] for d in fraction)
    return words


def load_pronunciation_dict(path: Path | None = None) -> dict[str, str]:
    """Load an optional local Khmer pronunciation dictionary JSON mapping."""
    target = (
        Path(path)
        if path is not None
        else Path(os.environ.get("SHADOW_DATA", "data")) / "config" / "khmer_pronunciation.json"
    )
    if not target.is_file():
        return {}
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {str(k): str(v) for k, v in data.items() if k and isinstance(v, str)}


def apply_pronunciation(text: str, dictionary: dict[str, str] | None = None) -> str:
    """Replace foreign terms, names and abbreviations cleanly while preserving Khmer clusters."""
    mapping = load_pronunciation_dict() if dictionary is None else dictionary
    if not text or not mapping:
        return text
    cleaned = {str(k): str(v) for k, v in mapping.items() if k}
    if not cleaned:
        return text
    parts: list[str] = []
    for key in sorted(cleaned, key=len, reverse=True):
        prefix = ""
        if key[0].isascii() and key[0].isalnum():
            prefix = r"(?<![A-Za-z0-9])"
        elif "\u1780" <= key[0] <= "\u17b3":
            prefix = r"(?<!្)"
        suffix = ""
        if key[-1].isascii() and key[-1].isalnum():
            suffix = r"(?![A-Za-z0-9])"
        elif "\u1780" <= key[-1] <= "\u17dd":
            suffix = r"(?![្឴-៑៝])"
        parts.append(f"{prefix}{re.escape(key)}{suffix}")
    pattern = re.compile("|".join(parts))
    return pattern.sub(lambda match: cleaned[match.group(0)], text)


def _normalize_currencies(text: str) -> str:
    for pattern, replacement in _CURRENCY_RULES:
        text = pattern.sub(replacement, text)
    return text


def _normalize_pauses(text: str) -> str:
    text = text.replace("。", "។").replace("！", "!").replace("？", "?")
    text = re.sub(r"…|\.{2,}|[—–]|[;:,，、؛]", ", ", text)
    text = re.sub(r'["«»“”‘’「」『』()\[\]]', " ", text)
    text = re.sub(r"(?:,\s*){2,}", ", ", text)
    return normalize(text)


def verbalize(text: str, pronunciations: dict[str, str] | None = None) -> str:
    """Prepare text for speech synthesis: apply pronunciation fixes, currencies, dates, numbers, and pauses."""
    text = apply_pronunciation(text, pronunciations)
    text = expand_repetition(normalize(text)).translate(_DIGITS)
    text = _normalize_currencies(text)
    text = re.sub(r"\b(\d{1,2})[/-](\d{1,2})[/-](\d{4})\b", _date, text)
    text = re.sub(r"(\d+(?:\.\d+)?)\s*%", lambda m: _number(re.match(r".+", m[1])) + " ភាគរយ", text)
    text = re.sub(_AMOUNT, _number, text)
    return _normalize_pauses(text)


def for_speech(text: str, pronunciations: dict[str, str] | None = None) -> str:
    """Alias for `verbalize`: normalize Khmer text, currencies, numbers, and pauses for TTS."""
    return verbalize(text, pronunciations)


def split_long(text: str, limit: int = 120) -> list[str]:
    """Split at sentence marks, then spaces, then cluster boundaries, so no piece exceeds `limit`."""
    pieces: list[str] = []
    for sentence in filter(None, (s.strip() for s in re.split(r"(?<=[។៕?!])", text))):
        current = ""
        for phrase in sentence.split(" "):
            units = [phrase] if len(phrase) <= limit else clusters(phrase)
            for index, unit in enumerate(units):
                gap = " " if current and index == 0 else ""
                if current and len(current) + len(gap) + len(unit) > limit:
                    pieces.append(current)
                    current, gap = "", ""
                current += gap + unit
        if current:
            pieces.append(current)
    return pieces
