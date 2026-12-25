"""Khmer normalization, number/date verbalization and safe line/sentence splitting."""
from __future__ import annotations

import re
import unicodedata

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


def verbalize(text: str, pronunciations: dict[str, str] | None = None) -> str:
    """Prepare text for speech synthesis: apply pronunciation fixes, then spell out numbers."""
    for written, spoken in sorted((pronunciations or {}).items(), key=lambda item: -len(item[0])):
        text = text.replace(written, spoken)
    text = normalize(text).translate(_DIGITS)
    text = re.sub(r"\b(\d{1,2})[/-](\d{1,2})[/-](\d{4})\b", _date, text)
    text = re.sub(r"(\d+(?:\.\d+)?)\s*%", lambda m: _number(re.match(r".+", m[1])) + " ភាគរយ", text)
    return re.sub(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?", _number, text)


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
