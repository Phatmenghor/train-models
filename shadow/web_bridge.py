"""Translate through the user's own Gemini web app by copying text out and pasting the reply back.

Nothing is automated or scraped: the person pastes into gemini.google.com and copies the answer. Imported lines
go into the same per-job cache as API results, so both ways can finish one film.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from shadow import gemini, series, speaker_check, translation
from shadow.pipeline import _dialogue_slot, fingerprint_of_translation, invalidate, read_json, write_json

URL = "https://gemini.google.com"
_KHMER = re.compile(r"[\u1780-\u17ff0-9០-៩]")
_HAN = re.compile(r"[\u4e00-\u9fff]")


def _segments(folder: Path) -> list[dict]:
    segments = read_json(folder / "segments.json", [])
    if not segments:
        raise RuntimeError("This film has no transcript yet; let it run until translation first")
    return segments


def export(folder: Path, params: dict) -> list[str]:
    """One ready-to-paste prompt for every batch that still has untranslated lines."""
    segments = _segments(folder)
    profiles = read_json(folder / "speakers.json", {})
    size, _ = translation.settings(params)
    groups = translation.batches(segments, size)
    name = lambda s: profiles.get(s.get("speaker", "S1"), {}).get("name") or s.get("speaker", "S1")
    prompts = []
    for number, group in enumerate(groups, 1):
        lines = [{"id": segments[i]["id"], "speaker": name(segments[i]), "zh": segments[i]["zh"],
                  "seconds": round(_dialogue_slot(segments, i), 1), "start_ms": round(segments[i]["start"] * 1000),
                  "end_ms": round((segments[i]["start"] + _dialogue_slot(segments, i)) * 1000),
                  "gender": profiles.get(segments[i].get("speaker", "S1"), {}).get("gender") or "unknown"}
                 for i in group if not segments[i].get("km")]
        if not lines:
            continue
        glossary, characters = series.notes(params)
        body = gemini.compact(lines, glossary=glossary, characters=characters,
                              context=translation.context(segments, group[0], name))
        prompts.append(f"{gemini.instruction('km', params.get('style') or 'cinematic')}\n"
                       f"Put the whole reply in one code block.\n\nBatch {number} of {len(groups)}:\n```\n{body}\n```\n")
    return prompts


def parse_reply(reply: str, expected) -> dict:
    """`id|khmer` lines, or JSON {id, text} objects if Gemini answered that way."""
    merged = gemini.merge_compact_translation(reply, expected)
    if merged["matched"] or merged["unknown"]:
        return merged
    decoder, objects, position = json.JSONDecoder(), [], 0
    while found := re.compile(r"[\[{]").search(reply, position):
        try:
            value, position = decoder.raw_decode(reply, found.start())
        except ValueError:
            position = found.start() + 1
            continue
        if isinstance(value, dict):
            value = value.get("lines") or value.get("translations") or [value]
        objects += [item for item in value if isinstance(item, dict) and "id" in item and "text" in item]
    return gemini.merge_compact_translation(
        "\n".join(f"{o['id']}|{' '.join(str(o['text']).split())}" for o in objects), expected)


def import_reply(folder: Path, params: dict, reply: str) -> dict:
    segments = _segments(folder)
    size, _ = translation.settings(params)
    groups = translation.batches(segments, size)
    place = {segments[i]["id"]: (number, i) for number, group in enumerate(groups, 1) for i in group}
    fingerprint = fingerprint_of_translation(params)
    merged = parse_reply(reply, place)
    if not merged["matched"] and not merged["unknown"]:
        raise ValueError("No translations found. Paste the reply with its id|khmer lines")
    accepted, rejected, touched = {}, {}, set()
    for identifier, text in merged["matched"].items():
        number, index = place[identifier]
        touched.add(number)
        segment = segments[index]
        if segment.get("km"):
            continue  # already translated: a pasted reply never overwrites
        if not _KHMER.search(text) or _HAN.search(text):
            rejected[identifier] = "not Khmer"
            continue
        translation.apply(segment, {"km": text, "emotion": merged["emotions"].get(identifier),
                                    "translated_by": "gemini.google.com", "provider": "gemini-web"},
                          _dialogue_slot(segments, index))
        if identifier in merged["speakers"]:
            speaker_check.take(segment, merged["speakers"][identifier], merged["continues"].get(identifier),
                               merged["archetypes"].get(identifier))
        accepted.setdefault(number, []).append(segment)
    for number, lines in accepted.items():
        translation.save_batch(folder, number, fingerprint, lines)
    if accepted:
        write_json(folder / "segments.json", segments)
        invalidate(folder, "translate")
    missing = [segments[i]["id"] for number in sorted(touched) for i in groups[number - 1]
               if not segments[i].get("km") and segments[i]["id"] not in rejected]
    return {"imported": sum(map(len, accepted.values())), "missing": missing, "rejected": rejected,
            "unknown": merged["unknown"], "duplicate": merged["duplicate"], "untranslated": sum(not s.get("km") for s in segments)}
