"""A text-only second opinion on who says each line, what they feel and where a sentence carries on.

Diarization hears two similar women as one person; the conversation usually shows otherwise. Gemini sees the
dialogue only, never the audio, so its changes are limited to the labels allowed here.
"""
from __future__ import annotations

import re

from shadow import gemini

# role -> (gender, age)
ROLES = {"boy": ("male", "child"), "girl": ("female", "child"), "young_woman": ("female", "young"),
         "young_man": ("male", "young"), "woman": ("female", "adult"), "man": ("male", "adult"),
         "parent_female": ("female", "older"), "parent_male": ("male", "older"), "announcer": ("female", "adult")}
EMOTIONS = ("neutral", "angry", "excited", "warm")
_NAME = re.compile(r"S\d+(_?[A-Z])?|ANNOUNCER(_\d)?|CHILD(_\d)?")
JOIN_GAP, JOIN_SECONDS = 0.4, 10.0
SHORT_LINE, SHORT_GAP, SHORT_JOIN = 1.3, 0.3, 6.0  # a fragment spoken on its own sounds chopped
INSTRUCTION = (
    "You check the speaker labels of a Chinese film scene that an audio model assigned. Each line is "
    "`id|speaker|start-end seconds|chinese|khmer`, in order. Read it as a conversation. Keep the given label "
    "unless it is clearly impossible: one label asking a question and answering it, two people arguing under "
    "one label, or a public announcement or a child's words under an adult's label. For a second person hiding "
    "in label S2 use S2_B (then S2_C), for a loudspeaker announcement ANNOUNCER_1, for a child CHILD_1. Use one "
    "label for one person throughout. Return every id as `id|label|role|emotion|next`, where role is one of "
    f"{', '.join(ROLES)} and is the same on every line of a label; emotion is one of {', '.join(EMOTIONS)}; next "
    "is `join` only when the following line is the same speaker finishing the same sentence, else `-`. "
    "Nothing else.")


def parse(reply: str, ids: set[int]) -> dict[int, dict]:
    found = {}
    for line in reply.splitlines():
        parts = [part.strip() for part in line.strip().strip("`").split("|")]
        if len(parts) != 5 or not parts[0].isdigit() or int(parts[0]) not in ids or not _NAME.fullmatch(parts[1]):
            continue
        found.setdefault(int(parts[0]), {"speaker": parts[1], "role": parts[2] if parts[2] in ROLES else None,
                                         "emotion": parts[3] if parts[3] in EMOTIONS else "neutral",
                                         "join": parts[4] == "join"})
    return found


def ask(segments: list[dict], size: int = 60, model: str | None = None, notes: str = "") -> dict[int, dict]:
    answers: dict[int, dict] = {}
    for first in range(0, len(segments), size):
        chunk = segments[first:first + size]
        prompt = "\n".join(f"{s['id']}|{s.get('speaker', 'S1')}|{s['start']:.1f}-{s['end']:.1f}|"
                           f"{gemini._field(s['zh'])}|{gemini._field(s.get('km', ''))}" for s in chunk)
        if notes:
            prompt = f"# names and relationships: {gemini._field(notes)}\n{prompt}"
        answers.update(parse(gemini.ask_any(INSTRUCTION, prompt, model), {s["id"] for s in chunk}))
    return answers


def apply(segments: list[dict], answers: dict[int, dict]) -> tuple[dict[str, str], int]:
    """Set labels and emotions. Returns ({label: role} by majority, lines that changed speaker)."""
    votes: dict[str, dict[str, int]] = {}
    changed = 0
    for segment in segments:
        answer = answers.get(segment["id"])
        if not answer:
            continue
        if not segment.get("speaker_manual") and answer["speaker"] != segment.get("speaker"):
            segment["speaker"] = answer["speaker"]
            segment.pop("audio", None)
            changed += 1
        if not segment.get("emotion_manual"):
            segment["emotion"] = answer["emotion"]
        segment["sentence_continues"] = answer["join"]
        if answer["role"]:
            roles = votes.setdefault(segment["speaker"], {})
            roles[answer["role"]] = roles.get(answer["role"], 0) + 1
    return {name: max(count, key=count.get) for name, count in votes.items()}, changed


def join_sentences(segments: list[dict]) -> tuple[list[dict], int]:
    """One clip for a sentence that speech recognition cut in two, or for a very short line beside another:
    same speaker, hardly any gap."""
    joined: list[dict] = []
    for segment in segments:
        last = joined[-1] if joined else None
        same = (last and last.get("speaker") == segment.get("speaker") and last.get("km") and segment.get("km")
                and not (last.get("km_manual") or segment.get("km_manual")))
        gap = segment["start"] - last["end"] if same else 0.0
        length = segment["end"] - last["start"] if same else 0.0
        unfinished = same and gap < JOIN_GAP and length <= JOIN_SECONDS and (
            last.get("sentence_continues") or not re.search(r"[。！？!?.…]$", last["zh"]))
        short = same and gap < SHORT_GAP and length <= SHORT_JOIN \
            and min(last["end"] - last["start"], segment["end"] - segment["start"]) < SHORT_LINE
        if unfinished or short:
            mark = "" if last["zh"].endswith(("，", "、", "？", "！", "?", "!")) else "，"
            zh = last["zh"].rstrip("。") + mark + segment["zh"]
            # a finished sentence keeps its ending, so the voice still pauses there
            first = last["km"].rstrip("។") if unfinished else last["km"]
            last.update(end=segment["end"], zh=zh, km=f"{first} {segment['km']}",
                        sentence_continues=segment.get("sentence_continues", False))
            last.pop("audio", None)
            last.pop("words", None)
            continue
        joined.append(dict(segment))
    return joined, len(segments) - len(joined)


def take(segment: dict, label: str, continues: bool | None, gender_age: str | None = None) -> None:
    """Put the one-request answer about a line on it: who says it and whether the sentence carries on."""
    if not segment.get("speaker_manual") and label != segment.get("speaker") and _NAME.fullmatch(label):
        segment.setdefault("speaker_heard", segment.get("speaker", "S1"))  # what diarization said
        segment["speaker"] = label
        segment.pop("audio", None)
    segment["sentence_continues"] = bool(continues)
    segment["one_shot"] = True
    if gender_age in gemini.ARCHETYPES:
        segment["gender_age"] = gender_age
