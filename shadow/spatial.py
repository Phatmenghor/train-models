"""Put each dubbed line in the room: a loudspeaker sound for announcements, a touch of space for people."""
from __future__ import annotations

from pathlib import Path

from shadow import media

PA_FILTER = "highpass=f=300,lowpass=f=3400,aecho=0.8:0.6:40|90:0.25|0.15"
ROOM_FILTER = "aecho=0.8:0.88:18:0.06"


def line_filter(role: str | None, speaker: str = "") -> str:
    return PA_FILTER if role == "announcer" or speaker.startswith("ANNOUNCER") else ROOM_FILTER


def place_in_room(clips: list[tuple[float, Path]], segments: list[dict], profiles: dict, folder: Path
                  ) -> list[tuple[float, Path]]:
    """Filtered copies of the voiced lines; the clips themselves are never changed, so a remix is repeatable."""
    speakers = {Path(s["audio"]["file"]).name: s.get("speaker", "S1") for s in segments if s.get("audio")}
    folder.mkdir(parents=True, exist_ok=True)
    placed = []
    for start, clip in clips:
        speaker = speakers.get(clip.name, "")
        target = folder / clip.name
        media.ffmpeg("-i", str(clip), "-af", line_filter(profiles.get(speaker, {}).get("role"), speaker),
                     "-ac", "1", "-ar", str(media.MIX_RATE), "-c:a", "pcm_s16le", str(target))
        placed.append((start, target))
    return placed
