"""Put each dubbed line in the room: a loudspeaker sound for announcements, a touch of space for people."""
from __future__ import annotations

from pathlib import Path

from shadow import media

PA_FILTER = "highpass=f=300,lowpass=f=3400,aecho=0.8:0.6:40|90:0.25|0.15"
ROOM_FILTER = "aecho=0.8:0.88:18:0.06"
PHONE_FILTER = "highpass=f=300,lowpass=f=3400,acompressor=threshold=-18dB:ratio=3:attack=5:release=80"
PRESETS = {"phone": PHONE_FILTER, "pa_reverb": PA_FILTER, "indoor_warm": ROOM_FILTER}


# Before the room: less rumble, mud and harsh "s", a little more clarity, a steadier level.
POLISH_FILTER = ("highpass=f=70,deesser=i=0.3,equalizer=f=250:t=q:w=1:g=-2,equalizer=f=3500:t=q:w=1:g=2,"
                 "acompressor=threshold=-20dB:ratio=2:attack=10:release=150")


def line_filter(role: str | None, speaker: str = "", effect: str | None = None) -> str:
    if effect in PRESETS:  # chosen for the line or the character
        return PRESETS[effect]
    return PA_FILTER if role == "announcer" or speaker.startswith("ANNOUNCER") else ROOM_FILTER


def place_in_room(clips: list[tuple[float, Path]], segments: list[dict], profiles: dict, folder: Path,
                  effects: dict | None = None
                  ) -> list[tuple[float, Path]]:
    """Filtered copies of the voiced lines; the clips themselves are never changed, so a remix is repeatable."""
    speakers = {Path(s["audio"]["file"]).name: s.get("speaker", "S1") for s in segments if s.get("audio")}
    chosen = {Path(s["audio"]["file"]).name: s.get("fx") for s in segments if s.get("audio")}
    folder.mkdir(parents=True, exist_ok=True)
    placed = []
    for start, clip in clips:
        speaker = speakers.get(clip.name, "")
        target = folder / clip.name
        effect = chosen.get(clip.name) or (effects or {}).get(speaker)
        room = line_filter(profiles.get(speaker, {}).get("role"), speaker, effect)
        media.ffmpeg("-i", str(clip), "-af", f"{POLISH_FILTER},{room}",
                     "-ac", "1", "-ar", str(media.MIX_RATE), "-c:a", "pcm_s16le", str(target))
        placed.append((start, target))
    return placed
