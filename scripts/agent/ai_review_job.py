"""Have Codex check every line of a finished movie job for meaning, apply its corrections and re-render.

The timing script (ai_shorten_app_job.py) only sees flagged lines; a wrong translation can pass every
automatic check. Edits are recorded as AI-written and stay unverified until a Khmer speaker reads them.
Sends the whole dialogue to a cloud service: only use it on film you may share.

usage: [SHADOW_URL=...] [NOTES=<listener report>] ai_review_job.py <scratch folder> <job id> [<job id> ...]

CAST=1 also has Codex say whether a man or a woman speaks each line, and casts the voices from that: speaker
detection can merge people, and pitch misleads on old soundtracks.
NOTES adds a report from someone who listened to the dub, so those findings are checked line by line.
"""
import os
import sys
import urllib.parse
from pathlib import Path

from ai_shorten_app_job import call, codex

BATCH = 60  # lines a call, with enough neighbours to follow the scene
PROMPT = ("You are checking the Khmer dubbing script of the film Spring in a Small Town (1948). Columns: id, "
          "speaker label (from automatic detection, may be wrong), start second, seconds available, Mandarin (from speech "
          "recognition, may contain homophone errors: judge from the scene), current Khmer. Correct only lines "
          "that are wrong: mistranslated, missing part of the meaning, unnatural as spoken Khmer, or using the "
          "wrong pronoun or a name inconsistently. Keep each correction short enough to say in the seconds "
          "available (about 6 Khmer character clusters a second) and keep every number. Leave good lines out. "
          "Do not run commands. Output only JSON {\"id\": \"khmer\"}.\n")


CAST_PROMPT = ("Below is the dialogue of the film Spring in a Small Town (1948) in order (id, start second, "
               "Mandarin). Characters: the wife Zhou Yuwen, her husband Dai Liyan, his teenage sister Dai Xiu, the "
               "visiting doctor Zhang Zhichen, the old servant Lao Huang. From who is addressed and what is said, "
               "name whoever SPEAKS each line, with m for a man, f for a woman or g for a girl. Use exactly one "
               "name per character throughout (Yuwen, Liyan, Xiu, Zhichen, Huang). Do not run commands. Output "
               "only JSON {\"id\": [\"name\", \"m\"|\"f\"|\"g\"]} for every id.\n")
# One Khmer voice reads everyone; pitch is what tells the cast apart.
PITCH = {"m": "low", "f": "neutral", "g": "higher"}


def cast(folder, job_id, lines):
    rows = [f"{i}\t{lines[i]['start']:.1f}\t{lines[i]['zh']}" for i in sorted(lines)]
    spoken = codex(folder, CAST_PROMPT + "\n".join(rows), f"cast-{job_id}")
    characters = {}
    for key, value in spoken.items():
        if int(key) in lines and isinstance(value, list) and len(value) == 2 and value[1] in PITCH:
            name = str(value[0]).strip()[:40].replace("/", " ")
            if name:
                call("PATCH", f"/movie/{job_id}/segments/{int(key)}", {"speaker": name})
                characters.setdefault(name, PITCH[value[1]])
    for name, voice in characters.items():
        call("PATCH", f"/movie/{job_id}/speakers/{urllib.parse.quote(name)}", {"voice": voice})
    print(job_id, "cast", len(spoken), "of", len(lines), "lines:", characters, flush=True)


def main(folder, job_id):
    lines = {line["id"]: line for line in call("GET", f"/movie/{job_id}")["segments"]}
    ordered, fixes = sorted(lines), {}
    prompt = PROMPT
    if os.environ.get("NOTES"):
        prompt += ("A listener reported the problems below (times are minutes:seconds). Check each against the line "
                   "starting at that time, given here in seconds as the third column; fix real ones, preferring "
                   "easy-to-pronounce words where a word came out unclear. Reports can be wrong.\n"
                   + Path(os.environ["NOTES"]).read_text(encoding="utf-8") + "\nLines:\n")
    for offset in range(0, len(ordered), BATCH):
        rows = [f"{i}\t{lines[i].get('speaker', '')}\t{lines[i]['start']:.1f}\t{lines[i]['end'] - lines[i]['start']:.1f}\t"
                f"{lines[i]['zh']}\t{lines[i].get('km', '')}" for i in ordered[offset:offset + BATCH]]
        fixes |= codex(folder, prompt + "\n".join(rows), f"review-{job_id}-{offset}")
    changed = 0
    for key, km in fixes.items():
        line = lines.get(int(key))
        if line and isinstance(km, str) and km.strip() and km.strip() != line.get("km"):
            call("PATCH", f"/movie/{job_id}/segments/{line['id']}", {"km": km.strip(), "editor": "codex-review"})
            changed += 1
    if os.environ.get("CAST"):
        cast(folder, job_id, lines)
        changed = True
    # Also render when an earlier run saved edits but never reached the retry (the report is then stale).
    if changed or call("GET", f"/movie/{job_id}")["quality"] is None:
        call("POST", f"/jobs/{job_id}/retry")
    print(job_id, "lines", len(lines), "corrected", changed, flush=True)


if __name__ == "__main__":
    for job in sys.argv[2:]:
        main(sys.argv[1], job)
