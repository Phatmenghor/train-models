"""Have Codex check every line of a finished movie job for meaning, apply its corrections and re-render.

The timing script (ai_shorten_app_job.py) only sees flagged lines; a wrong translation can pass every
automatic check. Edits are recorded as AI-written and stay unverified until a Khmer speaker reads them.
Sends the whole dialogue to a cloud service: only use it on film you may share.

usage: [SHADOW_URL=...] ai_review_job.py <scratch folder> <job id> [<job id> ...]
"""
import sys

from ai_shorten_app_job import call, codex

BATCH = 60  # lines a call, with enough neighbours to follow the scene
PROMPT = ("You are checking the Khmer dubbing script of the film Spring in a Small Town (1948). Columns: id, "
          "speaker label (from automatic detection, may be wrong), seconds available, Mandarin (from speech "
          "recognition, may contain homophone errors: judge from the scene), current Khmer. Correct only lines "
          "that are wrong: mistranslated, missing part of the meaning, unnatural as spoken Khmer, or using the "
          "wrong pronoun or a name inconsistently. Keep each correction short enough to say in the seconds "
          "available (about 6 Khmer character clusters a second) and keep every number. Leave good lines out. "
          "Do not run commands. Output only JSON {\"id\": \"khmer\"}.\n")


def main(folder, job_id):
    lines = {line["id"]: line for line in call("GET", f"/movie/{job_id}")["segments"]}
    ordered, fixes = sorted(lines), {}
    for offset in range(0, len(ordered), BATCH):
        rows = [f"{i}\t{lines[i].get('speaker', '')}\t{lines[i]['end'] - lines[i]['start']:.1f}\t"
                f"{lines[i]['zh']}\t{lines[i].get('km', '')}" for i in ordered[offset:offset + BATCH]]
        fixes |= codex(folder, PROMPT + "\n".join(rows), f"review-{job_id}-{offset}")
    changed = 0
    for key, km in fixes.items():
        line = lines.get(int(key))
        if line and isinstance(km, str) and km.strip() and km.strip() != line.get("km"):
            call("PATCH", f"/movie/{job_id}/segments/{line['id']}", {"km": km.strip(), "editor": "codex-review"})
            changed += 1
    # Also render when an earlier run saved edits but never reached the retry (the report is then stale).
    if changed or call("GET", f"/movie/{job_id}")["quality"] is None:
        call("POST", f"/jobs/{job_id}/retry")
    print(job_id, "lines", len(lines), "corrected", changed, flush=True)


if __name__ == "__main__":
    for job in sys.argv[2:]:
        main(sys.argv[1], job)
