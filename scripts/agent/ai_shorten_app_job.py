"""Ask Codex to shorten the flagged lines of a movie run, save them through the app's API and re-render.

Edits are recorded as AI-written (`editor`), so the dashboard says they are unverified. The Khmer text of
the flagged lines and their Mandarin are sent to Codex, a cloud service: only use it on film you may share.

usage: ai_shorten_app_job.py <scratch folder> <job id> [<job id> ...]
"""
import json
import os
import subprocess
import sys
import time
import urllib.request

API = os.environ.get("SHADOW_URL", "http://127.0.0.1:8600")


def call(method, path, body=None):
    request = urllib.request.Request(API + path, method=method, data=json.dumps(body).encode() if body else None,
                                     headers={"Content-Type": "application/json",
                                             "X-Shadow-Token": os.environ.get("SHADOW_API_TOKEN", "")})
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.load(response)


def codex(folder, prompt, name):
    folder = os.path.abspath(folder)
    out = f"{folder}/{name}.json"
    subprocess.run(["codex", "exec", "-s", "read-only", "--skip-git-repo-check", "-o", out, "-"],
                   input=prompt, text=True, cwd=folder, capture_output=True, check=True)
    text = open(out, encoding="utf-8").read()
    return json.loads(text[text.find("{"):text.rfind("}") + 1])


def flagged(quality):
    late = {int(key) for key in quality.get("delayed_lines", {})}
    bad = set(quality.get("timing_overruns", [])) | set(quality.get("accelerated_lines", []))
    bad |= set(quality.get("cut_off_lines", [])) | late | {line - 1 for line in late}
    return bad | {int(key) for key in quality.get("flagged_translation", {})}


def main(folder, job_id):
    for attempt in range(1, 5):
        # A run started by an interrupted session keeps rendering in the worker; wait for it, don't edit it.
        while call("GET", f"/jobs/{job_id}")["status"] not in ("completed", "failed", "cancelled", "paused"):
            time.sleep(10)
        details = call("GET", f"/movie/{job_id}")
        quality = details["quality"]
        print(job_id, "round", attempt, quality["review_counts"], flush=True)
        lines = {line["id"]: line for line in details["segments"]}
        wanted = sorted(i for i in flagged(quality) if i in lines)
        if not wanted:
            return
        rows = []
        for i in wanted:
            line, audio = lines[i], lines[i].get("audio", {})
            spoken = audio.get("seconds", 0) * audio.get("speed", 1)
            ratio = spoken / max(0.3, line["end"] - line["start"])
            rows.append(f"{i}\tslot_ratio={ratio:.2f}\tflags={line.get('translation_flags') or ''}\t{line['zh']}\t{line.get('km', '')}")
        fixes = codex(folder, "Khmer dubbing lines of the film Spring in a Small Town (1948) that fail timing or "
                      "translation checks. Columns: id, slot_ratio (spoken length / time available; aim for 1.0 or "
                      "less), flags, Mandarin, current Khmer. Rewrite each as short natural spoken Khmer that keeps "
                      "the meaning and names; fix flagged meaning problems; keep every number. Omit an id if it "
                      "cannot be shortened without losing meaning. Do not run commands. Output only JSON "
                      "{\"id\": \"khmer\"}.\n" + "\n".join(rows), f"{job_id}-{attempt}")
        changed = 0
        for key, km in fixes.items():
            line = lines.get(int(key))
            if line and isinstance(km, str) and km.strip() and km.strip() != line.get("km"):
                call("PATCH", f"/movie/{job_id}/segments/{line['id']}", {"km": km.strip(), "editor": "codex"})
                changed += 1
        if not changed:
            return
        call("POST", f"/jobs/{job_id}/retry")
        while (status := call("GET", f"/jobs/{job_id}")["status"]) not in ("completed", "failed", "cancelled"):
            time.sleep(5)
        if status != "completed":
            raise SystemExit(f"{job_id} {status}")


if __name__ == "__main__":
    for job in sys.argv[2:]:
        main(sys.argv[1], job)
    for job in sys.argv[2:]:
        print("FINAL", job, call("GET", f"/movie/{job}")["quality"]["review_counts"])
