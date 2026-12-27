"""Render one movie job in an isolated data folder, so the live worker and its queue are not touched.

usage: SHADOW_DATA=data/experiments/native render_isolated.py <input under that folder> <profile> [key=json ...]
The folder needs `models` and a database listing them (copy of the app's `models` table).
"""
import json
import sys

from shadow import config, jobs, pipeline  # noqa: F401  (pipeline registers the movie handler)

live = (config.ROOT / "data", config.ROOT / "data" / "macos-preview")
if config.DATA in live or not config.DB_PATH.resolve().is_relative_to(config.DATA):
    raise SystemExit("set SHADOW_DATA to an isolated folder with its own database (no SHADOW_DB)")
if jobs.claim_next():
    raise SystemExit("that folder already has queued jobs")
extra = {key: json.loads(value) for key, value in (item.split("=", 1) for item in sys.argv[3:])}
job = jobs.create("movie", {"input": sys.argv[1], "mode": "full", "profile": sys.argv[2], "dual_voice": True, **extra})
print("job", job["id"], flush=True)
jobs.work(once=True)
result = jobs.get(job["id"])
print(result["status"], result.get("error") or "")
raise SystemExit(result["status"] != "completed")
