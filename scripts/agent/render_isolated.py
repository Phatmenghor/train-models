"""Render one movie job in an isolated data folder, so the live worker and its queue are not touched.

usage: SHADOW_DATA=data/experiments/native render_isolated.py <input under that folder> <profile> [key=json ...]
The folder needs `models` and a database listing them (copy of the app's `models` table).
"""
import json
import sys

from shadow import config, jobs, pipeline  # noqa: F401  (pipeline registers the movie handler)

if config.DATA == config.ROOT / "data":
    raise SystemExit("set SHADOW_DATA to an isolated folder")
extra = {key: json.loads(value) for key, value in (item.split("=", 1) for item in sys.argv[3:])}
job = jobs.create("movie", {"input": sys.argv[1], "mode": "full", "profile": sys.argv[2], "dual_voice": True, **extra})
print("job", job["id"], flush=True)
jobs.work(once=True)
print(json.dumps(jobs.get(job["id"])["status"]), json.dumps(jobs.get(job["id"]).get("error")))
