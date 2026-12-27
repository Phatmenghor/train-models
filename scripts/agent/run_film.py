import json, sys
from shadow import config, jobs
p = {"input": "inputs/test_media/clips/spring_in_a_small_town_15min_37667007_900s.mp4", "mode": "full",
     "profile": "lite", "dual_voice": True, "models": {"asr": "asr-whisper-large-v3-turbo", "audio": "sep-spleeter"}}
if len(sys.argv) > 1: p["glossary"] = json.load(open(sys.argv[1]))
job = jobs.create("movie", p); r = jobs.run_job(job["id"])
q = json.load(open(config.JOBS / job["id"] / "quality_report.json"))
print(job["id"], r["status"], r["error"], q["segments"], q["review_counts"], q["problems"], q["missing_speech"], q["cut_off_lines"], q["flagged_translation"])
