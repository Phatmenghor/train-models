"""Audition shorter drafts in private copies of the authorized 1948 film checkpoints."""
import json
import shutil
from pathlib import Path
from shadow import config, pipeline, jobs
from shadow.evaluation import translation_checks

drafts={}
for p in Path("reports/recovery").glob("editorial-*.json"):
    for item in json.loads(p.read_text()):
        drafts[item["zh"]]=item["draft"]
drafts.update(json.loads(Path("reports/recovery/fixture-drafts.json").read_text(encoding="utf8")))
for seconds in (30,300):
    src=config.JOBS/f"real{seconds}s_offline"
    movie=next((config.INPUTS/"test_media/clips").glob(f"*_{seconds}s.mp4"))
    job=jobs.create("movie",dict(input=str(movie.relative_to(config.DATA)),profile="performance",dual_voice=True))
    dest=config.JOBS/job["id"]
    dest.mkdir(exist_ok=True)
    for filename in ("state.json","segments.json","speakers.json","scenes.json","media.json","separation.json","background.wav"):
        shutil.copyfile(src/filename,dest/filename)
    state=pipeline.read_json(dest/"state.json")
    rows=pipeline.read_json(dest/"segments.json")
    for s in rows:
        if s["zh"] in drafts:
            s.update(km=drafts[s["zh"]],km_manual=True)
            s["translation_flags"]=translation_checks.check(s["zh"],s["km"],s["end"]-s["start"])
    pipeline.write_json(dest/"segments.json",rows)
    pipeline.invalidate(dest,"synthesize")
    run=pipeline.Run(jobs.JobContext(job["id"]),job["params"])
    # Explicit downstream-only experiment. No inference on the original source track.
    import time
    jobs.transition(job["id"],"preparing")
    jobs.transition(job["id"],"running")
    stages={}
    for name in ("synthesize","mix","subtitles","render","validate"):
        start=time.perf_counter()
        result=pipeline.FUNCTIONS[name](run)
        stages[name]=dict(seconds=round(time.perf_counter()-start,3),**result)
        print(seconds,name,result,flush=True)
    pipeline.write_json(dest/"processing_report.json",dict(stages=stages,media_seconds=state["done"]["probe"]["duration"],
        processing_seconds=sum(r["seconds"] for r in stages.values()), reused_from=src.name,models=run.models))
    outputs=pipeline.publish(run)
    jobs.transition(job["id"],"completed",result=json.dumps(dict(outputs=outputs)),progress=1)
