"""Collect local evidence and generate handover views from one canonical JSON snapshot."""
import csv
import datetime as dt
import hashlib
import html
import json
from pathlib import Path
import subprocess
from collections import Counter
from desktop.client import Api
from desktop.workflow import build_workflow_state

root = Path(__file__).resolve().parents[1]
out = root / "reports/recovery"
status = root / "project_status.json"


def read(path, default=None):
    return json.loads(path.read_text(encoding="utf-8-sig")) if path.exists() else default


def command(*args):
    return subprocess.check_output(args, text=True, encoding="utf8", creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).strip()


def collect():
    api = Api()
    data = {k: api.request("GET", "/" + k) for k in ("health", "hardware", "usage", "jobs", "datasets", "models")}
    containers = [json.loads(row) for row in command("docker","ps","--filter","name=shadow-ai-studio-",
                  "--format","{{json .}}").splitlines()]
    services = [dict(name=r["Names"], state=r["State"], image=r["Image"], network=r["Networks"],
                     status=r["Status"]) for r in containers]
    workflow = build_workflow_state(**data, docker_info=dict(running=bool(services), containers=services))
    data["jobs"] = [{key:j.get(key) for key in ("id","type","status","stage","error","message","started_at","finished_at")}
                    for j in data["jobs"] if j["type"]=="movie" or j["status"] not in ("completed","failed","cancelled")]
    data["datasets"] = []
    for path in sorted((root/"data/datasets").glob("*/*/manifest.json")):
        m = read(path)
        bad = [fname for fname, digest in m["files"].items()
               if not (path.parent/fname).is_file() or hashlib.sha256((path.parent/fname).read_bytes()).hexdigest()!=digest]
        data["datasets"].append(dict(name=m["dataset"],version=m["version"],splits=m["counts"],
                                     licenses=m["licenses"],bad_checksums=bad,reviewed_only=m["require_review"]))
    movies = []
    for path in sorted((root/"data/outputs").glob("*/quality_report*.json")):
        folder=path.parent
        if "spring" not in folder.name and folder.name!="recovery30s":
            continue
        q=read(path)
        suffix=path.stem.removeprefix("quality_report")
        report=read(folder/f"processing_report{suffix}.json",{})
        segments=read(folder/f"translation{suffix}.json",read(folder/"segments.json",[]))
        movies.append(dict(folder=folder.relative_to(root).as_posix(),job=folder.name.split("-")[-1]+suffix,video=(folder/f"movie_khmer{suffix}.mp4").relative_to(root).as_posix(),
                           seconds=report.get("processing_seconds"),rtf=report.get("real_time_factor"),
                           segments=q["segments"],issues=q["problems"],flags=len(q["flagged_translation"]),
                           late=len(q["delayed_lines"]),early=len(q.get("early_lines",{})),
                           cutoff=len(q["cut_off_lines"]),missing=len(q["missing_speech"]),
                           av_delta=q.get("av_duration_delta"),clipping=q["audio"]["clipped_ratio"],
                           mismatches=q.get("voice_mismatches"),stages=report.get("stages"),
                           voices=dict(Counter(s.get("audio",{}).get("model","unrecorded") for s in segments))))
    mt=[]
    for path in sorted(out.glob("mt-*/*.json")):
        m=read(path)
        if not m.get("complete") or "batches" not in m:
            continue
        b=m["batches"][:20]
        elapsed=sum(x["seconds"] for x in b)
        gpu="cuda" in path.name
        mt.append(dict(model=m["model"]+(" extended" if "extended" in path.name else ""),
                       device="CUDA" if gpu else "CPU",**m["metrics"],seconds=round(elapsed,3),
                       lines_s=round(100/elapsed,3),tokens_s=round(sum(x["tokens"] for x in b)/elapsed,2),
                       limit_hits=sum(d["finish"]=="length" for x in b for d in x.get("details",[])) if gpu else None,
                       warm_s=round(sum(x["warm"] for x in b),6) if not gpu else None,
                       load_s=b[0].get("load"),rss_mib=m.get("peak_rss_mib"),movie_s=round(m["batches"][-1]["seconds"],3)))
    retry=read(next(out.glob("mt-*/*-retry.json")))
    if retry.get("complete"):
        base=next(r for r in mt if r["model"].endswith(" extended"))
        total=base["seconds"]+retry["retry_seconds"]
        mt.append({**base,**retry["metrics"],"model":"Hy-MT selective retry","seconds":round(total,3),
                   "lines_s":round(100/total,3),"tokens_s":None,"limit_hits":retry["length_stops"]})
    samples=list(csv.DictReader((out/"monitor.csv").open(encoding="utf-8-sig")))
    metrics=dict(samples=len(samples),start=samples[0]["time"],end=samples[-1]["time"],
                 responsive=sum(s["responsive"]=="True" for s in samples),
                 peak_mib=round(max(int(s["rss"]) for s in samples)/2**20,2),
                 end_mib=round(int(samples[-1]["rss"])/2**20,2))
    data["heartbeat"]=list(csv.DictReader((out/"live-heartbeat.csv").open(encoding="utf-8-sig")))
    data.update(date=dt.datetime.now().astimezone().isoformat(timespec="seconds"),services=services,
                workflow=workflow,movies=movies,mt=mt,monitor=metrics,asr=[read(p) for p in sorted(out.glob("asr*.json"))],
                checksums=read(out/"checksums.json"),cards=read(out/"cards.json",{}),tests=read(out/"pytest.json"),
                training=read(out/"training.json"),playback={p.stem:read(p) for p in out.glob("playback*.json")},
                files=command("git","status","--short").splitlines(),
                packages={p.name: p.stat().st_size for p in (root/"data/outputs/packages").glob("*.zip")})
    temp=status.with_suffix(".tmp")
    temp.write_text(json.dumps(data,indent=2,ensure_ascii=False),encoding="utf8")
    temp.replace(status)
    return read(status)


def table(headers, rows):
    lines=[headers, ["---"]*len(headers), *rows]
    return "\n".join("| "+" | ".join(str(x if x is not None else "—").replace("|","/") for x in row)+" |" for row in lines)


def generate(s):
    w=s["workflow"]
    live=[j for j in s["jobs"] if j["status"] not in ("completed","failed","cancelled")]
    current=", ".join(j["id"]+" "+j["message"] for j in live) or "No active queue entries."
    tests=s["tests"]
    title=f"Shadow AI Studio · {s['date']}"
    checks={r["id"]:r["ok"] for r in s["checksums"]}
    heartbeat=s["heartbeat"]
    summary=f"""ការសាកល្បងលើម៉ាស៊ីននេះបានផ្ទៀងផ្ទាត់ម៉ូដែលចំនួន {sum(checks.values())} និងការប្រើប្រាស់ GPU។ ការបកប្រែ និងការបង្កើតសំឡេងខ្មែរដំណើរការក្នុងម៉ាស៊ីន។ ការបែងចែកសំឡេងប្រុស និងស្រីតាមលេខអ្នកនិយាយត្រូវការការផ្ទៀងផ្ទាត់ពីមនុស្ស។ ត្រូវពិនិត្យអត្ថន័យ ភាពធម្មជាតិ និងពេលវេលានៃសំឡេង។ មិនទាន់បានបណ្តុះបណ្តាលពេញលេញ ឬអនុម័តឱ្យប្រើប្រាស់ជាផលិតផលទេ។"""
    overview=f"""Dashboard evidence covers {w['counts']['completed']} of {w['counts']['total_required']} required checks ({w['overall_progress']}%). This percentage measures local workflow evidence. Human acceptance and commercial rights remain separate.

{table(["Area","State","Evidence"],[[g["title"],g["status"],g["result"]] for g in w["groups"]])}

{current}

{table(["Service","Network","State"],[[r["name"],r["network"],r["status"]] for r in s["services"]])}

API health {s["health"]["status"]}. Worker heartbeat {s["health"]["worker_alive"]}. API offline flag {s["health"]["offline"]} controls download policy. Offline inference {s["health"]["offline_inference"]} is the default. Both new film runs used a worker with Docker network none. Recreate the worker without compose.offline.yaml for an authorized download.

Regression suite · {tests["passed"]} passed and {tests["failed"]} failed. See reports/recovery/pytest.log for warnings. The monitoring log contains {s["monitor"]["samples"]} samples, {s["monitor"]["responsive"]} responsive, peak desktop RSS {s["monitor"]["peak_mib"]} MiB and final {s["monitor"]["end_mib"]} MiB. The ten-minute sample tracked the inherited UI during CPU processing. The later GPU job exposed a blocked heartbeat during speaker identification. The replacement monitor runs independently of the inference thread. {sum(h['alive']=='True' for h in heartbeat)} of {len(heartbeat)} sampled API heartbeats were healthy across the separate diarization and movie checks."""
    models=table(["Model","MiB","Adapter","Declared license","Checksum"],[
        [m["id"],round(m["size_bytes"]/2**20,2) if m.get("installed") else None,m.get("adapter"),
         m.get("license"),checks.get(m["id"])] for m in s["models"]])
    models+="\n\nLicenses above come from the catalog. See cards.json for publisher checks. Missing or conflicting metadata requires review. The five individual baseline ZIPs passed independent offline checksum and inference tests. No custom package is approved. The combined size target remains experimental."
    datasets=table(["Dataset","Train","Validation","Test","Manifest license","Bad files"],[
        [m["name"]+"/"+m["version"],*[m["splits"][k] for k in ("train","validation","test")],
         ", ".join(m["licenses"]),len(m["bad_checksums"])] for m in s["datasets"]])
    datasets+="\n\nALT is parallel news. NTREX and the two FLEURS samples are held out for testing. OpenSLR 42 is a male speech sample with no independent test split. No commercial dialogue or speaker rights attestation has been entered."
    train=s["training"]
    training=f"""Two CPU LoRA optimizer steps on smoke-zh-km/v1 resumed after step 1. {train['changed_tensors']} tensors changed between checkpoints. Final validation loss {train['report']['final_loss']:.4f}. A merged export reloaded and generated text. The tiny validation set cannot demonstrate improvement. See data/checkpoints/recovery-lora and reports/recovery/training.json. The GPU greeting smoke test used three steps and 2,016 MiB peak reserved VRAM. No full-scale training or promotion took place."""
    with (out/"benchmarks.csv").open("w",newline="",encoding="utf-8-sig") as file:
        writer=csv.DictWriter(file,fieldnames=s["mt"][0].keys())
        writer.writeheader()
        writer.writerows(s["mt"])
    bench=table(["Model","Device","chrF","Char BLEU","Lines/s","Tokens/s","Limit hits"],[
        [m[k] for k in ("model","device","chrf","bleu_char","lines_s","tokens_s","limit_hits")] for m in s["mt"]])
    bench+="\n\nFirst 100 NTREX v2 test rows, same order. Five additional film lines have no independent reference. CPU CTranslate2 used beam 2. Hy-MT used a separate CUDA llama.cpp runtime. After the 384-token run, retrying eight length stops with a 1024-token limit took 52.19 s. No retries hit that limit. A length stop is a mechanical signal, not semantic verification. Token counts use different tokenizers. Concurrent workloads and cache state limit speed comparisons. No automatic score determines the preferred Khmer translation.\n\n"
    bench+=table(["Mandarin FLEURS · 12 clips","CER","RTF","Load s"],[[a["model"],f"{100*a['cer']:.2f}%",round(a["rtf"],3),a["load"]] for a in s["asr"]])
    bench+="\n\nGTX 1660 SUPER 6 GiB, driver 560.94, PyTorch 2.14.1+cu126. Two NLLB lines took 0.356 s on CUDA vs 0.841 s on CPU after loading. Separate ONNX GPU probe ran 42 CUDA kernels. The normal Sherpa and VITS paths use CPU. See gpu.md for limits and methodology."
    movie=table(["Job","Stage s","Lines","Late","Flags","Cut off","A/V Δ s"],[
        [m[k] for k in ("job","seconds","segments","late","flags","cutoff","av_delta")] for m in s["movies"]])
    movie+="\n\nLate means over 250 ms. Flags count flagged translations. The inherited 15-minute output d1f67c954d46 lost a 5.738 s leading gap. Keep it as historical evidence. The 30 s repair advances the final line by 0.974 s at 1.45×. The 120 s dual-voice render assigns S1 to female VITS and S2 to male VITS. Cluster parity is an audition rule. Review identities, timing and original speech leakage.\n\n"
    movie+="Numbered renders include editorial drafts. They are not model-only results. Stage totals include reused checkpoints. See the canonical JSON for the full paths and voice counts."
    actions_files="\n\n".join(m["video"] for m in s["movies"] if "(" in m["video"])
    movie+="\n\n"+actions_files
    issues="""Human review is required for names, pronouns, emotion, residual Mandarin, omissions, pacing and speaker identity. Current source footage ends at 903.736 s. No licensed longer or modern narrative film was verified. Use Import Modern Movie with authorized media. No evidence certifies every button, absence of all popups, Apple hardware, low-memory profiles, commercial readiness or full training. Stock llama.cpp and ONNX GPU deployment remain separate from successful compatibility probes."""
    actions="""Open Review Results, select a line, compare both tracks and correct the Khmer or speaker. Save the line before regenerating. Choose a voice override to recast a speaker. Obtain reviewed Mandarin–Khmer dialogue and explicitly authorized Khmer recordings before commercial training. Preserve originals and independent holdouts. Check the queue before any restart."""
    progress="""Recovered main with extensive pre-existing edits. Source snapshot C:/developer/shadow-source-20261226-161037.zip. Restored the packet timeline, added stream checks, per-speaker VITS routing, a native review player, selective corrections, protected test corpora, version-specific rights review and a longer Hy-MT output budget. Verified with local models and offline containers. Changed paths are recorded in project_status.json."""
    commands="""Executed docker compose --profile cpu build api, docker compose -f compose.yaml -f compose.offline.yaml --profile gpu up -d --no-build api worker-gpu, Docker pytest, scripts.verify_resume, scripts.paired_mt, scripts.paired_asr, scripts.verify_packages, scripts.verify_movie_ui and scripts.verify_playback. GPU-specific reproductions are in reports/recovery/gpu.md. Use python -m scripts.recovery_report from the project venv to refresh the snapshot after new evidence. Never run both queue consumers concurrently."""
    progress+=" The two-minute and 15-minute review passes used 18 and 65 draft edits, respectively. See reports/recovery/editorial-*.json. Native speakers must check the name transliterations and compressed lines."
    sections={"PROJECT_STATUS":overview,"DEVELOPMENT_PROGRESS":progress,"CURRENT_TASKS":current,"REMAINING_TASKS":actions,
              "KNOWN_ISSUES":issues,"MODEL_REGISTRY":models,"TRAINING_READINESS":datasets+"\n\n"+training,
              "BENCHMARK_RESULTS":bench+"\n\n"+movie,"NEXT_AGENT_HANDOVER":current+"\n\n"+actions+"\n\n"+commands}
    for key,value in sections.items():
        (root/(key+".md")).write_text(f"# {key.replace('_',' ').title()}\n\n{title} · Generated from project_status.json\n\n{value}\n",encoding="utf8")
    pages=[("Workflow and service health",summary+"\n\n"+overview),("Model inventory",models),
           ("Data and training",datasets+"\n\n"+training+"\n\n"+progress),
           ("Paired measurements",bench),("Movie timing",movie),("Review and continuation",issues+"\n\n"+actions+"\n\n"+commands)]
    (out/"FINAL_REPORT.md").write_text("# "+title+"\n\n"+"\n\n".join("## "+k+"\n\n"+v for k,v in pages),encoding="utf8")
    doc="""<!doctype html><meta charset=utf-8><title>Shadow AI Studio</title><style>
    @page{size:A4;margin:15mm}body{font:14px/1.48 'Segoe UI','Khmer UI',sans-serif;color:#202039;margin:auto;max-width:880px}
    section{break-before:page;padding:10px 0}section:first-child{break-before:auto}small{color:#6253aa;font-weight:bold}
    h1{font-size:26px;letter-spacing:-.7px;margin:10px 0;color:#302352}table{width:100%;border-collapse:collapse;font-size:12px}
    tr{break-inside:avoid}tr:nth-child(even){background:#f0f0fa}td,th{text-align:left;padding:5px;overflow-wrap:anywhere}
    th{background:#443571;color:white}p{overflow-wrap:anywhere}p:lang(km){font-size:16px;line-height:1.8;color:#483192}
    @media print{*{-webkit-print-color-adjust:exact}body{font-size:12px}table{font-size:11px}td,th{padding:4px}}
    </style>"""
    for i,(key,body) in enumerate(pages,1):
        doc+=f"<section><small>{i:02} / 06　{title}</small><h1>{key}</h1>"
        for block in body.split("\n\n"):
            if block.startswith("|"):
                doc+="<table>"
                for n,line in enumerate(block.splitlines()):
                    if n==1: continue
                    tag="td" if n else "th"
                    doc+="<tr>"+"".join(f"<{tag}>{html.escape(x.strip())}</{tag}>" for x in line.strip("|").split("|"))+"</tr>"
                doc+="</table>"
            else:
                doc+=("<p lang=km>" if block==summary else "<p>")+html.escape(block)+"</p>"
        doc+="</section>"
    (out/"FINAL_REPORT.html").write_text(doc,encoding="utf8")


if __name__=="__main__":
    generate(collect())
