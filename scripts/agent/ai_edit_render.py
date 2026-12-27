import json, shutil, subprocess, sys
from shadow import config, jobs
S, base = sys.argv[1], sys.argv[2]

def codex(prompt, name):
    subprocess.run(["codex", "exec", "-s", "read-only", "--skip-git-repo-check", "-o", f"{S}/review/{name}.json", "-"],
                   input=prompt, text=True, cwd=S + "/review", capture_output=True, check=True)
    out = open(f"{S}/review/{name}.json").read()
    return json.loads(out[out.find("{"):out.rfind("}") + 1])

def render(source, fixes, label):
    job = jobs.create("movie", {**jobs.get(source)["params"], "from_stage": "synthesize"})
    folder = config.JOBS / job["id"]
    shutil.copytree(config.JOBS / source, folder, ignore=shutil.ignore_patterns("*.mp4"))
    segs = json.load(open(folder / "segments.json"))
    if not any(322 < s["start"] < 328 and len(s["zh"]) <= 4 for s in segs):
        # Two shouted calls that recognition misses, placed where the voice stem shows them.
        for start, end in ((325.0, 326.2), (326.5, 327.6)):
            segs.append({"id": 900 + int(start), "start": start, "end": end, "zh": "哥哥！", "km": "បងប្រុស!",
                         "km_manual": True, "zh_manual": True, "speaker": "Xiu", "speaker_manual": True,
                         "flags": [], "translation_flags": [], "words": []})
        segs.sort(key=lambda s: s["start"])
    if any(fixes.get(str(s["id"]), {}).get("who") for s in segs):
        for s in segs:
            who = fixes.get(str(s["id"]), {}).get("who") or ("Xiu" if s["zh"] == "哥哥！" else "Yuwen")
            s["speaker"], s["speaker_manual"] = who, True
        cast = {name: {"name": name, "voice": "neutral", "gender": gender} for name, gender in
                (("Yuwen", "female"), ("Xiu", "female"), ("Liyan", "male"), ("Zhichen", "male"), ("Huang", "male"))}
        json.dump(cast, open(folder / "speakers.json", "w"))
    for s in segs:
        fix = fixes.get(str(s["id"]))
        if fix:
            if fix.get("zh") and fix["zh"] != s["zh"]:
                s["zh"], s["zh_manual"] = fix["zh"], True
            s["km"], s["km_manual"], s["translation_flags"] = fix["km"], True, []
            s["editorial_source"] = "ai-edit: codex, unverified by a native speaker"
        s.pop("audio", None)
    if any(s["id"] >= 900 for s in segs):
        for number, s in enumerate(segs, 1):
            s["id"] = number
    json.dump(segs, open(folder / "segments.json", "w"), ensure_ascii=False, indent=1)
    r = jobs.run_job(job["id"])
    q = json.load(open(folder / "quality_report.json"))
    print(label, job["id"], r["status"], r["error"], q["review_counts"], q["problems"], q["cut_off_lines"], flush=True)
    return job["id"], q

segs = json.load(open(config.JOBS / base / "segments.json"))
def slot(n):
    s = segs[n]; nxt = segs[n + 1]["start"] if n + 1 < len(segs) else s["end"]
    return max(s["end"], nxt) - s["start"]
rows = "\n".join(f"{s['id']}\tmax={max(3, int(slot(n) * 5.8 * 1.15))}\t{s['zh']}\t{s['km']}" for n, s in enumerate(segs))
fixes = codex("Mandarin->Khmer dubbing script for the 1948 film Spring in a Small Town (public domain). Rows: id, max "
    "(maximum Khmer character clusters that can be spoken in the slot), Mandarin from speech recognition (may contain "
    "homophone errors), machine Khmer draft. Narrator of the opening is Zhou Yuwen (female, first person); husband "
    "戴礼言, visitor 章志忱, sister 戴秀, servant 老黄. For EVERY row give corrected Mandarin and natural spoken Khmer "
    "within max, keeping meaning and consistent names. Also give who speaks each row: Yuwen, Liyan, "
    "Zhichen, Xiu or Huang (judge from the content and neighbouring rows). Do not run commands. Output only JSON "
    "{\"id\": {\"zh\": \"...\", \"km\": \"...\", \"who\": \"...\"}}.\n" + rows, "full_edit")
print("rows", len(segs), "edited", len(fixes), flush=True)
current, q = render(base, fixes, "edit")
for round_ in (1, 2, 3):
    lines = json.load(open(config.JOBS / current / "segments.json"))
    bad = set(q["timing_overruns"]) | set(q["accelerated_lines"]) | set(q["cut_off_lines"]) | {int(k) for k in q["delayed_lines"]}
    bad |= {int(k) - 1 for k in q["delayed_lines"]}
    if not bad:
        break
    rows = "\n".join(f"{s['id']}\tslot_ratio={s['audio']['seconds'] * s['audio']['speed'] / max(0.3, s['end'] - s['start']):.2f}"
                     f"\t{s['zh']}\t{s['km']}" for s in lines if s["id"] in bad)
    short = codex("These Khmer dub lines are too long for their slot (slot_ratio = spoken length / slot; aim near 1.0). "
        "Rewrite each shorter as natural spoken Khmer keeping names and core meaning; omit an id if it cannot be "
        "shortened without losing meaning. Do not run commands. Output only JSON {\"id\": {\"km\": \"...\"}}.\n" + rows,
        f"short{round_}")
    if not short:
        break
    current, q = render(current, short, f"shorten{round_}")
print("FINAL", current)
