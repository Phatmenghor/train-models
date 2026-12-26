"""Offline Hy-MT comparison via loopback of an isolated llama.cpp container."""
import hashlib
import os
import json
import time
import urllib.request
from pathlib import Path

from shadow import config
from shadow.components.llm_translate import STOP_SEQUENCES, build_prompt, estimate_max_tokens, sanitize_output
from shadow.evaluation.metrics import translation_metrics


def translate(text, budget):
    req = dict(messages=[dict(role="user", content=build_prompt(text, None, [], None))], temperature=0.2,
               max_tokens=budget, repeat_penalty=1.05, stop=STOP_SEQUENCES, seed=193)
    request = urllib.request.Request("http://127.0.0.1:9182/v1/chat/completions", json.dumps(req).encode(),
                                     {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=90) as response:
        reply = json.load(response)
    return reply, reply["choices"][0]


def retry_truncated(rows, base):
    original = json.loads(base.read_text())
    if not original["complete"]:
        raise ValueError("Complete the 384-token run before retrying.")
    path = base.with_name(base.stem + "-retry.json")
    entries = [(s, d) for b in original["batches"] for s, d in zip(b["outputs"], b["details"])][:100]
    refs = [r["km"] for r in rows[:100]]
    if len(entries) != len(refs) or translation_metrics([s for s, _ in entries], refs) != original["metrics"]:
        raise ValueError("Reference data or baseline has changed")
    result = json.loads(path.read_text()) if path.exists() else dict(
        baseline=base.name, context=2048, budget=1024, retries={}, original_metrics=original["metrics"])
    for i, (_, detail) in enumerate(entries):
        if detail["finish"] != "length" or str(i) in result["retries"]:
            continue
        start = time.perf_counter()
        reply, choice = translate(rows[i]["zh"], result["budget"])
        output = sanitize_output(choice["message"]["content"])
        result["retries"][str(i)] = dict(output=output, seconds=time.perf_counter()-start,
                                          finish=choice["finish_reason"], usage=reply["usage"])
        path.with_suffix(".tmp").write_text(json.dumps(result, indent=2))
        path.with_suffix(".tmp").replace(path)
        print(i, choice["finish_reason"], flush=True)
    retries = result["retries"]
    result["metrics"] = translation_metrics([retries.get(str(i), {}).get("output", s)
                                             for i, (s, _) in enumerate(entries)], refs)
    result["length_stops"] = sum(r["finish"] == "length" for r in retries.values())
    result["retry_seconds"] = sum(r["seconds"] for r in retries.values())
    result["complete"] = True
    path.with_suffix(".tmp").write_text(json.dumps(result, indent=2))
    path.with_suffix(".tmp").replace(path)
    print(result["metrics"], result["length_stops"], result["retry_seconds"])


def main():
    rows = [json.loads(line) for line in (config.DATASETS / "ntrex128-zh-km/v2/test.jsonl").read_text().splitlines()[:100]]
    assert len(rows) == 100
    movie = json.loads((config.JOBS / "d1f67c954d46/segments.json").read_text())
    rows += [{"zh": s["zh"]} for s in movie[:5]]
    model = "mt-hymt2-1.8b-gguf"
    revision = "6c541cd9ceb0"
    key = hashlib.sha256(json.dumps([rows, revision]).encode()).hexdigest()
    folder = Path("reports/recovery") / model
    folder.mkdir(parents=True, exist_ok=True)
    if os.environ.get("RETRY_TRUNCATED") == "1":
        return retry_truncated(rows, folder / f"{key}-cuda-extended.json")
    extended = os.environ.get("EXTENDED") == "1"
    suffix = "-extended" if extended else ""
    path = folder / f"{key}-cuda{suffix}.json"
    result = json.loads(path.read_text()) if path.exists() else dict(model=model, revision=revision, backend="llama.cpp b1-7013832 CUDA", batches=[])
    for i in range(0, len(rows), 5):
        if i // 5 < len(result["batches"]):
            continue
        details, outputs = [], []
        start = time.perf_counter()
        for row in rows[i:i+5]:
            text = row["zh"]
            reply, choice = translate(text, 384 if extended else estimate_max_tokens(text))
            outputs.append(sanitize_output(choice["message"]["content"]))
            details.append(dict(timings=reply["timings"], finish=choice["finish_reason"], usage=reply["usage"]))
        seconds = time.perf_counter() - start
        tokens = sum(d["usage"]["completion_tokens"] for d in details)
        result["batches"].append(dict(start=i, outputs=outputs, seconds=seconds, tokens=tokens, details=details))
        hyp = [s for b in result["batches"] for s in b["outputs"]][:100]
        result["metrics"] = translation_metrics(hyp, [r["km"] for r in rows[:len(hyp)]])
        result["complete"] = i+len(outputs) == len(rows)
        path.with_suffix(".tmp").write_text(json.dumps(result, indent=2))
        path.with_suffix(".tmp").replace(path)
        print(i, seconds, result["metrics"], flush=True)


if __name__ == "__main__":
    main()
