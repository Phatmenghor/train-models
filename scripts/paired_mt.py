"""Offline paired benchmark. Resume completed batches only when inputs and model revision match."""
import hashlib
import json
import resource
import time
from pathlib import Path

from shadow import config, registry
from shadow.components import create
from shadow.evaluation.metrics import translation_metrics


def compare(model_id, rows, output):
    key = hashlib.sha256(json.dumps([rows, registry.get(model_id)["revision"]]).encode()).hexdigest()
    folder = output / model_id
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{key}.json"
    result = json.loads(path.read_text()) if path.exists() else {"model": model_id, "batches": []}
    if result.get("complete"):
        return
    with create(model_id, device="cpu", threads=5) as model:
        for i in range(0, len(rows), 5):
            if i // 5 < len(result["batches"]):
                continue
            texts = [row["zh"] for row in rows[i:i+5]]
            cpu, start = time.process_time(), time.perf_counter()
            outputs = model.translate(texts, context=[], num_beams=2)
            seconds = time.perf_counter() - start
            cpu = time.process_time() - cpu
            start = time.perf_counter()
            assert outputs == model.translate(texts, context=[], num_beams=2)
            warm = time.perf_counter() - start
            tokens = sum(len(model.model.tokenize(s.encode(), add_bos=False)) if hasattr(model.model, "tokenize")
                         else len(model.tokenizer.encode(s, add_special_tokens=False)) for s in outputs)
            result["batches"].append(dict(start=i, outputs=outputs, seconds=seconds, warm=warm,
                                          cpu_seconds=cpu, tokens=tokens, load=model.load_seconds))
            n = min(100, i+len(outputs))
            hyp = [s for b in result["batches"] for s in b["outputs"]][:n]
            result["metrics"] = translation_metrics(hyp, [r["km"] for r in rows[:n]])
            result["peak_rss_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
            result["complete"] = i+len(outputs) == len(rows)
            path.with_suffix(".tmp").write_text(json.dumps(result, indent=2))
            path.with_suffix(".tmp").replace(path)
            print(model_id, i, seconds, result["metrics"], flush=True)


if __name__ == "__main__":
    import sys
    if sys.argv[1].startswith("mt-hymt") and Path("reports/recovery/hymt-gpu-assigned").exists():
        sys.exit("Hy-MT evaluation assigned to GPU")
    test = config.DATASETS / "ntrex128-zh-km/v2/test.jsonl"
    rows = [json.loads(line) for line in test.read_text().splitlines()[:100]]
    movie = json.loads((config.JOBS / "d1f67c954d46/segments.json").read_text())
    compare(sys.argv[1], rows + [{"zh": s["zh"]} for s in movie[:5]], Path("reports/recovery"))
