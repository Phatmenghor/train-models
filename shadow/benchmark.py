"""Repeatable measurements. Each model is measured in its own process so peak RAM is its own."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import psutil

from shadow import config, hardware, jobs, media, registry

SAMPLE_LINES = ["你到底是谁？为什么要跟着我？", "师父，弟子知错了。", "我们明天早上八点出发。",
                "别怕，有我在。", "陛下，边关告急，敌军已到城下！"]
SAMPLE_KHMER = "ខ្ញុំនឹងនៅក្បែរអ្នក កុំខ្លាចអី។"


def measure_here(model_id: str, audio: str | None, repeats: int, threads: int, device: str = "auto") -> dict:
    """Runs inside the child process."""
    from shadow.components import adapter_name, create

    adapter = adapter_name(model_id)
    component = create(model_id, threads=threads, device=device)
    cpu_before = time.process_time()
    component.model
    latencies, extra = [], {}
    out = config.DATA / "tmp"
    out.mkdir(parents=True, exist_ok=True)
    for _ in range(repeats):
        getattr(component, "_cache", {}).clear()  # a cached translation would time a dictionary lookup
        started = time.perf_counter()
        if adapter in ("ct2-translation", "hf-translation", "llama-translation"):
            component.translate(SAMPLE_LINES)
            extra = {"lines": len(SAMPLE_LINES)}
        elif adapter in ("vits", "vits-onnx-graphemes"):
            component.synthesize(SAMPLE_KHMER, out / "bench.wav")
            extra = {"media_seconds": media.probe(out / "bench.wav")["duration"]}
        elif audio is None:
            raise ValueError(f"{model_id} needs an input recording to benchmark")
        elif adapter == "faster-whisper":
            component.transcribe(Path(audio))
        elif adapter == "sherpa-diarization":
            component.diarize(Path(audio))
        else:
            component.separate(Path(audio), out / "bench_bg.wav", out / "bench_voice.wav")
        latencies.append(time.perf_counter() - started)
    if audio and "media_seconds" not in extra and adapter not in ("ct2-translation", "hf-translation", "llama-translation"):
        extra = {"media_seconds": media.probe(Path(audio))["duration"]}
    started = time.perf_counter()
    component.unload()
    median = sorted(latencies)[len(latencies) // 2]
    result = {"model_id": model_id, "adapter": adapter, "load_seconds": component.load_seconds,
              "unload_seconds": round(time.perf_counter() - started, 3), "latency_seconds": round(median, 3),
              "latencies": [round(v, 3) for v in latencies], "cpu_seconds": round(time.process_time() - cpu_before, 2),
              "threads": threads, "device": component.device,
              "compute_type": component.compute_type, **extra}
    if "media_seconds" in extra:
        result["real_time_factor"] = round(median / extra["media_seconds"], 3)
    if "lines" in extra:
        result["lines_per_second"] = round(extra["lines"] / median, 2)
    return result


def _gpu_used_mb() -> float | None:
    gpus = hardware.usage()["gpus"]
    return gpus[0].get("vram_used_mb", gpus[0].get("shared_memory_mb")) if gpus else None


def measure(model_id: str, audio: Path | None = None, repeats: int = 3, threads: int = 4,
            device: str = "auto") -> dict:
    """Run the child and sample its resident memory until it exits."""
    args = [sys.executable, "-m", "shadow.benchmark", model_id, "--repeats", str(repeats), "--threads", str(threads),
            "--device", device]
    if audio:
        args += ["--audio", str(audio)]
    started = time.perf_counter()
    # Output goes to files: an unread pipe would block a chatty child forever.
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        process = subprocess.Popen(args, stdout=out, stderr=err, cwd=config.ROOT)
        peak, watcher = 0, psutil.Process(process.pid)
        baseline = vram_peak = _gpu_used_mb()
        sampled = 0.0
        while process.poll() is None:
            try:
                peak = max(peak, watcher.memory_info().rss)
            except psutil.NoSuchProcess:
                break
            if baseline is not None and time.perf_counter() - sampled > 0.25:
                vram_peak, sampled = max(vram_peak, _gpu_used_mb() or 0), time.perf_counter()
            time.sleep(0.05)
        process.wait()
        out.seek(0), err.seek(0)
        stdout, stderr = out.read(), err.read()
    if process.returncode:
        raise RuntimeError(f"Benchmark of {model_id} failed: {stderr.decode(errors='replace')[-800:]}")
    result = json.loads(stdout.decode().strip().splitlines()[-1])
    result.update(peak_rss_mb=round(peak / 2**20, 1), process_seconds=round(time.perf_counter() - started, 2),
                  model_size_mb=round(registry.get(model_id)["size_bytes"] / 1e6, 1))
    if result["device"] == "cuda" and baseline is not None:
        # Whole-GPU figure minus what was already in use before the process started.
        result["peak_vram_mb"] = vram_peak - baseline
    return result


@jobs.handler("benchmark")
def benchmark(context: jobs.JobContext, params: dict) -> dict:
    model_ids = params.get("models") or [m["id"] for m in registry.installed() if m["active"]]
    audio = None
    if params.get("input"):
        source = config.safe_path(params["input"], roots=(config.INPUTS, config.DATA))
        stream = media.choose_tracks(media.probe(source))["dialogue"]
        audio = media.extract_audio(source, context.directory / "bench_input.wav", stream, 16_000, 1)
    results, skipped = [], []
    for index, model_id in enumerate(model_ids):
        context.check()
        context.progress(index / len(model_ids), "benchmark", model_id)
        try:
            results.append(measure(model_id, audio, int(params.get("repeats", 3)), int(params.get("threads", 4)),
                                   params.get("device", "auto")))
        except Exception as error:
            context.log(str(error), "warning")
            skipped.append({"model_id": model_id, "reason": str(error)[-300:]})
    report = {"created_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "hardware": hardware.detect(),
              "input": params.get("input"), "results": results, "not_measured": skipped}
    target = config.unique_path(config.REPORTS / f"benchmark_report-{context.job_id}.json")
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"report": target.relative_to(config.DATA).as_posix(), "measured": len(results), "skipped": len(skipped)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model_id")
    parser.add_argument("--audio")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    print(json.dumps(measure_here(args.model_id, args.audio, args.repeats, args.threads, args.device)))
