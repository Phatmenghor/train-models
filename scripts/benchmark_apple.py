"""Compare local model inference on native Apple Silicon without starting a worker.

Run as python -m scripts.benchmark_apple MODEL REVISION_DIRECTORY [--audio WAV].
Each variant runs in a fresh process with a temporary database and no model writes.
"""
from __future__ import annotations

import argparse
import hashlib
from importlib.metadata import version
import json
import os
import platform
import resource
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

VARIANTS = {
    "faster-whisper": (("cpu", "int8"), ("cpu", "float32"), ("mps", "float16"), ("mps", "int8_float32")),
    "ct2-translation": (("cpu", "int8"), ("cpu", "float32"), ("mps", "float16"), ("mps", "int8_float32")),
    "vits": (("cpu", "float32"), ("mps", "float32")),
    "vits-onnx-graphemes": (("cpu", "float32"), ("coreml", "float32")),
    "llama-translation": (("cpu", "gguf"), ("metal", "gguf")),
    "sherpa-diarization": (("cpu", "onnx"),),
    "sherpa-separation": (("cpu", "onnx-int8"),),
}
RUNTIME_PACKAGES = {
    "faster-whisper": ("faster-whisper", "ctranslate2"),
    "ct2-translation": ("ctranslate2", "transformers"),
    "vits": ("torch", "transformers"),
    "vits-onnx-graphemes": ("onnxruntime",),
    "llama-translation": ("llama-cpp-python",),
    "sherpa-diarization": ("sherpa-onnx",),
    "sherpa-separation": ("sherpa-onnx",),
}
AUDIO_ADAPTERS = {"faster-whisper", "sherpa-diarization", "sherpa-separation"}


def _digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _describe_audio(path, np, sf):
    wave, rate = sf.read(path, dtype="float32", always_2d=True)
    if not len(wave) or not np.isfinite(wave).all() or not np.any(wave):
        raise RuntimeError(f"{path.name} contains no usable audio")
    return {
        "samples": len(wave),
        "channels": wave.shape[1],
        "rate": rate,
        "duration_seconds": round(len(wave) / rate, 4),
        "rms": float(np.sqrt(np.mean(wave**2))),
        "pcm_sha256": hashlib.sha256(wave.tobytes()).hexdigest(),
    }


def _run_child(args):
    import numpy as np
    import soundfile as sf

    from shadow import registry
    from shadow.benchmark import SAMPLE_KHMER, SAMPLE_LINES
    from shadow.components import create
    from shadow.evaluation.metrics import character_error_rate, translation_metrics

    info = json.loads(os.environ["SHADOW_BENCH_MODEL"])
    registry.get = lambda model_id: info if model_id == args.model else None
    adapter = info["meta"]["adapter"]
    rows = None
    if args.translation_fixture:
        rows = [json.loads(line) for line in args.translation_fixture.read_text(encoding="utf-8").splitlines()]
        if not rows or not all(isinstance(row, dict) and row.get("zh") and row.get("km") for row in rows):
            raise ValueError("translation fixture requires nonempty zh and km fields on every line")
    lines = [row["zh"] for row in rows] if rows else SAMPLE_LINES
    device, compute = args.variant.split("/")
    component = create(args.model, device="cpu", threads=args.threads, compute_type=compute)
    if device == "mps":
        component.device = "mps"
    elif device == "metal":
        import llama_cpp

        if not llama_cpp.llama_supports_gpu_offload():
            raise RuntimeError("llama.cpp has no GPU offload support")

        def load_metal():
            return llama_cpp.Llama(
                model_path=str(args.directory / info["meta"]["model_files"]["gguf"]),
                n_ctx=2048,
                n_threads=args.threads,
                n_gpu_layers=-1,
                verbose=True,
            )

        component._load = load_metal

    if adapter == "vits-onnx-graphemes":
        import onnxruntime as ort

        ort.set_seed(555)
        options = ort.SessionOptions()
        options.intra_op_num_threads = args.threads
        options.enable_profiling = True
        options.profile_file_prefix = str(Path(os.environ["SHADOW_DATA"]) / "onnx-profile")
        providers = ["CPUExecutionProvider"]
        if device == "coreml":
            if "CoreMLExecutionProvider" not in ort.get_available_providers():
                raise RuntimeError("ONNX Runtime has no CoreML execution provider")
            providers.insert(0, ("CoreMLExecutionProvider", {
                "ModelFormat": "MLProgram",
                "MLComputeUnits": "CPUAndGPU",
            }))

        def load_onnx():
            component.meta = json.loads((args.directory / "tts_meta.json").read_text(encoding="utf-8"))
            component.ids = {character: index for index, character in enumerate(component.meta["vocab"])}
            return ort.InferenceSession(
                str(args.directory / info["meta"]["model_files"]["onnx"]),
                options,
                providers=providers,
            )

        component._load = load_onnx

    cpu_start = time.process_time()
    model = component.model
    load_cpu = time.process_time() - cpu_start
    times = []
    cpu_times = []
    quality = None
    stable = True
    directory = Path(os.environ["SHADOW_DATA"])
    voice_path = directory / "benchmark-voice.wav"
    background_path = directory / "benchmark-background.wav"
    for _ in range(args.repeats):
        getattr(component, "_cache", {}).clear()
        start = time.perf_counter()
        cpu_start = time.process_time()
        if adapter.endswith("-translation"):
            output = []
            flags = []
            for index in range(0, len(lines), 5):
                output.extend(component.translate(lines[index:index + 5], num_beams=2))
                flags.extend(getattr(component, "last_flags", []))
        elif adapter == "faster-whisper":
            output = component.transcribe(args.audio, beam_size=2)
        elif adapter == "sherpa-diarization":
            output = component.diarize(args.audio)
        elif adapter == "sherpa-separation":
            component.separate(args.audio, background_path, voice_path)
        else:
            component.synthesize(SAMPLE_KHMER, voice_path)
        times.append(time.perf_counter() - start)
        cpu_times.append(time.process_time() - cpu_start)
        if adapter.endswith("-translation"):
            if len(output) != len(lines) or not all(output):
                raise RuntimeError("translation produced incomplete output")
            observed = {"lines": output, "flags": flags}
        elif adapter == "faster-whisper":
            if not output:
                raise RuntimeError("ASR found no speech in the input")
            observed = {
                "text": "".join(row["zh"] for row in output),
                "segments": [[row["start"], row["end"]] for row in output],
            }
        elif adapter == "sherpa-diarization":
            if not output:
                raise RuntimeError("diarization found no speech in the input")
            observed = {"turns": output}
        elif adapter == "sherpa-separation":
            observed = {"vocals": _describe_audio(voice_path, np, sf),
                        "accompaniment": _describe_audio(background_path, np, sf)}
        else:
            observed = _describe_audio(voice_path, np, sf)
        if quality is None:
            quality = observed
        stable = stable and quality == observed
    result = {
        "device": device,
        "requested_compute": compute,
        "load_seconds": component.load_seconds,
        "load_cpu_seconds": round(load_cpu, 3),
        "work_seconds": [round(v, 4) for v in times],
        "median_seconds": round(statistics.median(times), 4),
        "work_cpu_seconds": [round(v, 4) for v in cpu_times],
        "peak_rss_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 1),
        "quality": quality,
        "repeat_exact_match": stable,
        "packages": {name: version(name) for name in RUNTIME_PACKAGES[adapter]},
    }
    if args.audio:
        result["fixture_seconds"] = sf.info(args.audio).duration
        result["real_time_factor"] = round(statistics.median(times) / result["fixture_seconds"], 4)
    if rows:
        result["reference_metrics"] = translation_metrics(quality["lines"], [row["km"] for row in rows])
    if args.audio_reference:
        reference = args.audio_reference.read_text(encoding="utf-8")
        result["reference_cer"] = character_error_rate([quality["text"]], [reference])
    runtime = getattr(model, "model", model) if adapter == "faster-whisper" else model
    if hasattr(runtime, "compute_type"):
        result["actual_compute"] = str(runtime.compute_type)
    if hasattr(runtime, "device"):
        result["runtime_device"] = str(runtime.device)
    if adapter == "vits-onnx-graphemes":
        events = json.loads(Path(model.end_profiling()).read_text())
        result["onnx_provider_passes"] = {
            provider: sum(e.get("args", {}).get("provider") == provider for e in events)
            for provider in model.get_providers()
        }
    if device == "mps" and adapter == "vits":
        import torch

        result["mps_driver_allocated_mib"] = round(torch.mps.driver_allocated_memory() / 2**20, 1)
    print(json.dumps(result, ensure_ascii=False))


def _run_variant(info, variant):
    import psutil

    from desktop.apple_hardware import gpu_sample

    with tempfile.TemporaryDirectory(prefix="shadow-apple-bench-") as directory:
        environment = os.environ | {
            "SHADOW_DATA": directory,
            "SHADOW_DB": str(Path(directory) / "db" / "shadow.sqlite3"),
            "SHADOW_BENCH_MODEL": json.dumps(info),
            "SHADOW_OFFLINE": "1",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "USE_HUB_KERNELS": "NO",
            "PYTORCH_ENABLE_MPS_FALLBACK": "0",
            "SHADOW_LLM_CTX": "2048",
        }
        command = [sys.executable, "-m", "scripts.benchmark_apple", *sys.argv[1:], "--variant", "/".join(variant)]
        free_min = psutil.virtual_memory().available
        gpu = [gpu_sample()]
        with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
            process = subprocess.Popen(command, env=environment, stdout=out, stderr=err)
            deadline = time.monotonic() + 600
            try:
                while process.poll() is None:
                    if time.monotonic() >= deadline:
                        return {"device": variant[0], "compute": variant[1], "error": "variant timed out after 600 seconds"}
                    gpu.append(gpu_sample())
                    free_min = min(free_min, psutil.virtual_memory().available)
                    time.sleep(0.25)
            finally:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
            err.seek(0)
            if process.returncode:
                error = err.read().decode(errors="replace").strip()
                return {"device": variant[0], "compute": variant[1],
                        "error": error[-2000:] or f"variant exited with status {process.returncode}"}
            out.seek(0)
            result = json.loads(out.read().decode().splitlines()[-1])
            if variant[0] == "metal":
                logs = err.read().decode(errors="replace")
                offload = [line.strip() for line in logs.splitlines() if "offloaded" in line and "GPU" in line]
                result["metal_offload"] = offload
        result["system_gpu_percent_samples"] = [
            sample["utilization_pct"] for sample in gpu if sample.get("utilization_pct") is not None
        ]
        result["system_gpu_shared_memory_peak_mib"] = max(
            (sample["shared_memory_mb"] for sample in gpu if sample.get("shared_memory_mb") is not None), default=None
        )
        result["system_available_memory_min_mib"] = round(free_min / 2**20, 1)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("directory", type=Path)
    parser.add_argument("--audio", type=Path, help="Local 16 kHz mono WAV for ASR")
    parser.add_argument("--audio-reference", type=Path, help="Reference transcript for ASR character error rate")
    parser.add_argument("--translation-fixture", type=Path, help="Local JSONL with zh and km pairs")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--cpu-only", action="store_true", help="Establish the baseline without probing GPU runtimes")
    parser.add_argument("--variant", help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.directory = args.directory.resolve()
    if args.variant:
        if "SHADOW_BENCH_MODEL" not in os.environ:
            parser.error("--variant is an internal child-process option")
        _run_child(args)
        return
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        parser.error("the Apple Silicon probe requires native ARM64 macOS")
    if args.repeats < 1 or args.threads < 1:
        parser.error("repeats and threads must be positive")
    import yaml

    root = Path(__file__).resolve().parent.parent
    meta = yaml.safe_load((root / "config/models.yaml").read_text(encoding="utf-8"))["models"].get(args.model)
    if not meta or meta["adapter"] not in VARIANTS:
        parser.error("no Apple runtime comparison for this model")
    adapter = meta["adapter"]
    if adapter in AUDIO_ADAPTERS and not (args.audio and args.audio.is_file()):
        parser.error("this adapter requires --audio pointing to a local WAV")
    if args.audio and adapter not in AUDIO_ADAPTERS:
        parser.error("--audio requires an ASR, diarization or separation model")
    if args.audio_reference and (meta["adapter"] != "faster-whisper" or not args.audio_reference.is_file()):
        parser.error("--audio-reference requires an ASR model and a local transcript")
    if args.translation_fixture and (not meta["adapter"].endswith("-translation") or not args.translation_fixture.is_file()):
        parser.error("--translation-fixture requires a translation model and a local fixture")
    try:
        manifest = json.loads((args.directory / "shadow_manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        parser.error(f"cannot read model manifest: {error}")
    if not isinstance(manifest, dict) or not manifest:
        parser.error("empty model manifest")
    if not set(meta.get("model_files", {}).values()).issubset(manifest):
        parser.error("model manifest is missing catalog files")
    size = 0
    for name, entry in manifest.items():
        path = (args.directory / name).resolve()
        if not path.is_relative_to(args.directory) or not path.is_file():
            parser.error(f"invalid model file {name!r}")
        if (not isinstance(entry, dict) or path.stat().st_size != entry.get("size")
                or _digest(path) != entry.get("sha256")):
            parser.error(f"model size or checksum mismatch for {name!r}")
        size += path.stat().st_size
    info = {"directory": str(args.directory), "meta": meta}
    variants = VARIANTS[adapter]
    if args.cpu_only:
        variants = variants[:1]
    results = [_run_variant(info, variant) for variant in variants]
    baseline = results[0]
    matches = [
        result for result in results if result.get("repeat_exact_match") and baseline.get("repeat_exact_match")
        and result["quality"] == baseline["quality"]
        and (result["device"] != "coreml" or result["onnx_provider_passes"].get("CoreMLExecutionProvider"))
        and (result["device"] != "metal" or result["metal_offload"])
    ]
    fastest = min(matches, key=lambda result: result["median_seconds"], default={})
    print(json.dumps({
        "model": args.model,
        "revision": args.directory.name,
        "manifest_files": len(manifest),
        "bytes": size,
        "threads": args.threads,
        "fixture_sha256": {
            key: _digest(path) for key, path in (
                ("audio", args.audio), ("audio_reference", args.audio_reference), ("translation", args.translation_fixture)
            ) if path
        },
        "results": results,
        "fastest_exact_smoke_match": fastest.get("device"),
        "fastest_exact_smoke_compute": fastest.get("actual_compute", fastest.get("requested_compute")),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
