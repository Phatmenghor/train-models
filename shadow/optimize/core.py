"""Create a smaller candidate, measure source and candidate, and keep it only if quality holds."""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path

from shadow.components import ADAPTERS
from shadow import config, registry
from shadow.text import khmer
from shadow.training import data

CT2 = {"ct2_int8": "int8", "ct2_int8_float16": "int8_float16", "ct2_float16": "float16"}
OPERATIONS = (*CT2, "fp16", "bf16", "onnx", "dynamic_int8")
UNSUPPORTED = {
    "vocab_prune": "Vocabulary pruning is experimental and not implemented: it needs the tokenizer, embeddings "
                   "and output layer remapped together and re-validated on real Khmer text.",
    "gguf": "GGUF is a format for llama.cpp language models. M2M100, NLLB, VITS and Whisper here cannot be "
            "converted to it.",
}
COPY_FILES = ("tokenizer_config.json", "special_tokens_map.json", "vocab.json", "sentencepiece.bpe.model",
              "tokenizer.json", "added_tokens.json", "generation_config.json")


def check_operation(operation: str, model_type: str) -> None:
    if operation in UNSUPPORTED:
        raise ValueError(UNSUPPORTED[operation])
    if operation not in OPERATIONS:
        raise ValueError(f"Unknown operation {operation!r}. Choose one of {', '.join(OPERATIONS)}.")
    if model_type not in ("m2m_100", "vits"):
        raise ValueError(f"Optimisation supports M2M100, NLLB and VITS, not {model_type!r}. Whisper fine-tunes "
                         "are converted to CTranslate2 by ASR training itself.")
    if operation in CT2 and model_type != "m2m_100":
        raise ValueError("CTranslate2 conversion here supports the M2M100/NLLB translation models only")
    if operation == "onnx" and model_type != "vits":
        raise ValueError("ONNX export is supported for VITS only; use a ct2_* operation for translation")
    if operation == "onnx" and importlib.util.find_spec("onnx") is None:
        raise ValueError("ONNX export needs the `onnx` package, which this environment does not have")
    if operation == "bf16" and model_type == "vits":
        raise ValueError("VITS does not run in bf16 (its duration predictor fails numerically); use fp16")


def directory_bytes(directory: Path) -> int:
    return sum(p.stat().st_size for p in directory.rglob("*") if p.is_file() and p.name != registry.MANIFEST)


def convert(source: Path, operation: str, destination: Path) -> None:
    import torch

    if operation in CT2:
        from ctranslate2.converters import TransformersConverter

        files = [name for name in COPY_FILES if (source / name).is_file()]
        TransformersConverter(str(source), copy_files=files).convert(str(destination), quantization=CT2[operation])
        return
    from transformers import AutoConfig, AutoModelForSeq2SeqLM, AutoTokenizer, VitsModel

    is_vits = AutoConfig.from_pretrained(source).model_type == "vits"
    model = (VitsModel if is_vits else AutoModelForSeq2SeqLM).from_pretrained(source).float().eval()
    tokenizer = AutoTokenizer.from_pretrained(source)
    destination.mkdir(parents=True)
    if operation in ("fp16", "bf16"):
        model.to(torch.float16 if operation == "fp16" else torch.bfloat16).save_pretrained(destination)
    elif operation == "dynamic_int8":
        # Not loadable with from_pretrained: use measure.load_dynamic_int8.
        quantized = torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
        torch.save(quantized.state_dict(), destination / "dynamic_int8.pt")
        model.config.save_pretrained(destination)
    else:
        export_vits_onnx(model, tokenizer, destination / "model.onnx")
        model.config.save_pretrained(destination)
    tokenizer.save_pretrained(destination)


def export_vits_onnx(model, tokenizer, target: Path) -> None:
    """Export with noise disabled, then prove onnxruntime reproduces torch on a different input length."""
    import numpy as np
    import onnxruntime
    import torch

    model.noise_scale = 0.0
    model.noise_scale_duration = 0.0

    class Waveform(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.vits = model

        def forward(self, input_ids):
            return self.vits(input_ids=input_ids).waveform

    example = tokenizer("សួស្តី", return_tensors="pt")["input_ids"]
    other = tokenizer("អរគុណច្រើនសម្រាប់ជំនួយរបស់អ្នក", return_tensors="pt")["input_ids"]
    try:
        torch.onnx.export(Waveform().eval(), (example,), str(target), input_names=["input_ids"],
                          output_names=["waveform"], opset_version=17, dynamo=False,
                          dynamic_axes={"input_ids": {1: "tokens"}, "waveform": {1: "samples"}})
        session = onnxruntime.InferenceSession(str(target), providers=["CPUExecutionProvider"])
        for ids in (example, other):
            produced = session.run(None, {"input_ids": ids.numpy()})[0]
            with torch.no_grad():
                expected = Waveform()(ids).numpy()
            if produced.shape != expected.shape or not np.allclose(produced, expected, atol=1e-2):
                raise RuntimeError(f"ONNX output differs from torch ({produced.shape} vs {expected.shape})")
    except Exception as error:
        target.unlink(missing_ok=True)
        raise RuntimeError(f"ONNX export does not work for this model and library version: {error}") from error


def measure(kind: str, model: Path, texts: list[str], work: Path) -> dict:
    """Load and run in a fresh process, so RAM figures are not polluted by this one."""
    request, response = work / "measure_in.json", work / "measure_out.json"
    request.write_text(json.dumps({"kind": kind, "model": str(model), "texts": texts}), encoding="utf-8")
    done = subprocess.run([sys.executable, "-m", "shadow.optimize.measure", str(request), str(response)],
                          cwd=config.ROOT, capture_output=True, text=True)
    if done.returncode != 0:
        raise RuntimeError(f"Measuring {model.name} failed (exit {done.returncode}): {done.stderr[-1500:]}")
    result = json.loads(response.read_text(encoding="utf-8"))
    result["size_mb"] = round(directory_bytes(model) / 2**20, 2)
    return result


def optimize(params: dict, ctx) -> dict:
    model_ref, operation = params["model"], params["operation"]
    if operation in UNSUPPORTED:
        raise ValueError(UNSUPPORTED[operation])
    source = data.model_dir(model_ref)
    model_type = json.loads((source / "config.json").read_text(encoding="utf-8")).get("model_type")
    check_operation(operation, model_type)
    voice = model_type == "vits"

    references: list[str] = []
    if voice:
        texts = ["សួស្តី", "អរគុណច្រើនសម្រាប់ជំនួយរបស់អ្នក"]
    else:
        texts = ["你好。", "我们明天早上八点出发。"]
        if params.get("dataset"):
            split = params.get("split", "test")
            if split not in ("train", "validation", "test"):
                raise ValueError("split must be train, validation or test")
            records = data.translation_records(data.dataset_dir(params["dataset"]) / f"{split}.jsonl")
            records = records[: int(params.get("samples", 100))]
            texts, references = [r["zh"] for r in records], [r["km"] for r in records]

    ctx.progress(0.1, "convert", operation)
    ctx.directory.mkdir(parents=True, exist_ok=True)
    candidate = config.unique_path(ctx.directory / operation)
    convert(source, operation, candidate)
    ctx.check()
    ctx.progress(0.4, "measure", "source model")
    before = measure("vits" if voice else "hf", source, texts, ctx.directory)
    ctx.check()
    ctx.progress(0.65, "measure", "candidate")
    kind = ("vits_onnx" if operation == "onnx" else "dynamic" if operation == "dynamic_int8"
            else "ct2" if operation in CT2 else "vits" if voice else "hf")
    after = measure(kind, candidate, texts, ctx.directory)

    report = {"model_id": params.get("register_as") or model_ref, "source_model": model_ref,
              "operation": operation, "candidate": str(candidate), "before": before, "after": after,
              "created_at": time.time()}
    if references:
        from sacrebleu.metrics import CHRF

        norm_refs = [khmer.normalize(t) for t in references]
        for side in (before, after):
            norm_outs = [khmer.normalize(t) for t in side["outputs"]]
            side["chrf"] = round(CHRF().corpus_score(norm_outs, [norm_refs]).score, 3)
        report["samples"] = len(references)
        drop = before["chrf"] - after["chrf"]
        floor = params.get("min_chrf")
        rejected = drop > float(params.get("max_chrf_drop", 2.0)) or (floor is not None and after["chrf"] < floor)
        report["status"] = "rejected" if rejected else "accepted"
    elif voice:
        report["status"] = "needs_listening_review"
        report["waveform_similarity"] = _similarity(before.pop("waveforms"), after.pop("waveforms"))
    else:
        report["status"] = "unverified"
        report["note"] = "No dataset given, so translation quality was not measured."
    before.pop("outputs", None), after.pop("outputs", None)
    before.pop("waveforms", None), after.pop("waveforms", None)

    register = params.get("register_as")
    unverified = report["status"] in ("unverified", "needs_listening_review")
    if register and (report["status"] == "accepted" or (unverified and params.get("accept_unverified"))):
        try:
            meta = registry.get(model_ref)["meta"]
        except RuntimeError:
            meta = {"license": "unknown"}
        adapter = ("ct2-translation" if operation in CT2 else "vits-onnx" if operation == "onnx"
                   else "vits-dynamic-int8" if voice and operation == "dynamic_int8"
                   else "translation-dynamic-int8" if operation == "dynamic_int8"
                   else "vits" if voice else "hf-translation")
        if operation == "onnx":
            meta = {**meta, "format": "ONNX", "model_files": {"onnx": "model.onnx"}}
        if not voice:
            from shadow.components.translate import load_tokenizer
            from shadow.training.adapters import set_languages

            meta = {**meta, "family": set_languages(load_tokenizer(candidate))[0]}
        if adapter not in ADAPTERS:
            raise ValueError(f"The {operation} candidate was measured but no inference adapter can load it, "
                             f"so it cannot be registered. Files: {candidate}")
        installed = registry.register_local(register, candidate, {
            **meta, "component": "voice" if voice else "translate", "adapter": adapter,
            "optimized_from": model_ref, "operation": operation})
        report["registered"] = {"id": register, "revision": installed["revision"]}

    config.REPORTS.mkdir(parents=True, exist_ok=True)
    target = config.unique_path(config.REPORTS / f"optimize-{source.parent.name}-{operation}.json")
    target.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    report["report_file"] = str(target)
    return report


def _similarity(before: list[list[float]], after: list[list[float]]) -> list[dict]:
    """Numbers to help a listener decide; they are not a speech quality score."""
    import numpy as np

    rows = []
    for left, right in zip(before, after):
        size = min(len(left), len(right))
        a, b = np.asarray(left[:size]), np.asarray(right[:size])
        correlation = float(np.corrcoef(a, b)[0, 1]) if size > 1 and a.std() and b.std() else None
        rows.append({"length_ratio": round(len(right) / max(1, len(left)), 4), "correlation": correlation})
    return rows
