"""Subprocess: load one model, run the given texts, report time and peak RAM."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import psutil


def peak_rss_mb() -> float:
    try:  # Linux: VmHWM starts afresh at exec, unlike getrusage's maxrss.
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                return round(int(line.split()[1]) / 1024, 1)
    except OSError:
        pass
    return round(psutil.Process().memory_info().rss / 2**20, 1)


def load_dynamic_int8(directory: Path):
    """Rebuild the quantized module structure, then load the saved weights."""
    import torch
    from transformers import AutoConfig, AutoModelForSeq2SeqLM, VitsModel

    configuration = AutoConfig.from_pretrained(directory)
    model = VitsModel(configuration) if configuration.model_type == "vits" else \
        AutoModelForSeq2SeqLM.from_config(configuration)
    model = torch.ao.quantization.quantize_dynamic(model.eval(), {torch.nn.Linear}, dtype=torch.qint8)
    # Packed quantized weights need the full unpickler; this file is one we wrote ourselves.
    model.load_state_dict(torch.load(directory / "dynamic_int8.pt", map_location="cpu", weights_only=False))
    return model


def run(kind: str, directory: Path, texts: list[str]) -> dict:
    import torch
    from transformers import AutoConfig, AutoModelForSeq2SeqLM, VitsModel

    from shadow.components.translate import load_tokenizer
    from shadow.training.adapters import set_languages

    started = time.perf_counter()
    tokenizer = load_tokenizer(directory)
    model, parameters = None, None
    if kind == "ct2":
        import ctranslate2

        model = ctranslate2.Translator(str(directory), device="cpu", compute_type="default")
    elif kind == "vits_onnx":
        import onnxruntime

        model = onnxruntime.InferenceSession(str(directory / "model.onnx"), providers=["CPUExecutionProvider"])
    else:
        if kind == "dynamic":
            model = load_dynamic_int8(directory)
        else:
            is_vits = AutoConfig.from_pretrained(directory).model_type == "vits"
            loader = VitsModel if is_vits else AutoModelForSeq2SeqLM
            # Keep the stored precision: that is what is being measured.
            model = loader.from_pretrained(directory, torch_dtype="auto").eval()
            parameters = sum(p.numel() for p in model.parameters())
    load_seconds = time.perf_counter() - started
    voice = kind.startswith("vits") or (kind == "dynamic" and model.config.model_type == "vits")
    target = None if voice else set_languages(tokenizer)[3]

    result: dict = {}
    started = time.perf_counter()
    if voice:
        waveforms = []
        for text in texts:
            ids = tokenizer(text, return_tensors="pt")["input_ids"]
            if kind == "vits_onnx":
                waveform = model.run(None, {"input_ids": ids.numpy()})[0][0]
            else:
                model.noise_scale = model.noise_scale_duration = 0.0
                with torch.no_grad():
                    waveform = model(input_ids=ids).waveform[0].float().numpy()
            waveforms.append(waveform.tolist())
        result["waveforms"] = waveforms
    elif kind == "ct2":
        tokens = [tokenizer.convert_ids_to_tokens(tokenizer(t)["input_ids"]) for t in texts]
        output = model.translate_batch(tokens, target_prefix=[[target]] * len(tokens), max_batch_size=4,
                                       beam_size=1, max_decoding_length=128)
        result["outputs"] = [tokenizer.decode(tokenizer.convert_tokens_to_ids(o.hypotheses[0][1:]),
                                              skip_special_tokens=True) for o in output]
    else:
        outputs = []
        for start in range(0, len(texts), 4):
            batch = tokenizer(texts[start:start + 4], return_tensors="pt", padding=True, truncation=True)
            with torch.no_grad():
                generated = model.generate(**batch, forced_bos_token_id=tokenizer.convert_tokens_to_ids(target),
                                           num_beams=1, do_sample=False, max_length=128)
            outputs += tokenizer.batch_decode(generated, skip_special_tokens=True)
        result["outputs"] = outputs
    seconds = time.perf_counter() - started
    return {**result, "load_seconds": round(load_seconds, 3), "seconds": round(seconds, 3),
            "sentences_per_second": round(len(texts) / seconds, 3), "parameters": parameters,
            "peak_rss_mb": peak_rss_mb()}


if __name__ == "__main__":
    request = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    response = run(request["kind"], Path(request["model"]), request["texts"])
    Path(sys.argv[2]).write_text(json.dumps(response, ensure_ascii=False), encoding="utf-8")
