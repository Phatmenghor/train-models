"""`python -m shadow.training.smoke <model_dir>`: a few real training steps on an installed model.

Proves the model loads, backpropagates and updates on this machine. It trains on three greeting pairs, so it
says nothing about quality, and saves nothing.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import psutil

from shadow import config
from shadow.training import adapters, data
from shadow.training.config import TrainConfig

PAIRS = [{"zh": "你好。", "km": "សួស្តី។"}, {"zh": "谢谢你。", "km": "អរគុណ។"}, {"zh": "再见。", "km": "លាហើយ។"}]


def run(directory: Path, method: str = "lora", steps: int = 3) -> dict:
    import torch

    from shadow.training.trainer import _loss

    cfg = TrainConfig(name="smoke", method=method, base_model=str(directory), dataset="unused")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(cfg.seed)
    adapter = adapters.Seq2Seq(directory)
    model = adapters.build_model(cfg, directory, device).train()
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=cfg.learning_rate)
    batch = adapter.batch(PAIRS, cfg, model.config, device)
    labels = batch.pop("labels")
    losses, started = [], time.perf_counter()
    for _ in range(steps):
        loss = _loss(model(**batch, use_cache=False).logits, labels, 0.0)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        losses.append(round(float(loss.detach()), 4))
    seconds = time.perf_counter() - started
    if not all(math.isfinite(value) for value in losses):
        raise RuntimeError(f"Training produced a non-finite loss: {losses}")
    return {"model": str(directory), "family": adapter.family, "languages": [adapter.source, adapter.target],
            "method": method, "device": device, "steps": steps, "losses": losses,
            "seconds_per_step": round(seconds / steps, 2),
            "trainable_parameters": sum(p.numel() for p in parameters),
            "total_parameters": sum(p.numel() for p in model.parameters()),
            "rss_mb_after": round(psutil.Process().memory_info().rss / 2**20),
            "peak_vram_mb": round(torch.cuda.max_memory_reserved() / 2**20) if device == "cuda" else None,
            "note": "Mechanical check only; not a quality result."}


def make_data() -> list[str]:
    """Write tiny datasets for the *_smoke.yaml configs. Mechanical check only: three greeting pairs, and
    for ASR generated tones labelled with text. Neither can teach a model anything."""
    import numpy as np
    import soundfile

    written = []
    for name in ("smoke/1", "smoke-asr/1"):
        folder = config.DATASETS / name
        if folder.exists():
            continue
        (folder / "audio").mkdir(parents=True)
        rows = []
        for index, pair in enumerate(PAIRS * 22):
            if name == "smoke/1":
                rows.append({**pair, "source": "smoke", "license": "test-only"})
                continue
            clip = f"audio/{index:02d}.wav"
            wave = 0.2 * np.sin(2 * np.pi * (200 + 10 * index) * np.arange(32000) / 16000)
            soundfile.write(folder / clip, wave.astype("float32"), 16000)
            rows.append({"audio": clip, "text": pair["zh"], "speaker": "synthetic-tone",
                         "consent": "generated signal, no person", "license": "test-only"})
        for split in ("train", "validation"):
            (folder / f"{split}.jsonl").write_text(
                "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        written.append(str(folder))
    return written


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m shadow.training.smoke")
    parser.add_argument("model_dir", nargs="?", help="installed model id or model folder")
    parser.add_argument("--make-data", action="store_true", help="write the datasets the smoke configs use")
    parser.add_argument("--method", default="lora", choices=["full", "lora", "qlora"])
    parser.add_argument("--steps", type=int, default=3)
    arguments = parser.parse_args()
    if arguments.make_data:
        print(json.dumps({"written": make_data()}))
        return
    if not arguments.model_dir:
        parser.error("model_dir is required")
    folder = Path(arguments.model_dir)
    folder = folder if (folder / "config.json").is_file() else data.model_dir(arguments.model_dir)
    print(json.dumps(run(folder, arguments.method, arguments.steps), indent=2))


if __name__ == "__main__":
    main()
