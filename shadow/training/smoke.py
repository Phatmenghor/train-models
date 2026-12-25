"""`python -m shadow.training.smoke <model_dir>`: a few real training steps on an installed model.

Proves the model loads, backpropagates and updates on this machine. It trains on three greeting pairs, so it
says nothing about quality, and saves nothing.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import psutil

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
    return {"model": str(directory), "family": adapter.family, "languages": [adapter.source, adapter.target],
            "method": method, "device": device, "steps": steps, "losses": losses,
            "seconds_per_step": round(seconds / steps, 2),
            "trainable_parameters": sum(p.numel() for p in parameters),
            "total_parameters": sum(p.numel() for p in model.parameters()),
            "rss_mb_after": round(psutil.Process().memory_info().rss / 2**20),
            "note": "Mechanical check only; not a quality result."}


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m shadow.training.smoke")
    parser.add_argument("model_dir", help="installed model id or model folder")
    parser.add_argument("--method", default="lora", choices=["full", "lora", "qlora"])
    parser.add_argument("--steps", type=int, default=3)
    arguments = parser.parse_args()
    folder = Path(arguments.model_dir)
    folder = folder if (folder / "config.json").is_file() else data.model_dir(arguments.model_dir)
    print(json.dumps(run(folder, arguments.method, arguments.steps), indent=2))


if __name__ == "__main__":
    main()
