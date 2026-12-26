"""Dataset and model resolution, deterministic batching."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from shadow import config, registry
from shadow.datasets.policy import check_training_source


def dataset_dir(reference: str) -> Path:
    path = config.safe_path(config.DATASETS / reference, roots=(config.DATASETS,))
    if not path.is_dir():
        raise ValueError(f"Dataset folder not found: {reference} (expected under {config.DATASETS})")
    return path


def model_dir(reference: str) -> Path:
    """An installed model id, or a folder inside the data directory holding config.json."""
    try:
        candidate = config.safe_path(reference)
    except ValueError:
        candidate = None
    found = candidate if candidate and (candidate / "config.json").is_file() else registry.path_of(reference)
    if (found / "model.bin").is_file():
        raise ValueError(f"{reference} is a CTranslate2 inference model and cannot be trained or converted. "
                         "Use the Hugging Face checkpoint (catalog ids ending in -base).")
    return found


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        raise ValueError(f"Missing dataset file: {path.name} in {path.parent}")
    with path.open(encoding="utf-8") as handle:
        records = [json.loads(line) for line in handle if line.strip()]


    if path.name in {"train.jsonl", "validation.jsonl"}:
        check_training_source(path.parent.parent.name)
        for record in records:
            check_training_source(record.get("source", ""))
        manifest = path.parent / "manifest.json"
        if manifest.is_file():
            files = json.loads(manifest.read_text(encoding="utf8")).get("files", {})
            for name, digest in files.items():
                source = config.safe_path(path.parent / name, roots=(path.parent,))
                if not source.is_file() or config.sha256_file(source) != digest:
                    raise ValueError(f"Dataset checksum mismatch: {name}")
    return records


def translation_records(path: Path) -> list[dict]:
    records = read_jsonl(path)
    for number, record in enumerate(records, 1):
        if not str(record.get("zh", "")).strip() or not str(record.get("km", "")).strip():
            raise ValueError(f"{path.name} line {number}: 'zh' and 'km' must be non-empty")
    if not records:
        raise ValueError(f"{path.name} is empty")
    return records


def fingerprint(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def epoch_groups(count: int, batch_size: int, accumulation: int, seed: int, epoch: int) -> list[list[list[int]]]:
    """Optimizer steps of one epoch: each is a list of micro-batches. A pure function of its arguments,
    so a resumed run continues at exactly the same data position."""
    import torch

    order = torch.randperm(count, generator=torch.Generator().manual_seed(seed * 100_003 + epoch)).tolist()
    batches = [order[i:i + batch_size] for i in range(0, count, batch_size)]
    return [batches[i:i + accumulation] for i in range(0, len(batches), accumulation)]
