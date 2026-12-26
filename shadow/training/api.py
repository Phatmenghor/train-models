"""Routes under /training."""
from __future__ import annotations

import json

from fastapi import APIRouter

from shadow import config, jobs
from shadow.training.config import DISTILL, UNSUPPORTED, TrainConfig, load_config, recommend_batch_size

router = APIRouter(prefix="/training")
METHODS = ("full", "lora", "qlora") + DISTILL


@router.get("/options")
def options():
    return {"methods": list(METHODS), "unsupported": UNSUPPORTED,
            "voice": "full fine-tuning through an external recipe on a CUDA machine only",
            "asr": "Whisper LoRA (task: asr, method: lora) from a Hugging Face checkpoint",
            "batch_size": {method: recommend_batch_size(method) for method in METHODS},
            "asr_batch_size": recommend_batch_size("lora", task="asr"),
            "schema": TrainConfig.model_json_schema()}


@router.post("/validate")
def validate(body: dict):
    return load_config(body).model_dump()


@router.post("/jobs", status_code=201)
def create(body: dict):
    cfg = load_config(body)
    return jobs.create("distill" if cfg.method in DISTILL else "train", cfg.model_dump())


def _runs() -> dict:
    if not config.CHECKPOINTS.is_dir():
        return {}
    return {p.name: p for p in sorted(config.CHECKPOINTS.iterdir())
            if (p / "config.json").is_file() or (p / "report.json").is_file()}


def _read(path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


@router.get("/runs")
def runs():
    return [{"run": name, "report": _read(path / "report.json")} for name, path in _runs().items()]


@router.get("/runs/{name}")
def run_detail(name: str):
    path = _runs().get(name)
    if path is None:
        raise KeyError(f"No training run {name}")
    metrics = path / "metrics.jsonl"
    lines = metrics.read_text(encoding="utf-8").splitlines() if metrics.is_file() else []
    return {"run": name, "config": _read(path / "config.json"), "report": _read(path / "report.json"),
            "history": [json.loads(line) for line in lines[-2000:]]}
