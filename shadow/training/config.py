"""Training configuration (YAML or JSON -> validated model) and batch size recommendation."""
from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from shadow import hardware

DISTILL = ("distill_sequence", "distill_logits")
UNSUPPORTED = {
    "speaker": "Speaker model training is not supported: the speaker component uses a fixed embedding model and "
               "there is no consented, labelled speaker dataset or verified training recipe in this project.",
    "audio": "Audio separation training is not supported: it needs isolated speech/background stems, which this "
             "project does not have, and the separation model is used as a released checkpoint only.",
    "asr": "ASR fine-tuning is not implemented. Whisper is used as a released checkpoint.",
}


class TrainConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
    task: Literal["translation", "voice", "asr", "speaker", "audio"] = "translation"
    method: Literal["full", "lora", "qlora", "distill_sequence", "distill_logits"] = "lora"
    base_model: str  # installed model id, or a model folder under the data directory
    dataset: str  # "<name>/<version>" under data/datasets
    register_as: str | None = None

    epochs: int = Field(3, ge=1, le=1000)
    max_steps: int | None = Field(None, ge=1)
    batch_size: int | Literal["auto"] = "auto"
    gradient_accumulation: int = Field(1, ge=1, le=256)
    learning_rate: float | None = Field(None, gt=0, lt=1)
    weight_decay: float = Field(0.01, ge=0)
    warmup_ratio: float = Field(0.05, ge=0, le=0.5)
    schedule: Literal["linear", "cosine", "constant"] = "linear"
    label_smoothing: float = Field(0.1, ge=0, lt=1)
    max_grad_norm: float = Field(1.0, gt=0)
    max_source_length: int = Field(128, ge=8, le=1024)
    max_target_length: int = Field(128, ge=8, le=1024)
    precision: Literal["auto", "fp32", "fp16", "bf16"] = "auto"
    gradient_checkpointing: bool = False
    device: Literal["auto", "cpu", "cuda"] = "auto"
    seed: int = 42

    lora_r: int = Field(16, ge=1, le=256)
    lora_alpha: int = Field(32, ge=1)
    lora_dropout: float = Field(0.05, ge=0, lt=1)

    teacher_model: str | None = None
    student_model: str | None = None  # default student is base_model
    student_layers: int | None = Field(None, ge=1)  # shrink to this many encoder and decoder layers
    distill_temperature: float = Field(2.0, gt=0)
    distill_alpha: float = Field(0.5, ge=0, le=1)  # weight of the teacher term (logit distillation)
    teacher_beams: int = Field(4, ge=1, le=16)
    mix_gold: bool = False  # sequence distillation: also train on the human references

    eval_steps: int | None = Field(None, ge=1)  # None: at the end of every epoch
    eval_samples: int = Field(200, ge=1)
    eval_beams: int = Field(1, ge=1, le=16)
    metric: Literal["chrf", "loss"] = "chrf"
    early_stopping_patience: int = Field(3, ge=0)  # 0 disables
    save_steps: int = Field(100, ge=1)
    keep_checkpoints: int = Field(2, ge=1)
    max_runtime_minutes: float | None = Field(None, gt=0)  # stop cleanly before a notebook session ends

    platform: Literal["local", "kaggle", "colab", "paid"] = "local"
    allow_paid_gpu: bool = False
    hourly_price_usd: float | None = Field(None, ge=0)

    speaker: str | None = None  # voice: which speaker of the dataset to train

    @model_validator(mode="after")
    def _consistent(self):
        if self.task in UNSUPPORTED:
            raise ValueError(UNSUPPORTED[self.task])
        if self.platform == "paid" and not self.allow_paid_gpu:
            raise ValueError("Paid GPU training is disabled. Set allow_paid_gpu: true after deciding to pay for it.")
        if self.method in DISTILL and not self.teacher_model:
            raise ValueError(f"{self.method} needs teacher_model")
        if self.task == "voice" and self.method != "full":
            raise ValueError("Voice (VITS) training supports only method: full (adversarial fine-tuning); "
                             "LoRA, QLoRA and distillation are not available for this architecture.")
        if self.learning_rate is None:
            self.learning_rate = 2e-5 if self.method == "full" else 1e-4
        return self


def load_config(source: str | Path | dict) -> TrainConfig:
    if isinstance(source, dict):
        data = dict(source)
    else:
        data = yaml.safe_load(Path(source).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("A training config must be a mapping")
    return TrainConfig.model_validate(data)


def recommend_batch_size(method: str, info: dict | None = None) -> dict:
    """A starting point from memory size, not a measurement. Lower it if you hit out-of-memory."""
    info = info or hardware.detect()
    if info["gpus"]:
        vram = max(g["vram_total_mb"] for g in info["gpus"]) / 1024
        per_gb = {"full": 0.6, "lora": 1.0, "qlora": 1.5, "distill_sequence": 1.0, "distill_logits": 0.5}[method]
        size = max(1, min(64, int(vram * per_gb)))
        basis = f"{vram:.0f} GB VRAM"
    else:
        ram = info["ram_total_gb"]
        size = 1 if ram < 12 else 2 if ram < 24 else 4
        basis = f"{ram} GB RAM, no GPU (CPU training of a full-size model is impractically slow)"
    return {"batch_size": size, "basis": basis, "heuristic": True}
