"""Common lifecycle for model adapters: load on demand, unload to give memory back."""
from __future__ import annotations

import gc
import os
import time

import psutil


def resolve_device(requested: str = "auto") -> str:
    """`auto` follows SHADOW_DEVICE, then uses the GPU when CTranslate2 and the driver can see one."""
    if requested == "auto":
        requested = os.environ.get("SHADOW_DEVICE") or "auto"
    if requested not in ("auto", "cpu", "cuda"):
        raise ValueError(f"Device must be auto, cpu or cuda, not {requested!r}")
    if requested == "cpu":
        return "cpu"
    try:
        import torch

        available = torch.cuda.is_available()
    except ImportError:
        available = False
    if requested == "cuda" and not available:
        raise RuntimeError("SHADOW_DEVICE=cuda but no CUDA GPU is visible to this process")
    return "cuda" if available else "cpu"


class Component:
    gpu_capable = True  # False: the installed runtime has no CUDA build

    def __init__(self, model_id: str, device: str = "auto", threads: int = 4, compute_type: str = "int8"):
        self.model_id = model_id
        self.device = resolve_device(device) if self.gpu_capable else "cpu"
        self.threads = threads
        if self.device == "cuda" and compute_type == "int8":
            compute_type = os.environ.get("SHADOW_GPU_COMPUTE") or "int8_float16"
        self.compute_type = compute_type
        self.load_seconds: float | None = None
        self._model = None

    def _load(self):
        raise NotImplementedError

    @property
    def model(self):
        if self._model is None:
            started = time.perf_counter()
            self._model = self._load()
            self.load_seconds = round(time.perf_counter() - started, 3)
        return self._model

    def unload(self) -> None:
        self._model = None
        gc.collect()

    def __enter__(self):
        self.model
        return self

    def __exit__(self, *exc):
        self.unload()


def rss_mb() -> float:
    return round(psutil.Process().memory_info().rss / 2**20, 1)
