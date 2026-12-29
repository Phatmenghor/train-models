"""Common lifecycle for model adapters: load on demand, unload to give memory back."""
from __future__ import annotations

import gc
import os
import time

import psutil


def resolve_device(requested: str = "auto", *, mps_capable: bool = False) -> str:
    """`auto` follows SHADOW_DEVICE, then uses CUDA (or MPS when the adapter supports it)."""
    from_env = requested == "auto"
    if from_env:
        requested = (os.environ.get("SHADOW_DEVICE") or "auto").strip().lower()
    if requested not in ("auto", "cpu", "cuda", "mps"):
        raise ValueError(f"Device must be auto, cpu, cuda or mps, not {requested!r}")
    if requested == "cpu":
        return "cpu"
    try:
        import torch

        cuda_available = torch.cuda.is_available()
        mps_available = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
    except ImportError:
        cuda_available = False
        mps_available = False
    if requested == "cuda":
        if not cuda_available:
            raise RuntimeError("SHADOW_DEVICE=cuda but no CUDA GPU is visible to this process")
        return "cuda"
    if requested == "mps":
        # A global SHADOW_DEVICE=mps preference must not force MPS onto adapters
        # whose verified policy is CPU (e.g., CTranslate2 / faster-whisper).
        if from_env and not mps_capable:
            return "cpu"
        if not mps_available:
            raise RuntimeError("SHADOW_DEVICE=mps but Apple MPS is not available in this process")
        return "mps"
    if cuda_available:
        return "cuda"
    if mps_capable and mps_available:
        return "mps"
    return "cpu"


class Component:
    gpu_capable = True  # False: the installed runtime has no CUDA build
    mps_capable = False  # True only for adapters verified faster and accurate on Apple MPS

    def __init__(self, model_id: str, device: str = "auto", threads: int = 4, compute_type: str = "int8"):
        self.model_id = model_id
        self.device = resolve_device(device, mps_capable=self.mps_capable) if self.gpu_capable else "cpu"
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

    keep_warm = False  # set by a worker that has another film of the same series to do

    def __enter__(self):
        self.model
        return self

    def __exit__(self, *exc):
        if not (Component.keep_warm and self.model_id.startswith(("asr-", "tts-"))):
            self.unload()


def rss_mb() -> float:
    return round(psutil.Process().memory_info().rss / 2**20, 1)
