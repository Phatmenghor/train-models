"""Common lifecycle for model adapters: load on demand, unload to give memory back."""
from __future__ import annotations

import gc
import time

import psutil


class Component:
    def __init__(self, model_id: str, device: str = "cpu", threads: int = 4, compute_type: str = "int8"):
        self.model_id = model_id
        self.device = device
        self.threads = threads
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
