"""Adapter factory. The catalog's `adapter` field decides which class runs a model."""
from __future__ import annotations

import importlib

from shadow import registry
from shadow.components.base import Component

ADAPTERS = {
    "faster-whisper": ("shadow.components.asr", "WhisperASR"),
    "ct2-translation": ("shadow.components.translate", "CT2Translator"),
    "hf-translation": ("shadow.components.translate", "TransformersTranslator"),
    "voxcpm": ("shadow.components.voice", "VoxCPMVoice"),
    "voxcpm2-mlx": ("shadow.components.voice", "VoxCPM2Voice"),
    "sherpa-diarization": ("shadow.components.speaker", "SherpaDiarizer"),
    "sherpa-separation": ("shadow.components.audio", "SherpaSeparator"),
}


def adapter_name(model_id: str) -> str:
    return registry.get(model_id)["meta"]["adapter"]


_warm: dict = {}  # the speech models a batch keeps loaded between films


def create(model_id: str, **options) -> Component:
    name = adapter_name(model_id)
    if name not in ADAPTERS:
        raise ValueError(f"Model {model_id} needs unknown adapter {name!r}")
    module, class_name = ADAPTERS[name]
    kind = getattr(importlib.import_module(module), class_name)
    if not (Component.keep_warm and model_id.startswith(("asr-", "tts-"))):
        return kind(model_id, **options)
    key = (model_id, tuple(sorted(options.items())))
    if key not in _warm:
        _warm[key] = kind(model_id, **options)
    return _warm[key]
