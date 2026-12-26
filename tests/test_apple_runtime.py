"""Tests for Apple Silicon runtime selection, hardware detection, and Metal offload."""
from __future__ import annotations

import platform
from unittest.mock import patch

import pytest

from shadow import hardware
from shadow.components import base, llm_translate


def test_resolve_device_rejects_invalid():
    with pytest.raises(ValueError, match="auto, cpu, cuda or mps"):
        base.resolve_device("tpu")


def test_resolve_device_mps_capability_gating(monkeypatch):
    monkeypatch.delenv("SHADOW_DEVICE", raising=False)
    with patch("torch.cuda.is_available", return_value=False), \
         patch("torch.backends.mps.is_available", return_value=True):
        assert base.resolve_device("auto", mps_capable=False) == "cpu"
        assert base.resolve_device("auto", mps_capable=True) == "mps"
        assert base.resolve_device("mps", mps_capable=False) == "mps"
        assert base.resolve_device("cpu", mps_capable=True) == "cpu"


def test_resolve_device_mps_unavailable_raises(monkeypatch):
    monkeypatch.delenv("SHADOW_DEVICE", raising=False)
    with patch("torch.cuda.is_available", return_value=False), \
         patch("torch.backends.mps.is_available", return_value=False):
        with pytest.raises(RuntimeError, match="Apple MPS is not available"):
            base.resolve_device("mps")


def test_llm_resolve_gpu_layers_apple_metal(monkeypatch):
    monkeypatch.delenv("SHADOW_LLM_GPU_LAYERS", raising=False)
    with patch.object(llm_translate, "_apple_metal_available", return_value=True):
        assert llm_translate._resolve_gpu_layers("cpu", "auto") == -1
        assert llm_translate._resolve_gpu_layers("cpu", "cpu") == 0
        monkeypatch.setenv("SHADOW_LLM_GPU_LAYERS", "12")
        assert llm_translate._resolve_gpu_layers("cpu", "auto") == 12


def test_hardware_detect_reports_apple_fields():
    info = hardware.detect()
    assert "mps" in info
    assert "metal_llama" in info
    assert "apple_silicon" in info
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        assert info["apple_silicon"] is True
        assert info["gpus"] and info["gpus"][0]["vendor"] == "apple"
