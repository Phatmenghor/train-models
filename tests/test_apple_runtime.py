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
        # Global SHADOW_DEVICE=mps must not force MPS onto CPU-policy adapters (e.g. CTranslate2)
        monkeypatch.setenv("SHADOW_DEVICE", "mps")
        assert base.resolve_device("auto", mps_capable=False) == "cpu"
        assert base.resolve_device("auto", mps_capable=True) == "mps"


def test_resolve_device_mps_unavailable_raises(monkeypatch):
    monkeypatch.delenv("SHADOW_DEVICE", raising=False)
    with patch("torch.cuda.is_available", return_value=False), \
         patch("torch.backends.mps.is_available", return_value=False):
        with pytest.raises(RuntimeError, match="Apple MPS is not available"):
            base.resolve_device("mps")


def test_llm_resolve_gpu_layers_apple_metal(monkeypatch):
    monkeypatch.delenv("SHADOW_LLM_GPU_LAYERS", raising=False)
    monkeypatch.delenv("SHADOW_DEVICE", raising=False)
    with patch.object(llm_translate, "_apple_metal_available", return_value=True):
        assert llm_translate._resolve_gpu_layers("cpu", "auto") == -1
        assert llm_translate._resolve_gpu_layers("cpu", "cpu") == 0
        monkeypatch.setenv("SHADOW_DEVICE", "cpu")
        assert llm_translate._resolve_gpu_layers("cpu", "auto") == 0
        monkeypatch.delenv("SHADOW_DEVICE", raising=False)
        monkeypatch.setenv("SHADOW_LLM_GPU_LAYERS", "12")
        assert llm_translate._resolve_gpu_layers("cpu", "auto") == 12


def test_llm_sanitize_output_strips_quoted_prefix():
    assert llm_translate.sanitize_output('"Khmer: សួស្តី"') == "សួស្តី"
    assert llm_translate.sanitize_output('"Khmer": សួស្តី') == "សួស្តី"
    assert llm_translate.sanitize_output('Khmer translation: "សួស្តី"') == "សួស្តី"


def test_workflow_apple_gpu_reconciliation_not_cuda():
    from desktop.workflow import reconcile_gpu_status

    res = reconcile_gpu_status(
        {"gpus": [{"vendor": "apple", "name": "Apple M1 Pro", "cores": 14, "unified_memory": True}], "mps": True},
        {},
        {},
    )
    assert res["worker_device"] == "apple"
    assert res["gpu_runtime_status"] == "active"
    assert "CUDA" not in res["detail"]
    assert "Apple" in res["detail"]

    # Without mps/metal_llama, Apple GPU inventory alone must not claim active runtime
    res_no_accel = reconcile_gpu_status(
        {"gpus": [{"vendor": "apple", "name": "Apple M1 Pro", "cores": 14, "unified_memory": True}]},
        {},
        {},
    )
    assert res_no_accel["worker_device"] == "apple"
    assert res_no_accel["gpu_runtime_status"] == "unavailable"


def test_hardware_detect_reports_apple_fields():
    info = hardware.detect()
    assert "mps" in info
    assert "metal_llama" in info
    assert "apple_silicon" in info
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        assert info["apple_silicon"] is True
        assert info["gpus"] and info["gpus"][0]["vendor"] == "apple"
