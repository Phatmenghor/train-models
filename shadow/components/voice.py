"""Khmer speech synthesis with a VITS checkpoint (facebook/mms-tts-khm: one speaker).

The profiles below are pitch and tempo variants of that one voice, made with signal processing.
They are not different people, and the model has no emotion control.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import soundfile as sf

from shadow import registry
from shadow.components.base import Component
from shadow.text import khmer

VOICE_PROFILES = {
    "neutral": {"semitones": 0.0, "label": "Base voice"},
    "lower": {"semitones": -2.5, "label": "Base voice, lowered"},
    "low": {"semitones": -4.0, "label": "Base voice, much lower"},
    "higher": {"semitones": 2.5, "label": "Base voice, raised"},
    "high": {"semitones": 4.0, "label": "Base voice, much higher"},
}


class VitsVoice(Component):
    def _load(self):
        import torch
        from transformers import AutoTokenizer, VitsModel

        torch.set_num_threads(self.threads)
        path = str(registry.path_of(self.model_id))
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        return VitsModel.from_pretrained(path, local_files_only=True).to(self.device).eval()

    def pitch_of(self, profile: dict) -> float:
        name = profile.get("voice", "neutral")
        if name not in VOICE_PROFILES:
            raise ValueError(f"Unknown voice profile {name!r}. Choose one of {sorted(VOICE_PROFILES)}")
        return VOICE_PROFILES[name]["semitones"]

    def synthesize(self, text: str, target: Path, pronunciations: dict | None = None, seed: int = 555) -> Path:
        """Write mono WAV. The fixed seed keeps regeneration reproducible."""
        import torch

        model = self.model
        pieces = khmer.split_long(khmer.verbalize(text, pronunciations))
        rate = model.config.sampling_rate
        audio = []
        for piece in pieces:
            inputs = self.tokenizer(piece, return_tensors="pt").to(self.device)
            if inputs["input_ids"].shape[1] == 0:
                continue  # nothing the model can pronounce (punctuation or foreign script only)
            torch.manual_seed(seed)
            with torch.inference_mode():
                audio.append(model(**inputs).waveform[0].cpu().numpy())
            audio.append(np.zeros(int(rate * 0.18), dtype="float32"))
        if not audio:
            raise ValueError("The text contains nothing this voice can pronounce")
        sf.write(target, np.concatenate(audio[:-1]), rate, subtype="PCM_16")
        return target


class GraphemeVitsVoice(VitsVoice):
    """A VITS voice exported to ONNX with a character vocabulary (tts_meta.json). CPU only here."""

    gpu_capable = False

    def _load(self):
        import onnxruntime

        root = registry.path_of(self.model_id)
        meta = json.loads((root / "tts_meta.json").read_text(encoding="utf-8"))
        self.meta = meta
        self.ids = {character: index for index, character in enumerate(meta["vocab"])}
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = self.threads
        model = root / registry.get(self.model_id)["meta"]["model_files"]["onnx"]
        return onnxruntime.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])

    def tokens(self, text: str) -> list[int]:
        found = [self.ids[c] for c in text if c in self.ids]
        if not found or not self.meta.get("add_blank"):
            return found
        blank = self.ids[self.meta["blank"]]
        output = [blank]
        for value in found:
            output += [value, blank]
        return output

    def synthesize(self, text: str, target: Path, pronunciations: dict | None = None, seed: int = 555) -> Path:
        import onnxruntime

        onnxruntime.set_seed(seed)  # must precede session creation to have an effect
        session = self.model
        rate = self.meta["sample_rate"]
        audio = []
        for piece in khmer.split_long(khmer.verbalize(text, pronunciations)):
            ids = self.tokens(piece)
            if not ids:
                continue
            x = np.array([ids], dtype=np.int64)
            wave = session.run(None, {"x": x, "x_lengths": np.array([x.shape[1]], dtype=np.int64)})[0]
            audio.append(np.clip(np.asarray(wave, dtype="float32").reshape(-1), -1, 1))
            audio.append(np.zeros(int(rate * 0.18), dtype="float32"))
        if not audio:
            raise ValueError("The text contains nothing this voice can pronounce")
        sf.write(target, np.concatenate(audio[:-1]), rate, subtype="PCM_16")
        return target


class VitsOnnxVoice(VitsVoice):
    """A Hugging Face VITS checkpoint exported to ONNX (`model.onnx` + tokenizer + `config.json`)."""

    gpu_capable = False

    def _load(self):
        import onnxruntime
        from transformers import AutoTokenizer

        root = registry.path_of(self.model_id)
        config_data = json.loads((root / "config.json").read_text(encoding="utf-8"))
        self.sampling_rate = int(config_data.get("sampling_rate", 16_000))
        self.tokenizer = AutoTokenizer.from_pretrained(str(root), local_files_only=True)
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = self.threads
        onnx_name = registry.get(self.model_id)["meta"].get("model_files", {}).get("onnx", "model.onnx")
        return onnxruntime.InferenceSession(str(root / onnx_name), options, providers=["CPUExecutionProvider"])

    def synthesize(self, text: str, target: Path, pronunciations: dict | None = None, seed: int = 555) -> Path:
        """Write mono WAV using the ONNX-exported VITS checkpoint."""
        session = self.model
        pieces = khmer.split_long(khmer.verbalize(text, pronunciations))
        rate = self.sampling_rate
        audio = []
        for piece in pieces:
            inputs = self.tokenizer(piece, return_tensors="np")
            input_ids = np.asarray(inputs["input_ids"], dtype=np.int64)
            if input_ids.shape[1] == 0:
                continue  # nothing the model can pronounce (punctuation or foreign script only)
            waveform = session.run(None, {"input_ids": input_ids})[0]
            audio.append(np.clip(np.asarray(waveform, dtype="float32").reshape(-1), -1.0, 1.0))
            audio.append(np.zeros(int(rate * 0.18), dtype="float32"))
        if not audio:
            raise ValueError("The text contains nothing this voice can pronounce")
        sf.write(target, np.concatenate(audio[:-1]), rate, subtype="PCM_16")
        return target
