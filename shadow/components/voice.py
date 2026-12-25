"""Khmer speech synthesis with a VITS checkpoint (facebook/mms-tts-khm: one speaker).

The profiles below are pitch and tempo variants of that one voice, made with signal processing.
They are not different people, and the model has no emotion control.
"""
from __future__ import annotations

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
