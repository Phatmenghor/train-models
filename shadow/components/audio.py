"""Dialogue/background separation with sherpa-onnx (Spleeter or UVR MDX models).

Spleeter is trained on music (vocals/accompaniment), not film dialogue: some speech can remain in
the background and vocal-like effects can be removed with the speech. Benchmark real material.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import soundfile as sf

from shadow import registry
from shadow.components.base import Component

CHUNK_SECONDS = 30
OVERLAP_SECONDS = 1.0


class SherpaSeparator(Component):
    gpu_capable = False

    def _load(self):
        import sherpa_onnx

        root = registry.path_of(self.model_id)
        meta = registry.get(self.model_id)["meta"]
        files = meta["model_files"]
        if "uvr" in files:
            family = {"uvr": sherpa_onnx.OfflineSourceSeparationUvrModelConfig(model=str(root / files["uvr"]))}
        else:
            family = {"spleeter": sherpa_onnx.OfflineSourceSeparationSpleeterModelConfig(
                vocals=str(root / files["vocals"]), accompaniment=str(root / files["accompaniment"]))}
        self.speech_stem = int(meta.get("speech_stem", 0))
        configuration = sherpa_onnx.OfflineSourceSeparationConfig(
            model=sherpa_onnx.OfflineSourceSeparationModelConfig(**family, num_threads=max(self.threads, os.cpu_count() or 1)))  # separation runs alone and is the slowest step
        if not configuration.validate():
            raise RuntimeError(f"Invalid separation model files in {root}")
        return sherpa_onnx.OfflineSourceSeparation(configuration)

    def _split(self, block: np.ndarray, rate: int) -> tuple[np.ndarray, np.ndarray, int]:
        """block is (frames, 2); returns vocals and accompaniment as (frames, 2)."""
        output = self.model.process(sample_rate=rate, samples=np.ascontiguousarray(block.T))
        stems = [np.asarray(stem.data, dtype="float32").T for stem in output.stems[:2]]
        speech = getattr(self, "speech_stem", 0)
        vocals, rest = stems[speech], stems[1 - speech]
        return vocals, rest, output.sample_rate

    def separate(self, source: Path, background: Path, dialogue: Path, check=None) -> None:
        """Process in overlapping chunks and crossfade the joins, holding one chunk in memory."""
        with sf.SoundFile(source) as reader:
            rate = reader.samplerate
            step, overlap = CHUNK_SECONDS * rate, int(OVERLAP_SECONDS * rate)
            writers, tails, position = None, None, 0
            try:
                while position < reader.frames:
                    if check:
                        check()
                    reader.seek(position)
                    block = reader.read(step + overlap, dtype="float32", always_2d=True)
                    if block.shape[1] == 1:
                        block = np.repeat(block, 2, axis=1)
                    vocals, rest, out_rate = self._split(block[:, :2], rate)
                    if writers is None:
                        writers = [sf.SoundFile(p, "w", out_rate, 2, "PCM_16") for p in (dialogue, background)]
                    last = position + step + overlap >= reader.frames
                    keep = int(round(step * out_rate / rate))
                    fade = int(round(overlap * out_rate / rate))
                    stems = [vocals, rest]
                    if tails:
                        for stem, tail in zip(stems, tails):
                            length = min(len(tail), len(stem))
                            ramp = np.linspace(0, 1, length, dtype="float32")[:, None]
                            stem[:length] = stem[:length] * ramp + tail[:length] * (1 - ramp)
                    if position == 0:
                        # The model's first samples can spike to full scale; fade them in.
                        ramp = np.linspace(0, 1, min(len(vocals), out_rate // 100), dtype="float32")[:, None]
                        for stem in stems:
                            stem[:len(ramp)] *= ramp
                    for writer, stem in zip(writers, stems):
                        writer.write(np.clip(stem if last else stem[:keep], -1, 1))
                    if last:
                        break
                    tails = [stem[keep:keep + fade].copy() for stem in stems]
                    position += step
            finally:
                for writer in writers or []:
                    writer.close()
