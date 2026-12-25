"""Speaker diarization with sherpa-onnx: pyannote segmentation, speaker embeddings, clustering."""
from __future__ import annotations

from pathlib import Path

import soundfile as sf

from shadow import registry
from shadow.components.base import Component


class SherpaDiarizer(Component):
    num_speakers = -1
    threshold = 0.5

    def _load(self):
        import sherpa_onnx

        root = registry.path_of(self.model_id)
        files = registry.get(self.model_id)["meta"]["model_files"]
        configuration = sherpa_onnx.OfflineSpeakerDiarizationConfig(
            segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
                pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(
                    model=str(root / files["segmentation"])), num_threads=self.threads),
            embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(
                model=str(root / files["embedding"]), num_threads=self.threads),
            clustering=sherpa_onnx.FastClusteringConfig(num_clusters=self.num_speakers, threshold=self.threshold),
            min_duration_on=0.3, min_duration_off=0.5)
        if not configuration.validate():
            raise RuntimeError(f"Invalid diarization model files in {root}")
        return sherpa_onnx.OfflineSpeakerDiarization(configuration)

    def diarize(self, path: Path, num_speakers: int | None = None) -> list[dict]:
        wanted = int(num_speakers) if num_speakers else -1
        if wanted != self.num_speakers:
            self.num_speakers = wanted
            self.unload()
        audio, rate = sf.read(path, dtype="float32", always_2d=False)
        if rate != self.model.sample_rate or audio.ndim != 1:
            raise ValueError(f"Diarization needs {self.model.sample_rate} Hz mono audio")
        turns = self.model.process(audio).sort_by_start_time()
        return [{"start": round(t.start, 3), "end": round(t.end, 3), "speaker": int(t.speaker)} for t in turns]
