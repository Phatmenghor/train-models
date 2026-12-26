"""Speaker diarization with sherpa-onnx: pyannote segmentation, speaker embeddings, clustering."""
from __future__ import annotations

import os
from pathlib import Path

import soundfile as sf

from shadow import registry
from shadow.components.base import Component

DEFAULT_THRESHOLD = 0.72  # 0.5 and 0.7 over-split speakers (data/reports/component_eval.jsonl)
MERGE_GAP_SECONDS = 0.35
MICRO_TURN_SECONDS = 0.6
SPURIOUS_SPEAKER_SECONDS = 1.5
SPURIOUS_SPEAKER_RATIO = 0.05
REASSIGN_MAX_GAP_SECONDS = 1.0


def _merge_same_speaker_gaps(turns: list[dict], max_gap: float = MERGE_GAP_SECONDS) -> list[dict]:
    merged: list[dict] = []
    for turn in turns:
        if merged and turn["speaker"] == merged[-1]["speaker"] and (turn["start"] - merged[-1]["end"]) < max_gap:
            merged[-1]["end"] = max(merged[-1]["end"], turn["end"])
        else:
            merged.append({"start": float(turn["start"]), "end": float(turn["end"]), "speaker": turn["speaker"]})
    return merged


def postprocess_turns(
    turns: list[dict],
    *,
    merge_gap: float = MERGE_GAP_SECONDS,
    micro_turn_max: float = MICRO_TURN_SECONDS,
    spurious_max_duration: float = SPURIOUS_SPEAKER_SECONDS,
    spurious_max_ratio: float = SPURIOUS_SPEAKER_RATIO,
    reassign_max_gap: float = REASSIGN_MAX_GAP_SECONDS,
    collapse_rare: bool = True,
) -> list[dict]:
    """Clean raw diarization turns: merge micro-gaps, absorb spurious micro-speakers, normalize IDs."""
    if not turns:
        return []

    ordered = sorted(
        ({"start": float(t["start"]), "end": float(t["end"]), "speaker": t["speaker"]} for t in turns),
        key=lambda t: (t["start"], t["end"]),
    )
    cleaned = _merge_same_speaker_gaps(ordered, max_gap=merge_gap)

    durations: dict = {}
    for turn in cleaned:
        durations[turn["speaker"]] = durations.get(turn["speaker"], 0.0) + max(0.0, turn["end"] - turn["start"])
    total_duration = sum(durations.values())

    if collapse_rare and len(durations) > 1 and total_duration > 0:
        spurious = {
            spk for spk, dur in durations.items()
            if dur < spurious_max_duration and (dur / total_duration) < spurious_max_ratio
        }
        dominant = set(durations) - spurious
        if spurious and dominant:
            reassigned = False
            for idx, turn in enumerate(cleaned):
                if turn["speaker"] not in spurious or (turn["end"] - turn["start"]) >= micro_turn_max:
                    continue
                candidates: list[tuple[float, object]] = []
                for prev_idx in range(idx - 1, -1, -1):
                    if cleaned[prev_idx]["speaker"] in dominant:
                        candidates.append((max(0.0, turn["start"] - cleaned[prev_idx]["end"]),
                                           cleaned[prev_idx]["speaker"]))
                        break
                for next_idx in range(idx + 1, len(cleaned)):
                    if cleaned[next_idx]["speaker"] in dominant:
                        candidates.append((max(0.0, cleaned[next_idx]["start"] - turn["end"]),
                                           cleaned[next_idx]["speaker"]))
                        break
                if candidates:
                    gap, target_speaker = min(candidates, key=lambda item: item[0])
                    if gap <= reassign_max_gap:
                        turn["speaker"] = target_speaker
                        reassigned = True
            if reassigned:
                cleaned = _merge_same_speaker_gaps(cleaned, max_gap=merge_gap)

    mapping: dict = {}
    normalized: list[dict] = []
    for turn in cleaned:
        speaker = turn["speaker"]
        if speaker not in mapping:
            mapping[speaker] = f"SPEAKER_{len(mapping):02d}"
        normalized.append({
            "start": round(turn["start"], 3),
            "end": round(turn["end"], 3),
            "speaker": mapping[speaker],
        })
    return normalized


class SherpaDiarizer(Component):
    gpu_capable = False
    num_speakers = -1
    threshold = DEFAULT_THRESHOLD

    def __init__(self, model_id: str, threshold: float | None = None, **options):
        super().__init__(model_id, **options)
        if threshold is not None:
            self.threshold = float(threshold)
        elif os.environ.get("SHADOW_DIARIZATION_THRESHOLD"):
            self.threshold = float(os.environ["SHADOW_DIARIZATION_THRESHOLD"])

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
            min_duration_on=0.35, min_duration_off=0.5)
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
        # Sherpa may emit turns in the padded tail. Round the cap down to
        # millisecond precision so postprocessing cannot extend past the audio.
        duration = (len(audio) * 1000 // rate) / 1000
        raw = []
        for turn in turns:
            start = max(0.0, float(turn.start))
            end = min(duration, float(turn.end))
            if start < end:
                raw.append({"start": start, "end": end, "speaker": int(turn.speaker)})
        return postprocess_turns(raw, collapse_rare=(num_speakers is None or num_speakers <= 0))
