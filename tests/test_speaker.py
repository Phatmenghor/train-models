from types import SimpleNamespace

import numpy as np
import soundfile as sf

from shadow.components.speaker import SherpaDiarizer


def test_diarization_excludes_padded_turns(tmp_path, monkeypatch):
    audio = tmp_path / "speech.wav"
    sf.write(audio, np.zeros(16015, dtype="float32"), 16000)
    turns = [
        SimpleNamespace(start=0.1, end=1.1, speaker=7),
        SimpleNamespace(start=1.006, end=1.2, speaker=8),
    ]
    model = SimpleNamespace(
        sample_rate=16000,
        process=lambda _: SimpleNamespace(sort_by_start_time=lambda: turns),
    )
    diarizer = SherpaDiarizer("spk-diarization")
    monkeypatch.setattr(diarizer, "_model", model)

    assert diarizer.diarize(audio) == [{"start": 0.1, "end": 1.0, "speaker": "SPEAKER_00"}]
