"""Exercise the offline adapter and film pipeline with a fake executable."""
import json
import sys
from types import SimpleNamespace

import pytest

from shadow import pipeline, registry
from shadow.components import create

MODEL_ID = "tts-voxcpm2"


@pytest.fixture
def fake_voxcpm(tmp_path, monkeypatch):
    python = tmp_path / "fake-voxcpm"
    trace = tmp_path / "trace.jsonl"
    python.write_text(f"#!{sys.executable}\n" + """
import json
import os
import sys
import wave

assert os.environ["HF_HUB_OFFLINE"] == "1"
assert os.environ["TORCH_FORCE_WEIGHTS_ONLY_LOAD"] == "1"
assert "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD" not in os.environ
assert os.path.isdir(sys.argv[-2])
with open(os.environ["VOX_TRACE"], "a", encoding="utf-8", buffering=1) as trace:
    def reply(**fields):
        print(json.dumps(fields), flush=True)

    print(json.dumps({"event": "start"}), file=trace)
    if os.environ.get("VOX_FAIL"):
        reply(error="invalid local weights")
        sys.exit()
    reply(ok=True)
    for line in sys.stdin:
        request = json.loads(line)
        print(json.dumps(request), file=trace)
        if request["text"].endswith(")fail"):
            reply(error="test generation error")
            continue
        with wave.open(request["target"], "wb") as output:
            output.setparams((1, 2, 44100, 0, "NONE", "not compressed"))
            output.writeframes((b"\\x00\\x10" * 50 + b"\\x00\\xf0" * 50) * 441)
        reply(ok=True, peak_memory_mb=4321.0)
    print(json.dumps({"event": "stop"}), file=trace)
""", encoding="utf-8")
    python.chmod(0o755)
    monkeypatch.setenv("SHADOW_MLX_PYTHON", str(python))
    monkeypatch.setenv("VOX_TRACE", str(trace))
    monkeypatch.setenv("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    model = tmp_path / "local model"
    model.mkdir()
    monkeypatch.setattr(registry, "get", lambda model_id: {
        "directory": str(model), "revision": "test", "meta": registry.catalog()[model_id],
    })
    return lambda: [json.loads(line) for line in trace.read_text(encoding="utf-8").splitlines()]


def test_voxcpm_errors_and_shutdown(fake_voxcpm, tmp_path, monkeypatch):
    with create(MODEL_ID) as voice:
        child = voice.model
        with pytest.raises(RuntimeError, match="test generation error"):
            voice.synthesize("fail", tmp_path / "fail.wav")
        voice.synthesize("សួស្តី", tmp_path / "ok.wav")
        assert voice.peak_memory_mb == 4321.0
    assert child.returncode == 0
    assert [r["event"] for r in fake_voxcpm() if "event" in r] == ["start", "stop"]

    monkeypatch.setenv("VOX_FAIL", "1")
    with pytest.raises(RuntimeError, match="loading model: invalid local weights"):
        with create(MODEL_ID):
            pass
    monkeypatch.delenv("SHADOW_MLX_PYTHON")
    monkeypatch.setattr("shadow.components.voice.mlx_python", lambda: tmp_path / "not-installed")
    with pytest.raises(RuntimeError, match="VoxCPM2 is not installed"):
        with create(MODEL_ID):
            pass


def test_character_references_persist_and_emotion_only_changes_its_line(fake_voxcpm, tmp_path, monkeypatch):
    shape_speech = pipeline.media.shape_speech

    def shape(*args, **kwargs):
        assert kwargs["semitones"] == 0
        return shape_speech(*args, **kwargs)

    monkeypatch.setattr(pipeline.media, "shape_speech", shape)
    context = SimpleNamespace(directory=tmp_path, check=lambda: None, progress=lambda *a: None, log=lambda *a: None)
    run = pipeline.Run(context, {"input": "inputs/film.mp4", "models": {"voice": MODEL_ID}})
    run.save_segments([{"id": i, "start": i * 0.7, "end": (i + 1) * 0.7, "km": "សួស្តី",
                        "speaker": speaker, "scene": i, "emotion": emotion}
                       for i, (speaker, emotion) in enumerate(
                           [("S1", "happy"), ("S2", "romantic"), ("S1", "worried")])])
    profiles_path = run.path("speakers.json")
    pipeline.write_json(profiles_path, {s: {"gender": "female", "age": "older", "voice": "low"}
                                       for s in ("S1", "S2")})
    assert pipeline.synthesize(run)["failed_segments"] == []
    assert all(s["audio"]["speed"] > 1 for s in run.segments())

    requests = [r for r in fake_voxcpm() if "text" in r]
    first_design, first_line, second_design, second_line, third_line = requests
    assert first_design["seed"] != second_design["seed"]
    assert first_design["text"] != second_design["text"]
    assert all(r["text"].startswith("(An older woman") for r in (first_design, second_design))
    assert first_line["text"].startswith("(happy, smiling tone)")
    assert second_line["text"] == third_line["text"] == "សួស្តី"
    # one reference per character, whether the line sends it with its transcript (plain) or without (styled)
    def clip(request):
        return request["prompt"].get("ref_wav_path") or request["prompt"].get("prompt_wav_path")

    assert clip(first_line) == clip(third_line) != clip(second_line)
    assert third_line["prompt"]["prompt_text"] in first_design["text"]
    assert len(list(run.path("voice_references").glob("*.wav"))) == 2

    before = pipeline.fingerprint(run, "synthesize")
    segments = run.segments()
    segments[0]["emotion"] = "sad"
    run.save_segments(segments)
    assert pipeline.fingerprint(run, "synthesize") != before
    previous_count = len(fake_voxcpm())
    pipeline.synthesize(run)
    start, changed, stop = fake_voxcpm()[previous_count:]
    assert start["event"] == "start" and stop["event"] == "stop"
    assert changed["text"].startswith("(sad, low and slow tone)")
    assert clip(changed) == clip(first_line)

    profiles = pipeline.read_json(profiles_path)
    profiles["S1"].update(age="young", gender="male")
    pipeline.write_json(profiles_path, profiles)
    previous_count = len(fake_voxcpm())
    pipeline.synthesize(run)
    new_design, *lines = [r for r in fake_voxcpm()[previous_count:] if "text" in r]
    assert new_design["text"].startswith("(A young man")
    assert new_design["seed"] == first_design["seed"]
    assert len(lines) == 2 and clip(lines[0]) == clip(lines[1]) != clip(first_line)


def test_emotion_tag_is_never_sent_with_a_transcript(fake_voxcpm, tmp_path):
    """With a transcript VoxCPM continues the recording and speaks the tag, so a styled line sends audio only."""
    with create(MODEL_ID) as voice:
        reference = tmp_path / "ref.wav"
        voice.synthesize("សួស្តី", tmp_path / "styled.wav", reference=reference, style="sad")
        voice.synthesize("សួស្តី", tmp_path / "plain.wav", reference=reference)
    requests = [r for r in fake_voxcpm() if "text" in r][-2:]
    assert requests[0]["text"].startswith("(sad)") and set(requests[0]["prompt"]) == {"ref_wav_path"}
    assert "(" not in requests[1]["text"] and set(requests[1]["prompt"]) == {"prompt_wav_path", "prompt_text"}
