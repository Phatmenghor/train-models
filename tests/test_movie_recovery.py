"""Regressions for real film recovery, review and casting."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from shadow import config, jobs, media, pipeline as p
from shadow.api import app


def test_real_boundary_window_and_impossible_window(tmp_path):
    clips = [{"start": 9.74, "end": 12.74, "audio": {"seconds": 3.791, "file": "prev.wav"}},
             {"start": 28.19, "end": 29.99, "audio": {"seconds": 2.812, "file": "end.wav", "speed": 1.45}}]
    start = p.fit_boundary_clips(clips, tmp_path, 30.03)[1][0]
    assert 28.19 - p.MAX_GAP_ADVANCE <= start <= 30.03 - 2.812
    clips[0]["audio"]["seconds"] = 18.4
    start = p.fit_boundary_clips(clips, tmp_path, 30.03)[1][0]
    assert start >= 28.14 and start + 2.812 > 30.03


def test_consecutive_clip_overruns_do_not_cascade(tmp_path):
    rate = 16000
    samples = np.sin(np.arange(int(3.25 * rate)) / 30) * 0.1
    segments = []
    for index in range(24):
        start = 0.4 + 3 * index + 0.25 * (index // 8)
        name = f"{index}.wav"
        sf.write(tmp_path / name, samples, rate)
        segments.append({"start": start, "end": start + 3,
                         "audio": {"file": name, "seconds": 3.25, "speed": 1.30}})

    assert p.schedule(segments)[-1][0] - segments[-1]["start"] > 5
    clips = p.fit_boundary_clips(segments, tmp_path, 80)
    assert len(clips) == len(segments)
    assert clips[0][0] < segments[0]["start"]
    delays = [segment["audio"]["delay_seconds"] for segment in segments]
    assert min(delays) >= -p.MAX_BOUNDARY_SHIFT
    assert max(delays) <= 0.025
    assert 1.30 < max(segment["audio"]["speed"] for segment in segments) <= p.MAX_BOUNDARY_SPEEDUP
    for (start, path), (following, _) in zip(clips, clips[1:]):
        assert start + sf.info(path).duration <= following + 0.001


def test_context_translation_is_per_line_and_scene_bounded(tmp_path):
    calls = []
    translations = {"谢谢": "អរគុណ", "再见": "លាហើយ", "进来": "ចូលមក"}

    class Translator:
        supports_context = True

        def translate(self, texts, *, glossary, context, characters, repetition_penalty=1.05):
            calls.append((texts, context, characters, repetition_penalty))
            assert glossary == {"名字": "ឈ្មោះ"}
            assert len(texts) == 1
            text = texts[0]
            self.last_flags = [["token_limit"] if text == "再见" and repetition_penalty == 1.05 else []]
            return [translations[text]]

    context = SimpleNamespace(directory=tmp_path, check=lambda: None, progress=lambda *args: None)
    run = p.Run(context, {"input": "inputs/film.mp4", "profile": "standard", "glossary": {"名字": "ឈ្មោះ"}})
    run.component = lambda kind: nullcontext(Translator())
    p.write_json(run.path("scenes.json"), [0, 4])
    run.save_segments([
        {"id": 1, "start": 0, "end": 1, "zh": "你好", "km": "សួស្តី", "speaker": "S1"},
        {"id": 2, "start": 2, "end": 3, "zh": "谢谢", "speaker": "S1"},
        {"id": 3, "start": 4, "end": 5, "zh": "再见", "speaker": "S2"},
        {"id": 4, "start": 6, "end": 7, "zh": "进来", "speaker": "S2"},
    ])

    assert p.translate(run) == {"translated": 3, "flagged": 0}
    assert calls == [
        (["谢谢"], ["S1: 你好 -> សួស្តី"], "Speakers: S1", 1.05),
        (["再见"], [], "Speakers: S2", 1.05),
        (["再见"], [], "Speakers: S2", 1.3),
        (["进来"], ["S2: 再见 -> លាហើយ"], "Speakers: S2", 1.05),
    ]


def test_extraction_preserves_first_audio_packet_time(tmp_path):
    path = tmp_path / "delayed.mkv"
    media.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=s=16x16:d=1",
               "-itsoffset", "0.5", "-f", "lavfi", "-i", "sine=duration=0.5",
               "-c:a", "pcm_s16le", "-c:v", "ffv1", str(path)])
    extracted = media.extract_audio(path, tmp_path / "aligned.wav", 1, 16000, 1)
    samples, rate = sf.read(extracted)
    assert len(samples) == pytest.approx(rate, abs=100)
    assert not np.any(samples[:7000]) and np.any(samples[8500:])


@pytest.mark.parametrize("duck", [True, False])
def test_short_background_preserves_final_dialogue(tmp_path, duck):
    rate = media.MIX_RATE
    sf.write(tmp_path / "bed.wav", np.zeros(rate // 2), rate)
    sf.write(tmp_path / "voice.wav", np.sin(np.arange(rate) / 30) * 0.17, rate)
    result = media.mix(tmp_path / "voice.wav", tmp_path / "bed.wav", tmp_path / "mix.wav", duck=duck)
    samples, rate = sf.read(result)
    assert len(samples) == pytest.approx(rate, abs=100)
    assert np.max(np.abs(samples[-1000:])) > 0.01


def test_dual_cast_stable_and_only_changed_model_regenerated(tmp_path, monkeypatch):
    calls = []

    class Voice:
        def __init__(self, model_id, **kwargs):
            self.model_id = model_id

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def pitch_of(self, profile):
            return 0

        def synthesize(self, text, raw, **kwargs):
            calls.append((text, self.model_id))
            sf.write(raw, np.sin(np.arange(3000) / 30) * 0.1, 16000)

    monkeypatch.setattr(p, "create", Voice)
    monkeypatch.setattr(p, "_model_revision", lambda model: "v1")
    context = SimpleNamespace(directory=tmp_path, check=lambda: None, progress=lambda *args: None)
    run = p.Run(context, {"input": "inputs/film.mp4", "dual_voice": True})
    run.save_segments([{"id": i, "start": i, "end": i + 1, "km": str(i), "speaker": speaker}
                       for i, speaker in enumerate(("S2", "S1", "S2"))])
    p.synthesize(run)
    female, male = p.DUAL_VOICES
    assert [s["audio"]["model"] for s in run.segments()] == [male, female, male]
    assert p.read_json(run.path("speakers.json"))["S2"]["model_id"] == male
    calls.clear()
    before = p.fingerprint(run, "synthesize")
    run.params["speaker_models"] = {"S1": male}
    assert before != p.fingerprint(run, "synthesize")
    p.synthesize(run)
    assert calls == [("1", male)]


def test_concurrent_corrections_and_stale_results():
    job = jobs.create("movie", {"input": "inputs/film.mp4"})["id"]
    jobs.cancel(job)
    folder = config.JOBS / job
    folder.mkdir(exist_ok=True)
    p.write_json(folder / "segments.json", [
        {"id": i, "start": i, "end": i + 1, "zh": "你好", "audio": {"file": "old.wav"}} for i in range(4)])
    p.write_json(folder / "state.json", {"done": {"synthesize": {}, "validate": {}}})
    p.write_json(folder / "quality_report.json", {"old": True})
    client = TestClient(app)
    base = f"/movie/{job}"
    assert client.patch(f"{base}/segments/1", json={"km": "  "}).status_code == 422
    assert client.patch(f"{base}/speakers/S1", json={"speed": 0}).status_code == 422

    def edit(i):
        return client.patch(f"{base}/segments/{i}", json={"km": "hello"}).status_code

    with ThreadPoolExecutor(max_workers=4) as pool:
        assert list(pool.map(edit, range(4))) == [200] * 4
    review = client.get(base).json()
    assert review["quality"] is None
    assert all("audio" not in s and "not_khmer" in s["translation_flags"] for s in review["segments"])


def test_validation_distinguishes_cue_and_render_failures(tmp_path):
    run = p.Run(SimpleNamespace(directory=tmp_path), {"input": "inputs/film.mp4", "mode": "subtitle"})
    p.write_json(run.path("media.json"), {"duration": 1, "video": [{}]})
    run.save_segments([{"id": i, "start": 0, "end": 2, "zh": "你好"} for i in (1, 2)])
    p.validate(run)
    report = p.read_json(run.path("quality_report.json"))
    assert report["duplicate_subtitles"] == [2]
    assert report["invalid_timestamps"] == report["missing_translation"] == [1, 2]
    run.mode = "full"
    for name in ("movie_khmer_audio.wav", "khmer_dialogue.wav"):
        sf.write(run.path(name), np.zeros(16000), 16000)
    problems = p.validate(run)["problems"]
    assert "empty or silent audio" in problems
    assert any(reason.startswith("invalid render:") for reason in problems)


def test_validation_detects_silent_and_missing_legacy_clips(tmp_path):
    run = p.Run(SimpleNamespace(directory=tmp_path), {"input": "inputs/film.mp4", "mode": "dub"})
    p.write_json(run.path("media.json"), {"duration": 4, "video": []})
    rate = 16000
    silent, audible = np.zeros(rate), np.sin(np.arange(rate) / 30) * 0.1
    for name, samples in (("silent.wav", silent), ("spoken.wav", audible),
                          ("movie_khmer_audio.wav", audible), ("khmer_dialogue.wav", audible)):
        sf.write(run.path(name), samples, rate)
    run.save_segments([
        {"id": i, "start": i, "end": i + 1, "zh": "你好", "km": "សួស្តី",
         "audio": {"file": name, "seconds": 1, "model": run.models["voice"]}}
        for i, name in enumerate(("silent.wav", "missing.wav", "spoken.wav"), start=1)
    ])
    p.validate(run)
    assert p.read_json(run.path("quality_report.json"))["missing_speech"] == [1, 2]
