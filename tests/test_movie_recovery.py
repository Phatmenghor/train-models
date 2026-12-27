"""Regressions for real film recovery, review and casting."""
import shutil
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from shadow import config, jobs, media, pipeline as p
from shadow.api import app
from shadow.evaluation import translation_checks


def test_trim_wav_edges_keeps_pads_and_applies_fades(tmp_path):
    rate = 16000
    lead, speech, tail = 1600, 3200, 2400
    samples = np.full((lead + speech + tail, 2), 0.003, dtype=np.float32)
    samples[lead:lead + speech, 1] = 0.1
    clip = tmp_path / "edges.wav"
    sf.write(clip, samples, rate, subtype="FLOAT")

    assert p._trim_trailing_silence(clip)
    trimmed, _ = sf.read(clip)
    lead_pad, tail_pad, fade = 240, 320, 80
    assert sf.info(clip).subtype == "FLOAT"
    assert len(trimmed) == lead_pad + speech + tail_pad
    np.testing.assert_allclose(trimmed[lead_pad:lead_pad + speech, 1], 0.1)
    np.testing.assert_allclose(trimmed[:fade, 0], np.linspace(0, 0.003, fade), atol=1e-9)
    np.testing.assert_allclose(trimmed[-fade:, 0], np.linspace(0.003, 0, fade), atol=1e-9)
    assert not p._trim_trailing_silence(clip)

    # At the exact thresholds both edges are preserved.
    short_edges = np.concatenate([np.zeros(640), np.full(speech, 0.1), np.zeros(1280)])
    sf.write(clip, short_edges, rate)
    assert not p._trim_trailing_silence(clip)


def test_translation_flags_thai_word_inside_khmer():
    target = "ខ្ញុំចង់ទៅផ្សារ ไป ជាមួយអ្នក"
    assert translation_checks.check("我想和你一起去市场", target) == ["foreign_script"]
    assert translation_checks.check("我想和你一起去市场", "ខ្ញុំចង់ទៅផ្សារជាមួយអ្នក") == []


def test_real_boundary_window_and_impossible_window(tmp_path):
    clips = [{"start": 9.74, "end": 12.74, "audio": {"seconds": 3.791, "file": "prev.wav"}},
             {"start": 28.19, "end": 29.99, "audio": {"seconds": 2.812, "file": "end.wav", "speed": 1.45}}]
    start = p.fit_boundary_clips(clips, tmp_path, 30.03)[1][0]
    assert 28.19 - p.MAX_GAP_ADVANCE <= start <= 30.03 - 2.812
    # With the previous cue already against the start of the film, there is no pause to borrow.
    clips[0]["start"] = 0.0
    clips[0]["audio"]["seconds"] = 28.14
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
    assert min(delays) >= -p.SAFE_EARLY_SHIFT
    assert max(delays) <= 0.25
    assert 1.30 < max(segment["audio"]["speed"] for segment in segments) <= p.MAX_BOUNDARY_SPEEDUP
    for (start, path), (following, _) in zip(clips, clips[1:]):
        assert start + sf.info(path).duration <= following + 0.001


def test_pause_redistribution_moves_an_earlier_cue_to_make_room(tmp_path):
    segments = [
        {"start": start, "end": end, "audio": {"file": f"{index}.wav", "seconds": length,
                                               "speed": p.MAX_SPEEDUP}}
        for index, (start, end, length) in enumerate([
            (1, 1.6, 0.95), (2, 2.7, 1.50), (3.1, 3.8, 0.92), (4.04, 4.5, 0.45),
        ])
    ]
    assert p.schedule(segments)[-1][0] - segments[-1]["start"] > 0.25
    clips = p.fit_boundary_clips(segments, tmp_path, 5)
    assert [start for start, _ in clips] == pytest.approx([0.81, 1.76, 3.26, 4.18])
    delays = [segment["audio"]["delay_seconds"] for segment in segments]
    assert min(delays) == -0.24
    assert max(delays) <= 0.25


def test_boundary_fit_trims_both_edges_before_advancing(tmp_path):
    rate = 16000
    first = tmp_path / "first.wav"
    speech = np.sin(np.arange(int(0.85 * rate)) / 30) * 0.1
    sf.write(first, np.concatenate([np.zeros(3200), speech, np.zeros(3200)]), rate)
    segments = [
        {"start": 1, "end": 1.8, "audio": {"file": first.name, "seconds": 1.25, "speed": 1.0,
                                           "overrun_seconds": 0.25}},
        {"start": 2, "end": 2.8, "audio": {"file": "next.wav", "seconds": 0.8}},
    ]

    p.fit_boundary_clips(segments, tmp_path, 3)

    first_audio = segments[0]["audio"]
    assert first_audio["seconds"] == pytest.approx(0.885, abs=0.001)
    assert first_audio["delay_seconds"] == first_audio["overrun_seconds"] == 0
    assert first_audio["speed"] == 1.0


def test_safe_advance_avoids_early_warning_and_extra_tempo(tmp_path):
    rate = 16000
    first = tmp_path / "first.wav"
    sf.write(first, np.sin(np.arange(int(1.30 * rate)) / 30) * 0.1, rate)
    segments = [
        {"start": 1.0, "end": 1.75, "audio": {"file": first.name, "seconds": 1.30, "speed": 1.35}},
        {"start": 2.0, "end": 2.75, "audio": {"file": "next.wav", "seconds": 0.75}},
    ]
    p.fit_boundary_clips(segments, tmp_path, 4)
    first_audio, next_audio = [segment["audio"] for segment in segments]
    assert first_audio["delay_seconds"] == -0.24
    assert first_audio["speed"] == 1.35
    assert next_audio["delay_seconds"] == 0.06


def test_boundary_tempo_tier_resolves_late_cue_after_normal_headroom_is_spent(tmp_path):
    rate = 16000
    first = tmp_path / "first.wav"
    sf.write(first, np.sin(np.arange(int(1.6 * rate)) / 30) * 0.1, rate)
    segments = [
        {"start": 0, "end": 1.3, "audio": {"file": first.name, "seconds": 1.6, "speed": 1.35}},
        {"start": 1.3, "end": 2, "audio": {"file": "next.wav", "seconds": 0.7}},
    ]

    p.fit_boundary_clips(segments, tmp_path, 3)

    assert segments[0]["audio"]["speed"] == 1.45
    assert 0 < segments[1]["audio"]["delay_seconds"] <= 0.25


def test_translate_skips_model_for_saved_and_manual_lines(tmp_path):
    run = p.Run(SimpleNamespace(directory=tmp_path), {"input": "inputs/film.mp4", "translator": "local", "segment_ids": [2]})

    def unexpected_component(kind):
        pytest.fail(f"Loaded {kind} despite having no pending translations")

    run.component = unexpected_component
    run.save_segments([
        {"id": 1, "start": 0, "end": 1, "zh": "谢谢", "km": "អរគុណ"},
        {"id": 2, "start": 1, "end": 2, "zh": "再见", "km": "អរគុណ", "km_manual": True},
    ])

    assert p.translate(run).items() >= {"translated": 0, "flagged": 1}.items()
    assert run.segments()[1]["translation_flags"] == ["duplicate"]


def test_context_translation_is_per_line_and_scene_bounded(tmp_path):
    calls = []
    translations = {"谢谢": "អរគុណ", "再见": "លាហើយ", "进来": "ចូលមក"}

    class Translator:
        supports_context = True

        def translate(self, texts, *, glossary, context, characters, target_seconds, repetition_penalty=1.05):
            calls.append((texts, context, characters, target_seconds, repetition_penalty))
            assert glossary == {"名字": "ឈ្មោះ"}
            assert len(texts) == 1
            text = texts[0]
            self.last_flags = [["token_limit"] if text == "再见" and repetition_penalty == 1.05 else []]
            return [translations[text]]

    context = SimpleNamespace(directory=tmp_path, check=lambda: None, progress=lambda *args: None)
    run = p.Run(context, {"input": "inputs/film.mp4", "translator": "local", "profile": "standard", "glossary": {"名字": "ឈ្មោះ"}})
    run.component = lambda kind: nullcontext(Translator())
    p.write_json(run.path("scenes.json"), [0, 4])
    run.save_segments([
        {"id": 1, "start": 0, "end": 1, "zh": "你好", "km": "សួស្តី", "speaker": "S1"},
        {"id": 2, "start": 2, "end": 3, "zh": "谢谢", "speaker": "S1"},
        {"id": 3, "start": 4, "end": 5, "zh": "再见", "speaker": "S2"},
        {"id": 4, "start": 6, "end": 7, "zh": "进来", "speaker": "S2"},
    ])

    assert p.translate(run).items() >= {"translated": 3, "flagged": 0}.items()
    assert calls == [
        (["谢谢"], ["S1: 你好 -> សួស្តី"], "Speakers: S1", 1.95, 1.05),
        (["再见"], [], "Speakers: S2", 1.95, 1.05),
        (["再见"], [], "Speakers: S2", 1.95, 1.3),
        (["进来"], ["S2: 再见 -> លាហើយ"], "Speakers: S2", 1.0, 1.05),
    ]


@pytest.mark.parametrize(("next_start", "targets"), [(1.2, [1.15, 0.92]), (0.2, [0.2, 0.16])])
def test_translate_retries_timing_with_tighter_target_and_prefers_shorter_line(tmp_path, next_start, targets):
    source = "我想和你一起去市场"
    original = "ខ្ញុំចង់ទៅផ្សារជាមួយអ្នកនៅព្រឹកស្អែក"
    shorter = "ខ្ញុំចង់ទៅផ្សារជាមួយអ្នក"
    calls = []

    class Translator:
        supports_context = True

        def translate(self, texts, *, target_seconds, **options):
            assert texts == [source]
            calls.append(target_seconds)
            return [original if len(calls) == 1 else shorter]

    context = SimpleNamespace(directory=tmp_path, check=lambda: None, progress=lambda *args: None)
    run = p.Run(context, {"input": "inputs/film.mp4", "translator": "local"})
    run.component = lambda kind: nullcontext(Translator())
    run.save_segments([
        {"id": 1, "start": 0, "end": 0.2, "zh": source},
        {"id": 2, "start": next_start, "end": 2, "zh": "再见", "km": "លាហើយ"},
    ])
    assert translation_checks.check(source, original, 0.2) == ["too_long_for_timing"]
    assert translation_checks.check(source, shorter, 0.2) == ["too_long_for_timing"]
    # Length is judged against the dubbing slot: the shorter line fits 1.15s but not 0.2s.
    assert p.translate(run).items() >= {"translated": 1, "flagged": int(next_start < 1)}.items()
    # A line that still does not fit also gets four short-wording attempts, at the tighter target.
    extra = [targets[-1]] * 4 if next_start < 1 else []
    assert calls == targets + extra
    assert run.segments()[0]["km"] == shorter


def test_pause_redistribution_respects_scene_cut_boundaries(tmp_path):
    for name in ("a.wav", "b.wav", "c.wav"):
        sf.write(tmp_path / name, np.sin(np.arange(16000) / 30) * 0.15, 16000)
    segments = [
        {"id": 1, "scene": 1, "start": 0.5, "end": 1.2, "audio": {"file": "a.wav", "seconds": 0.7, "speed": 1.0}},
        {"id": 2, "scene": 2, "start": 2.0, "end": 2.7, "audio": {"file": "b.wav", "seconds": 0.9, "speed": 1.35}},
        {"id": 3, "scene": 2, "start": 2.7, "end": 3.7, "audio": {"file": "c.wav", "seconds": 0.8, "speed": 1.0}},
    ]
    clips = p.fit_boundary_clips(segments, tmp_path, 5.0)
    assert clips[1][0] >= 2.0  # Never pull scene 2 line #2 into scene 1 before 2.0s!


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
            speech = np.sin(np.arange(3000) / 30) * 0.1
            sf.write(raw, np.concatenate([np.zeros(2000), speech, np.zeros(2000)]), 16000)

    monkeypatch.setattr(p, "create", Voice)
    monkeypatch.setattr(p, "_model_revision", lambda model: "v1")
    context = SimpleNamespace(directory=tmp_path, check=lambda: None, progress=lambda *args: None)
    run = p.Run(context, {"input": "inputs/film.mp4", "dual_voice": True})
    run.save_segments([{"id": i, "start": i, "end": i + 1, "km": str(i), "speaker": speaker}
                       for i, speaker in enumerate(("S2", "S1", "S2"))])
    p.synthesize(run)
    voice, other = p.DUAL_VOICE, "tts-mms-khm"
    assert [s["audio"]["model"] for s in run.segments()] == [voice] * 3
    assert all(0.1 <= s["audio"]["seconds"] < 0.3 for s in run.segments())
    # Without a measured pitch the even cluster is cast as a man: same model, lowered pitch.
    assert p._cast_profile(run, "S2", {"voice": "neutral"})["voice"] == p.MALE_PROFILE
    assert p._cast_profile(run, "S1", {"voice": "neutral"})["voice"] == "neutral"
    assert p._cast_profile(run, "S2", {"voice": "neutral", "gender": "female"})["voice"] == "neutral"
    assert p._cast_profile(run, "S1", {"voice": "high", "gender": "male"})["voice"] == "high"
    calls.clear()
    before = p.fingerprint(run, "synthesize")
    run.params["speaker_models"] = {"S1": other}
    assert before != p.fingerprint(run, "synthesize")
    p.synthesize(run)
    assert calls == [("1", other)]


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


@pytest.mark.parametrize(("installed", "overrides", "expected"),
                         [(True, {}, p.BEST_SEPARATOR), (True, {"audio": "sep-spleeter"}, "sep-spleeter"), (False, {}, None), (True, {"audio": None}, None)])
def test_lite_removes_original_voices_when_the_separator_is_installed(monkeypatch, tmp_path, installed,
                                                                      overrides, expected):
    source = config.INPUTS / "lite-separation.wav"
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_bytes(b"x")
    monkeypatch.setattr(p, "_installed", lambda model_id: installed)
    context = SimpleNamespace(directory=tmp_path)
    run = p.Run(context, {"input": str(source), "profile": "lite", "models": overrides})
    assert run.models["audio"] == expected


def test_utterances_joined_across_silence_become_separate_lines():
    from shadow.components import asr

    def word(text, start, end):
        return {"word": text, "start": start, "end": end, "probability": 0.5}

    words = [word("郁", 469.56, 470.04), word("文，", 470.04, 470.2), word("老", 486.54, 487.78)]
    joined = {"start": 469.56, "end": 487.78, "zh": "郁文，老。", "words": words, "flags": []}
    first, second = asr.split_at_silences(joined)
    assert (first["start"], first["end"], second["start"], second["end"]) == (469.56, 470.2, 486.54, 487.78)
    assert first["zh"].startswith("郁文") and second["zh"].startswith("老")
    assert asr.split_at_silences(second) == [second]


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_khmer_captions_are_drawn_into_the_picture(tmp_path):
    from shadow import captions

    try:
        captions.font_path("km")
    except RuntimeError:
        pytest.skip("no Khmer font on this system")
    folder = tmp_path / "it's [a], test: dir"
    folder.mkdir()
    source, audio = folder / "source.mp4", folder / "audio.wav"
    media.ffmpeg("-f", "lavfi", "-i", "color=c=gray:s=640x360:d=3", "-pix_fmt", "yuv420p", str(source))
    sf.write(audio, np.zeros(144000, dtype="float32"), 48000)
    burn = captions.render([{"start": 0.5, "end": 2, "km": "តើអ្នកសុខសប្បាយទេ? " * 3}], folder / "captions",
                           ("km",), 640, 360, 3.0)

    def frame(movie, at):
        target = movie.with_suffix(".gray")
        media.ffmpeg("-ss", str(at), "-i", str(movie), "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "gray",
                     str(target))
        return np.frombuffer(target.read_bytes(), dtype=np.uint8).reshape(360, 640)

    plain = media.render_movie(source, audio, folder / "plain.mp4")
    burned = media.render_movie(source, audio, folder / "burned.mp4", burn=burn)
    assert frame(plain, 1).max() < 200
    shown = frame(burned, 1)
    assert shown[240:].max() > 230 and shown[:120].max() < 200  # white text near the bottom, nothing higher up
    assert frame(burned, 2.6).max() < 200  # gone once the line is over
    assert abs(media.probe(burned)["duration"] - 3) < 0.25


def test_chinese_lines_never_end_with_two_punctuation_marks():
    from shadow.text import chinese

    assert chinese.normalize("离开了这个世界,。眼睛里看不见什么，") == "离开了这个世界。眼睛里看不见什么。"


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_background_stays_original_away_from_speech(tmp_path):
    rate = 44100
    sf.write(tmp_path / "original.wav", np.full((rate * 10, 2), 0.5, dtype="float32"), rate)
    sf.write(tmp_path / "separated.wav", np.full((rate * 10, 2), 0.1, dtype="float32"), rate)
    share = media.speech_only_bed(tmp_path / "original.wav", tmp_path / "separated.wav", [(4.0, 6.0)],
                                  tmp_path / "bed.wav")
    bed = sf.read(tmp_path / "bed.wav", dtype="float32")[0][:, 0]
    at = lambda second: float(bed[int(second * rate)])
    assert at(1) == pytest.approx(0.5, abs=0.01) and at(9) == pytest.approx(0.5, abs=0.01)
    assert at(4) == pytest.approx(0.1, abs=0.01) and at(6) == pytest.approx(0.1, abs=0.01)
    assert 0.1 < at(3.5) < 0.5 and np.max(np.abs(np.diff(bed))) < 0.001  # a ramp, not a cut
    assert 0.6 < share < 0.75
