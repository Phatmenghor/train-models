"""Text processing, subtitles, job state machine, registry safety and the API guard."""
import zipfile

import pytest
from fastapi.testclient import TestClient

from shadow import config, jobs, registry, subtitles
from shadow.evaluation import translation_checks as checks
from shadow.text import chinese, khmer


@pytest.mark.parametrize("value,words", [
    (0, "សូន្យ"), (7, "ប្រាំពីរ"), (25, "ម្ភៃប្រាំ"), (100, "មួយរយ"), (1999, "មួយពាន់ប្រាំបួនរយកៅសិបប្រាំបួន"),
    (20_000, "ពីរម៉ឺន"), (3_000_000, "បីលាន")])
def test_khmer_numbers(value, words):
    assert khmer.number_to_words(value) == words


def test_khmer_verbalize_dates_and_percent():
    spoken = khmer.verbalize("ថ្ងៃ 25/12/2026 គឺ ៥០%")
    assert "ខែធ្នូ" in spoken and "ភាគរយ" in spoken and not any(c.isdigit() for c in spoken)


def test_khmer_split_never_breaks_a_cluster():
    text = "ខ្ញុំស្រឡាញ់អ្នក" * 30
    pieces = khmer.split_long(text, 25)
    assert "".join(pieces) == text
    assert all(len(p) <= 25 and not p.startswith(("្", "ា", "ិ", "ំ")) for p in pieces)


def test_chinese_normalize_and_screen():
    assert chinese.normalize("這個東西,很好") == "这个东西，很好。"
    assert "known_hallucination_phrase" in chinese.screen("请不吝点赞订阅", 2)
    assert "repetition" in chinese.screen("好的好的好的好的好的", 3)
    assert chinese.screen("我们走吧。", 1.5, -0.2, 0.05, 1.1) == []


def test_translation_checks():
    assert checks.check("你好", "") == ["missing"]
    assert "untranslated_chinese" in checks.check("你好", "你好")
    assert "number_lost" in checks.check("我有25块", "ខ្ញុំមានលុយ")
    assert checks.check("我有25块", "ខ្ញុំមាន ២៥ យន់") == []
    assert "too_long_for_timing" in checks.check("走", "ខ្ញុំ" * 20, duration=0.5)


def test_subtitle_round_trip(tmp_path):
    segments = [{"id": 1, "start": 1.0, "end": 2.5, "zh": "你好。", "km": "សួស្តី"}]
    path = subtitles.save(segments, tmp_path / "out.srt", ("km", "zh"))
    loaded = subtitles.load(path)
    assert loaded[0]["start"] == 1.0 and "你好" in loaded[0]["zh"]


def test_long_dub_lines_delay_the_next_instead_of_overlapping():
    from shadow.pipeline import schedule

    segments = [{"start": 0.0, "end": 2.0, "audio": {"file": "a", "seconds": 3.0}},
                {"start": 2.5, "end": 4.0, "audio": {"file": "b", "seconds": 1.0}},
                {"start": 3.5, "end": 5.0, "audio": {"file": "c", "seconds": 1.0}}]  # overlaps b originally
    assert [start for start, _ in schedule(segments)] == [0.0, 3.0, 3.5]
    assert segments[1]["audio"]["delay_seconds"] == 0.5


def test_worker_slot_prevents_second_consumer(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "shadow.sqlite3")
    with jobs.worker_slot() as first:
        assert first
        with pytest.raises(SystemExit, match="Another worker"):
            jobs.work(once=True)
    with jobs.worker_slot() as after_release:
        assert after_release


def test_job_lifecycle_pause_resume_cancel_and_failure():
    @jobs.handler("test_fail")
    def fail(context, params):
        raise RuntimeError("boom")

    @jobs.handler("test_pause")
    def pause_self(context, params):
        if params.get("pause"):
            jobs.pause(context.job_id)
        context.check()
        return {"ok": True}

    failed = jobs.run_job(jobs.create("test_fail", {})["id"])
    assert failed["status"] == jobs.FAILED and "boom" in failed["error"]
    assert jobs.retry(failed["id"])["status"] == jobs.QUEUED

    paused = jobs.run_job(jobs.create("test_pause", {"pause": True})["id"])
    assert paused["status"] == jobs.PAUSED
    assert jobs.resume(paused["id"])["status"] == jobs.QUEUED
    assert jobs.cancel(paused["id"])["status"] == jobs.CANCELLED
    with pytest.raises(ValueError):
        jobs.transition(paused["id"], jobs.COMPLETED)


def test_running_jobs_are_requeued_after_restart():
    job = jobs.create("anything", {})
    jobs.transition(job["id"], jobs.PREPARING)
    jobs.transition(job["id"], jobs.RUNNING)
    assert jobs.recover_interrupted() >= 1
    assert jobs.get(job["id"])["status"] == jobs.QUEUED


def test_recovery_honors_pending_pause_and_cancel():
    for request, expected in ((jobs.pause, jobs.PAUSED), (jobs.cancel, jobs.CANCELLED)):
        job_id = jobs.create("anything", {})["id"]
        jobs.transition(job_id, jobs.PREPARING)
        jobs.transition(job_id, jobs.RUNNING, attempts=jobs.MAX_ATTEMPTS)
        request(job_id)
        jobs.recover_interrupted()
        assert jobs.get(job_id)["status"] == expected
        assert "Recovered after restart" in jobs.logs(job_id)[-1]["message"]


def test_safe_path_and_unique_path(tmp_path):
    with pytest.raises(ValueError):
        config.safe_path("../../etc/passwd")
    (tmp_path / "a.txt").write_text("x")
    assert config.unique_path(tmp_path / "a.txt").name == "a (2).txt"


def test_archive_traversal_is_rejected(tmp_path):
    archive = tmp_path / "bad.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("../escape.txt", "no")
    with pytest.raises(ValueError):
        registry.safe_extract(archive, tmp_path / "out")
    assert not (tmp_path / "escape.txt").exists()


def test_registry_verify_rollback_and_approval(tmp_path):
    source = tmp_path / "weights"
    source.mkdir()
    (source / "w.bin").write_bytes(b"one")
    first = registry.register_local("unit-model", source, {"component": "translate"})
    assert registry.verify("unit-model")["ok"]
    (registry.path_of("unit-model") / "w.bin").write_bytes(b"tampered")
    assert registry.verify("unit-model")["bad"] == ["w.bin"]
    report = tmp_path / "report.json"
    report.write_text('{"model_id": "unit-model", "passed": true, "human_reviewed": false}')
    with pytest.raises(ValueError):
        registry.approve("unit-model", report)
    import time

    time.sleep(1.1)  # revisions are timestamps with one-second resolution
    (source / "w.bin").write_bytes(b"two")
    registry.register_local("unit-model", source, {"component": "translate"})
    assert registry.rollback("unit-model")["revision"] == first["revision"]
    registry.delete("unit-model")
    with pytest.raises(registry.ModelNotInstalled):
        registry.get("unit-model")


def test_api_refuses_browser_origin_and_bad_token(monkeypatch):
    from shadow.api import app

    client = TestClient(app)
    assert client.get("/health").status_code == 200
    assert client.get("/jobs", headers={"origin": "http://evil.example"}).status_code == 403
    assert client.get("/jobs", headers={"host": "evil.example"}).status_code == 403
    monkeypatch.setenv("SHADOW_API_TOKEN", "a-long-test-token")
    assert client.get("/jobs").status_code == 401
    assert client.get("/jobs", headers={"x-shadow-token": "a-long-test-token"}).status_code == 200
    assert client.get("/files/download", params={"path": "../x"},
                      headers={"x-shadow-token": "a-long-test-token"}).status_code == 400


def test_big5_subtitles_are_not_read_as_gb18030(tmp_path):
    path = tmp_path / "big5.srt"
    path.write_bytes("1\n00:00:01,000 --> 00:00:02,000\n我們在這裡等你。\n".encode("big5"))
    assert subtitles.load(path)[0]["zh"] == "我们在这里等你。"


def test_retry_drops_one_shot_requests_and_crash_loops_fail():
    job = jobs.create("anything", {"input": "a", "from_stage": "translate", "segment_ids": [1]})
    jobs.cancel(job["id"])
    assert jobs.retry(job["id"])["params"] == {"input": "a"}
    for _ in range(jobs.MAX_ATTEMPTS):
        attempts = jobs.get(job["id"])["attempts"]
        jobs.transition(job["id"], jobs.PREPARING, attempts=attempts + 1)
        jobs.recover_interrupted()
    assert jobs.get(job["id"])["status"] == jobs.FAILED


def test_manual_corrections_survive_a_new_transcript():
    from shadow.pipeline import keep_corrections

    old = [{"id": 1, "start": 0.0, "end": 2.0, "zh": "改", "zh_manual": True, "km": "ក", "km_manual": True}]
    new = [{"id": 1, "start": 0.1, "end": 2.1, "zh": "旧"}, {"id": 2, "start": 3.0, "end": 4.0, "zh": "新"}]
    merged = keep_corrections(new, old)
    assert merged[0]["zh"] == "改" and merged[0]["km"] == "ក" and "km" not in merged[1]


def test_pipeline_passes_context_and_characters_to_context_translator(tmp_path):
    from shadow import pipeline

    config.ensure_dirs()
    media_file = config.INPUTS / "ctx_test.mp4"
    media_file.write_bytes(b"")
    job_dir = tmp_path / "job"
    job_dir.mkdir()

    class DummyContext:
        directory = job_dir
        job_id = "ctx-job"

        def check(self):
            pass

        def progress(self, *_):
            pass

        def log(self, *_, **__):
            pass

    class ContextTranslator:
        supports_context = True

        def __init__(self):
            self.calls = []

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def translate(self, texts, *, glossary=None, context=None, characters=None, **_unused):
            self.calls.append({"texts": texts, "context": context, "characters": characters})
            return ["អរគុណ" for _ in texts]

    class PlainTranslator:
        supports_context = False

        def __init__(self):
            self.calls = []

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def translate(self, texts, *, glossary=None, num_beams=4, no_repeat_ngram_size=3,
                      repetition_penalty=1.1, max_length=200, context=None):
            self.calls.append({"texts": texts, "context": context})
            return ["អរគុណ" for _ in texts]

    run = pipeline.Run(DummyContext(), {"input": str(media_file), "translator": "local", "profile": "standard", "characters": "Drama"})
    pipeline.write_json(run.path("scenes.json"), [0.0])
    pipeline.write_json(run.path("speakers.json"), {"S1": {"name": "Lead"}, "S2": {"name": "Friend"}})
    run.save_segments([
        {"id": 1, "start": 0.0, "end": 1.0, "zh": "你好", "km": "សួស្តី", "speaker": "S1"},
        {"id": 2, "start": 1.5, "end": 3.0, "zh": "谢谢", "speaker": "S2"},
        {"id": 3, "start": 3.2, "end": 4.5, "zh": "再见", "speaker": "S1"},
    ])

    ctx_translator = ContextTranslator()
    run.component = lambda kind: ctx_translator
    pipeline.translate(run)
    assert ctx_translator.calls[0]["context"] == ["S1: 你好 -> សួស្តី"]
    assert "Drama" in ctx_translator.calls[0]["characters"]
    assert "S2 (Friend)" in ctx_translator.calls[0]["characters"]
    assert "S1 (Lead)" in ctx_translator.calls[0]["characters"]

    # Non-context translators must continue to work without receiving `characters` or `context`.
    run.save_segments([{"id": 1, "start": 0.0, "end": 1.5, "zh": "谢谢", "speaker": "S1"}])
    plain = PlainTranslator()
    run.component = lambda kind: plain
    pipeline.translate(run)
    assert plain.calls[0]["context"] is None


def test_whisper_asr_respects_language_and_skips_mandarin_prompt(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import numpy as np
    import soundfile as sf

    from shadow.components import asr as asr_mod

    clip = tmp_path / "speech.wav"
    sf.write(clip, np.zeros(16_000, dtype="float32"), 16_000)

    recorded = []

    class FakeModel:
        def transcribe(self, audio, **settings):
            recorded.append(settings)
            seg = SimpleNamespace(text=" សួស្តី ", start=0.0, end=1.0, words=[], avg_logprob=-0.1,
                                  no_speech_prob=0.01, compression_ratio=1.0)
            return [seg], None

    component = asr_mod.WhisperASR("fake-asr", device="cpu")
    component._model = FakeModel()
    monkeypatch.setattr(component, "_missed_speech", lambda *a, **kw: [])

    # Explicit non-zh language skips Mandarin prompt and Chinese screening.
    out_km = component.transcribe(clip, language="km")
    assert recorded[-1]["language"] == "km" and recorded[-1]["initial_prompt"] is None
    assert out_km[0]["zh"] == "សួស្តី" and out_km[0]["flags"] == []

    # Language from model metadata is respected when parameter is omitted.
    monkeypatch.setattr(registry, "get", lambda model_id: {"meta": {"languages": ["en"]}})
    component.transcribe(clip)
    assert recorded[-1]["language"] == "en" and recorded[-1]["initial_prompt"] is None

    # Default zh keeps the Mandarin initial_prompt.
    monkeypatch.setattr(registry, "get", lambda model_id: {"meta": {"languages": ["zh"]}})
    component.transcribe(clip)
    assert recorded[-1]["language"] == "zh" and recorded[-1]["initial_prompt"] == asr_mod.PROMPT


def test_vits_onnx_adapter_registered_and_synthesizes(tmp_path):
    import numpy as np
    import soundfile as sf

    from shadow.components import ADAPTERS
    from shadow.components.voice import VitsOnnxVoice

    assert "vits-onnx" in ADAPTERS

    seen = []

    class FakeSession:
        def run(self, outputs, feed):
            seen.append(feed)
            return [np.full((1, 1600), 0.25, dtype=np.float32)]

    voice = VitsOnnxVoice("fake-vits-onnx", device="cpu")
    voice._model = FakeSession()
    voice.sampling_rate = 16_000
    voice.tokenizer = lambda text, return_tensors="np": {"input_ids": np.array([[1, 2, 3]], dtype=np.int64)}

    target = tmp_path / "out.wav"
    voice.synthesize("សួស្តី", target)
    assert seen and "input_ids" in seen[0] and seen[0]["input_ids"].dtype == np.int64
    samples, rate = sf.read(target, dtype="float32")
    assert rate == 16_000 and len(samples) == 1600 and float(np.max(np.abs(samples))) > 0.1


def test_llama_translator_cache_token_budget_and_sanitization():
    from shadow.components.llm_translate import (
        STOP_SEQUENCES,
        LlamaTranslator,
        estimate_max_tokens,
        sanitize_output,
    )

    assert estimate_max_tokens("你好") == 48
    assert estimate_max_tokens("我们现在马上出发吧，别让他们等太久了。") == 76
    assert estimate_max_tokens("长" * 100, max_length=200) == 200
    assert estimate_max_tokens("长" * 100, max_length=400) == 256

    assert sanitize_output('  Khmer: "សួស្តី"  ') == "សួស្តី"
    assert sanitize_output("Translation: 「អរគុណ」") == "អរគុណ"
    assert sanitize_output("ភាសាខ្មែរ： “ទៅណា?”") == "ទៅណា?"

    calls = []

    class FakeLlama:
        def create_chat_completion(self, **kwargs):
            calls.append(kwargs)
            return {"choices": [{"message": {"content": 'Khmer: "សួស្តី"'}}]}

    translator = LlamaTranslator("fake-llm", device="cpu")
    translator._model = FakeLlama()

    first = translator.translate(["你好"], context=["上一句"], glossary={"你好": "សួស្តី"})
    assert first == ["សួស្តី"]
    assert len(calls) == 1
    assert calls[0]["max_tokens"] == 48
    assert calls[0]["stop"] == STOP_SEQUENCES

    # Exact same (zh, context, glossary) returns from cache without calling the model again.
    second = translator.translate(["你好"], context=["上一句"], glossary={"你好": "សួស្តី"})
    assert second == ["សួស្តី"] and len(calls) == 1

    # Different context misses cache and invokes the model.
    third = translator.translate(["你好"], context=["另一句"], glossary={"你好": "សួស្តី"})
    assert third == ["សួស្តី"] and len(calls) == 2


def test_ct2_compute_type_safety_for_turing_cuda():
    from shadow.components.translate import _safe_ct2_compute_type

    class FakeTuringCT2:
        @staticmethod
        def get_supported_compute_types(device):
            if device == "cuda":
                return {"default", "float32", "float16", "int8", "int8_float16"}
            return {"default", "float32", "int8"}

    assert _safe_ct2_compute_type(FakeTuringCT2, "cuda", "int8_bfloat16") == "int8_float16"
    assert _safe_ct2_compute_type(FakeTuringCT2, "cuda", "bfloat16") == "float16"
    assert _safe_ct2_compute_type(FakeTuringCT2, "cuda", "int8_float16") == "int8_float16"
    assert _safe_ct2_compute_type(FakeTuringCT2, "cpu", "int8") == "int8"


def test_speaker_postprocess_turns():
    from shadow.components.speaker import postprocess_turns

    assert postprocess_turns([]) == []

    # Micro-gap (< 0.35s) merges same speaker; larger gap (>= 0.35s) stays separate;
    # IDs are renumbered in order of first appearance.
    raw = [
        {"start": 0.0, "end": 5.0, "speaker": 7},
        {"start": 5.2, "end": 10.0, "speaker": 7},   # 0.2s gap -> merge with previous
        {"start": 10.5, "end": 15.0, "speaker": 7},  # 0.5s gap -> keep separate
        {"start": 15.2, "end": 15.6, "speaker": 9},  # 0.4s spurious micro-speaker (<1.5s & <5%), 0.2s from spk 7
        {"start": 16.5, "end": 30.0, "speaker": 2},  # dominant second speaker
    ]
    cleaned = postprocess_turns(raw)
    assert cleaned == [
        {"start": 0.0, "end": 10.0, "speaker": "SPEAKER_00"},
        {"start": 10.5, "end": 15.6, "speaker": "SPEAKER_00"},
        {"start": 16.5, "end": 30.0, "speaker": "SPEAKER_01"},
    ]

    # Isolated spurious turn (> 1.0s away from any dominant speaker) is NOT reassigned.
    isolated = [
        {"start": 0.0, "end": 15.0, "speaker": 4},
        {"start": 17.0, "end": 17.4, "speaker": 8},  # 2.0s from spk 4, 2.6s from spk 1 -> kept
        {"start": 20.0, "end": 35.0, "speaker": 1},
    ]
    cleaned_isolated = postprocess_turns(isolated)
    assert [t["speaker"] for t in cleaned_isolated] == ["SPEAKER_00", "SPEAKER_01", "SPEAKER_02"]

    # Explicit speaker count mode (collapse_rare=False) preserves short interjections.
    preserved = postprocess_turns(raw, collapse_rare=False)
    assert [t["speaker"] for t in preserved] == ["SPEAKER_00", "SPEAKER_00", "SPEAKER_01", "SPEAKER_02"]


def test_khmer_pronunciation_dict_and_currency_for_speech(tmp_path, monkeypatch):
    monkeypatch.setenv("SHADOW_DATA", str(tmp_path))
    assert khmer.load_pronunciation_dict() == {}

    dict_path = tmp_path / "config" / "khmer_pronunciation.json"
    dict_path.parent.mkdir(parents=True, exist_ok=True)
    dict_path.write_text('{"AI": "អេអាយ", "VIP": "វីអាយភី", "Alex": "អាឡិច"}', encoding="utf-8")
    loaded = khmer.load_pronunciation_dict()
    assert loaded == {"AI": "អេអាយ", "VIP": "វីអាយភី", "Alex": "អាឡិច"}

    # Replaces foreign terms without mangling Latin words or Khmer clusters.
    assert khmer.apply_pronunciation("WAIT for Alex at VIP AI") == "WAIT for អាឡិច at វីអាយភី អេអាយ"
    assert khmer.apply_pronunciation("ខ្ញុំស្រឡាញ់", {"ញ": "ង"}) == "ខ្ញុំស្រឡាញ់"

    spoken = khmer.for_speech("Alex ទិញ $25, 100 USD, ¥50 និង 4,000៛... អរគុណ!")
    assert "អាឡិច" in spoken
    assert "ម្ភៃប្រាំ ដុល្លារ" in spoken
    assert "មួយរយ ដុល្លារ" in spoken
    assert "ហាសិប យន់" in spoken
    assert "បួនពាន់ រៀល" in spoken
    assert "..." not in spoken and not any(c.isdigit() for c in spoken)


def test_khmer_voice_candidates_registered_in_catalog():
    models = registry.catalog()
    for model_id in ("tts-khm-male-vits", "tts-khm-multispeaker-vits", "tts-khm-voxpocket", "tts-khm-voxcpm2"):
        assert model_id in models
        entry = models[model_id]
        assert entry["component"] == "voice"
        assert entry["commercial_use"] is True
        assert "km" in entry["languages"]


def test_offline_mode_blocks_download_and_preflight_detects_missing(tmp_path, monkeypatch):
    monkeypatch.setenv("SHADOW_OFFLINE", "1")
    with pytest.raises(RuntimeError, match="Offline mode"):
        registry.download("asr-whisper-base")

    source = tmp_path / "local-ok"
    source.mkdir()
    (source / "weights.bin").write_bytes(b"ok")
    registry.register_local("preflight-ok-model", source, {"component": "voice"})
    try:
        report = registry.preflight_models(["preflight-ok-model", "preflight-missing-model"])
        assert report["ok"] is False
        assert report["missing"] == ["preflight-missing-model"]
        assert report["offline"] is True
        with pytest.raises(RuntimeError, match="preflight-missing-model"):
            registry.preflight_models(["preflight-ok-model", "preflight-missing-model"], strict=True)
        assert registry.preflight_models(["preflight-ok-model"], strict=True)["ok"] is True
    finally:
        registry.delete("preflight-ok-model")


def test_export_bundle_lite_has_checksums_and_no_training_deps(tmp_path):
    import hashlib

    from shadow import export

    source = tmp_path / "lite-voice"
    source.mkdir()
    (source / "voice.onnx").write_bytes(b"fake-onnx-weights")
    registry.register_local(
        "bundle-lite-voice",
        source,
        {"component": "voice", "adapter": "vits-onnx-graphemes", "license": "CC-BY-SA-4.0", "commercial_use": True},
    )
    try:
        bundle_path = export.export_bundle("lite", model_ids=["bundle-lite-voice"])
        assert bundle_path.is_file()
        with zipfile.ZipFile(bundle_path) as zf:
            names = set(zf.namelist())
            assert {"checksums.sha256", "metadata.json", "requirements.txt", "LICENSES.txt", "INTEGRATION.md"} <= names
            assert "models/bundle-lite-voice/voice.onnx" in names

            for line in zf.read("checksums.sha256").decode("utf-8").splitlines():
                if not line.strip():
                    continue
                expected_hex, member_name = line.split("  ", 1)
                assert hashlib.sha256(zf.read(member_name)).hexdigest() == expected_hex

            reqs = zf.read("requirements.txt").decode("utf-8").lower()
            assert "onnxruntime" in reqs
            for train_pkg in ("peft", "accelerate", "datasets", "bitsandbytes", "trl", "tensorboard", "wandb"):
                assert train_pkg not in reqs
    finally:
        registry.delete("bundle-lite-voice")


def test_dataset_downloaders_refuse_offline_without_urlopen(tmp_path, monkeypatch):
    import urllib.request

    from shadow.datasets import catalog, samples

    def _forbid_urlopen(*_args, **_kwargs):
        raise AssertionError("urlopen must not be called in offline mode")

    monkeypatch.setenv("SHADOW_OFFLINE", "1")
    monkeypatch.setattr(urllib.request, "urlopen", _forbid_urlopen)

    with pytest.raises(RuntimeError, match="Offline mode"):
        samples._open("https://example.com/archive.tar.gz")

    with pytest.raises(RuntimeError, match="Offline mode"):
        samples.fetch({"reader": "fleurs", "languages": ["zh"]}, tmp_path, limit=1, language="zh")

    with pytest.raises(RuntimeError, match="Offline mode"):
        catalog.download("fleurs")


def test_export_package_excludes_cache_and_unverified_files(tmp_path):
    from shadow import export

    source = tmp_path / "pkg-voice"
    source.mkdir()
    (source / "voice.onnx").write_bytes(b"fake-onnx-weights")
    registry.register_local(
        "pkg-cache-voice",
        source,
        {"component": "voice", "adapter": "vits-onnx-graphemes", "license": "CC-BY-SA-4.0", "commercial_use": True},
    )
    try:
        model_dir = registry.path_of("pkg-cache-voice")
        cache_dir = model_dir / ".cache" / "huggingface"
        cache_dir.mkdir(parents=True, exist_ok=True)
        (cache_dir / "lock.tmp").write_bytes(b"unverified-cache")
        (model_dir / "unverified.tmp").write_bytes(b"unverified-extra")

        pkg_path = export.package("pkg-cache-voice")
        with zipfile.ZipFile(pkg_path) as zf:
            names = set(zf.namelist())
            assert "model/voice.onnx" in names
            assert not any(".cache" in name for name in names)
            assert "model/unverified.tmp" not in names
    finally:
        registry.delete("pkg-cache-voice")


def test_pipeline_fingerprint_tracks_revision_and_required_models_skips_done(tmp_path, monkeypatch):
    from shadow import pipeline

    config.ensure_dirs()
    media_file = config.INPUTS / "fp_test.mp4"
    media_file.write_bytes(b"media")
    job_dir = tmp_path / "fp-job"
    job_dir.mkdir()

    class DummyContext:
        directory = job_dir
        job_id = "fp-job"

    rev = {"v": "rev1"}
    monkeypatch.setattr(registry, "get", lambda mid: {"revision": f"{mid}-{rev['v']}"})

    run = pipeline.Run(DummyContext(), {"input": str(media_file), "translator": "local", "mode": "subtitle", "profile": "lite"})
    fp1 = pipeline.fingerprint(run, "translate")
    rev["v"] = "rev2"
    fp2 = pipeline.fingerprint(run, "translate")
    assert fp1 != fp2

    # External subtitles skip requiring ASR model.
    run_sub = pipeline.Run(DummyContext(), {"input": str(media_file), "mode": "subtitle", "profile": "lite", "translator": "local", 
                                            "subtitles": "in.srt"})
    req_sub = pipeline._required_models(run_sub, pipeline.MODE_STAGES["subtitle"])
    assert run_sub.models["asr"] not in req_sub and run_sub.models["translate"] in req_sub

    # Completed and valid stages are skipped from required models.
    order = pipeline.MODE_STAGES["subtitle"]
    for stage in ("probe", "extract", "scenes", "transcribe"):
        run.state["done"][stage] = {"fingerprint": pipeline.fingerprint(run, stage)}
    req_resumed = pipeline._required_models(run, order)
    assert run.models["asr"] not in req_resumed and run.models["translate"] in req_resumed


def test_end_of_clip_boundary_fitting_prevents_cutoff(tmp_path):
    import numpy as np
    import soundfile as sf

    from shadow import media, pipeline

    rate = media.MIX_RATE
    clips_dir = tmp_path / "clips"
    clips_dir.mkdir()

    def write_tone_with_tail(path, tone_s: float, silence_s: float) -> float:
        t = np.arange(int(round(tone_s * rate)), dtype="float32") / rate
        tone = 0.25 * np.sin(2.0 * np.pi * 220.0 * t).astype("float32")
        tail = np.zeros(int(round(silence_s * rate)), dtype="float32")
        sf.write(path, np.concatenate([tone, tail]), rate, subtype="PCM_16")
        return round(sf.info(str(path)).duration, 3)

    # Trailing silence (> 80 ms below -45 dBFS) is trimmed; short tail (< 80 ms) is untouched.
    short_tail = clips_dir / "short.wav"
    short_len = write_tone_with_tail(short_tail, 0.5, 0.04)
    assert pipeline._trim_trailing_silence(short_tail) is False
    assert round(sf.info(str(short_tail)).duration, 3) == short_len

    # End-of-clip segment (like Test 01: 30.03s clip, last line at 27.5..29.99s) fits cleanly
    # after trailing silence trim + bounded shift (<= 0.35s) + bounded speedup (<= 1.45x).
    prev_clip = clips_dir / "00001.wav"
    prev_len = write_tone_with_tail(prev_clip, 1.0, 0.0)
    last_clip = clips_dir / "00002.wav"
    last_len = write_tone_with_tail(last_clip, 3.0, 0.45)  # 3.45s -> would end at 30.95s (> 30.03s)

    segments = [
        {"id": 1, "start": 25.0, "end": 26.0,
         "audio": {"file": "clips/00001.wav", "seconds": prev_len, "speed": 1.0, "overrun_seconds": 0.0}},
        {"id": 2, "start": 27.5, "end": 29.99,
         "audio": {"file": "clips/00002.wav", "seconds": last_len, "speed": 1.2, "overrun_seconds": 0.96}},
    ]
    fitted = pipeline.fit_boundary_clips(segments, tmp_path, media_duration=30.03)
    start_2 = fitted[1][0]
    end_2 = start_2 + segments[1]["audio"]["seconds"]
    assert start_2 >= 26.0  # never overlaps previous clip
    assert 27.5 - start_2 <= pipeline.MAX_BOUNDARY_SHIFT + 0.001
    assert segments[1]["audio"]["speed"] <= pipeline.MAX_BOUNDARY_SPEEDUP + 0.01
    assert end_2 <= 30.03 + 0.05
    assert segments[1]["start"] + segments[1]["audio"]["delay_seconds"] + segments[1]["audio"]["seconds"] <= 30.03 + 0.05

    # Genuine overflow beyond 1.45x + 0.35s shift is still honestly flagged as cut off.
    huge_clip = clips_dir / "00003.wav"
    huge_len = write_tone_with_tail(huge_clip, 5.0, 0.0)
    overflow_segments = [
        {"id": 1, "start": 27.5, "end": 29.99,
         "audio": {"file": "clips/00003.wav", "seconds": huge_len, "speed": 1.2, "overrun_seconds": 2.51}},
    ]
    fitted_huge = pipeline.fit_boundary_clips(overflow_segments, tmp_path, media_duration=30.03)
    assert overflow_segments[0]["audio"]["speed"] <= pipeline.MAX_BOUNDARY_SPEEDUP + 0.01
    assert fitted_huge[0][0] + overflow_segments[0]["audio"]["seconds"] > 30.03 + 0.05


def test_offline_inference_enabled_by_default(monkeypatch):
    from shadow.api import app

    monkeypatch.delenv("SHADOW_OFFLINE_INFERENCE", raising=False)
    monkeypatch.setenv("SHADOW_OFFLINE", "0")
    assert config.is_offline() is False
    assert config.is_offline_inference() is True

    client = TestClient(app)
    health_default = client.get("/health").json()
    assert health_default["offline"] is False
    assert health_default["offline_inference"] is True

    monkeypatch.setenv("SHADOW_OFFLINE_INFERENCE", "0")
    assert config.is_offline_inference() is False
    assert client.get("/health").json()["offline_inference"] is False
