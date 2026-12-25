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
