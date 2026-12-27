from shadow.components.asr import merge_degenerate_repeats, move_displaced_words
from shadow.pipeline import keep_corrections


def word(text, start, end, probability=0.9):
    return {"word": text, "start": start, "end": end, "probability": probability}


def line(text, *words):
    return {"zh": text, "start": words[0]["start"], "end": words[-1]["end"], "words": list(words), "flags": []}


def test_leading_word_in_silence_moves_next_to_its_line():
    source = line("那戴围巾", word("那", 215.77, 216.05, 0.03), word("戴", 237.4, 237.64), word("围巾", 237.64, 238.06))
    fixed = move_displaced_words(source, [(237.3, 238.1)])
    assert 237.0 < fixed["start"] < 237.4
    assert fixed["words"][0]["end"] == 237.4
    assert fixed["timing_repaired_from"] == 215.77


def test_leading_word_that_was_really_spoken_stays():
    source = line("好，走吧", word("好", 10.0, 10.5), word("走", 13.0, 13.3), word("吧", 13.3, 13.5))
    assert move_displaced_words(source, [(9.9, 10.6), (12.9, 13.6)]) == source


def test_two_displaced_leading_words_move_together():
    source = line("少爷您", word("少", 1.0, 1.3), word("爷", 1.3, 1.6), word("您", 6.0, 6.3))
    fixed = move_displaced_words(source, [(5.8, 6.4)])
    assert fixed["start"] > 5.0
    assert [w["end"] <= n["start"] + 1e-6 for w, n in zip(fixed["words"], fixed["words"][1:])] == [True, True]


def test_degenerate_repeat_is_folded_into_previous_line():
    real = line("老黄。", word("老", 885.11, 885.57, 0.6), word("黄", 885.63, 886.89))
    ghost = line("老黄。", word("老", 886.89, 887.07, 0.01), word("黄", 887.07, 887.07))
    merged = merge_degenerate_repeats([real, ghost], [(886.5, 887.11)])
    assert len(merged) == 1
    assert merged[0]["end"] == 887.07 and merged[0]["merged_repeats"] == 1


def test_confident_repeat_is_kept():
    first = line("李延！", word("李", 1.0, 1.3), word("延", 1.3, 1.6))
    second = line("李延！", word("李", 1.7, 2.0), word("延", 2.0, 2.3))
    assert len(merge_degenerate_repeats([first, second], [(1.0, 2.3)])) == 2


def test_manual_correction_survives_a_much_shorter_retimed_line():
    old = [{"start": 215.77, "end": 239.08, "zh": "a", "km": "fixed", "km_manual": True}]
    new = [{"start": 237.12, "end": 239.08, "zh": "a", "km": "machine"}]
    assert keep_corrections(new, old)[0]["km"] == "fixed"


def test_subtitle_credit_is_recognised_but_dialogue_about_subtitles_is_not():
    from shadow.text.chinese import is_subtitle_credit

    assert is_subtitle_credit("字幕by索兰娅。")
    assert is_subtitle_credit("字幕由 Amara.org 社区提供")
    assert not is_subtitle_credit("字幕太小了，我看不清。")
    assert not is_subtitle_credit("字幕组什么时候能交稿？")


def test_chinese_leakage_is_retried_without_surrounding_dialogue(tmp_path):
    from contextlib import nullcontext
    from types import SimpleNamespace

    from shadow import pipeline as p

    contexts = []

    class Translator:
        supports_context = True

        def translate(self, texts, *, context, **options):
            contexts.append(context)
            return ["有客人。" if len(contexts) < 3 else "មានភ្ញៀវ។"]

    job = SimpleNamespace(directory=tmp_path, check=lambda: None, progress=lambda *a: None)
    run = p.Run(job, {"input": "inputs/film.mp4", "translator": "local"})
    run.component = lambda kind: nullcontext(Translator())
    run.save_segments([{"id": 1, "start": 0, "end": 1, "zh": "有客人。"},
                       {"id": 2, "start": 1.5, "end": 2, "zh": "再见", "km": "លាហើយ"}])
    assert p.translate(run).items() >= {"translated": 1, "flagged": 0}.items()
    assert len(contexts) == 3 and contexts[-1] == []
    assert run.segments()[0]["km"] == "មានភ្ញៀវ។"


def test_correction_follows_the_matching_text_not_the_longest_overlap():
    old = [{"start": 0, "end": 10, "zh": "走吧", "km": "ទៅ", "km_manual": True}]
    new = [{"start": 1, "end": 3, "zh": "你好", "km": "a"}, {"start": 9, "end": 10, "zh": "走吧", "km": "b"}]
    assert [s["km"] for s in keep_corrections(new, old)] == ["a", "ទៅ"]


def test_voiced_leading_word_is_not_dragged_along():
    source = line("好走吧", word("好", 1.0, 1.2), word("走", 1.2, 1.7), word("吧", 4.0, 4.3))
    assert move_displaced_words(source, [(0.9, 1.2), (3.9, 4.4)]) == source


def test_full_length_repeat_with_one_bad_alignment_is_kept():
    first = line("老黄", word("老黄", 1.0, 1.5))
    second = line("老黄", word("老", 1.65, 1.65, 0.01), word("黄", 1.65, 2.2))
    assert len(merge_degenerate_repeats([first, second], [(1.6, 2.2)])) == 2


def test_repetition_sign_is_spoken_not_sent_to_the_voice():
    from shadow.text.khmer import verbalize

    assert verbalize("ជួសជុលបន្តិចម្តងៗបានតើ") == "ជួសជុលបន្តិចម្តងម្តងបានតើ"
    assert verbalize("ថ្ងៃៗ") == "ថ្ងៃថ្ងៃ"
    assert "ៗ" not in verbalize("ៗ គ្នា ៗ")


def test_long_monologue_is_split_at_sentence_ends_with_word_timing():
    from shadow.components.asr import split_long_segment

    source = line("我回来了。你好吗？", word("我回来", 0.0, 2.0), word("了。", 2.0, 4.0),
                  word("你好", 4.2, 7.0), word("吗？", 7.0, 9.0))
    parts = split_long_segment(source)
    assert [(p["start"], p["end"], p["zh"]) for p in parts] == [(0.0, 4.0, "我回来了。"), (4.2, 9.0, "你好吗？")]


def test_long_line_without_a_natural_break_stays_whole():
    from shadow.components.asr import split_long_segment

    source = line("啊啊", word("啊", 0.0, 4.0), word("啊", 4.0, 9.0))
    assert split_long_segment(source) == [source]


def test_dashboard_flags_a_dubbed_credit_and_ignores_hand_edited_folders(tmp_path):
    import json

    from desktop.workflow import NOT_EVIDENCE_MARKER, _scan_movie_artifacts

    for name, marked in (("clip_30s-a", False), ("edited_30s-b", True)):
        folder = tmp_path / "outputs" / name
        folder.mkdir(parents=True)
        (folder / "movie_khmer.mp4").write_bytes(b"x")
        (folder / "processing_report.json").write_text(json.dumps({"media_seconds": 30.0}))
        (folder / "quality_report.json").write_text("{\"problems\": []}")
        (folder / "translation.json").write_text(json.dumps([{"id": 1, "zh": "字幕by索兰娅。"}]))
        if marked:
            (folder / NOT_EVIDENCE_MARKER).touch()
    completed, _, _ = _scan_movie_artifacts(tmp_path)
    (record,) = completed.values()
    assert record["dir"] == "clip_30s-a"
    assert any("subtitle credit" in warning for warning in record["warnings"])


def test_a_corrected_line_that_is_now_split_is_not_said_twice():
    old = [{"start": 0, "end": 9, "zh": "我终于回来了。你好吗？", "km": "ខ្មែរ", "km_manual": True}]
    new = [{"id": 1, "start": 0, "end": 4, "zh": "我回来了。"}, {"id": 2, "start": 4.2, "end": 9, "zh": "你好吗？"}]
    (merged,) = keep_corrections(new, old)
    assert (merged["start"], merged["end"], merged["km"]) == (0, 9, "ខ្មែរ")


def test_dubbing_voice_follows_the_speakers_pitch(tmp_path):
    import numpy as np
    import soundfile as sf

    from shadow.pitch import speaker_genders

    t = np.arange(32000) / 16000
    tone = lambda hz: 0.3 * sum(np.sin(2 * np.pi * hz * n * t) / n for n in (1, 2, 3))
    path = tmp_path / "speech.wav"
    sf.write(path, np.concatenate([tone(115), tone(230)]), 16000)
    genders = speaker_genders(path, [{"start": 0, "end": 2, "speaker": "S1"}, {"start": 2, "end": 4, "speaker": "S2"}])
    assert [genders[s]["gender"] for s in ("S1", "S2")] == ["male", "female"]
    assert abs(genders["S1"]["pitch_hz"] - 115) < 4


def test_pitch_casting_ignores_bad_cue_times_and_a_strong_second_harmonic(tmp_path):
    import numpy as np
    import soundfile as sf

    from shadow.pipeline import _cast_profile
    from shadow.pitch import speaker_genders

    t = np.arange(32000) / 16000
    path = tmp_path / "speech.wav"
    sf.write(path, 0.05 * np.sin(2 * np.pi * 120 * t) + 0.25 * np.sin(2 * np.pi * 240 * t), 16000)
    assert speaker_genders(path, [{"start": -0.2, "end": 2, "speaker": "S1"}])["S1"]["gender"] == "male"
    assert speaker_genders(path, [{"start": 0.5, "end": 0.2, "speaker": "S1"}]) == {}

    class Run:
        params = {"dual_voice": True}

    chosen = {"voice": "neutral", "gender": "male", "voice_manual": True}
    assert _cast_profile(Run(), "S1", chosen) == chosen


def test_background_is_lowered_only_while_the_actor_speaks(tmp_path):
    import numpy as np
    import soundfile as sf

    from shadow import media

    bed, voice = np.full((16000 * 3, 2), 0.05, dtype="float32"), np.zeros((16000 * 3, 2), dtype="float32")
    voice[16000:32000] = 0.3
    sf.write(tmp_path / "bed.wav", bed, 16000)
    sf.write(tmp_path / "voice.wav", voice, 16000)
    media.quieten_under_speech(tmp_path / "bed.wav", tmp_path / "voice.wav")
    result, _ = sf.read(tmp_path / "bed.wav")
    assert abs(result[24000, 0] - 0.05 * 10 ** (-3 / 20)) < 0.002
    assert abs(result[4000, 0] - 0.05) < 0.001 and abs(result[44000, 0] - 0.05) < 0.001


def test_cancelled_jobs_say_so_and_khmer_warnings_are_translated():
    from desktop import dashboard_single, i18n
    from shadow import jobs

    job = jobs.create("movie", {"input": "inputs/film.mp4"})["id"]
    assert jobs.cancel(job)["message"] == "Cancelled"
    i18n.set_language("km")
    try:
        text = dashboard_single._localized_detail("2 overruns (#1) · 1 missing speech (#2) · 1 cut off (#3)")
    finally:
        i18n.set_language("en")
    assert not any(word in text for word in ("overruns", "missing speech", "cut off"))


def test_background_reduction_handles_short_and_out_of_phase_audio(tmp_path):
    import numpy as np
    import soundfile as sf

    from shadow import media

    sf.write(tmp_path / "bed.wav", np.full((8000, 2), 0.05), 16000)
    sf.write(tmp_path / "voice.wav", np.tile([0.3, -0.3], (8000, 1)), 16000)
    media.quieten_under_speech(tmp_path / "bed.wav", tmp_path / "voice.wav")
    result, _ = sf.read(tmp_path / "bed.wav")
    assert len(result) == 8000 and abs(result[4000, 0] - 0.05 * 10 ** (-3 / 20)) < 0.002


def test_unfinished_tasks_are_listed_with_next_step_and_history(tmp_path):
    from desktop import workflow

    step = {"id": "07_train_voice", "no": "07.2", "title": "Voice", "status": "blocked", "required": True, "result": "No rights"}
    done = {**step, "id": "01_x", "no": "01.1", "status": "completed"}
    snapshot = {"groups": [{"steps": [step, done]}]}
    items = workflow.open_items(snapshot)
    assert [i["id"] for i in items] == ["07_train_voice"] and "consent" in items[0]["next"]
    assert len(workflow.record_status_changes(snapshot, tmp_path)) == 1
    assert len(workflow.record_status_changes(snapshot, tmp_path)) == 1
    normalised = {"groups": [{"children": [{**step, "number": "07.2"}]}]}
    assert workflow.open_items(normalised)[0]["no"] == "07.2"
    step["status"] = "completed"
    assert "blocked -> completed" in workflow.record_status_changes(snapshot, tmp_path)[-1]


def test_pause_and_resume_do_not_use_up_crash_attempts():
    from shadow import db, jobs

    job = jobs.create("movie", {"input": "inputs/film.mp4"})["id"]
    jobs.pause(job)
    with db.session() as connection:
        connection.execute("UPDATE jobs SET attempts=? WHERE id=?", (jobs.MAX_ATTEMPTS, job))
    assert jobs.resume(job)["attempts"] == 0


def test_overlapping_detection_windows_are_merged():
    from shadow.components.asr import merge_ranges

    assert merge_ranges([(50, 90), (0, 20), (25, 40), (80, 100)], 6) == [(0, 40), (50, 100)]


def test_free_disk_space_is_not_the_workers_startup_value(monkeypatch):
    from fastapi.testclient import TestClient

    from shadow import hardware
    from shadow.api import app

    monkeypatch.setattr(hardware, "from_worker", lambda key: {"disk_free_gb": -1.0, "gpus": [], "ram_total_gb": 8,
                                                              "ram_available_gb": 4, "cpu_cores": 4, "cpu_threads": 8,
                                                              "cuda": False, "mps": False, "apple_silicon": False})
    assert TestClient(app).get("/hardware").json()["hardware"]["disk_free_gb"] >= 0
    assert TestClient(app).get("/usage").json()["disk_free_gb"] >= 0


def test_typed_form_values_survive_a_page_rebuild(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication, QCheckBox, QComboBox, QLineEdit, QVBoxLayout, QWidget

    from desktop.app import _form_values, _restore_form

    app = QApplication.instance() or QApplication([])

    def page():
        widget = QWidget()
        layout = QVBoxLayout(widget)
        combo = QComboBox()
        combo.addItems(["full", "fast"])
        for child in (QLineEdit(), QCheckBox(), combo):
            layout.addWidget(child)
        return widget

    before, after = page(), page()
    before.findChild(QLineEdit).setText("/tmp/movie.mp4")
    before.findChild(QCheckBox).setChecked(True)
    before.findChild(QComboBox).setCurrentIndex(1)
    _restore_form(after, _form_values(before))
    assert after.findChild(QLineEdit).text() == "/tmp/movie.mp4"
    assert after.findChild(QCheckBox).isChecked() and after.findChild(QComboBox).currentIndex() == 1
    assert app is not None


def test_a_passing_test_summary_is_not_coloured_as_an_error():
    from desktop.widgets import _LogHighlighter

    for line in ("Tests finished: passed=231, failed=0, skipped=0", "231 passed, 0 failed"):
        assert not _LogHighlighter._ERR.search(line)
    for line in ("passed=1, failed=2", "job failed: boom", "10 failed", "RuntimeError: error"):
        assert _LogHighlighter._ERR.search(line)


def test_ai_written_lines_are_reported_on_the_film_row(tmp_path):
    import json

    from desktop.workflow import _movie_artifact_record

    video = tmp_path / "movie_khmer.mp4"
    video.write_bytes(b"x")
    (tmp_path / "quality_report.json").write_text(json.dumps({"ai_edited_lines": [3, 4]}))
    assert _movie_artifact_record(video)["ai_edited"] == 2
