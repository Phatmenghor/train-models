import json
import subprocess

import pytest

from shadow import config, spatial, voice_bank, voice_memory


@pytest.fixture(autouse=True)
def data(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA", tmp_path)


def tone(path, seconds):
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i",
                    f"sine=frequency=220:duration={seconds}", str(path)], check=True)
    return path


def test_starters_exist_and_every_age_has_one():
    bank = voice_bank.voices()
    assert {"female_mature", "female_young", "male_adult", "child_girl", "child_boy", "announcer"} <= set(bank)
    assert voice_bank.default_for("older_woman") == "female_mature"


def test_an_added_voice_needs_permission_is_trimmed_and_is_not_stored_twice(tmp_path):
    source = tone(tmp_path / "me.wav", 10)
    with pytest.raises(ValueError, match="may use"):
        voice_bank.add(source, "Mum", "older_woman", permission=False)
    with pytest.raises(ValueError, match="3 seconds"):
        voice_bank.add(tone(tmp_path / "short.wav", 1), "Short", "adult_man", permission=True)
    key = voice_bank.add(source, "Mum", "older_woman", permission=True)
    assert voice_bank.add(source, "Mum again", "older_woman", permission=True) == key
    assert voice_bank.get(key)["file"].is_file() and not voice_bank.get(key)["designed"]
    voice_bank.remove(key)
    assert voice_bank.get(key) is None


def test_memory_persists_and_an_empty_emotion_uses_the_usual_voice():
    voice_memory.update("Show", "S1", primary_voice_id="female_mature", emotions={"angry": "female_adult"})
    entry = voice_memory.load("Show")["S1"]
    assert voice_memory.voice_for(entry, "angry") == "female_adult"
    assert voice_memory.voice_for(entry, "warm") == voice_memory.voice_for(entry, "neutral") == "female_mature"
    voice_memory.update("Show", "S1", emotions={"angry": ""})
    assert voice_memory.voice_for(voice_memory.load("Show")["S1"], "angry") == "female_mature"
    assert voice_memory.chosen({"series": "Show"}) and not voice_memory.chosen({"series": "Other"})


def test_revoicing_keeps_the_translation_and_marks_only_that_character(tmp_path):
    lines = [{"id": 1, "speaker": "S1", "km": "a"}, {"id": 2, "speaker": "S2", "km": "b"}]
    (tmp_path / "segments.json").write_text(json.dumps(lines))
    (tmp_path / "state.json").write_text(json.dumps({"done": {"translate": {}, "synthesize": {}, "mix": {}}}))
    assert voice_memory.revoice(tmp_path, "S2") == 1
    after = json.loads((tmp_path / "segments.json").read_text())
    assert [line.get("fit_tried") for line in after] == [None, True] and [l["km"] for l in after] == ["a", "b"]
    assert list(json.loads((tmp_path / "state.json").read_text())["done"]) == ["translate"]


def test_sound_presets_are_chosen_over_the_automatic_one():
    assert "lowpass=f=3400" in spatial.line_filter(None, "S1", "phone")
    assert spatial.line_filter("announcer", "S1", "indoor_warm") == spatial.ROOM_FILTER
    assert spatial.line_filter(None, "S1", "pa_reverb") == spatial.line_filter("announcer")


def test_the_voice_drawer_offers_the_bank(qtbot, tmp_path):
    from PySide6.QtCore import QSettings

    from desktop.app import MainWindow
    from desktop.service import LocalApi

    window = MainWindow(LocalApi(), QSettings(str(tmp_path / "s.ini"), QSettings.IniFormat), refresh_ms=0)
    qtbot.addWidget(window)
    window.hub.inspect("voice")
    combo = window.hub.bank_combos["primary_voice_id"]
    assert combo.count() == len(voice_bank.voices()) + 1 and window.hub.bank_combos["fx"].count() == 4
    window.api.pool.waitForDone(10000)


def test_a_single_line_can_be_given_a_sound_and_an_emotion(tmp_path, monkeypatch):
    from shadow import pipeline_api

    monkeypatch.setattr(pipeline_api, "_folder", lambda job: tmp_path)
    (tmp_path / "segments.json").write_text(json.dumps([{"id": 1, "zh": "a", "km": "b", "audio": {}}]))
    line = pipeline_api.edit_segment.__wrapped__("job", 1, pipeline_api.SegmentEdit(fx="phone", emotion="angry"))
    assert (line["fx"], line["emotion"], "audio" in line) == ("phone", "angry", False)


def test_a_very_short_line_is_spoken_with_its_neighbour():
    from shadow import speaker_check

    def line(i, start, end, speaker="S1"):
        return {"id": i, "start": start, "end": end, "speaker": speaker, "zh": "好。", "km": "ល្អ។"}

    joined, fewer = speaker_check.join_sentences([line(1, 0, 0.7), line(2, 0.7, 1.5), line(3, 1.5, 2.2, "S2"),
                                                  line(4, 3.0, 5.0, "S2")])
    assert fewer == 1 and [s["id"] for s in joined] == [1, 3, 4] and joined[0]["km"] == "ល្អ។ ល្អ។"
