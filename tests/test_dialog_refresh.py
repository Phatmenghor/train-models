from types import SimpleNamespace

import pytest

pytest.importorskip("PySide6.QtMultimedia")

from desktop.app import MainWindow  # noqa: E402


@pytest.mark.parametrize("method", ["tick", "refresh_now"])
def test_an_open_window_refreshes_even_when_the_main_screen_queues_many_requests(method):
    api = SimpleNamespace(pending=0)
    refreshed = []
    dashboard = SimpleNamespace(is_refreshing=lambda: False, refresh=lambda: setattr(api, "pending", 8))
    page = SimpleNamespace(live=True, is_refreshing=lambda: False, refresh=lambda: refreshed.append(True))
    window = SimpleNamespace(api=api, dashboard=dashboard, _check_stale=lambda: None, _auto_refresh=True,
                             _refresh_ms=5000, _tool_dialogs={"x": SimpleNamespace(isVisible=lambda: True, page=page)})
    getattr(MainWindow, method)(window)
    assert refreshed == [True]


def test_characters_sharing_a_voice_and_gender_get_different_lasting_pitches():
    from shadow.pipeline import _distinct_pitches

    segments = [{"speaker": name} for name in ("A", "B", "C", "A")]
    profiles = {"A": {"model_id": "v", "gender": "male"}, "B": {"model_id": "v", "gender": "male"},
                "C": {"model_id": "v", "gender": "female"}}
    _distinct_pitches(segments, profiles)
    assert [profiles[n]["pitch_offset"] for n in "ABC"] == [0.0, -2.5, 0.0]
    profiles["D"] = {"model_id": "v", "gender": "male"}
    _distinct_pitches(segments + [{"speaker": "D"}], profiles)
    assert profiles["B"]["pitch_offset"] == -2.5 and profiles["D"]["pitch_offset"] == 2.0
    assert all("_seen" not in p for p in profiles.values())


def test_a_woman_gets_the_female_voice_instead_of_a_male_only_one(monkeypatch, tmp_path):
    from shadow import pipeline

    monkeypatch.setattr(pipeline.registry, "path_of", lambda model_id: tmp_path)
    pipeline.write_json(tmp_path / "speakers.json", {"W": {"gender": "female"}, "M": {"gender": "male"}})
    run = SimpleNamespace(params={}, models={"voice": "tts-mms-khm"}, path=lambda name: tmp_path / name)
    assert pipeline._voice_for(run, "W") == pipeline.DUAL_VOICE
    assert pipeline._voice_for(run, "M") == "tts-mms-khm"
    assert pipeline._voice_models(run) == ("tts-mms-khm", pipeline.DUAL_VOICE)


def test_every_listed_model_file_is_a_path():
    from shadow import registry

    for model_id, entry in registry.catalog().items():
        files = entry.get("model_files")
        if isinstance(files, dict):
            assert all(isinstance(value, str) for value in files.values()), model_id


def test_a_film_that_would_not_fit_on_the_disk_is_refused_before_any_work(monkeypatch, tmp_path):
    from shadow import pipeline

    monkeypatch.setattr(pipeline.shutil, "disk_usage", lambda path: SimpleNamespace(free=2e9))
    pipeline._require_disk_space(tmp_path, 120)
    with pytest.raises(RuntimeError, match="Not enough free disk space"):
        pipeline._require_disk_space(tmp_path, 5400)
