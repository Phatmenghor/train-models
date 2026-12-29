"""All-in-one mode: the hub page, its routing choices, the in-process service and the per-job runner."""
import sys
import time

import pytest
from PySide6.QtCore import QSettings, Qt, QTimer
from PySide6.QtWidgets import QAbstractButton, QFrame, QLabel

from desktop.app import MainWindow
from desktop.hub.config import HubConfig
from desktop.hub.connection_map import NODES, ORDER
from desktop.runner import JobRunner
from desktop.service import LocalApi
from shadow import config, jobs


@pytest.fixture
def window(qtbot, tmp_path, monkeypatch):
    monkeypatch.setenv("SHADOW_NO_CLOSE_PROMPT", "1")
    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.IniFormat)
    main = MainWindow(LocalApi(), settings, refresh_ms=0)
    qtbot.addWidget(main)
    main.show()
    yield main
    main.hub.timer.stop()
    main.api.pool.waitForDone(10000)


def test_hub_fits_a_small_laptop_with_one_bar_and_no_duplicates(qtbot, window):
    window.resize(1280, 720)
    qtbot.wait(50)
    hub = window.hub
    assert (window.width(), window.height()) == (1280, 720)
    assert set(hub.map.cards) == {node[0] for node in NODES}
    assert hub.map.rect().contains(hub.map.studio.geometry())
    assert hub.map.studio.sizeHint().width() <= hub.map.studio.width()  # no clipped controls
    for card in hub.map.cards.values():
        assert card.isVisible() and hub.map.rect().contains(card.geometry())
        assert card.text_fits(), (card.title, card.status, card.width())
    cards = [card.geometry() for card in hub.map.cards.values()]
    assert not any(a.intersects(b) for i, a in enumerate(cards) for b in cards[i + 1:])
    bars = [w for w in window.findChildren(QFrame) if w.objectName() in ("hub_bar", "headerBar") and w.isVisible()]
    assert [bar.objectName() for bar in bars] == ["hub_bar"] and bars[0].height() == 44
    visible = [b.text() for b in window.findChildren(QAbstractButton) if b.isVisible()]
    assert visible.count("Settings") == 1
    brands = [label for label in window.findChildren(QLabel)
              if label.isVisible() and "shadow" in label.text().lower()]
    assert len(brands) == 1 and brands[0].text() == "Shadow AI Studio"
    assert window.dashboard is None and not window.statusBar().isVisible()
    assert not hub.inspector.isVisible() and not hub.terminal.isVisible()


def test_clicking_a_node_slides_the_inspector_open(qtbot, window):
    hub = window.hub
    qtbot.mouseClick(hub.map.cards["translator"], Qt.LeftButton)
    qtbot.waitUntil(lambda: hub.inspector.width() == 280, timeout=3000)
    assert hub.inspector_title.text() == "Gemini Translate"
    assert hub.translator_box.isVisible() and not hub.voice_box.isVisible()
    qtbot.mouseClick(hub.map.cards["voice"], Qt.LeftButton)
    assert hub.inspector_title.text() == "VoxCPM2 Voice"
    assert hub.voice_box.isVisible() and not hub.translator_box.isVisible()
    hub.close_drawer()
    qtbot.waitUntil(lambda: not hub.inspector.isVisible(), timeout=3000)


def test_terminal_footer_expands_and_collapses(qtbot, window):
    hub = window.hub
    hub.toggle_terminal()
    qtbot.waitUntil(lambda: hub.terminal.height() == 180, timeout=3000)
    hub.toggle_terminal()
    qtbot.waitUntil(lambda: not hub.terminal.isVisible(), timeout=3000)


def test_a_clone_clip_is_only_sent_in_clone_mode():
    choices = HubConfig(voice_mode="clone", description="old man", clip_text="hello")
    assert choices.job_params("a", "inputs/me.wav")["voice_clip"] == "inputs/me.wav"
    assert "voice_description" not in choices.job_params("a", "inputs/me.wav")
    choices.voice_mode = "design"
    assert "voice_clip" not in choices.job_params("a", "inputs/me.wav")


def test_nodes_follow_a_job_without_blocking_the_window(qtbot, window):
    hub = window.hub
    hub.timer.stop()
    window.api.pool.waitForDone(10000)
    qtbot.wait(50)
    job = {"id": "j1", "type": "movie", "status": "running", "stage": "transcribe", "progress": 30,
           "created_at": 1.0, "started_at": time.time(), "finished_at": None, "params": {"input": "inputs/a.mp4"}}
    ticks = []
    pulse = QTimer()
    pulse.timeout.connect(lambda: ticks.append(1))
    pulse.start(10)
    hub.job = None
    hub.render_state()
    assert hub.map.cards["asr"].state != "running"
    hub.apply_jobs([job])
    states = {key: card.state for key, card in hub.map.cards.items()}
    assert states["asr"] == "running" and states["separator"] == "done" and states["translator"] != "done"
    assert hub.map.animation.isActive()
    qtbot.waitUntil(lambda: len(ticks) > 3, timeout=2000)  # the event loop keeps turning while a job runs
    hub.apply_jobs([{**job, "status": "completed", "stage": "validate", "progress": 100}])
    assert {hub.map.cards[key].state for key in ORDER} == {"done"}
    assert not hub.map.animation.isActive()  # nothing is redrawn while idle


def test_the_local_service_needs_no_server():
    api = LocalApi()
    assert api.request("GET", "/health")["status"] == "ok"
    with pytest.raises(Exception, match="Unknown job type"):
        api.request("POST", "/jobs", body={"type": "nothing", "params": {}})


def test_runner_starts_one_process_per_queued_job(qtbot):
    config.ensure_dirs()
    for other in jobs.list_jobs("queued", limit=500):  # left by earlier tests
        jobs.cancel(other["id"])
    job = jobs.create("movie", {"input": "inputs/none.mp4"})
    runner = JobRunner(command=[sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        with qtbot.waitSignal(runner.started, timeout=5000):
            runner.start()
        assert runner.busy and runner.job_id == job["id"]
        first = runner.child
        runner.tick()
        assert runner.child is first  # no second process while one is working
    finally:
        runner.shutdown()
        jobs.cancel(job["id"])
        (config.DB_PATH.parent / "worker.heartbeat").unlink(missing_ok=True)  # other tests expect no worker
    assert not runner.busy


def test_there_is_one_dark_theme_even_for_someone_who_had_chosen_light(qtbot, window):
    window.settings.setValue("hub/theme", "light")
    again = MainWindow(LocalApi(), window.settings, refresh_ms=0)
    qtbot.addWidget(again)
    assert again.theme == "dark" and again.hub.findChild(QAbstractButton, "hub_theme") is None
    again.hub.timer.stop()
    again.api.pool.waitForDone(10000)


def job_row(status="running", stage="transcribe", **extra):
    return {"id": "j1", "type": "movie", "status": status, "stage": stage, "progress": 32, "message": "",
            "created_at": 1.0, "started_at": time.time(), "finished_at": None,
            "params": {"input": "inputs/a-very-long-film-name-that-cannot-fit-in-a-card.mp4"}, **extra}


@pytest.mark.parametrize("language", ["en"])
def test_nothing_is_truncated_in_any_state_at_1280x720(qtbot, window, language):
    hub = window.hub
    hub.timer.stop()
    window.api.pool.waitForDone(10000)
    qtbot.wait(50)
    window.resize(1280, 720)
    hub.inspect("voice")  # the narrowest layout: drawer open
    qtbot.waitUntil(lambda: hub.inspector.width() == 280, timeout=3000)
    for installed in (False, True):
        hub.apply_models([{"id": i, "installed": installed} for i in
                          ("sep-uvr-kara2", "asr-whisper-small", "spk-diarization", "tts-voxcpm2")])
        for translator in ("gemini", "local"):
            hub.set_config(translator=translator)
            for status, stage in (("running", "translate"), ("running", "subtitles"), ("paused", "translate"),
                                  ("completed", "validate"), ("queued", "")):
                hub.apply_jobs([job_row(status, stage)])
                qtbot.wait(5)
                for card in hub.map.cards.values():
                    assert card.text_fits(), (card.title, card.status, card.width())
    assert not any("…" in card.status for card in hub.map.cards.values())


def test_hover_shows_a_preview_and_lights_the_node(qtbot, window):
    hub = window.hub
    hub.timer.stop()
    card = hub.map.cards["asr"]
    card.set_hover(True)
    assert hub.preview.isVisible() and hub.map.hover_key == "asr"
    assert "faster-whisper small" in hub.preview.label.text() and "not measured yet" in hub.preview.label.text()
    qtbot.waitUntil(lambda: card.lift == 1.0, timeout=2000)
    assert hub.rect().contains(hub.preview.geometry())
    card.set_hover(False)
    assert not hub.preview.isVisible() and hub.map.hover_key == ""


def test_running_stage_shows_progress_and_a_live_message(qtbot, window):
    hub = window.hub
    hub.timer.stop()
    window.api.pool.waitForDone(10000)
    qtbot.wait(50)
    hub.apply_jobs([job_row(message="transcribe 40%")])
    assert hub.map.cards["asr"].fraction == 0.4
    assert "Transcribing Chinese speech... [32%]" in hub.summary.text()
    assert "RAM " in hub.device.text()
    hub.apply_jobs([job_row("completed", "validate")])
    assert "RAM " not in hub.device.text() and not hub.map.animation.isActive()


def test_voice_settings_are_saved_and_sent_with_the_job(window):
    hub = window.hub
    hub.set_config(cfg_value=2.5, inference_timesteps=12)
    params = HubConfig.load(window.settings).job_params("inputs/a.mp4")
    assert params["models"] == {"voice": "tts-voxcpm2"}
    assert (params["cfg_value"], params["inference_timesteps"]) == (2.5, 12)
    assert "translator" not in params and "dual_voice" not in params
    assert not hasattr(hub, "translator") and not hasattr(hub, "voice_engine")


def test_watch_mode_cannot_start_or_stop_work_and_shows_the_log(window):
    hub = window.hub
    hub.watch_only()
    assert not any(hub.findChild(QAbstractButton, name).isEnabled() for name in ("hub_start", "hub_batch", "hub_stop"))
    assert hub.terminal_open


def test_hub_own_strings_are_khmer_in_khmer_mode():
    from desktop import i18n
    from desktop.khmer import say

    previous = i18n.language()
    try:
        i18n.set_language("km")
        for english in ("Dub + video", "Voice Mode", "movie", "synthesize", "Completed", "4 FILMS", "Inspecting the video"):
            assert say(english) != english, english
        assert say("sep-uvr-kara2") == "sep-uvr-kara2"
        i18n.set_language("en")
        assert say("Dub + video") == "Dub + video"
    finally:
        i18n.set_language(previous)
