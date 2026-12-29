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
        assert card.title_fits(), (card.title, card.width())
    cards = [card.geometry() for card in hub.map.cards.values()]
    assert not any(a.intersects(b) for i, a in enumerate(cards) for b in cards[i + 1:])
    bars = [w for w in window.findChildren(QFrame) if w.objectName() in ("hub_bar", "headerBar") and w.isVisible()]
    assert [bar.objectName() for bar in bars] == ["hub_bar"] and bars[0].height() == 44
    visible = [b.text() for b in window.findChildren(QAbstractButton) if b.isVisible()]
    assert visible.count("Settings") == 1
    brands = [label for label in window.findChildren(QLabel)
              if label.isVisible() and "shadow" in label.text().lower()]
    assert len(brands) == 1
    assert window.dashboard is None and not window.statusBar().isVisible()
    assert not hub.inspector.isVisible() and not hub.terminal.isVisible()


def test_clicking_a_node_slides_the_inspector_open(qtbot, window):
    hub = window.hub
    qtbot.mouseClick(hub.map.cards["translator"], Qt.LeftButton)
    qtbot.waitUntil(lambda: hub.inspector.width() == 280, timeout=3000)
    assert hub.inspector_title.text() == "Translator Hub"
    assert hub.translator.isVisible() and not hub.voice_engine.isVisible()
    qtbot.mouseClick(hub.map.cards["voice"], Qt.LeftButton)
    assert hub.inspector_title.text() == "Voice Hub"
    assert hub.voice_engine.isVisible() and not hub.translator.isVisible()
    hub.close_drawer()
    qtbot.waitUntil(lambda: not hub.inspector.isVisible(), timeout=3000)


def test_terminal_footer_expands_and_collapses(qtbot, window):
    hub = window.hub
    hub.toggle_terminal()
    qtbot.waitUntil(lambda: hub.terminal.height() == 180, timeout=3000)
    hub.toggle_terminal()
    qtbot.waitUntil(lambda: not hub.terminal.isVisible(), timeout=3000)


def test_switching_routes_changes_saved_config_and_job_parameters(window):
    hub = window.hub
    hub.translator.setCurrentIndex(hub.translator.findData("local"))
    hub.voice_engine.setCurrentIndex(hub.voice_engine.findData("fast"))
    saved = HubConfig.load(window.settings)
    assert (saved.translator, saved.voice_engine) == ("local", "fast")
    assert saved.job_params("inputs/a.mp4") == {"input": "inputs/a.mp4", "mode": "full", "translator": "local",
                                                "dual_voice": True}
    hub.voice_engine.setCurrentIndex(hub.voice_engine.findData("voxcpm2"))
    hub.translator.setCurrentIndex(hub.translator.findData("gemini"))
    params = HubConfig.load(window.settings).job_params("inputs/a.mp4")
    assert params["translator"] == "gemini" and params["models"] == {"voice": "tts-voxcpm2"}
    assert (params["cfg_value"], params["inference_timesteps"]) == (2.0, 10)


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
    assert not runner.busy


def test_theme_toggle_switches_and_is_remembered(qtbot, window):
    window.hub.toggle_theme()
    qtbot.wait(100)
    assert window.theme == "light" and HubConfig.load(window.settings).theme == "light"
    window.hub.toggle_theme()
    qtbot.wait(100)
    assert window.theme == "dark"
