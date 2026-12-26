"""Unit tests for Shadow AI Studio one-click launcher, single-instance guard & startup dialog."""
from __future__ import annotations

import os
import sys
import threading
import uuid

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication, QDialog  # noqa: E402

from desktop.launcher import (  # noqa: E402
    STARTUP_STEPS,
    SingleInstanceGuard,
    StartupWorker,
    StartupWindow,
    choose_execution_profile,
    is_windows_autostart_enabled,
    set_windows_autostart,
)


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance() or QApplication([])
    yield app


class TestChooseExecutionProfile:
    def test_gpu_and_gpu_image_returns_gpu(self):
        docker_info = {
            "installed": True,
            "running": True,
            "gpu": {"available": True, "name": "NVIDIA GeForce RTX 4060", "driver": "560.70"},
        }
        images = ["shadow-ai-studio:runtime", "shadow-ai-studio:training", "shadow-ai-studio:gpu"]
        assert choose_execution_profile(docker_info, images) == "gpu"

    def test_gpu_without_gpu_image_returns_cpu(self):
        docker_info = {
            "installed": True,
            "running": True,
            "gpu": {"available": True, "name": "NVIDIA GeForce RTX 4060", "driver": "560.70"},
        }
        images = ["shadow-ai-studio:runtime", "shadow-ai-studio:training"]
        assert choose_execution_profile(docker_info, images) == "cpu"

    def test_no_gpu_even_with_gpu_image_returns_cpu(self):
        docker_info = {
            "installed": True,
            "running": True,
            "gpu": {"available": False, "name": None},
        }
        images = ["shadow-ai-studio:runtime", "shadow-ai-studio:gpu"]
        assert choose_execution_profile(docker_info, images) == "cpu"

    def test_missing_gpu_key_returns_cpu(self):
        assert choose_execution_profile({}, ["shadow-ai-studio:gpu"]) == "cpu"
        assert choose_execution_profile(None, None) == "cpu"

    def test_non_nvidia_gpu_returns_cpu(self):
        docker_info = {
            "gpu": {"available": True, "vendor": "amd", "name": "AMD Radeon RX 7900 XTX"},
        }
        assert choose_execution_profile(docker_info, ["shadow-ai-studio:gpu"]) == "cpu"


class TestSingleInstanceGuard:
    def test_second_instance_blocked_and_released_on_close(self, qapp):
        guard_name = f"ShadowAIStudioTest_{uuid.uuid4().hex}"
        first = SingleInstanceGuard(name=guard_name)
        second = SingleInstanceGuard(name=guard_name)
        raised_events: list[bool] = []
        first.raise_requested.connect(lambda: raised_events.append(True))

        try:
            assert first.try_acquire() is True
            assert first.is_acquired is True

            # Second instance must be blocked while first holds lock and send RAISE.
            assert second.try_acquire() is False
            assert second.is_acquired is False

            # Process Qt events briefly so the local socket RAISE message is delivered.
            for _ in range(20):
                qapp.processEvents()
                if raised_events:
                    break
            assert raised_events == [True]
        finally:
            first.close()

        assert first.is_acquired is False

        # After closing the first guard, a new guard can acquire the lock cleanly.
        third = SingleInstanceGuard(name=guard_name)
        try:
            assert third.try_acquire() is True
            assert third.is_acquired is True
        finally:
            third.close()


class TestStartupWindow:
    def test_renders_all_startup_steps_offscreen(self, qapp):
        dlg = StartupWindow(auto_start=False)
        try:
            assert dlg.steps_table.rowCount() == len(STARTUP_STEPS)
            assert dlg.steps_table.columnCount() == 5

            for row, (step_num, step_name) in enumerate(STARTUP_STEPS):
                assert dlg.steps_table.item(row, 0).text() == str(step_num)
                assert dlg.steps_table.item(row, 1).text() == step_name
                assert dlg.steps_table.item(row, 2).text() == "Pending"

            # Verify live step updates, profile badge, progress bar, and log box.
            dlg._on_step_updated(1, "ok", "Docker 27.0.0", 0.4)
            assert dlg.steps_table.item(0, 2).text() == "OK"
            assert dlg.steps_table.item(0, 3).text() == "Docker 27.0.0"
            assert dlg.steps_table.item(0, 4).text() == "0.4s"

            dlg._on_profile_selected("gpu")
            assert dlg.selected_profile == "gpu"
            assert "GPU" in dlg.mode_badge.text()

            dlg._append_log("Checking containers...")
            assert "Checking containers..." in dlg.log_box.toPlainText()

            # Verify failure enables Retry, and Open Dashboard Anyway accepts the dialog.
            dlg._on_finished(False, "cpu", "Docker engine stopped")
            assert dlg.retry_btn.isEnabled() is True

            dlg._on_open_anyway()
            assert dlg.opened_anyway is True
            assert dlg.result() == QDialog.DialogCode.Accepted
        finally:
            dlg.close()

    def test_open_anyway_waits_for_startup_thread_to_exit(self, qtbot, monkeypatch):
        started = threading.Event()
        finish = threading.Event()

        def blocked_probe(_worker):
            started.set()
            finish.wait(timeout=3)

        monkeypatch.setattr(StartupWorker, "run", blocked_probe)
        dialog = StartupWindow(auto_start=False)
        qtbot.addWidget(dialog)
        dialog.start_bootstrap()
        try:
            qtbot.waitUntil(started.is_set)
            dialog._on_open_anyway()
            assert dialog.result() != QDialog.DialogCode.Accepted
            assert not dialog.open_anyway_btn.isEnabled()
            finish.set()
            qtbot.waitUntil(lambda: dialog.result() == QDialog.DialogCode.Accepted)
        finally:
            finish.set()
            dialog._worker.wait(3000)


class TestAutostartNonWindows:
    def test_autostart_noop_on_non_windows(self, monkeypatch):
        monkeypatch.setattr(sys, "platform", "linux")
        assert is_windows_autostart_enabled() is False
        assert set_windows_autostart(True) is False
        assert set_windows_autostart(False) is False


def test_preview_launcher_reads_compose_project_and_data_root(monkeypatch, tmp_path):
    from desktop import docker_ctrl

    monkeypatch.setattr(docker_ctrl, "PROJECT_ROOT", tmp_path)
    for key in ("COMPOSE_PROJECT_NAME", "SHADOW_DATA_DIR", "SHADOW_DATA", "SHADOW_PORT", "SHADOW_API_URL"):
        monkeypatch.delenv(key, raising=False)
    (tmp_path / ".env").write_text(
        "COMPOSE_PROJECT_NAME=shadow-ai-studio-macos-preview\n"
        "SHADOW_DATA_DIR=./data/macos-preview\nSHADOW_PORT=8601\n",
        encoding="utf-8",
    )

    assert docker_ctrl.project_name() == "shadow-ai-studio-macos-preview"
    assert docker_ctrl.local_data_root() == tmp_path / "data/macos-preview"
    assert docker_ctrl.configured_api_url() == "http://127.0.0.1:8601"


@pytest.mark.parametrize("action", ["up", "restart"])
def test_compose_start_refuses_second_queue_consumer(monkeypatch, action):
    from desktop import docker_ctrl

    monkeypatch.setenv("COMPOSE_PROJECT_NAME", "shadow-ai-studio-macos-preview")
    monkeypatch.setattr(docker_ctrl.platform, "system", lambda: "Darwin")
    calls = []

    def existing_worker(argv):
        calls.append(argv)
        return 0, "active-gpu-worker\n", ""

    monkeypatch.setattr(docker_ctrl, "_run_quick", existing_worker)
    monkeypatch.setattr(docker_ctrl, "_run_streaming", lambda *a, **kw: pytest.fail("Unexpected worker start"))
    result = docker_ctrl.compose_action(action, profile="cpu")

    assert result["ok"] is False
    assert result["output"] == "Stop worker-gpu before starting worker."
    assert "label=com.docker.compose.project=shadow-ai-studio-macos-preview" in calls[0]
    assert "label=com.docker.compose.service=worker-gpu" in calls[0]


def test_apple_gpu_reports_shared_memory_and_docker_cpu():
    from desktop.dashboard_single import reconcile_gpu_status
    from desktop.i18n import set_language

    set_language("en")
    gpu = {
        "available": True, "vendor": "apple", "name": "Apple M1 Pro", "cores": 14,
        "utilization_pct": 31, "shared_memory_mb": 440,
    }
    docker_info = {"gpu": gpu}
    assert choose_execution_profile(docker_info, ["shadow-ai-studio:gpu"]) == "cpu"

    state = reconcile_gpu_status(docker_info=docker_info)
    assert state["worker_mode"] == "cpu"
    assert state["value"] == "Apple M1 Pro · 14 cores"
    assert state["sample"] == 31
    assert state["detail"] == "Worker: Docker CPU · Host GPU 31% · GPU shared 440 MiB"
