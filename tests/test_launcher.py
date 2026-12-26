"""Unit tests for Shadow AI Studio one-click launcher, single-instance guard & startup dialog."""
from __future__ import annotations

import os
import sys
import uuid

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication, QDialog  # noqa: E402

from desktop.launcher import (  # noqa: E402
    STARTUP_STEPS,
    SingleInstanceGuard,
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


class TestAutostartNonWindows:
    def test_autostart_noop_on_non_windows(self, monkeypatch):
        monkeypatch.setattr(sys, "platform", "linux")
        assert is_windows_autostart_enabled() is False
        assert set_windows_autostart(True) is False
        assert set_windows_autostart(False) is False
