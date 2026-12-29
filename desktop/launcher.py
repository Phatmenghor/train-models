"""One-click launcher, single-instance guard, and startup progress dialog for Shadow AI Studio."""
from __future__ import annotations

import os
import logging
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from PySide6.QtCore import QLockFile, QObject, QStandardPaths, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QColor, QIcon
from PySide6.QtNetwork import QLocalServer, QLocalSocket
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from desktop.theme import COLORS, STATE_COLORS, STYLESHEET, app_font, redact_secrets

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SINGLE_INSTANCE_NAME = "ShadowAIStudioSingleInstance"
AUTOSTART_REG_PATH = r"Software\Microsoft\Windows\CurrentVersion\Run"
AUTOSTART_VALUE_NAME = "ShadowAIStudio"

STARTUP_STEPS: tuple[tuple[int, str], ...] = (
    (1, "Detect Docker Desktop & Engine"),
    (2, "Start Docker Desktop & Wait for Engine"),
    (3, "Detect CPU/GPU & Select Execution Mode"),
    (4, "Verify Required Docker Images"),
    (5, "Start Compose Services (API + Worker)"),
    (6, "Verify API Health & Worker Heartbeat"),
)

_NVIDIA_MARKERS = ("nvidia", "geforce", "rtx", "gtx", "quadro", "tesla")
_NON_NVIDIA_MARKERS = ("amd", "radeon", "intel", "apple", "mali")


def _has_nvidia_gpu(gpu_info: Any) -> bool:
    """Return True only when ``gpu_info`` clearly reports an available NVIDIA GPU."""
    if not gpu_info:
        return False
    if isinstance(gpu_info, str):
        lower = gpu_info.lower()
        if any(m in lower for m in _NON_NVIDIA_MARKERS) and "nvidia" not in lower:
            return False
        return any(m in lower for m in _NVIDIA_MARKERS)
    if isinstance(gpu_info, dict):
        if gpu_info.get("available") is False:
            return False
        if gpu_info.get("nvidia") is True:
            return True
        vendor = str(gpu_info.get("vendor") or "").lower()
        if vendor == "nvidia":
            return True
        if vendor and any(m in vendor for m in _NON_NVIDIA_MARKERS):
            return False
        for key in ("name", "gpu_name", "model", "driver_name", "summary", "detail"):
            val = gpu_info.get(key)
            if isinstance(val, str) and _has_nvidia_gpu(val):
                return True
        nested = gpu_info.get("gpus")
        if isinstance(nested, (list, tuple)):
            return any(_has_nvidia_gpu(item) for item in nested)
        return False
    if isinstance(gpu_info, (list, tuple)):
        return any(_has_nvidia_gpu(item) for item in gpu_info)
    return False


def choose_execution_profile(docker_info: dict | None, images: list[str] | None) -> str:
    """Select ``'gpu'`` ONLY if an NVIDIA GPU is detected AND ``shadow-ai-studio:gpu`` exists.

    Otherwise cleanly returns ``'cpu'`` so startup never fails trying to run an unbuilt GPU image.
    """
    gpu_info = (docker_info or {}).get("gpu")
    if not _has_nvidia_gpu(gpu_info):
        return "cpu"

    normalized_images: set[str] = set()
    for img in images or []:
        if isinstance(img, str):
            normalized_images.add(img.strip().lower())
        elif isinstance(img, dict):
            for key in ("name", "tag", "repo_tag"):
                val = img.get(key)
                if isinstance(val, str) and val.strip():
                    normalized_images.add(val.strip().lower())

    if "shadow-ai-studio:gpu" in normalized_images:
        return "gpu"
    return "cpu"


def _autostart_command() -> str:
    pythonw = PROJECT_ROOT / ".venv" / "Scripts" / "pythonw.exe"
    script = PROJECT_ROOT / "scripts" / "launch_studio.pyw"
    return f'"{pythonw}" "{script}"'


def is_windows_autostart_enabled() -> bool:
    """Return True if Shadow AI Studio is registered in HKCU Run on Windows."""
    if sys.platform != "win32":
        return False
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, AUTOSTART_REG_PATH, 0, winreg.KEY_READ) as key:
            value, _ = winreg.QueryValueEx(key, AUTOSTART_VALUE_NAME)
            return bool(str(value).strip())
    except FileNotFoundError:
        return False
    except OSError:
        return False


def set_windows_autostart(enabled: bool) -> bool:
    """Enable or disable Windows login autostart in HKCU Run (no-op on non-Windows)."""
    if sys.platform != "win32":
        return False
    try:
        import winreg

        with winreg.CreateKey(winreg.HKEY_CURRENT_USER, AUTOSTART_REG_PATH) as key:
            if enabled:
                winreg.SetValueEx(key, AUTOSTART_VALUE_NAME, 0, winreg.REG_SZ, _autostart_command())
            else:
                try:
                    winreg.DeleteValue(key, AUTOSTART_VALUE_NAME)
                except FileNotFoundError:
                    pass
        return True
    except OSError:
        return False


class SingleInstanceGuard(QObject):
    """Cross-process single-instance guard backed by QLockFile + QLocalServer/QLocalSocket."""

    raise_requested = Signal()

    def __init__(self, name: str = SINGLE_INSTANCE_NAME, parent: QObject | None = None):
        super().__init__(parent)
        self.name = name
        temp_dir = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.TempLocation) or tempfile.gettempdir()
        self.lock_path = Path(temp_dir) / f"{self.name}.lock"
        self._lock = QLockFile(str(self.lock_path))
        self._lock.setStaleLockTime(0)
        self._server: QLocalServer | None = None
        self._acquired = False

    @property
    def is_acquired(self) -> bool:
        return self._acquired

    def try_acquire(self) -> bool:
        """Acquire the primary lock; if another instance holds it, send RAISE and return False."""
        if self._acquired:
            return True

        if not self._lock.tryLock(100):
            self._notify_primary()
            return False

        QLocalServer.removeServer(self.name)
        server = QLocalServer(self)
        server.newConnection.connect(self._on_new_connection)
        if not server.listen(self.name):
            # Retry once after clearing any orphaned pipe/socket file.
            QLocalServer.removeServer(self.name)
            server.listen(self.name)

        self._server = server
        self._acquired = True
        return True

    acquire = try_acquire

    def _notify_primary(self) -> None:
        sock = QLocalSocket(self)
        sock.connectToServer(self.name)
        if sock.waitForConnected(500):
            sock.write(b"RAISE\n")
            sock.flush()
            sock.waitForBytesWritten(500)
            sock.disconnectFromServer()
        sock.close()
        sock.deleteLater()

    def _on_new_connection(self) -> None:
        if self._server is None:
            return
        while self._server.hasPendingConnections():
            sock = self._server.nextPendingConnection()
            if sock is None:
                continue
            if sock.bytesAvailable() == 0:
                sock.waitForReadyRead(200)
            payload = bytes(sock.readAll()).decode("utf-8", errors="ignore").strip().upper()
            sock.close()
            sock.deleteLater()
            if "RAISE" in payload:
                self.raise_requested.emit()

    def release(self) -> None:
        """Stop the local IPC server and release the lock file."""
        if self._server is not None:
            try:
                self._server.close()
                self._server.deleteLater()
            except RuntimeError:
                pass
            self._server = None
            QLocalServer.removeServer(self.name)
        if self._acquired:
            self._lock.unlock()
            self._acquired = False

    close = release


class StartupWorker(QThread):
    """Background worker executing the 6-step Shadow AI Studio startup pipeline."""

    step_updated = Signal(int, str, str, float)  # step_num (1..6), status, detail, elapsed_s
    progress_changed = Signal(int)  # 0..100
    profile_selected = Signal(str)  # "cpu" or "gpu"
    log_emitted = Signal(str)
    finished_startup = Signal(bool, str, str)  # success, profile, summary

    def __init__(
        self,
        *,
        engine_timeout_s: float = 90.0,
        engine_poll_s: float = 2.0,
        health_timeout_s: float = 30.0,
        health_poll_s: float = 2.0,
        parent: QObject | None = None,
    ):
        super().__init__(parent)
        self.engine_timeout_s = engine_timeout_s
        self.engine_poll_s = engine_poll_s
        self.health_timeout_s = health_timeout_s
        self.health_poll_s = health_poll_s
        self._stop_requested = False

    def request_stop(self) -> None:
        self._stop_requested = True

    def _sleep_interruptible(self, seconds: float) -> bool:
        """Sleep up to ``seconds``, returning True if stop was requested."""
        deadline = time.monotonic() + max(0.0, seconds)
        while time.monotonic() < deadline:
            if self._stop_requested:
                return True
            time.sleep(min(0.2, max(0.0, deadline - time.monotonic())))
        return self._stop_requested

    def _log(self, message: str) -> None:
        self.log_emitted.emit(redact_secrets(message))

    def _list_docker_images(self, docker_ctrl: Any) -> list[str]:
        rc, out, err = docker_ctrl._run_quick(
            ["docker", "images", "--format", "{{.Repository}}:{{.Tag}}"],
            timeout=15.0,
        )
        if rc != 0:
            self._log(f"Could not list Docker images: {err.strip() or 'unknown error'}")
            return []
        return [line.strip() for line in out.splitlines() if line.strip() and "<none>" not in line]

    @staticmethod
    def _services_running(containers: list[dict], profile: str) -> tuple[bool, list[str]]:
        running = [c for c in containers if c.get("state") == "running"]
        worker = "worker-gpu" if profile == "gpu" else "worker"
        return {"api", worker} <= {c.get("service") for c in running}, [c.get("name", "") for c in running]

    def run(self) -> None:
        from desktop import docker_ctrl  # Lazy import so GUI starts immediately.

        profile = "cpu"
        docker_info: dict[str, Any] = {}
        images: list[str] = []

        # Step 1: Detect Docker Desktop & Engine
        t0 = time.monotonic()
        self.step_updated.emit(1, "running", "Checking Docker CLI & Engine...", 0.0)
        self.progress_changed.emit(5)
        docker_info = docker_ctrl.docker_status()
        elapsed = round(time.monotonic() - t0, 2)

        if not docker_info.get("installed"):
            detail = docker_info.get("error") or "Docker CLI not found."
            hint = docker_info.get("instructions") or "Install Docker Desktop and retry."
            self.step_updated.emit(1, "failed", detail, elapsed)
            self._log(f"[Step 1] {detail}")
            self._log(hint)
            self.finished_startup.emit(False, profile, detail)
            return

        if docker_info.get("running"):
            ver = docker_info.get("docker_version") or "Docker Engine ready"
            self.step_updated.emit(1, "ok", ver, elapsed)
            self._log(f"[Step 1] {ver}")
        else:
            self.step_updated.emit(1, "warning", "Docker installed, engine stopped", elapsed)
            self._log("[Step 1] Docker installed but engine is stopped; starting Docker Desktop...")

        if self._stop_requested:
            return
        self.progress_changed.emit(18)

        # Step 2: Start Docker Desktop if stopped & wait until Engine is ready
        t0 = time.monotonic()
        if docker_info.get("running"):
            self.step_updated.emit(2, "ok", "Docker Engine already running", 0.0)
        else:
            self.step_updated.emit(2, "running", "Launching Docker Desktop...", 0.0)
            launch_res = docker_ctrl.start_docker_desktop()
            self._log(f"[Step 2] {launch_res.get('message', '')}")
            if not launch_res.get("ok"):
                elapsed = round(time.monotonic() - t0, 2)
                msg = launch_res.get("message") or "Could not start Docker Desktop."
                self.step_updated.emit(2, "failed", msg, elapsed)
                self.finished_startup.emit(False, profile, msg)
                return

            deadline = time.monotonic() + self.engine_timeout_s
            ready = False
            while time.monotonic() < deadline:
                if self._stop_requested:
                    return
                elapsed = round(time.monotonic() - t0, 2)
                self.step_updated.emit(2, "running", f"Waiting for Docker Engine ({int(elapsed)}s)...", elapsed)
                docker_info = docker_ctrl.docker_status(lightweight=True)
                if docker_info.get("running"):
                    ready = True
                    break
                if self._sleep_interruptible(self.engine_poll_s):
                    return

            elapsed = round(time.monotonic() - t0, 2)
            if not ready:
                msg = f"Docker Engine did not become ready within {int(self.engine_timeout_s)}s."
                self.step_updated.emit(2, "failed", msg, elapsed)
                self._log(f"[Step 2] {msg}")
                self.finished_startup.emit(False, profile, msg)
                return
            self.step_updated.emit(2, "ok", f"Docker Engine ready in {elapsed:.1f}s", elapsed)
            self._log(f"[Step 2] Docker Engine ready in {elapsed:.1f}s.")

        if self._stop_requested:
            return
        self.progress_changed.emit(36)

        # Step 3: Detect CPU & GPU availability and select compatible execution mode
        t0 = time.monotonic()
        self.step_updated.emit(3, "running", "Inspecting CPU, GPU & local images...", 0.0)
        images = self._list_docker_images(docker_ctrl)
        profile = choose_execution_profile(docker_info, images)
        self.profile_selected.emit(profile)

        cpus = os.cpu_count() or 0
        gpu_info = docker_info.get("gpu") or {}
        elapsed = round(time.monotonic() - t0, 2)
        if profile == "gpu":
            gpu_name = gpu_info.get("name") or "NVIDIA GPU"
            detail = f"GPU mode ({gpu_name}, {cpus} CPU threads)"
        elif _has_nvidia_gpu(gpu_info):
            gpu_name = gpu_info.get("name") or "NVIDIA GPU"
            detail = f"CPU mode ({gpu_name} detected, but GPU image not built)"
        elif gpu_info.get("vendor") == "apple":
            detail = f"Docker CPU mode ({cpus} CPU cores) · Host GPU: {gpu_info['name']}"
        else:
            detail = f"CPU mode ({cpus} CPU threads, no NVIDIA GPU)"
        self.step_updated.emit(3, "ok", detail, elapsed)
        self._log(f"[Step 3] Selected profile '{profile}': {detail}")

        if self._stop_requested:
            return
        self.progress_changed.emit(52)

        # Step 4: Verify required Docker images
        t0 = time.monotonic()
        worker_image = "shadow-ai-studio:gpu" if profile == "gpu" else "shadow-ai-studio:training"
        required_images = ["shadow-ai-studio:runtime", worker_image]
        self.step_updated.emit(4, "running", "Verifying local Docker images...", 0.0)
        normalized = {img.lower() for img in images}
        missing = [img for img in required_images if img.lower() not in normalized]
        elapsed = round(time.monotonic() - t0, 2)
        if missing:
            detail = f"Missing images: {', '.join(missing)}"
            self.step_updated.emit(4, "failed", detail, elapsed)
            self._log(f"[Step 4] {detail}. Open Dashboard -> Setup to build required images.")
            self.finished_startup.emit(False, profile, detail)
            return
        self.step_updated.emit(4, "ok", f"Ready: {', '.join(required_images)}", elapsed)
        self._log(f"[Step 4] Verified images: {', '.join(required_images)}")

        if self._stop_requested:
            return
        self.progress_changed.emit(68)

        # Step 5: Start required Compose services (idempotent)
        t0 = time.monotonic()
        worker_service = "worker-gpu" if profile == "gpu" else "worker"
        self.step_updated.emit(5, "running", f"Checking api + {worker_service}...", 0.0)
        fresh_status = docker_ctrl.docker_status(lightweight=True)
        already_up, running_names = self._services_running(fresh_status.get("containers", []), profile)
        if already_up:
            elapsed = round(time.monotonic() - t0, 2)
            detail = f"Already running ({', '.join(running_names)})"
            self.step_updated.emit(5, "ok", detail, elapsed)
            self._log(f"[Step 5] {detail}")
        else:
            self.step_updated.emit(5, "running", f"Starting api + {worker_service} ({profile})...", 0.0)
            res = docker_ctrl.compose_action("up", profile=profile, on_line=self._log)
            elapsed = round(time.monotonic() - t0, 2)
            if not res.get("ok"):
                output = res.get("output", "").strip().splitlines()
                detail = output[-1] if output else f"docker compose up failed (exit {res.get('returncode')})"
                self.step_updated.emit(5, "failed", detail, elapsed)
                self._log(f"[Step 5] {detail}")
                self.finished_startup.emit(False, profile, detail)
                return
            detail = f"Started api + {worker_service} ({profile})"
            self.step_updated.emit(5, "ok", detail, elapsed)
            self._log(f"[Step 5] {detail}")

        if self._stop_requested:
            return
        self.progress_changed.emit(84)

        # Step 6: Verify API /health and worker heartbeat (up to 30s)
        t0 = time.monotonic()
        self.step_updated.emit(6, "running", "Waiting for API /health & worker heartbeat...", 0.0)
        deadline = time.monotonic() + self.health_timeout_s
        api_ok = False
        worker_alive = False
        last_err = "API did not respond"

        while time.monotonic() < deadline:
            if self._stop_requested:
                return
            ok, payload, err = docker_ctrl._api_get("/health", timeout=5.0)
            elapsed = round(time.monotonic() - t0, 2)
            api_ok = bool(ok and isinstance(payload, dict) and payload.get("status") == "ok")
            if api_ok:
                worker_alive = bool(payload.get("worker_alive", False))
                if worker_alive:
                    break
                self.step_updated.emit(6, "running", f"API healthy; waiting for worker ({int(elapsed)}s)...", elapsed)
            else:
                last_err = err or "API not ready yet"
                self.step_updated.emit(6, "running", f"Waiting for API /health ({int(elapsed)}s)...", elapsed)
            if self._sleep_interruptible(self.health_poll_s):
                return

        elapsed = round(time.monotonic() - t0, 2)
        if api_ok and worker_alive:
            self.step_updated.emit(6, "ok", "API healthy & worker heartbeat active", elapsed)
            self.progress_changed.emit(100)
            self._log("[Step 6] API healthy and worker heartbeat active. Opening Dashboard...")
            self.finished_startup.emit(True, profile, "Ready")
            return

        if api_ok:
            detail = "API healthy; worker heartbeat still initializing"
            self.step_updated.emit(6, "warning", detail, elapsed)
            self.progress_changed.emit(100)
            self._log(f"[Step 6] {detail}. Opening Dashboard...")
            self.finished_startup.emit(True, profile, detail)
            return

        detail = f"API health check failed: {last_err}"
        self.step_updated.emit(6, "failed", detail, elapsed)
        self._log(f"[Step 6] {detail}")
        self.finished_startup.emit(False, profile, detail)


class StartupWindow(QDialog):
    """Compact Shadow-themed startup progress dialog that bootstraps Docker & services."""

    def __init__(self, *, auto_start: bool = True, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Shadow AI Studio — Starting")
        self.resize(580, 440)
        self.setMinimumSize(560, 420)
        self.setStyleSheet(STYLESHEET)

        self.selected_profile: str = "cpu"
        self.opened_anyway: bool = False
        self._worker: StartupWorker | None = None
        self._pending_result: int | None = None

        self._build_ui()
        self._reset_table()

        if auto_start:
            QTimer.singleShot(50, self.start_bootstrap)

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # Brand header bar matching MainWindow
        header = QFrame()
        header.setObjectName("headerBar")
        header.setFixedHeight(60)
        h_layout = QHBoxLayout(header)
        h_layout.setContentsMargins(16, 8, 16, 8)
        h_layout.setSpacing(12)

        brand_col = QVBoxLayout()
        brand_col.setContentsMargins(0, 0, 0, 0)
        brand_col.setSpacing(0)
        self.brand_label = QLabel("Shadow AI Studio")
        self.brand_label.setObjectName("brand")
        self.subtitle_label = QLabel("Preparing Docker engine, runtime images & local services...")
        self.subtitle_label.setObjectName("subtitle")
        brand_col.addWidget(self.brand_label)
        brand_col.addWidget(self.subtitle_label)
        h_layout.addLayout(brand_col, 1)

        self.mode_badge = QLabel("Mode: Detecting...")
        self.mode_badge.setObjectName("headerStatus")
        h_layout.addWidget(self.mode_badge)
        root.addWidget(header)

        # Body content
        body = QVBoxLayout()
        body.setContentsMargins(14, 12, 14, 12)
        body.setSpacing(10)

        self.steps_table = QTableWidget(len(STARTUP_STEPS), 5)
        self.steps_table.setObjectName("startup_steps_table")
        self.steps_table.setHorizontalHeaderLabels(["#", "Step", "Status", "Detail", "Elapsed"])
        self.steps_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.steps_table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.steps_table.setAlternatingRowColors(True)
        self.steps_table.verticalHeader().setVisible(False)
        self.steps_table.horizontalHeader().setStretchLastSection(False)
        self.steps_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.steps_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.steps_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self.steps_table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        self.steps_table.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        self.steps_table.setMinimumHeight(195)
        body.addWidget(self.steps_table, 1)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setFormat("%p%")
        body.addWidget(self.progress_bar)

        self.log_box = QPlainTextEdit()
        self.log_box.setObjectName("log_text")
        self.log_box.setReadOnly(True)
        self.log_box.setMaximumHeight(76)
        self.log_box.setPlaceholderText("Startup log and diagnostics will appear here...")
        body.addWidget(self.log_box)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        btn_row.addStretch(1)

        self.retry_btn = QPushButton("Retry")
        self.retry_btn.setObjectName("startup_retry_btn")
        self.retry_btn.setProperty("primary", True)
        self.retry_btn.setEnabled(False)
        self.retry_btn.clicked.connect(self.start_bootstrap)
        btn_row.addWidget(self.retry_btn)

        self.open_anyway_btn = QPushButton("Open Dashboard Anyway")
        self.open_anyway_btn.setObjectName("startup_open_anyway_btn")
        self.open_anyway_btn.clicked.connect(self._on_open_anyway)
        btn_row.addWidget(self.open_anyway_btn)

        body.addLayout(btn_row)
        root.addLayout(body, 1)

    def _reset_table(self) -> None:
        self.steps_table.setRowCount(len(STARTUP_STEPS))
        for row, (step_num, step_name) in enumerate(STARTUP_STEPS):
            num_item = QTableWidgetItem(str(step_num))
            num_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            name_item = QTableWidgetItem(step_name)
            status_item = QTableWidgetItem("Pending")
            status_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            status_item.setForeground(QColor(COLORS["text_muted"]))
            detail_item = QTableWidgetItem("")
            elapsed_item = QTableWidgetItem("-")
            elapsed_item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

            self.steps_table.setItem(row, 0, num_item)
            self.steps_table.setItem(row, 1, name_item)
            self.steps_table.setItem(row, 2, status_item)
            self.steps_table.setItem(row, 3, detail_item)
            self.steps_table.setItem(row, 4, elapsed_item)

    def start_bootstrap(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        if self._worker is not None:
            self._worker.deleteLater()

        self._reset_table()
        self.progress_bar.setValue(0)
        self.log_box.clear()
        self.retry_btn.setEnabled(False)
        self.subtitle_label.setText("Preparing Docker engine, runtime images & local services...")
        self.mode_badge.setText("Mode: Detecting...")

        worker = StartupWorker(parent=self)
        worker.finished.connect(self._finish_pending)
        worker.step_updated.connect(self._on_step_updated)
        worker.progress_changed.connect(self.progress_bar.setValue)
        worker.profile_selected.connect(self._on_profile_selected)
        worker.log_emitted.connect(self._append_log)
        worker.finished_startup.connect(self._on_finished)
        self._worker = worker
        worker.start()

    def _on_step_updated(self, step_num: int, status: str, detail: str, elapsed_s: float) -> None:
        row = step_num - 1
        if not (0 <= row < self.steps_table.rowCount()):
            return
        status_label = {
            "ok": "OK",
            "running": "Running",
            "warning": "Warning",
            "failed": "Failed",
            "pending": "Pending",
        }.get(status.lower(), status.title())

        status_item = self.steps_table.item(row, 2)
        if status_item is not None:
            status_item.setText(status_label)
            color_hex = STATE_COLORS.get(status.lower(), COLORS["text_secondary"])
            status_item.setForeground(QColor(color_hex))

        detail_item = self.steps_table.item(row, 3)
        if detail_item is not None:
            detail_item.setText(detail)
            detail_item.setToolTip(detail)

        elapsed_item = self.steps_table.item(row, 4)
        if elapsed_item is not None:
            elapsed_item.setText(f"{elapsed_s:.1f}s" if elapsed_s > 0 else "-")

    def _on_profile_selected(self, profile: str) -> None:
        self.selected_profile = profile
        label = "GPU Mode" if profile == "gpu" else "CPU Mode"
        accent = "#4cc38a" if profile == "gpu" else COLORS["active_tab"]
        self.mode_badge.setText(label)
        self.mode_badge.setStyleSheet(
            f"background-color: {COLORS['elevated']};"
            f" border: 1px solid {accent};"
            " border-radius: 6px;"
            " padding: 4px 10px;"
            f" color: {accent};"
            " font-size: 12px;"
            " font-weight: 600;"
        )

    def _append_log(self, line: str) -> None:
        if line:
            self.log_box.appendPlainText(line)

    def _on_finished(self, success: bool, profile: str, summary: str) -> None:
        if self._pending_result is not None:
            return
        self.selected_profile = profile
        if success:
            self.progress_bar.setValue(100)
            self.subtitle_label.setText(f"{summary}. Opening Shadow AI Studio...")
            QTimer.singleShot(350, self.accept)
        else:
            self.subtitle_label.setText(f"Startup paused: {summary}")
            self.retry_btn.setEnabled(True)

    def _on_open_anyway(self) -> None:
        self.opened_anyway = True
        self.accept()

    def done(self, result: int) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._pending_result = result
            self._worker.request_stop()
            self.subtitle_label.setText("Stopping startup checks…")
            self.retry_btn.setEnabled(False)
            self.open_anyway_btn.setEnabled(False)
            return
        super().done(result)

    def _finish_pending(self) -> None:
        if self._pending_result is not None:
            result, self._pending_result = self._pending_result, None
            super().done(result)


def _load_app_icon() -> QIcon:
    for filename in ("shadow_studio.ico", "shadow_studio.png"):
        candidate = PROJECT_ROOT / "desktop" / filename
        if candidate.is_file():
            icon = QIcon(str(candidate))
            if not icon.isNull():
                return icon
    return QIcon()


def _raise_main_window(window) -> None:
    if window.isMinimized():
        window.showNormal()
    window.show()
    window.raise_()
    window.activateWindow()


def _prepare_local_mode() -> None:
    """Point this process (and its job processes) at the data folder, and retire old background services."""
    from desktop import docker_ctrl, native_ctrl

    os.environ["SHADOW_DATA"] = str(docker_ctrl.local_data_root())
    os.environ.setdefault("SHADOW_PROFILE", docker_ctrl.project_setting("SHADOW_PROFILE", "lite") or "lite")
    try:
        native_ctrl.stop_processes()  # only the API and worker this app started earlier
    except Exception:
        logging.getLogger("shadow.desktop").exception("Could not stop the earlier background services")


def main(skip_startup: bool = False, argv: list[str] | None = None) -> int:
    """Entry point for one-click Shadow AI Studio launch."""
    args = list(sys.argv if argv is None else argv)
    if "--no-bootstrap" in args:
        skip_startup = True
    # --watch only reads jobs and their logs: for following a render another process is running.
    watch = "--watch" in args

    application = QApplication.instance() or QApplication(args)
    application.setApplicationName("Shadow AI Studio")
    application.setApplicationDisplayName("Shadow AI Studio")
    application.setFont(app_font(10))
    application.setStyleSheet(STYLESHEET)

    icon = _load_app_icon()
    if not icon.isNull():
        application.setWindowIcon(icon)

    guard = SingleInstanceGuard()
    if not guard.try_acquire():
        return 0

    # SHADOW_MODE=server keeps the earlier separate API, worker and Docker arrangement.
    all_in_one = os.environ.get("SHADOW_MODE", "local") != "server"
    if all_in_one:
        _prepare_local_mode()
    elif not skip_startup:
        startup = StartupWindow(auto_start=True)
        if not icon.isNull():
            startup.setWindowIcon(icon)
        result = startup.exec()
        if result != QDialog.DialogCode.Accepted:
            guard.release()
            return 0

    from desktop.app import MainWindow, configure

    configure(application)
    api = None
    if all_in_one:
        from desktop.service import LocalApi

        api = LocalApi()
    elif sys.platform == "darwin":
        from desktop.client import Api
        from desktop.docker_ctrl import configured_api_url, project_setting

        api = Api(configured_api_url(), project_setting("SHADOW_API_TOKEN"))
    window = MainWindow(api=api, refresh_ms=5000)
    if watch:
        window.hub.watch_only()
    elif all_in_one:
        from desktop.runner import JobRunner

        window.runner = JobRunner(window)
        window.runner.start()
        application.aboutToQuit.connect(window.runner.shutdown)
    if not icon.isNull():
        window.setWindowIcon(icon)
    window.select_page("dashboard")

    guard.raise_requested.connect(lambda: _raise_main_window(window))
    application.aboutToQuit.connect(guard.release)

    window.showMaximized()
    return application.exec()


if __name__ == "__main__":
    raise SystemExit(main())
