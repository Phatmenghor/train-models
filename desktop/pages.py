"""The pages. Each one is a composition of the widgets in `widgets`; only real server state is shown."""
from __future__ import annotations

import os
import subprocess
import sys
import time
from collections import deque
from pathlib import Path

from PySide6.QtCore import QObject, QRunnable, Qt, QThreadPool, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QCheckBox, QDialog, QDialogButtonBox,
                               QDoubleSpinBox, QFormLayout, QFrame,
                               QGridLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPlainTextEdit,
                               QProgressBar, QSpinBox,
                               QTableWidget, QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget)

from desktop.docker_ctrl import local_data_root
from desktop.i18n import LANGUAGES, tr
from desktop.theme import ACCENTS, COLORS, STATE_COLORS, breakable, state_color
from desktop.widgets import (ChoiceBox, DataTable, Field, Form, JobTable, LogView, LogViewer, LossChartWidget,
                             MetricCard, ResultView, button, commercial, debounce, heading, megabytes, parameters, row,
                             save_file, show, submit_job, when)

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_TEST_GROUP_TARGETS: dict[str, list[str]] = {
    "all": ["tests"],
    "core": ["tests/test_core.py", "tests/test_api.py", "tests/test_jobs.py"],
    "datasets": ["tests/test_datasets.py"],
    "evaluation": ["tests/test_evaluation.py"],
    "training": ["tests/test_training.py"],
    "desktop": ["tests/test_desktop.py"],
    "media": ["tests/test_media.py", "tests/test_movie.py"],
}


def _import_docker_ctrl():
    try:
        from desktop import docker_ctrl
        return docker_ctrl
    except ImportError:
        return None


def _popen_hidden(cmd: list[str], **kwargs) -> subprocess.Popen:
    try:
        from desktop import proc as desktop_proc
        popen_fn = getattr(desktop_proc, "popen_hidden", None)
        if callable(popen_fn):
            return popen_fn(cmd, **kwargs)
    except ImportError:
        pass
    if sys.platform == "win32":
        create_no_window = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
        kwargs["creationflags"] = kwargs.get("creationflags", 0) | create_no_window
        if "startupinfo" not in kwargs and hasattr(subprocess, "STARTUPINFO"):
            si = subprocess.STARTUPINFO()
            si.dwFlags |= getattr(subprocess, "STARTF_USESHOWWINDOW", 0)
            si.wShowWindow = 0
            kwargs["startupinfo"] = si
    kwargs.setdefault("text", True)
    kwargs.setdefault("encoding", "utf-8")
    kwargs.setdefault("errors", "replace")
    return subprocess.Popen(cmd, **kwargs)


class _BgSignals(QObject):
    finished = Signal(object, object)  # (result, error)
    progress = Signal(object)


class _BgTask(QRunnable):
    def __init__(self, work, signals: _BgSignals):
        super().__init__()
        self.work = work
        self.signals = signals

    def run(self) -> None:
        try:
            result = self.work(self.signals.progress.emit)
            error = None
        except Exception as exc:
            result = None
            error = f"{type(exc).__name__}: {exc}"
        try:
            self.signals.finished.emit(result, error)
        except RuntimeError:
            pass

PROFILES = ("ultralite", "lite", "standard", "performance", "professional")
VOICES = ("neutral", "lower", "low", "higher", "high")
JOB_TYPES = ("model_download", "export_package", "dataset_download", "dataset_import", "dataset_clean",
             "dataset_validate", "train", "distill", "optimize", "evaluate", "movie", "translate_text",
             "voice_preview", "transcribe_audio", "diarize_audio", "separate_audio", "benchmark")


class Page(QWidget):
    live = True  # refreshed periodically while visible

    def __init__(self, app, key: str):
        super().__init__()
        self.app, self.key = app, key
        self.setObjectName(f"page_{key}")
        self.body = QVBoxLayout(self)
        self.body.setContentsMargins(18, 14, 18, 16)
        self.body.setSpacing(10)
        title = heading(key)
        title.setProperty("title", True)
        self.body.addWidget(title)

    def activate(self) -> None:
        """Called when the page becomes visible: reload option lists, then data."""
        for form in self.findChildren(Form):
            form.reload()
        self.refresh()

    def refresh(self) -> None:
        for table in self.findChildren(JobTable):
            table.refresh()

    def is_refreshing(self) -> bool:
        return False


class JobPage(Page):
    """A form that creates a job, the jobs of that type, and the selected job's result."""

    def __init__(self, app, key: str, job_type: str, fields: list[Field]):
        super().__init__(app, key)
        self.job_type = job_type
        self.form = Form(app, fields, self.submit, name=key)
        self.jobs = JobTable(app, (job_type,), name=f"{key}_jobs")
        self.body.addWidget(self.form)
        self.body.addWidget(self.jobs)
        self.body.addWidget(heading("result"))
        self.detail = self.make_detail()
        self.body.addWidget(self.detail, 1)
        self.jobs.selected.connect(self.show_job)

    def make_detail(self) -> QWidget:
        return ResultView(f"{self.key}_result")

    def submit(self, values: dict) -> None:
        submit_job(self.app, self.form, self.jobs, self.job_type, values)

    def show_job(self, job) -> None:
        self.detail.set_value(None if not job else {"error": job["error"]} if job["error"] else job["result"])


class TranslationPage(JobPage):
    """Side-by-side comparison of the same lines through several models."""

    def __init__(self, app):
        super().__init__(app, "translation", "translate_text", [
            Field("text", "text", "multiline", required=True),
            Field("models", "compare_models", "multi", source="models:translate"),
            Field("glossary", "glossary", "glossary"),
            Field("profile", "profile", "choice", options=PROFILES, advanced=True),
            Field("num_beams", "num_beams", "int", advanced=True)])

    def make_detail(self) -> QWidget:
        holder = QWidget()
        layout = QVBoxLayout(holder)
        layout.setContentsMargins(0, 0, 0, 0)
        self.timing = QLabel(tr("empty"))
        self.timing.setObjectName("translation_timing")
        self.timing.setWordWrap(True)
        self.compare = QTableWidget()
        self.compare.setObjectName("translation_compare")
        self.compare.setAlternatingRowColors(True)
        self.compare.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.compare.horizontalHeader().setStretchLastSection(True)
        self.compare.setMinimumHeight(160)
        layout.addWidget(self.timing)
        layout.addWidget(self.compare)
        return holder

    def show_job(self, job) -> None:
        results = (job and job["result"] or {}).get("results", [])
        self.compare.clear()
        self.compare.setRowCount(len(results[0]["lines"]) if results else 0)
        self.compare.setColumnCount(1 + 2 * len(results) if results else 0)
        headers = [tr("zh")]
        for column, result in enumerate(results):
            headers += [f"{tr('km')} · {result['model_id']}", f"{tr('flags')} · {result['model_id']}"]
            for index, line in enumerate(result["lines"]):
                self.compare.setItem(index, 0, QTableWidgetItem(line["zh"]))
                self.compare.setItem(index, 1 + 2 * column, QTableWidgetItem(line["km"]))
                self.compare.setItem(index, 2 + 2 * column, QTableWidgetItem(show(line["flags"])))
        self.compare.setHorizontalHeaderLabels(headers)
        self.compare.resizeColumnsToContents()
        self.compare.resizeRowsToContents()
        self.timing.setText("\n".join(f"{r['model_id']}: {r['seconds']} s, RSS {show(r['rss_mb'])} MB" for r in results)
                            or (job and job["error"]) or tr("empty"))


class BenchmarkPage(JobPage):
    def __init__(self, app):
        super().__init__(app, "benchmarks", "benchmark", [
            Field("models", "bench_models", "multi", source="models:"),
            Field("input", "input", "file"),
            Field("repeats", "repeats", "int", advanced=True),
            Field("threads", "threads", "int", advanced=True)])

    def show_job(self, job) -> None:
        path = (job and job["result"] or {}).get("report")
        if not path:
            return super().show_job(job)
        self.app.api.get("/files/download", self.detail.set_value, self.app.notify_error, self, path=path)


_STORAGE_KEYS = ("models", "datasets", "checkpoints", "outputs", "cache")


def _format_storage_bytes(num_bytes: int | float) -> str:
    value = float(num_bytes)
    if value >= 1024 ** 3:
        return f"{value / (1024 ** 3):.1f} GB"
    if value >= 1024 ** 2:
        mb = value / (1024 ** 2)
        return f"{mb:.1f} MB" if mb < 10 else f"{mb:.0f} MB"
    if value >= 1024:
        return f"{value / 1024:.0f} KB"
    return f"{int(value)} B"


def _format_storage_summary(storage: object, limit: int = 2) -> str:
    if not isinstance(storage, dict):
        return ""
    items = [
        (key, float(storage[key]))
        for key in _STORAGE_KEYS
        if isinstance(storage.get(key), (int, float)) and not isinstance(storage.get(key), bool) and storage[key] > 0
    ]
    if not items:
        return ""
    items.sort(key=lambda pair: pair[1], reverse=True)
    return " · ".join(f"{tr(f'storage_{key}')} {_format_storage_bytes(size)}" for key, size in items[:limit])


class Dashboard(Page):
    def __init__(self, app):
        super().__init__(app, "dashboard")
        self._hw_info: dict = {}
        self._refresh_pending = 0
        self._docker_profile: str = "cpu"
        self._docker_refreshing = False
        self._last_docker_check: float = 0.0
        self._logs_refreshing = False
        self._setup_running = False
        self._tests_running = False
        self._test_proc: subprocess.Popen | None = None
        self._setup_steps: list[dict] = []
        self._setup_report_path: str = ""
        self._live_log_seen_max: int = 2000
        self._live_log_seen: set[str] = set()
        self._live_log_seen_order: deque[str] = deque()
        self._bg_signals: list[_BgSignals] = []
        self._bg_pool = QThreadPool(self)
        self._bg_pool.setMaxThreadCount(3)

        # Service status strip
        service = QFrame()
        service.setObjectName("accentCard")
        svc_layout = QHBoxLayout(service)
        svc_layout.setContentsMargins(14, 10, 14, 10)
        svc_layout.setSpacing(16)
        self.health = QLabel(tr("loading"))
        self.health.setObjectName("health")
        self.worker = QLabel()
        self.worker.setObjectName("worker")
        self.problem = QLabel()
        self.problem.setObjectName("dashboard_error")
        self.problem.setWordWrap(True)
        svc_layout.addWidget(self.health)
        svc_layout.addWidget(self.worker)
        svc_layout.addWidget(self.problem, 1)
        self.body.addWidget(service)

        # 4-column live KPI cards (real values only, "Unavailable" when absent)
        kpi_grid = QGridLayout()
        kpi_grid.setSpacing(10)
        self.cpu_card = MetricCard("cpu", ACCENTS["cpu"], show_sparkline=True, name="metric_cpu")
        self.ram_card = MetricCard("ram", ACCENTS["ram"], show_sparkline=True, name="metric_ram")
        self.gpu_card = MetricCard("gpu", ACCENTS["gpu"], show_sparkline=True, name="metric_gpu")
        self.disk_card = MetricCard("disk_free", ACCENTS["vram"], show_sparkline=True, name="metric_disk")
        for col, card in enumerate((self.cpu_card, self.ram_card, self.gpu_card, self.disk_card)):
            kpi_grid.addWidget(card, 0, col)
            kpi_grid.setColumnStretch(col, 1)
        self.body.addLayout(kpi_grid)

        # Quick Actions bar (compact 5-column grid with SETUP ALL & RUN ALL TESTS prominent)
        qa_group = QGroupBox(tr("quick_actions"))
        qa_layout = QGridLayout(qa_group)
        qa_layout.setSpacing(8)
        self.setup_all_btn = button(
            "action_setup_all", self._open_setup_and_run, "dashboard_setup_all", primary=True
        )
        self.run_tests_btn = button(
            "action_run_tests", self._open_tests_tab, "dashboard_run_tests"
        )
        quick_buttons = [
            self.setup_all_btn,
            self.run_tests_btn,
            button("action_download_model", lambda: self.app.select_page("models"), "quick_models", primary=True),
            button("action_import_dataset", lambda: self.app.select_page("datasets"), "quick_datasets"),
            button("action_new_training", lambda: self.app.select_page("training"), "quick_training"),
            button("action_test_translation", lambda: self.app.select_page("translation"), "quick_translation"),
            button("action_test_voice", lambda: self.app.select_page("voice"), "quick_voice"),
            button("action_evaluate", lambda: self.app.select_page("evaluation"), "quick_evaluation"),
            button("action_export", lambda: self.app.select_page("reports"), "quick_reports"),
            button("action_open_latest_movie", self._open_latest_movie, "quick_open_movie"),
        ]
        for idx, btn in enumerate(quick_buttons):
            qa_layout.addWidget(btn, idx // 5, idx % 5)
        self.body.addWidget(qa_group)

        # Centralized Dashboard Tabs
        self.tabs = QTabWidget()
        self.tabs.setObjectName("dashboard_tabs")
        self.tabs.addTab(self._build_overview_tab(), tr("tab_overview"))
        self.tabs.addTab(self._build_docker_tab(), tr("tab_docker").replace("&", "&&"))
        self.tabs.addTab(self._build_setup_tab(), tr("tab_setup"))
        self.tabs.addTab(self._build_tests_tab(), tr("tab_tests"))
        self.tabs.addTab(self._build_live_logs_tab(), tr("tab_live_logs"))
        self.tabs.currentChanged.connect(self._on_tab_changed)
        self.body.addWidget(self.tabs, 1)

    def _build_overview_tab(self) -> QWidget:
        tab = QWidget()
        tab.setObjectName("dashboard_tab_overview")
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(10)

        overview = QHBoxLayout()
        overview.setSpacing(12)

        jobs_box = QGroupBox(tr("recent_jobs"))
        jobs_layout = QVBoxLayout(jobs_box)
        self.recent_jobs = DataTable(
            [("id", "id"), ("type", "type"), ("status", "status", tr), ("progress", "progress")],
            name="dashboard_jobs",
        )
        self.recent_jobs.table.setSelectionMode(QAbstractItemView.SingleSelection)
        jobs_layout.addWidget(self.recent_jobs)

        models_box = QGroupBox(tr("installed_models"))
        models_layout = QVBoxLayout(models_box)
        self.installed_models = DataTable(
            [("id", "id"), ("component", "component"), ("format", "format"), ("approval", "approval", tr)],
            name="dashboard_models",
        )
        self.installed_models.table.setSelectionMode(QAbstractItemView.SingleSelection)
        models_layout.addWidget(self.installed_models)

        overview.addWidget(jobs_box, 1)
        overview.addWidget(models_box, 1)
        layout.addLayout(overview, 1)

        self.hardware = ResultView("hardware")
        layout.addWidget(heading("hardware"))
        layout.addWidget(self.hardware, 1)
        return tab

    def _build_docker_tab(self) -> QWidget:
        tab = QWidget()
        tab.setObjectName("dashboard_tab_docker")
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(8)

        self.docker_status_label = QLabel(tr("loading"))
        self.docker_status_label.setObjectName("docker_status_label")
        self.docker_message = QLabel("")
        self.docker_message.setObjectName("docker_message")
        self.docker_message.setProperty("muted", True)
        self.docker_message.setWordWrap(True)
        layout.addLayout(row(QLabel(f"{tr('docker_status')}:"), self.docker_status_label, self.docker_message, None))

        btn_grid = QGridLayout()
        btn_grid.setSpacing(6)
        docker_actions = (
            ("docker_start_all", lambda: self._docker_action("start_all"), "docker_start_all", True, False),
            ("docker_stop_all", lambda: self._docker_action("stop_all"), "docker_stop_all", False, True),
            ("docker_restart", lambda: self._docker_action("restart"), "docker_restart", False, False),
            ("docker_cpu_mode", lambda: self._docker_action("cpu_mode"), "docker_cpu_mode", False, False),
            ("docker_gpu_mode", lambda: self._docker_action("gpu_mode"), "docker_gpu_mode", False, False),
            ("docker_verify_gpu", lambda: self._docker_action("verify_gpu"), "docker_verify_gpu", False, False),
            ("docker_open_desktop", lambda: self._docker_action("open_desktop"), "docker_open_desktop", False, False),
            ("docker_container_logs", self._open_docker_logs_tab, "docker_container_logs", False, False),
            ("docker_open_project", self._open_project_folder, "docker_open_project", False, False),
        )
        for idx, (label_key, slot, obj_name, is_primary, is_danger) in enumerate(docker_actions):
            btn_grid.addWidget(
                button(label_key, slot, obj_name, primary=is_primary, danger=is_danger),
                idx // 5,
                idx % 5,
            )
        layout.addLayout(btn_grid)

        self.docker_containers = DataTable(
            [("name", "name"), ("service", "service"), ("status", "status"), ("ports", "ports"), ("health", "health")],
            key="name",
            name="docker_containers_table",
        )
        self.docker_containers.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.docker_containers.set_rows([])
        layout.addWidget(self.docker_containers, 1)
        return tab

    def _build_setup_tab(self) -> QWidget:
        tab = QWidget()
        tab.setObjectName("dashboard_tab_setup")
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(8)

        self.setup_run_btn = button("action_setup_all", self.run_setup_all, "setup_run_all", primary=True)
        self.setup_verify_btn = button("verify_all", self.run_verify_all, "setup_verify_all")
        self.setup_retry_btn = button("retry_failed", self.run_retry_failed, "setup_retry_failed")
        self.setup_report_btn = button("open_report", self.open_setup_report, "setup_open_report")
        self.setup_status_label = QLabel("")
        self.setup_status_label.setObjectName("setup_status_label")
        self.setup_status_label.setProperty("muted", True)
        self.setup_status_label.setWordWrap(True)

        layout.addLayout(row(
            self.setup_run_btn, self.setup_verify_btn, self.setup_retry_btn, self.setup_report_btn,
            self.setup_status_label, None,
        ))

        self.setup_steps_table = DataTable(
            [("step", "step"), ("name", "name"), ("status", "status", tr), ("detail", "detail"), ("elapsed", "elapsed")],
            key="step",
            name="setup_steps_table",
        )
        self.setup_steps_table.set_rows([])
        layout.addWidget(self.setup_steps_table, 1)
        return tab

    def _build_tests_tab(self) -> QWidget:
        tab = QWidget()
        tab.setObjectName("dashboard_tab_tests")
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(8)

        self.test_group = ChoiceBox()
        self.test_group.setObjectName("test_group_selector")
        for grp in ("all", "core", "datasets", "evaluation", "training", "desktop", "media"):
            self.test_group.addItem(grp, grp)

        self.test_run_btn = button("action_run_tests", self.run_tests, "test_run_btn", primary=True)
        self.test_stop_btn = button("stop", self.stop_tests, "test_stop_btn", danger=True)
        self.test_stop_btn.setEnabled(False)
        self.test_summary_label = QLabel(tr("tests_idle"))
        self.test_summary_label.setObjectName("test_summary_label")
        self.test_summary_label.setProperty("muted", True)

        layout.addLayout(row(
            QLabel(tr("test_group")), self.test_group, self.test_run_btn, self.test_stop_btn,
            self.test_summary_label, None,
        ))

        self.test_log_viewer = LogViewer("test_log_viewer")
        layout.addWidget(self.test_log_viewer, 1)
        return tab

    def _build_live_logs_tab(self) -> QWidget:
        tab = QWidget()
        tab.setObjectName("dashboard_tab_live_logs")
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(8)

        self.live_log_level = ChoiceBox()
        self.live_log_level.setObjectName("live_log_level")
        self.live_log_level.addItem(tr("all"), "")
        self.live_log_level.addItem("Warning", "warning")
        self.live_log_level.addItem("Error", "error")

        self.live_log_search = QLineEdit()
        self.live_log_search.setObjectName("live_log_search")
        self.live_log_search.setPlaceholderText(tr("search"))

        self.live_log_autoscroll = QCheckBox(tr("auto_scroll"))
        self.live_log_autoscroll.setObjectName("live_log_autoscroll")
        self.live_log_autoscroll.setChecked(True)

        self.live_log_copy = button("copy", self._copy_live_logs, "live_log_copy")
        self.live_log_clear = button("clear", self._clear_live_logs, "live_log_clear")

        self.live_log_viewer = LogViewer("dashboard_live_logs")
        self.live_log_level.currentIndexChanged.connect(
            lambda _: self.live_log_viewer.set_level_filter(self.live_log_level.currentData() or "")
        )
        self.live_log_search.textChanged.connect(self.live_log_viewer.set_search_filter)
        self.live_log_autoscroll.toggled.connect(self.live_log_viewer.set_auto_scroll)

        layout.addLayout(row(
            QLabel(tr("level")), self.live_log_level, self.live_log_search,
            self.live_log_autoscroll, self.live_log_copy, self.live_log_clear,
        ))
        layout.addWidget(self.live_log_viewer, 1)
        return tab

    # --- background task runner -----------------------------------------------------------------

    def _run_bg(self, work, on_done=None, on_fail=None, on_progress=None) -> None:
        signals = _BgSignals(self)
        self._bg_signals.append(signals)

        def _handle_progress(payload):
            from shiboken6 import isValid

            if isValid(self) and on_progress:
                on_progress(payload)

        def _handle_done(result, error):
            from shiboken6 import isValid

            if signals in self._bg_signals:
                self._bg_signals.remove(signals)
            signals.deleteLater()
            if not isValid(self):
                return
            if error is None:
                if on_done:
                    on_done(result)
            elif on_fail:
                on_fail(error)

        signals.progress.connect(_handle_progress)
        signals.finished.connect(_handle_done)
        self._bg_pool.start(_BgTask(work, signals))

    def shutdown(self) -> None:
        self.stop_tests()
        self._bg_pool.clear()
        self._bg_pool.waitForDone(1500)

    def is_refreshing(self) -> bool:
        return self._refresh_pending > 0

    def _on_tab_changed(self, index: int) -> None:
        if index == 1:
            self.refresh_docker(force=False)
        elif index == 4:
            self.refresh_live_logs()

    def _find_latest_movie(self) -> Path | None:
        root = local_data_root() / "outputs"
        candidates = [p for p in root.rglob("movie_khmer.mp4") if p.is_file()]
        if not candidates:
            return None
        candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        return candidates[0]

    def _open_latest_movie(self) -> None:
        latest = self._find_latest_movie()
        if latest is not None:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(latest.resolve())))
            self.app.notify(str(latest))
        else:
            self.app.select_page("movie")

    def _open_setup_and_run(self) -> None:
        self.tabs.setCurrentIndex(2)
        if not self._setup_running:
            self.run_setup_all()

    def _open_tests_tab(self) -> None:
        self.tabs.setCurrentIndex(3)

    def _open_docker_logs_tab(self) -> None:
        self.tabs.setCurrentIndex(4)
        self.refresh_live_logs()

    def _open_project_folder(self) -> None:
        ctrl = _import_docker_ctrl()
        fn = getattr(ctrl, "open_project_folder", None) if ctrl else None
        if callable(fn):
            self._run_bg(lambda _emit: fn(), lambda _r: self.docker_message.setText(tr("done")),
                         self.docker_message.setText)
        else:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(_PROJECT_ROOT)))
            self.docker_message.setText(str(_PROJECT_ROOT))

    # --- Docker & Services actions --------------------------------------------------------------

    def refresh_docker(self, *, force: bool = False) -> None:
        if self._docker_refreshing:
            return
        now = time.monotonic()
        if not force and self._last_docker_check > 0 and (now - self._last_docker_check) < 15.0:
            return
        ctrl = _import_docker_ctrl()
        if ctrl is None:
            self.docker_status_label.setText(tr("unavailable"))
            self.docker_message.setText(tr("docker_unavailable"))
            return
        self._docker_refreshing = True
        self._last_docker_check = now

        def work(_emit):
            status_fn = (getattr(ctrl, "docker_status", None) or getattr(ctrl, "get_status", None)
                         or getattr(ctrl, "status", None))
            containers_fn = getattr(ctrl, "list_containers", None) or getattr(ctrl, "containers", None)
            if callable(status_fn):
                try:
                    info = status_fn(lightweight=True)
                except TypeError:
                    info = status_fn()
            else:
                info = {}
            containers = info.get("containers") if isinstance(info, dict) and "containers" in info else None
            if containers is None and callable(containers_fn):
                containers = containers_fn()
            return {"info": info, "containers": containers or []}

        def done(payload):
            self._docker_refreshing = False
            info = payload.get("info")
            if isinstance(info, dict):
                summary = info.get("summary") or info.get("status") or (
                    "Running" if info.get("running") or info.get("available") else tr("unavailable")
                )
                self.docker_status_label.setText(str(summary))
            elif info:
                self.docker_status_label.setText(str(info))
            else:
                self.docker_status_label.setText(tr("unavailable"))
            rows = []
            for idx, item in enumerate(payload.get("containers") or []):
                if isinstance(item, dict):
                    rows.append({
                        "name": item.get("name") or item.get("Name") or f"container-{idx}",
                        "service": item.get("service") or item.get("Service") or "",
                        "status": item.get("status") or item.get("Status") or item.get("state") or "",
                        "ports": item.get("ports") or item.get("Ports") or "",
                        "health": item.get("health") or item.get("Health") or "",
                    })
            self.docker_containers.set_rows(rows)

        def fail(error):
            self._docker_refreshing = False
            self.docker_status_label.setText(tr("unavailable"))
            self.docker_message.setText(f"{tr('error')}: {error}")

        self._run_bg(work, done, fail)

    def _docker_action(self, action: str) -> None:
        ctrl = _import_docker_ctrl()
        if ctrl is None:
            self.docker_message.setText(tr("docker_unavailable"))
            return
        self.docker_message.setText(tr("loading"))

        if action == "cpu_mode":
            self._docker_profile = "cpu"
        elif action == "gpu_mode":
            self._docker_profile = "gpu"
        profile = self._docker_profile

        def work(_emit):
            if action == "start_all":
                return ctrl.compose_action("up", profile=profile)
            if action == "stop_all":
                return ctrl.compose_action("down", profile=profile)
            if action == "restart":
                return ctrl.compose_action("restart", profile=profile)
            if action == "cpu_mode":
                return ctrl.compose_action("up", profile="cpu")
            if action == "gpu_mode":
                return ctrl.compose_action("up", profile="gpu")
            if action == "verify_gpu":
                return ctrl.compose_action("gpu_check", profile="gpu")
            if action == "open_desktop":
                return ctrl.start_docker_desktop()
            if action in ("logs", "container_logs"):
                return ctrl.compose_action("logs", profile=profile)
            raise RuntimeError(f"Docker action '{action}' is not implemented.")

        def done(result):
            if isinstance(result, dict):
                output = str(result.get("output") or "").strip()
                last_line = output.splitlines()[-1] if output else ""
                msg = result.get("message") or result.get("detail") or last_line or tr("done")
                if result.get("ok") is False and not str(msg).lower().startswith("error"):
                    msg = f"{tr('error')}: {msg}"
            elif isinstance(result, str) and result.strip():
                msg = result.strip().splitlines()[-1]
            else:
                msg = tr("done")
            self.docker_message.setText(str(msg))
            self.refresh_docker(force=True)

        self._run_bg(work, done, lambda err: self.docker_message.setText(f"{tr('error')}: {err}"))

    # --- Environment Setup actions --------------------------------------------------------------

    def _set_setup_buttons_enabled(self, enabled: bool) -> None:
        for btn in (self.setup_run_btn, self.setup_verify_btn, self.setup_retry_btn):
            btn.setEnabled(enabled)

    def _normalize_step_row(self, step: dict, fallback_idx: int) -> dict:
        elapsed = step.get("elapsed_s")
        if elapsed is None:
            elapsed = step.get("elapsed")
        if isinstance(elapsed, (int, float)):
            elapsed_text = f"{elapsed:.1f}s"
        else:
            elapsed_text = str(elapsed or "")
        step_num = step.get("step")
        if step_num is None:
            step_num = step.get("index", fallback_idx)
        return {
            "step": step_num,
            "name": step.get("name", ""),
            "status": step.get("status", "pending"),
            "detail": step.get("detail") or step.get("message") or "",
            "elapsed": elapsed_text,
        }

    def run_setup_all(self, *, verify_only: bool = False, retry_only: bool = False) -> None:
        if self._setup_running:
            return
        self._setup_running = True
        self._set_setup_buttons_enabled(False)
        self.setup_status_label.setText(tr("loading"))
        failed_names = {s.get("name") for s in self._setup_steps if str(s.get("status", "")).lower() == "failed"}
        self._setup_steps = []
        self.setup_steps_table.set_rows([], force=True)
        profile = self._docker_profile

        def work(emit):
            ctrl = _import_docker_ctrl()
            fn = getattr(ctrl, "run_setup_steps", None) if ctrl is not None else None
            if callable(fn):
                return fn(profile=profile, on_step=emit)
            # Graceful fallback check when docker_ctrl is not yet installed
            t0 = time.monotonic()
            steps = [
                {"step": 1, "name": "Python runtime", "status": "completed",
                 "detail": sys.version.split()[0], "elapsed_s": round(time.monotonic() - t0, 2)},
                {"step": 2, "name": "Project workspace", "status": "completed",
                 "detail": str(_PROJECT_ROOT), "elapsed_s": round(time.monotonic() - t0, 2)},
                {"step": 3, "name": "Docker controller", "status": "warning",
                 "detail": tr("docker_unavailable"), "elapsed_s": round(time.monotonic() - t0, 2)},
            ]
            if retry_only and failed_names:
                steps = [s for s in steps if s["name"] in failed_names] or steps
            for s in steps:
                emit(s)
            return steps

        def on_progress(payload):
            if isinstance(payload, list):
                self._setup_steps = [self._normalize_step_row(s, i + 1) for i, s in enumerate(payload) if isinstance(s, dict)]
                self.setup_steps_table.set_rows(self._setup_steps, force=True)
            elif isinstance(payload, dict):
                row_item = self._normalize_step_row(payload, len(self._setup_steps) + 1)
                replaced = False
                for i, existing in enumerate(self._setup_steps):
                    if existing.get("step") == row_item["step"] or existing.get("name") == row_item["name"]:
                        self._setup_steps[i] = row_item
                        replaced = True
                        break
                if not replaced:
                    self._setup_steps.append(row_item)
                self.setup_steps_table.set_rows(list(self._setup_steps), force=True)

        def done(result):
            self._setup_running = False
            self._set_setup_buttons_enabled(True)
            if isinstance(result, dict):
                if isinstance(result.get("steps"), list):
                    on_progress(result["steps"])
                self._setup_report_path = str(result.get("report_path") or result.get("report") or self._setup_report_path)
            elif isinstance(result, list):
                on_progress(result)
            failed_count = sum(1 for s in self._setup_steps if str(s.get("status", "")).lower() == "failed")
            warn_count = sum(1 for s in self._setup_steps if str(s.get("status", "")).lower() == "warning")
            if failed_count > 0:
                self.setup_status_label.setText(f"{tr('failed')} ({failed_count} failed)")
            elif warn_count > 0:
                self.setup_status_label.setText(f"{tr('done')} ({warn_count} warning)")
            else:
                self.setup_status_label.setText(tr("done"))

        def fail(error):
            self._setup_running = False
            self._set_setup_buttons_enabled(True)
            self.setup_status_label.setText(f"{tr('error')}: {error}")

        self._run_bg(work, done, fail, on_progress)

    def run_verify_all(self) -> None:
        self.run_setup_all(verify_only=True)

    def run_retry_failed(self) -> None:
        self.run_setup_all(retry_only=True)

    def open_setup_report(self) -> None:
        path_str = self._setup_report_path
        if not path_str:
            ctrl = _import_docker_ctrl()
            fn = (getattr(ctrl, "latest_setup_report", None) or getattr(ctrl, "get_setup_report_path", None)) if ctrl else None
            if callable(fn):
                try:
                    path_str = str(fn() or "")
                except Exception:
                    path_str = ""
        if path_str and Path(path_str).exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(path_str).resolve())))
            self.setup_status_label.setText(path_str)
        else:
            self.setup_status_label.setText(tr("empty"))

    # --- Test Runner actions --------------------------------------------------------------------

    def run_tests(self) -> None:
        if self._tests_running:
            return
        group = str(self.test_group.currentData() or "all")
        self._tests_running = True
        self.test_run_btn.setEnabled(False)
        self.test_stop_btn.setEnabled(True)
        self.test_summary_label.setText(tr("tests_running"))
        self.test_log_viewer.clear_logs()

        def work(emit):
            ctrl = _import_docker_ctrl()
            fn = getattr(ctrl, "run_test_suite", None) if ctrl else None
            if callable(fn):
                return fn(group=group, on_line=emit)
            targets = [t for t in _TEST_GROUP_TARGETS.get(group, ["tests"]) if (_PROJECT_ROOT / t).exists()]
            if not targets:
                targets = ["tests"]
            cmd = [sys.executable, "-m", "pytest", "-q", *targets]
            proc = _popen_hidden(
                cmd,
                cwd=str(_PROJECT_ROOT),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
            )
            self._test_proc = proc
            lines: list[str] = []
            try:
                assert proc.stdout is not None
                for line in proc.stdout:
                    clean = line.rstrip("\r\n")
                    lines.append(clean)
                    emit(clean)
                rc = proc.wait()
            finally:
                self._test_proc = None
            return {"ok": rc == 0, "returncode": rc, "output": "\n".join(lines)}

        def on_progress(chunk):
            if isinstance(chunk, str) and chunk:
                self.test_log_viewer.append_log_text(chunk)

        def done(result):
            self._tests_running = False
            self.test_run_btn.setEnabled(True)
            self.test_stop_btn.setEnabled(False)
            ok = True
            summary = ""
            if isinstance(result, dict):
                if result.get("output") and not self.test_log_viewer._raw_text:
                    self.test_log_viewer.set_log_text(str(result["output"]))
                if "ok" in result:
                    ok = bool(result["ok"])
                elif "returncode" in result:
                    ok = result.get("returncode", 0) == 0
                summary = str(result.get("summary") or "")
                if not summary and any(k in result for k in ("passed", "failed", "skipped")):
                    passed = int(result.get("passed", 0) or 0)
                    failed = int(result.get("failed", 0) or 0)
                    skipped = int(result.get("skipped", 0) or 0)
                    elapsed = result.get("elapsed_s")
                    counts = f"{passed} passed, {failed} failed, {skipped} skipped"
                    if isinstance(elapsed, (int, float)):
                        counts += f" ({elapsed:.1f}s)"
                    summary = f"{tr('passed') if ok else tr('failed')} · {counts}"
            if not summary:
                rc = result.get("returncode", 0 if ok else 1) if isinstance(result, dict) else 0
                summary = f"{tr('passed')} (exit {rc})" if ok else f"{tr('failed')} (exit {rc})"
            color = STATE_COLORS["completed"] if ok else STATE_COLORS["failed"]
            self.test_summary_label.setText(summary)
            self.test_summary_label.setStyleSheet(f"color: {color}; font-weight: 600; background: transparent;")

        def fail(error):
            self._tests_running = False
            self.test_run_btn.setEnabled(True)
            self.test_stop_btn.setEnabled(False)
            self.test_summary_label.setText(f"{tr('error')}: {error}")

        self._run_bg(work, done, fail, on_progress)

    def stop_tests(self) -> None:
        proc = self._test_proc
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
            except Exception:
                pass

    # --- Centralized Live Logs ------------------------------------------------------------------

    def _copy_live_logs(self) -> None:
        QApplication.clipboard().setText(self.live_log_viewer.toPlainText())
        self.app.notify(tr("copied"))

    def _clear_live_logs(self) -> None:
        self._live_log_seen.clear()
        self._live_log_seen_order.clear()
        self.live_log_viewer.clear_logs()

    def _append_unique_log_lines(self, lines: list[str]) -> None:
        new_lines = []
        for line in lines:
            if line and line not in self._live_log_seen:
                if len(self._live_log_seen_order) >= self._live_log_seen_max:
                    oldest = self._live_log_seen_order.popleft()
                    self._live_log_seen.discard(oldest)
                self._live_log_seen.add(line)
                self._live_log_seen_order.append(line)
                new_lines.append(line)
        if new_lines:
            self.live_log_viewer.append_log_text("\n".join(new_lines))

    def refresh_live_logs(self) -> None:
        if self._logs_refreshing:
            return
        self._logs_refreshing = True

        # Pull latest API job logs incrementally
        def got_jobs(rows):
            if rows:
                latest_id = rows[0].get("id")
                if latest_id:
                    self.app.api.get(
                        f"/jobs/{latest_id}/logs",
                        lambda entries: self._append_unique_log_lines(
                            [f"{when(x.get('ts'))} [{latest_id}] {x.get('level', 'info')}: {x.get('message', '')}"
                             for x in (entries or [])]
                        ),
                        lambda _e: None,
                        self,
                    )

        self.app.api.get("/jobs", got_jobs, lambda _e: None, self, limit=1)

        # Also pull Docker container logs if docker_ctrl is available
        ctrl = _import_docker_ctrl()
        compose_fn = getattr(ctrl, "compose_action", None) if ctrl else None
        if callable(compose_fn):
            profile = self._docker_profile

            def work(_emit):
                return compose_fn("logs", profile=profile)

            def done(result):
                self._logs_refreshing = False
                if isinstance(result, dict):
                    output = str(result.get("output") or "")
                    if output.strip():
                        self._append_unique_log_lines(output.splitlines())
                elif isinstance(result, str) and result.strip():
                    self._append_unique_log_lines(result.splitlines())
                elif isinstance(result, list):
                    self._append_unique_log_lines([str(x) for x in result])

            def fail(_err):
                self._logs_refreshing = False

            self._run_bg(work, done, fail)
        else:
            self._logs_refreshing = False

    # --- Existing live API telemetry ------------------------------------------------------------

    def apply_health(self, data: dict) -> None:
        self.health.setText(tr("api_ok"))
        alive = bool(data.get("worker_alive"))
        self.worker.setText(tr("worker_up" if alive else "worker_down"))
        self.app.set_header_status(
            tr("worker_up") if alive else tr("api_ok"),
            "ok" if alive else "warning",
        )
        self.app.set_offline_status(bool(data.get("offline")))

    def apply_usage(self, data: dict) -> None:
        self.problem.clear()
        cpu = data.get("cpu_percent")
        if isinstance(cpu, (int, float)):
            cores = self._hw_info.get("cpu_cores") or self._hw_info.get("cpu_count")
            detail = f"{cores} cores" if cores else ""
            self.cpu_card.set_metric(f"{cpu:.0f}%", detail, sample=cpu)
        else:
            self.cpu_card.set_metric(None)

        ram_gb = data.get("ram_used_gb")
        ram_pct = data.get("ram_percent")
        ram_total = self._hw_info.get("ram_total_gb")
        if ram_gb is not None:
            detail = f"{ram_pct:.0f}%" if isinstance(ram_pct, (int, float)) else ""
            if ram_total is not None:
                detail = f"{detail} / {ram_total} GB".strip(" /")
            self.ram_card.set_metric(f"{ram_gb} GB", detail, sample=ram_pct if isinstance(ram_pct, (int, float)) else None)
        else:
            self.ram_card.set_metric(None)

        gpus = data.get("gpus") or []
        if gpus:
            g = gpus[0]
            util = g.get("utilization")
            vram_u, vram_t = g.get("vram_used_mb"), g.get("vram_total_mb")
            detail = f"{g.get('name', '')} · {vram_u}/{vram_t} MB".strip(" ·")
            self.gpu_card.set_metric(f"{util}%" if util is not None else tr("unavailable"), detail,
                                     sample=util if isinstance(util, (int, float)) else None)
        else:
            self.gpu_card.set_metric(None, tr("no_gpu"))

        disk_free = data.get("disk_free_gb")
        if disk_free is None:
            disk_free = self._hw_info.get("disk_free_gb")
        disk_used = data.get("disk_used_percent")
        storage_summary = _format_storage_summary(data.get("storage"))
        fallback_detail = f"{disk_used:.0f}% used" if isinstance(disk_used, (int, float)) else ""
        disk_detail = storage_summary or fallback_detail
        if disk_free is not None:
            self.disk_card.set_metric(f"{disk_free:.1f} GB", disk_detail,
                                      sample=disk_used if isinstance(disk_used, (int, float)) else None)
        elif isinstance(disk_used, (int, float)):
            self.disk_card.set_metric(f"{100.0 - disk_used:.0f}%", disk_detail, sample=disk_used)
        else:
            self.disk_card.set_metric(None)

    def refresh(self) -> None:
        api = self.app.api
        need_hardware = not self._hw_info
        self._refresh_pending += 5 if need_hardware else 4

        def _wrap(fn):
            def inner(arg):
                self._refresh_pending = max(0, self._refresh_pending - 1)
                fn(arg)
            return inner

        def down(error):
            self.health.setText(f"{tr('api_down')}: {error}")
            self.worker.clear()
            self.app.set_header_status(tr("api_down"), "error")

        def failed(error):  # /health needs no token, so other requests can fail while it succeeds
            self.problem.setText(f"{tr('error')}: {error}")

        def got_hardware(data):
            self._hw_info = data or {}
            self.hardware.set_value(data)

        api.get("/health", _wrap(self.apply_health), _wrap(down), self)
        if need_hardware:
            api.get("/hardware", _wrap(got_hardware), _wrap(failed), self)
        api.get("/usage", _wrap(self.apply_usage), _wrap(failed), self)
        api.get("/jobs", _wrap(lambda rows: self.recent_jobs.set_rows(rows[:6])), _wrap(self.recent_jobs.error),
                self, limit=6)
        api.get("/models", _wrap(lambda rows: self.installed_models.set_rows([m for m in rows if m.get("installed")])),
                _wrap(self.installed_models.error), self)

        current_tab = self.tabs.currentIndex()
        if current_tab == 1:
            self.refresh_docker(force=False)
        elif current_tab == 4:
            self.refresh_live_logs()


class ModelDetailsDialog(QDialog):
    """Detailed view of model metadata, roles, format, parameters, license, and revision info."""

    def __init__(self, model: dict, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("model_details_dialog")
        self.setAttribute(Qt.WA_DeleteOnClose)
        self.setWindowTitle(f"{tr('model_details')} · {model.get('id', '')}")
        self.resize(620, 500)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(10)

        title = QLabel(str(model.get("id", "")))
        title.setProperty("title", True)
        layout.addWidget(title)

        tech_box = QGroupBox(tr("technical_metadata"))
        tech_form = QFormLayout(tech_box)
        for label_key, value in (
            ("component", show(model.get("component"))),
            ("roles", show(model.get("roles"))),
            ("format", show(model.get("format"))),
            ("parameters", parameters(model.get("parameters"))),
            ("installed", show(model.get("installed"))),
            ("size", megabytes(model.get("size_bytes"))),
            ("revision", show(model.get("revision_installed"))),
            ("approval", tr(model["approval"]) if model.get("approval") else ""),
        ):
            val_label = QLabel(value or "—")
            val_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
            tech_form.addRow(tr(label_key), val_label)
        layout.addWidget(tech_box)

        lic_box = QGroupBox(tr("license_notes"))
        lic_form = QFormLayout(lic_box)
        lic_form.addRow(tr("license"), QLabel(show(model.get("license")) or "—"))
        lic_form.addRow(tr("commercial_use"), QLabel(commercial(model.get("commercial_use")) or "—"))
        if model.get("notes"):
            notes = QLabel(breakable(str(model["notes"])))
            notes.setWordWrap(True)
            lic_form.addRow(tr("message"), notes)
        layout.addWidget(lic_box)

        tree = ResultView("model_details_tree")
        tree.set_value(model)
        layout.addWidget(tree, 1)
        layout.addLayout(row(None, button("close", self.close, "model_details_close")))


class ModelsPage(Page):
    def __init__(self, app):
        super().__init__(app, "models")
        self.search_input = QLineEdit()
        self.search_input.setObjectName("models_search")
        self.search_input.setPlaceholderText(tr("filter_models"))
        self.component_filter = ChoiceBox()
        self.component_filter.setObjectName("models_component_filter")
        self.component_filter.addItem(tr("all_components"), "")
        self.search_input.textChanged.connect(self._apply_filters)
        self.component_filter.currentIndexChanged.connect(self._apply_filters)

        self.table = DataTable([("id", "id"), ("component", "component"), ("roles", "roles"),
                                ("format", "format"), ("parameters", "parameters", parameters),
                                ("installed", "installed"), ("size_bytes", "size", megabytes),
                                ("revision_installed", "revision"), ("approval", "approval", tr),
                                ("commercial_use", "commercial_use", commercial), ("license", "license")],
                               name="models_table")
        self.table.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.buttons = {
            "download": button("download", self.download, "models_download", primary=True),
            "verify": button("verify", self.verify, "models_verify"),
            "rollback": button("rollback", self.rollback, "models_rollback"),
            "export_package": button("export_package", self.export_package, "models_export_package"),
            "delete": button("delete", self.delete, "models_delete", danger=True),
        }
        self.details_btn = button("view_details", self.view_details, "models_details")
        self.message = QLabel()
        self.message.setObjectName("models_message")
        self.message.setWordWrap(True)
        self.jobs = JobTable(app, ("model_download", "export_package"), name="models_jobs")

        self.body.addLayout(row(self.search_input, self.component_filter))
        self.body.addWidget(self.table, 2)
        self.body.addLayout(row(*self.buttons.values(), self.details_btn, None))
        self.body.addWidget(self.message)
        self.body.addWidget(self.jobs, 1)
        self.table.selected.connect(self._enable)
        self._enable(None)

    def _apply_filters(self, *_) -> None:
        comp = self.component_filter.currentData() or ""
        text = self.search_input.text()
        predicate = (lambda m, c=comp: (m.get("component") or "") == c) if comp else None
        self.table.set_filter(text, predicate=predicate)

    def _enable(self, model) -> None:
        for name, widget in self.buttons.items():
            widget.setEnabled(bool(model) and (not model["installed"]) == (name == "download"))
        self.details_btn.setEnabled(bool(model))

    def _sync_components(self, models: list[dict]) -> None:
        comps = sorted({str(m.get("component")) for m in models if m.get("component")})
        existing = [self.component_filter.itemData(i) for i in range(1, self.component_filter.count())]
        if existing != comps:
            current = self.component_filter.currentData()
            self.component_filter.blockSignals(True)
            self.component_filter.clear()
            self.component_filter.addItem(tr("all_components"), "")
            for comp in comps:
                self.component_filter.addItem(comp, comp)
            idx = self.component_filter.findData(current)
            self.component_filter.setCurrentIndex(max(idx, 0))
            self.component_filter.blockSignals(False)
            self._apply_filters()

    def refresh(self) -> None:
        super().refresh()
        self.table.loading()

        def got_models(rows):
            self._sync_components(rows)
            self.table.set_rows(rows)

        self.app.api.get("/models", got_models, self.table.error, self)

    def view_details(self) -> None:
        model = self.table.current()
        if not model:
            return self.message.setText(tr("select_row"))
        dialog = ModelDetailsDialog(model, self)
        dialog.open()

    def _job(self, kind: str) -> None:
        def queued(job):
            self.message.setText(f"{tr('queued_job')}: {job['id']}")
            self.jobs.follow_id = job["id"]
            self.jobs.kind.setCurrentIndex(self.jobs.kind.findData(kind))
            self.jobs.refresh()

        self.app.api.send("POST", "/jobs", {"type": kind, "params": {"model_id": self.table.current()["id"]}},
                          queued, self.message.setText, self)

    def download(self) -> None:
        self._job("model_download")

    def export_package(self) -> None:
        self._job("export_package")

    def _call(self, method: str, path: str, done) -> None:
        self.message.setText(tr("loading"))
        self.app.api.send(method, path, None, lambda data: (done(data), self.refresh()), self.message.setText, self)

    def verify(self) -> None:
        def done(data):
            self.message.setText(tr("verify_ok", files=data["files"]) if data["ok"]
                                 else tr("verify_bad", files=", ".join(data["bad"])))

        self._call("POST", f"/models/{self.table.current()['id']}/verify", done)

    def rollback(self) -> None:
        self._call("POST", f"/models/{self.table.current()['id']}/rollback",
                   lambda data: self.message.setText(f"{tr('revision')}: {data['revision']}"))

    def delete(self) -> None:
        model = self.table.current()["id"]
        box = QMessageBox(QMessageBox.Warning, tr("delete"), tr("confirm_delete", name=model),
                          QMessageBox.Yes | QMessageBox.Cancel, self)
        box.setObjectName("confirm_delete")
        box.setDefaultButton(QMessageBox.Cancel)

        def finished(_):
            if box.clickedButton() is box.button(QMessageBox.Yes):
                self._call("DELETE", f"/models/{model}", lambda _: self.message.setText(tr("done")))
            box.deleteLater()

        box.finished.connect(finished)
        box.open()


class DatasetsPage(Page):
    def __init__(self, app):
        super().__init__(app, "datasets")
        self.tabs = QTabWidget()
        self.tabs.setObjectName("dataset_tabs")
        self.jobs = JobTable(app, ("dataset_import", "dataset_clean", "dataset_validate", "dataset_download"),
                             name="dataset_jobs")
        self.tabs.addTab(self._overview(), tr("datasets"))
        self.tabs.addTab(self._import(), tr("import"))
        self.tabs.addTab(self._review(), tr("review"))
        self.tabs.addTab(self.jobs, tr("jobs"))
        self.body.addWidget(self.tabs, 1)

    def _overview(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        self.table = DataTable([("name", "name"), ("kind", "kind"), ("records", "records"),
                                ("created_at", "created_at", when)], key="name", name="datasets_table")
        self.table.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.selected.connect(self._dataset_changed)
        actions = [button(k, lambda k=k: self._job(k), f"datasets_{k}") for k in ("clean", "validate")]
        actions += [button("statistics", self.statistics, "datasets_statistics"),
                    button("create_version", self.create_version, "datasets_create_version", primary=True)]
        self.reviewed_only = QCheckBox(tr("reviewed_only"))
        actions.extend([self.reviewed_only, button("review_rights", self.review_rights, "dataset_rights")])
        self.version = ChoiceBox()
        self.version.setObjectName("datasets_version")
        self.format = ChoiceBox()
        self.format.addItems(["zip", "jsonl", "csv", "tsv"])
        self.message = QLabel()
        self.message.setObjectName("datasets_message")
        self.message.setWordWrap(True)
        self.stats = ResultView("datasets_stats")
        layout.addWidget(self.table)
        layout.addLayout(row(*actions, None))
        layout.addLayout(row(QLabel(tr("version")), self.version, QLabel(tr("format")), self.format,
                             button("export", self.export, "datasets_export", primary=True), None))
        layout.addWidget(self.message)
        layout.addWidget(self.stats, 1)
        return page

    def _import(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        self.import_form = Form(self.app, [
            Field("dataset", "dataset", required=True),
            Field("path", "file", "file", required=True),
            Field("kind", "kind", "choice", default="translation", options=("translation", "voice", "asr"), required=True),
            Field("km_path", "km_file", "file"),
            Field("license", "license"),
            Field("source", "source"),
            Field("consent", "consent", advanced=True),
            Field("speaker", "speaker_name", advanced=True)], self._submit_import, "import", "dataset_import")
        self.source_form = Form(self.app, [
            Field("source_id", "source_id", "choice", source="sources", required=True),
            Field("limit", "sample_limit", "int", advanced=True),
            Field("language", "language", advanced=True)],
            lambda v: submit_job(self.app, self.source_form, self.jobs, "dataset_download", v),
            "download", "dataset_source")
        layout.addWidget(self.import_form)
        layout.addWidget(heading("download_source"))
        layout.addWidget(self.source_form)
        layout.addStretch()
        return page

    def _submit_import(self, values: dict) -> None:
        submit_job(self.app, self.import_form, self.jobs, "dataset_import", values)

    def _review(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        self.offset = 0
        self._records_request = 0
        self.review_dataset = QLabel()
        self.query = QLineEdit()
        self.query.setObjectName("review_search")
        self.query.setPlaceholderText(tr("search"))
        self.status = ChoiceBox()
        self.status.setObjectName("review_status")
        for value in ("", "new", "approved", "corrected", "rejected"):
            self.status.addItem(tr(value) if value else tr("all"), value)
        self.reviewer = QLineEdit(self.app.reviewer)
        self.reviewer.setObjectName("review_reviewer")
        self.reviewer.setPlaceholderText(tr("reviewer"))
        self.reviewer.textChanged.connect(self.app.set_reviewer)
        self.records = DataTable([("id", "id"), ("zh", "zh"), ("km", "km"), ("speaker", "speaker_name"),
                                  ("status", "status", tr), ("score", "score"), ("issues", "issues"),
                                  ("source", "source")], editable=("zh", "km", "speaker"), name="records_table")
        self.records.edited.connect(lambda record, key, text: self._review_record(record, {key: text}))
        self.page_label = QLabel()
        self.page_label.setProperty("muted", True)
        pause = debounce(self, self.load_records)
        # Typing already makes any request in flight stale, before the debounced reload starts.
        self.query.textChanged.connect(lambda _: (setattr(self, "offset", 0), setattr(
            self, "_records_request", self._records_request + 1), pause.start()))
        self.status.currentIndexChanged.connect(lambda _: (setattr(self, "offset", 0), self.load_records()))
        self.records.set_rows([])  # filled when a dataset is selected
        layout.addLayout(row(self.review_dataset, self.query, self.status, self.reviewer))
        layout.addWidget(self.records, 1)
        layout.addLayout(row(button("approve", lambda: self._mark("approved"), "review_approve", primary=True),
                             button("reject", lambda: self._mark("rejected"), "review_reject", danger=True), None,
                             button("previous", lambda: self._move(-50), "review_previous"), self.page_label,
                             button("next", lambda: self._move(50), "review_next")))
        return page

    def _name(self) -> str | None:
        current = self.table.current()
        return current["name"] if current else None

    def _dataset_changed(self, record) -> None:
        self.offset = 0
        self.review_dataset.setText(record["name"] if record else "")
        self.records.set_rows([], force=True)
        self.stats.set_value(None)
        self.load_versions()
        self.load_records()

    def refresh(self) -> None:
        super().refresh()
        self.table.loading()
        self.app.api.get("/datasets", self.table.set_rows, self.table.error, self)

    def load_versions(self) -> None:
        name = self._name()
        self.version.clear()
        if name:
            self.app.api.get(f"/datasets/{name}/versions",
                             lambda items: self._versions(name, items), self.message.setText, self)

    def _versions(self, name: str, items: list) -> None:
        if name == self._name():
            self.version.clear()
            self.version.addItems([v["version"] for v in reversed(items)])

    def load_records(self) -> None:
        self._records_request += 1
        request = self._records_request
        name = self._name()
        if not name:
            self.page_label.clear()
            return

        def done(data):
            if request != self._records_request:
                return
            self.records.set_rows(data["items"])
            last = self.offset + len(data["items"])
            self.page_label.setText(f"{min(self.offset + 1, last)}–{last} / {data['total']}")

        def failed(error):
            if request == self._records_request:
                self.records.error(error)

        self.app.api.get(f"/datasets/{name}/records", done, failed, self, q=self.query.text(),
                         status=self.status.currentData(), limit=50, offset=self.offset)

    def _move(self, step: int) -> None:
        if step < 0 or len(self.records.rows) == 50:
            self.offset = max(0, self.offset + step)
            self.load_records()

    def _review_record(self, record: dict, changes: dict) -> None:
        def done(updated):
            rows = [updated if r["id"] == updated["id"] else r for r in self.records.rows]
            self.records.set_rows(rows, force=True)

        def failed(error):
            self.app.notify_error(error)
            self.records.set_rows(self.records.rows, force=True)  # show the stored value again

        self.app.api.send("PATCH", f"/datasets/records/{record['id']}",
                          {"reviewer": self.reviewer.text(), **changes}, done, failed, self)

    def _mark(self, status: str) -> None:
        if not self.records.selection():
            return self.app.notify(tr("select_row"))
        for record in self.records.selection():
            self._review_record(record, {"status": status})

    def _job(self, kind: str) -> None:
        if not self._name():
            return self.message.setText(tr("select_row"))

        def queued(job):
            self.message.setText(f"{tr('queued_job')}: {job['id']}")
            self.jobs.follow_id = job["id"]
            self.jobs.kind.setCurrentIndex(self.jobs.kind.findData(f"dataset_{kind}"))
            self.jobs.refresh()

        self.app.api.send("POST", "/jobs", {"type": f"dataset_{kind}", "params": {"dataset": self._name()}},
                          queued, self.message.setText, self)

    def statistics(self) -> None:
        if not self._name():
            return self.message.setText(tr("select_row"))
        self.app.api.get(f"/datasets/{self._name()}/stats", self.stats.set_value, self.message.setText, self)

    def create_version(self) -> None:
        if not self._name():
            return self.message.setText(tr("select_row"))

        def done(manifest):
            self.message.setText(f"{tr('done')}: {manifest['version']}")
            self.stats.set_value(manifest)
            self.load_versions()

        body = {"require_review": self.reviewed_only.isChecked()}
        if self.table.current().get("evaluation_only"):
            body["ratios"] = [0, 0, 1]
        self.app.api.send("POST", f"/datasets/{self._name()}/versions", body, done, self.message.setText, self)

    def review_rights(self):
        from PySide6.QtWidgets import QDialogButtonBox
        current = self.table.current()
        if not current or not current.get("current_version"):
            return self.message.setText(tr("create_version"))
        name, version = current["name"], current["current_version"]
        dialog = QDialog(self)
        dialog.setWindowTitle(f"{tr('review_rights')} · {name}/{version}")
        form = QFormLayout(dialog)
        reviewer, evidence = QLineEdit(self.app.reviewer), QLineEdit()
        form.addRow(tr("reviewer"), reviewer)
        form.addRow(tr("rights_evidence"), evidence)
        form.addRow(QLabel(", ".join(current["licenses"])))
        approval = QCheckBox(tr("commercial_training"))
        voice = current["kind"] == "voice"
        scope = QCheckBox(tr("khmer_voice_consent" if voice else "dialogue_zh_km"))
        form.addRow(approval)
        form.addRow(scope)
        controls = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        controls.accepted.connect(dialog.accept)
        controls.rejected.connect(dialog.reject)
        form.addRow(controls)
        if dialog.exec():
            body = {"reviewer": reviewer.text(), "evidence": evidence.text(),
                    "commercial_training": approval.isChecked(),
                    "khmer_voice_consent" if voice else "dialogue_zh_km": scope.isChecked()}
            self.app.api.send("POST", f"/datasets/{name}/versions/{version}/rights", body,
                              self.stats.set_value, self.message.setText, self)

    def export(self) -> None:
        name, version = self._name(), self.version.currentText()
        if not name or not version:
            return self.message.setText(tr("select_row"))
        self.app.api.send("POST", f"/datasets/{name}/versions/{version}/export", None,
                          lambda data: (self.message.setText(data["path"]), save_file(self.app, data["path"], False)),
                          self.message.setText, self, format=self.format.currentText())


def _metric_text(entry: dict, best: bool = False) -> str:
    chrf_key, cer_key = ("best_chrf", "best_cer") if best else ("chrf", "cer")
    if entry.get(chrf_key) is not None:
        return f"chrF {entry[chrf_key]:.1f}"
    if entry.get(cer_key) is not None:
        return f"CER {entry[cer_key] * 100:.1f}%"
    return ""


class JobMonitorDialog(QDialog):
    """Modeless live monitor window for a training job: status, progress, loss curve, and logs."""

    def __init__(self, app, parent: QWidget | None = None):
        super().__init__(parent)
        self.app = app
        self.job_id: str | None = None
        self.run_name: str | None = None
        self.setObjectName("job_monitor_dialog")
        self.setModal(False)
        self.setWindowTitle(tr("job_monitor"))
        self.resize(800, 580)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(10)

        header = QFrame()
        header.setObjectName("accentCard")
        hdr_layout = QVBoxLayout(header)
        hdr_layout.setContentsMargins(12, 10, 12, 10)
        hdr_layout.setSpacing(6)

        self.status_label = QLabel(tr("no_job_selected"))
        self.status_label.setObjectName("monitor_status")
        self.message_label = QLabel("")
        self.message_label.setObjectName("monitor_message")
        self.message_label.setProperty("muted", True)
        self.message_label.setWordWrap(True)
        self.progress_bar = QProgressBar()
        self.progress_bar.setObjectName("monitor_progress")
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)

        hdr_layout.addWidget(self.status_label)
        hdr_layout.addWidget(self.message_label)
        hdr_layout.addWidget(self.progress_bar)
        layout.addWidget(header)

        layout.addWidget(heading("loss_curve"))
        self.loss_chart = LossChartWidget("monitor_loss_chart")
        layout.addWidget(self.loss_chart)

        self.warn_only = QCheckBox(tr("warnings_errors_only"))
        self.warn_only.setObjectName("monitor_warn_only")
        self.log_viewer = LogViewer("monitor_log_viewer")
        self.warn_only.toggled.connect(self.log_viewer.set_warnings_errors_only)
        layout.addLayout(row(heading("logs"), None, self.warn_only))
        layout.addWidget(self.log_viewer, 1)
        layout.addLayout(row(None, button("close", self.close, "monitor_close")))

        self._timer = QTimer(self)
        self._timer.setInterval(2000)
        self._timer.timeout.connect(self.refresh)

    def set_job(self, job: dict | None, run_name: str | None = None) -> None:
        if not job:
            self.job_id = None
            self.run_name = run_name
            self.status_label.setText(tr("no_job_selected"))
            self.message_label.clear()
            self.progress_bar.setValue(0)
            return
        self.job_id = job.get("id")
        self.run_name = run_name or (job.get("params") or {}).get("name")
        status = str(job.get("status") or "")
        color = state_color(status) or COLORS["text"]
        self.status_label.setText(f"{self.job_id} · {tr(status) if status else ''}")
        self.status_label.setStyleSheet(f"color: {color}; font-size: 14px; font-weight: 600; background: transparent;")
        stage = job.get("stage") or ""
        msg = job.get("message") or job.get("error") or ""
        self.message_label.setText(" · ".join(part for part in (stage, msg) if part))
        self.progress_bar.setValue(int(round(100 * (job.get("progress") or 0))))

    def set_history(self, history: list[dict]) -> None:
        self.loss_chart.set_history(history)

    def set_logs(self, lines: list[dict]) -> None:
        content = "\n".join(f"{when(x.get('ts'))} {x.get('level', 'info')}: {x.get('message', '')}" for x in lines)
        self.log_viewer.set_log_text(content)

    def refresh(self) -> None:
        if not self.isVisible():
            return
        if self.job_id:
            self.app.api.get(f"/jobs/{self.job_id}", self.set_job, lambda _: None, self)
            self.app.api.get(f"/jobs/{self.job_id}/logs", self.set_logs, lambda _: None, self)
        if self.run_name:
            self.app.api.get(f"/training/runs/{self.run_name}",
                             lambda data: self.set_history(data.get("history", [])), lambda _: None, self)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self.refresh()
        self._timer.start()

    def closeEvent(self, event) -> None:
        self._timer.stop()
        super().closeEvent(event)


class TrainingPage(Page):
    """The form is generated from the server's TrainConfig JSON schema."""
    BASIC = ("name", "task", "method", "base_model", "dataset", "register_as", "epochs", "batch_size", "teacher_model")
    SOURCES = {"base_model": "models:", "teacher_model": "models:translate", "student_model": "models:translate",
               "dataset": "versions"}

    def __init__(self, app):
        super().__init__(app, "training")
        self.monitor_dialog: JobMonitorDialog | None = None
        self.tabs = QTabWidget()
        self.tabs.setObjectName("training_tabs")
        setup = QWidget()
        self.setup = QVBoxLayout(setup)
        self.form = None
        self.note = QLabel(tr("loading"))
        self.note.setProperty("muted", True)
        self.note.setWordWrap(True)
        self.jobs = JobTable(app, ("train", "distill"), name="training_jobs")
        self.monitor_btn = button("monitor_window", self.open_monitor, "training_monitor", primary=True)
        self.setup.addLayout(row(heading("new_run"), None, self.monitor_btn))
        self.setup.addWidget(self.note)
        self.setup.addStretch()
        metrics = QWidget()
        layout = QVBoxLayout(metrics)
        self.runs = DataTable([("run", "run"), ("status", "status"), ("method", "method"), ("steps", "step"),
                               ("best_metric", "metric"), ("final_loss", "loss")], key="run", name="runs_table")
        self.runs.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.loss_chart = LossChartWidget("loss_chart")
        self.history = DataTable([("type", "type"), ("step", "step"), ("epoch", "epoch"), ("loss", "loss"),
                                  ("metric_text", "metric")], key="step", name="history_table")
        self.run_detail = ResultView("run_detail")
        layout.addWidget(self.runs)
        layout.addWidget(heading("loss_curve"))
        layout.addWidget(self.loss_chart)
        layout.addWidget(self.history, 1)
        layout.addWidget(self.run_detail, 1)
        self.runs.selected.connect(lambda _: self.load_run())
        self.jobs.selected.connect(self._sync_monitor)
        self.tabs.addTab(setup, tr("training"))
        self.tabs.addTab(metrics, tr("metrics"))
        self.body.addWidget(self.tabs)
        self.body.addWidget(self.jobs)

    def open_monitor(self) -> JobMonitorDialog:
        if self.monitor_dialog is None:
            self.monitor_dialog = JobMonitorDialog(self.app, self)
        job = self.jobs.table.current()
        run = self.runs.current()
        self.monitor_dialog.set_job(job, run_name=run["run"] if run else None)
        self.monitor_dialog.show()
        self.monitor_dialog.raise_()
        return self.monitor_dialog

    def _sync_monitor(self, job) -> None:
        if self.monitor_dialog and self.monitor_dialog.isVisible():
            run = self.runs.current()
            self.monitor_dialog.set_job(job, run_name=run["run"] if run else None)
            self.monitor_dialog.refresh()

    def activate(self) -> None:
        if not self.form:
            self.app.api.get("/training/options", self.build_form, self.note.setText, self)
        super().activate()

    def build_form(self, options: dict) -> None:
        if self.form:
            return
        schema, fields = options["schema"], []
        required = set(schema.get("required", ()))
        for key, spec in schema["properties"].items():
            types = [a for a in spec.get("anyOf", [spec]) if a.get("type") != "null"]
            first, kind, choices, numeric = types[0], "text", (), False
            if "enum" in first:
                kind, choices = "choice", tuple(first["enum"])
            elif len(types) > 1:
                numeric = any(t.get("type") == "integer" for t in types)
            else:
                kind = {"integer": "int", "number": "float", "boolean": "bool"}.get(first.get("type"), "text")
            source = self.SOURCES.get(key, "")
            default = spec.get("default")
            if source:
                kind, default = "choice", None
            elif kind not in ("choice", "bool"):
                default = None  # leave the server's default unless the user types something
            fields.append(Field(key, "workflow_task" if key == "task" else key, kind, default=default,
                                options=choices, source=source,
                                required=key in required or key == "method", advanced=key not in self.BASIC,
                                numeric_text=numeric))
        fields.sort(key=lambda f: self.BASIC.index(f.key) if f.key in self.BASIC else len(self.BASIC))
        self.form = Form(self.app, fields, self.submit, name="train")
        self.setup.insertWidget(2, self.form)
        self.form.show()  # added after the page was shown, so Qt will not do it for us reliably
        batch = options["batch_size"].get("lora", {})
        self.note.setText(f"{tr('batch_size')} (LoRA): {batch.get('batch_size')} · {batch.get('basis')}")
        self.form.reload()

    def submit(self, values: dict) -> None:
        submit_job(self.app, self.form, self.jobs, "train", values, "/training/jobs", values)

    def refresh(self) -> None:
        super().refresh()
        self.runs.loading()

        def got_runs(runs):
            rows = []
            for r in runs:
                row_data = {**(r["report"] or {}), "run": r["run"]}
                row_data["best_metric"] = _metric_text(row_data, best=True)
                rows.append(row_data)
            self.runs.set_rows(rows)

        self.app.api.get("/training/runs", got_runs, self.runs.error, self)
        self.load_run()

    def load_run(self) -> None:
        run = self.runs.current()
        if not run:
            self.history.set_rows([])
            self.loss_chart.set_history([])
            return

        def done(data):
            history = data["history"]
            self.loss_chart.set_history(history)
            if self.monitor_dialog and self.monitor_dialog.isVisible():
                self.monitor_dialog.set_history(history)
            self.history.set_rows([{**h, "metric_text": _metric_text(h, best=False)} for h in reversed(history)])
            if not history:
                self.history.state.setText(tr("no_metrics"))
            self.app.api.get("/files", lambda files: self.run_detail.set_value(
                {"config": data["config"], "report": data["report"],
                 "checkpoints": [f["path"] for f in files]}),
                self.app.notify_error, self, folder=f"checkpoints/{run['run']}")

        self.app.api.get(f"/training/runs/{run['run']}", done, self.history.error, self)


class OptimizationPage(JobPage):
    def __init__(self, app):
        super().__init__(app, "optimization", "optimize", [
            Field("model", "model", "choice", source="models:", required=True),
            Field("operation", "operation", "choice", source="operations", required=True),
            Field("dataset", "dataset", "choice", source="versions"),
            Field("register_as", "register_as"),
            Field("samples", "samples", "int", advanced=True),
            Field("max_chrf_drop", "max_chrf_drop", "float", advanced=True),
            Field("accept_unverified", "accept_unverified", "bool", default=False, advanced=True)])
        self.reports = DataTable([("source_model", "model"), ("operation", "operation"), ("status", "status"),
                                  ("created_at", "created_at", when)], key="created_at", name="optimize_reports")
        self.report_detail = ResultView("optimize_report")
        self.reports.selected.connect(self.report_detail.set_value)
        self.body.addWidget(heading("reports_list"))
        self.body.addWidget(self.reports)
        self.body.addWidget(self.report_detail)

    def submit(self, values: dict) -> None:
        submit_job(self.app, self.form, self.jobs, "optimize", values, "/optimize/jobs", values)

    def refresh(self) -> None:
        super().refresh()
        self.app.api.get("/optimize/reports", self.reports.set_rows, self.reports.error, self)


class GeminiPage(Page):
    live = False
    accounts_path = "/gemini/accounts"

    def __init__(self, app):
        super().__init__(app, "gemini")
        self.busy = False
        notice = QLabel(tr("gemini_privacy"))
        notice.setWordWrap(True)
        notice.setProperty("muted", True)
        self.body.addWidget(notice)
        self.table = DataTable([
            ("name", "name"), ("key_hint", "gemini_key_hint"),
            ("state", "status", lambda state: tr(f"gemini_state_{state}")),
            ("cooldown_seconds", "gemini_cooldown"), ("priority", "gemini_priority"),
            ("concurrency", "gemini_concurrency"), ("requests", "gemini_requests"),
            ("failures", "gemini_failures"), ("tokens", "gemini_tokens"),
        ], name="gemini_accounts")
        self.table.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.add_button = button("gemini_add", lambda: self._edit(), "gemini_add", primary=True)
        self.refresh_button = button("refresh", self.refresh, "gemini_refresh")
        self.toggle_button = button("gemini_disable", self._toggle, "gemini_toggle")
        self.actions = [
            button("gemini_edit", lambda: self._edit(self.table.current()), "gemini_edit"),
            self.toggle_button,
            button("gemini_reconnect", lambda: self._edit(self.table.current(), reconnect=True),
                   "gemini_reconnect"),
            button("gemini_test", self._test, "gemini_test"),
            button("gemini_remove", self._remove, "gemini_remove", danger=True),
        ]
        self.body.addLayout(row(self.add_button, self.refresh_button, None))
        self.body.addWidget(self.table, 1)
        self.body.addLayout(row(*self.actions, None))
        self.message = QLabel()
        self.message.setObjectName("gemini_message")
        self.message.setTextFormat(Qt.PlainText)
        self.message.setWordWrap(True)
        self.body.addWidget(self.message)
        self.models = QPlainTextEdit()
        self.models.setObjectName("gemini_models")
        self.models.setReadOnly(True)
        self.models.setMaximumHeight(160)
        self.models.hide()
        self.body.addWidget(self.models)
        self.table.selected.connect(self._update_buttons)
        self._update_buttons()

    def _update_buttons(self, *_):
        account = self.table.current()
        self.add_button.setEnabled(not self.busy)
        self.refresh_button.setEnabled(not self.busy)
        for action in self.actions:
            action.setEnabled(not self.busy and account is not None)
        self.toggle_button.setText(tr("gemini_enable" if account and not account["enabled"] else "gemini_disable"))

    def _set_busy(self, busy):
        self.busy = busy
        self._update_buttons()

    def refresh(self):
        if self.busy:
            return
        self._set_busy(True)

        def done(accounts):
            self.table.set_rows(accounts)
            self._set_busy(False)

        def failed(_):
            self.table.error(tr("gemini_load_error"))
            self._set_busy(False)

        self.app.api.get(self.accounts_path, done, failed, self)

    def _send(self, method, path, body=None, *, test=False):
        self._set_busy(True)
        self.message.setText(tr("loading"))
        self.models.clear()
        self.models.hide()
        has_key = body is not None and "key" in body

        def done(result):
            if test:
                self.message.setText(tr("gemini_connected", model=result["selected"]))
                self.models.setPlainText("\n".join(result["models"]))
                self.models.show()
            else:
                self.message.setText(tr("done"))
            self._set_busy(False)
            self.refresh()

        def failed(error):
            self.message.setText(tr("gemini_key_error") if has_key else error)
            self._set_busy(False)
            self.refresh()

        self.app.api.send(method, path, body, done, failed, self)

    def _edit(self, account=None, *, reconnect=False):
        action = "gemini_reconnect" if reconnect else "gemini_edit" if account else "gemini_add"
        dialog = QDialog(self.window())
        dialog.setWindowTitle(tr(action))
        form = QFormLayout(dialog)
        if not reconnect:
            name = QLineEdit(account["name"] if account else "")
            name.setObjectName("gemini_name_input")
            form.addRow(tr("name"), name)
            priority = QSpinBox()
            priority.setObjectName("gemini_priority_input")
            priority.setRange(-2147483648, 2147483647)
            priority.setValue(account["priority"] if account else 1)
            form.addRow(tr("gemini_priority"), priority)
            concurrency = QSpinBox()
            concurrency.setObjectName("gemini_concurrency_input")
            concurrency.setRange(1, 2147483647)
            concurrency.setValue(account["concurrency"] if account else 2)
            form.addRow(tr("gemini_concurrency"), concurrency)
        key = None
        controls = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        controls.button(QDialogButtonBox.Save).setText(tr("save"))
        controls.button(QDialogButtonBox.Cancel).setText(tr("cancel"))
        if not account or reconnect:
            key = QLineEdit()
            key.setObjectName("gemini_key_input")
            key.setEchoMode(QLineEdit.Password)
            key.setInputMethodHints(Qt.ImhSensitiveData | Qt.ImhNoPredictiveText)
            form.addRow(tr("gemini_api_key"), key)
            save = controls.button(QDialogButtonBox.Save)
            save.setEnabled(False)
            key.textChanged.connect(lambda value: save.setEnabled(bool(value.strip())))
        controls.accepted.connect(dialog.accept)
        controls.rejected.connect(dialog.reject)
        form.addRow(controls)

        try:
            if dialog.exec() != QDialog.Accepted:
                return
            body = {} if reconnect else {
                "name": name.text().strip(), "priority": priority.value(), "concurrency": concurrency.value(),
            }
            if key is not None:
                body["key"] = key.text().strip()
        finally:
            if key is not None:
                key.setText("")
            dialog.deleteLater()
        if account:
            self._send("PATCH", f"{self.accounts_path}/{account['id']}", body)
        else:
            self._send("POST", self.accounts_path, body)

    def _toggle(self):
        account = self.table.current()
        self._send("PATCH", f"{self.accounts_path}/{account['id']}", {"enabled": not account["enabled"]})

    def _test(self):
        account = self.table.current()
        self._send("POST", f"{self.accounts_path}/{account['id']}/test", test=True)

    def _remove(self):
        account = self.table.current()
        confirm = QMessageBox(self.window())
        confirm.setIcon(QMessageBox.Question)
        confirm.setWindowTitle(tr("gemini_remove"))
        confirm.setTextFormat(Qt.PlainText)
        confirm.setText(tr("gemini_remove_confirm", name=account["name"]))
        confirm.setStandardButtons(QMessageBox.Yes | QMessageBox.No)
        confirm.button(QMessageBox.Yes).setText(tr("gemini_remove"))
        confirm.button(QMessageBox.No).setText(tr("cancel"))
        confirm.setDefaultButton(QMessageBox.No)
        answer = confirm.exec()
        confirm.deleteLater()
        if answer == QMessageBox.Yes:
            self._send("DELETE", f"{self.accounts_path}/{account['id']}")


class MoviePage(Page):
    def __init__(self, app):
        super().__init__(app, "movie")
        self.form = Form(app, [
            Field("input", "input", "file", required=True),
            Field("mode", "mode", "choice", default="full", options=("subtitle", "dub", "full"), required=True),
            Field("translator", "translator", "choice", default="gemini",
                  options=("gemini", "local"), required=True, translated=True),
            Field("local_fallback", "local_fallback", "bool", default=False),
            Field("profile", "profile", "choice", options=PROFILES),
            Field("subtitles", "subtitles", "file"),
            Field("caption", "caption", "choice", default="khmer",
                  options=("khmer", "bilingual", "chinese", "soft", "none"), translated=True),
            Field("dual_voice", "dual_voice", "bool", default=False),
            Field("num_speakers", "num_speakers", "int", advanced=True),
            Field("glossary", "glossary", "glossary", advanced=True)], self.submit, name="movie")
        self.jobs = JobTable(app, ("movie",), name="movie_jobs")
        self.review_button = button("review_results", self.open_review, "movie_review_results")
        self.review_button.setEnabled(False)
        self.tabs = QTabWidget()
        self.tabs.setObjectName("movie_tabs")
        self.tabs.setMinimumHeight(340)
        segments = QWidget()
        layout = QVBoxLayout(segments)
        self.segments = DataTable([("id", "id"), ("start", "start_time"), ("end", "end_time"),
                                   ("speaker", "speaker_name"), ("zh", "zh"), ("km", "km"),
                                   ("translated_by", "translated_by"), ("warnings", "flags")], editable=("zh", "km", "speaker"), name="segments_table")
        self.segments.edited.connect(self.edit_segment)
        hint = QLabel(breakable(tr("edit_hint")))
        hint.setProperty("muted", True)
        hint.setWordWrap(True)
        layout.addWidget(hint)
        layout.addWidget(self.segments)
        layout.addLayout(row(button("retry_segments", self.retry_segments, "movie_retry_segments"),
                             button("apply_edits", self.apply_edits, "movie_apply_edits", primary=True), None))
        speakers = QWidget()
        layout = QVBoxLayout(speakers)
        self.speakers = DataTable([("id", "id"), ("name", "name"), ("voice", "voice_profile"), ("speed", "speed"),
                                   ("gain_db", "gain_db")], editable=("name", "voice", "speed", "gain_db"),
                                  name="speakers_table")
        self.speakers.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.speakers.edited.connect(self.edit_speaker)
        self.merge_into = ChoiceBox()
        self.merge_into.setObjectName("movie_merge_into")
        layout.addWidget(self.speakers)
        layout.addWidget(QLabel(f"{tr('voice_profile')}: {', '.join(VOICES)}"))
        layout.addLayout(row(QLabel(tr("merge")), self.merge_into,
                             button("apply", self.merge, "movie_merge", primary=True), None))
        self.quality = ResultView("movie_quality")
        self.tabs.addTab(segments, tr("segments"))
        self.tabs.addTab(speakers, tr("speakers"))
        self.tabs.addTab(self.quality, tr("quality"))
        self.message = QLabel(tr("pick_job"))
        self.message.setObjectName("movie_detail_message")
        self.message.setProperty("muted", True)
        self.message.setWordWrap(True)
        for widget in (self.form, self.jobs, self.review_button, self.message, self.tabs):
            self.body.addWidget(widget)
        self.job_id, self.mode = None, "full"
        for table in (self.segments, self.speakers):
            table.set_rows([])  # nothing is being loaded until a run is selected
        self.jobs.selected.connect(self.show_job)

    def submit(self, values: dict) -> None:
        submit_job(self.app, self.form, self.jobs, "movie", values)

    def open_review(self) -> None:
        from desktop.review import open_review

        job = self.jobs.table.current()
        if job and job["status"] == "completed":
            open_review(self.app, job)

    def show_job(self, job) -> None:
        self.review_button.setEnabled(bool(job and job["status"] == "completed"))
        changed = (job and job["id"]) != self.job_id
        self.job_id = job["id"] if job else None
        self.mode = job["params"].get("mode", "full") if job else "full"
        if changed:
            self.segments.set_rows([], force=True)
            self.speakers.set_rows([], force=True)
            self.quality.set_value(None)
            self.message.setText("" if job else tr("pick_job"))
        self.load(force=False)

    def load(self, force: bool = True) -> None:
        job_id = self.job_id
        if not job_id:
            return

        def done(data):
            if job_id != self.job_id:
                return
            rows = [{**s, "warnings": s.get("flags", []) + s.get("translation_flags", [])} for s in data["segments"]]
            self.segments.set_rows(rows, force)
            profiles = [{**p, "id": k} for k, p in data["speakers"].items()]
            names = [p["id"] for p in profiles]
            if [self.merge_into.itemText(i) for i in range(self.merge_into.count())] != names:
                self.merge_into.clear()
                self.merge_into.addItems(names)
            self.speakers.set_rows(profiles, force)
            self.quality.set_value({k: data[k] for k in ("quality", "processing") if data[k]})

        self.app.api.get(f"/movie/{job_id}", done, self.message.setText, self)

    def _patch(self, path: str, body: dict) -> None:
        def done(_):
            self.message.setText(tr("done"))
            self.load()

        def failed(error):
            self.message.setText(error)
            self.load()

        self.app.api.send("PATCH", f"/movie/{self.job_id}/{path}", body, done, failed, self)

    def edit_segment(self, segment: dict, key: str, text: str) -> None:
        self._patch(f"segments/{segment['id']}", {key: text})

    def edit_speaker(self, speaker: dict, key: str, text: str) -> None:
        try:
            value = float(text) if key in ("speed", "gain_db") else text
        except ValueError as error:
            self.message.setText(str(error))
            return self.load()
        self._patch(f"speakers/{speaker['id']}", {key: value})

    def merge(self) -> None:
        speaker = self.speakers.current()
        if not speaker:
            return self.message.setText(tr("select_row"))
        self._patch(f"speakers/{speaker['id']}", {"merge_into": self.merge_into.currentText()})

    def _rerun(self, params: dict) -> None:
        self.app.api.send("POST", f"/jobs/{self.job_id}/retry", params,
                          lambda job: (self.message.setText(f"{tr('queued_job')}: {job['id']}"), self.jobs.refresh()),
                          self.message.setText, self)

    def retry_segments(self) -> None:
        ids = [s["id"] for s in self.segments.selection()]
        if not ids:
            return self.message.setText(tr("select_row"))
        self._rerun({"segment_ids": ids, "from_stage": None})

    def apply_edits(self) -> None:
        """Retranslate lines whose Chinese changed; otherwise rebuild from speech (or subtitles)."""
        if not self.job_id:
            return self.message.setText(tr("pick_job"))
        missing = [s["id"] for s in self.segments.rows if not s.get("km")]
        # The API already invalidated affected clips and downstream stages.
        self._rerun({"segment_ids": missing} if missing else {})


class EvaluationPage(Page):
    def __init__(self, app):
        super().__init__(app, "evaluation")
        self.form = Form(app, [
            Field("model_id", "model", "choice", source="models:", required=True),
            Field("dataset", "dataset", "choice", source="versions"),
            Field("scope", "scope", "choice", default="translation", options=("translation", "voice", "movie"),
                  required=True),
            Field("split", "split", "choice", options=("test", "validation", "train"), advanced=True),
            Field("test_set", "file", "file", advanced=True)], self.submit, "run_eval", "evaluation")
        self.jobs = JobTable(app, ("evaluate",), name="evaluation_jobs")
        self.reports = DataTable([("report_id", "report_id"), ("model_id", "model_id"), ("scope", "scope"),
                                  ("final_score", "final_score"), ("passed", "passed"),
                                  ("human_reviewed", "reviewed")], key="report_id", name="eval_reports")
        self.reports.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.reports.selected.connect(self.show_report)
        automatic = QGroupBox(tr("automatic"))
        automatic.setObjectName("automatic_box")
        layout = QVBoxLayout(automatic)
        self.automatic = ResultView("eval_automatic")
        layout.addWidget(self.automatic)
        human = QGroupBox(tr("human"))
        human.setObjectName("human_box")
        layout = QVBoxLayout(human)
        self.reviewer = QLineEdit(app.reviewer)
        self.reviewer.setObjectName("rating_reviewer")
        self.reviewer.setPlaceholderText(tr("reviewer"))
        self.reviewer.textChanged.connect(app.set_reviewer)
        self.ratings = QFormLayout()
        self.spins: dict[str, QDoubleSpinBox] = {}
        self.comment = QLineEdit()
        self.comment.setPlaceholderText(tr("comment"))
        self.message = QLabel()
        self.message.setObjectName("eval_message")
        self.message.setWordWrap(True)
        layout.addWidget(self.reviewer)
        layout.addLayout(self.ratings)
        layout.addWidget(self.comment)
        layout.addLayout(row(button("submit_ratings", self.rate, "eval_submit", primary=True),
                             button("approve_model", self.approve, "eval_approve", primary=True), None))
        # A native speaker without this app rates a CSV sheet, which is then imported here.
        self.sheet_form = Form(app, [Field("path", "sheet_file", "file", required=True)], self.import_sheet,
                               "import_sheet", "eval_sheet")
        layout.addLayout(row(button("export_sheet", self.export_sheet, "eval_export_sheet"), None))
        layout.addWidget(self.sheet_form)
        layout.addWidget(self.message)
        layout.addStretch()
        panels = QHBoxLayout()
        panels.addWidget(automatic, 1)
        panels.addWidget(human, 1)
        for widget in (self.form, self.jobs, self.reports):
            self.body.addWidget(widget)
        self.body.addLayout(panels, 1)
        self.report_id = None

    def submit(self, values: dict) -> None:
        if "dataset" in values:
            values["dataset"], values["version"] = values["dataset"].split("/", 1)
        submit_job(self.app, self.form, self.jobs, "evaluate", values)

    def refresh(self) -> None:
        super().refresh()
        self.reports.loading()
        self.app.api.get("/evaluation/reports", lambda rows: self.reports.set_rows(rows[::-1]), self.reports.error,
                         self)

    def show_report(self, report) -> None:
        self.automatic.set_value(report and {**report["automatic"], "blockers": report["blockers"]})
        if (report and report["report_id"]) == self.report_id:
            return
        self.report_id = report and report["report_id"]
        while self.ratings.rowCount():
            self.ratings.removeRow(0)
        self.spins = {}
        self.message.clear()
        for item, data in (report["human"]["items"] if report else {}).items():
            spin = QDoubleSpinBox()
            spin.setObjectName(f"rate_{item}")
            spin.setRange(-1, data["max"])
            spin.setDecimals(1)
            spin.setSpecialValueText(tr("not_rated"))
            spin.setValue(-1)
            spin.setSuffix(f" / {data['max']}")
            self.spins[item] = spin
            label = tr("translation_quality" if item == "translation" else item)
            self.ratings.addRow(f"{label} ({show(data['mean']) or '–'})", spin)

    def rate(self) -> None:
        if not self.report_id:
            return self.message.setText(tr("select_row"))
        scores = {k: s.value() for k, s in self.spins.items() if s.value() >= 0}

        def done(report):
            rows = [report if r["report_id"] == report["report_id"] else r for r in self.reports.rows]
            self.report_id = None  # rebuild the rating inputs with the new averages
            self.reports.set_rows(rows, force=True)
            self.show_report(report)
            self.message.setText(tr("done"))

        self.app.api.send("POST", f"/evaluation/reports/{self.report_id}/ratings",
                          {"reviewer": self.reviewer.text(), "scores": scores, "comment": self.comment.text()},
                          done, self.message.setText, self)

    def export_sheet(self) -> None:
        if not self.report_id:
            return self.message.setText(tr("select_row"))
        self.app.api.send("POST", f"/evaluation/reports/{self.report_id}/sheet", {},
                          lambda d: self.message.setText(f"data/{d['path']}"), self.message.setText, self)

    def import_sheet(self, values: dict) -> None:
        if not self.report_id:
            return self.message.setText(tr("select_row"))

        def done(_):
            self.report_id = None
            self.message.setText(tr("done"))
            self.refresh()

        self.app.api.send("POST", f"/evaluation/reports/{self.report_id}/sheet/ratings",
                          {"reviewer": self.reviewer.text(), "path": values["path"]},
                          done, self.message.setText, self)

    def approve(self) -> None:
        if not self.report_id:
            return self.message.setText(tr("select_row"))
        self.app.api.send("POST", f"/evaluation/reports/{self.report_id}/approve", None,
                          lambda d: self.message.setText(f"{d['model_id']}: {tr(d['approval'])}"),
                          self.message.setText, self)


class ReportsPage(Page):
    def __init__(self, app):
        super().__init__(app, "reports")
        self.folder = ChoiceBox()
        self.folder.setObjectName("reports_folder")
        self.folder.addItems(["reports", "outputs"])
        self.table = DataTable([("path", "path"), ("size_bytes", "size", megabytes), ("modified", "modified", when)],
                               key="path", name="files_table")
        self.folder.currentIndexChanged.connect(lambda _: self.refresh())
        self.body.addLayout(row(QLabel(tr("folder")), self.folder, button("refresh", self.refresh), None))
        self.body.addWidget(self.table, 1)
        self.body.addLayout(row(button("save", lambda: self._save(False), "files_save"),
                                button("open", lambda: self._save(True), "files_open", primary=True), None))

    def refresh(self) -> None:
        self.table.loading()
        self.app.api.get("/files", self.table.set_rows, self.table.error, self, folder=self.folder.currentText())

    def _save(self, open_after: bool) -> None:
        if not self.table.selection():
            return self.app.notify(tr("select_row"))
        for item in self.table.selection():
            save_file(self.app, item["path"], open_after)


class JobsPage(Page):
    def __init__(self, app):
        super().__init__(app, "jobs")
        self.jobs = JobTable(app, ("",) + JOB_TYPES, name="all_jobs")
        self.logs = LogView(app)
        self.body.addWidget(self.jobs, 1)
        self.body.addWidget(self.logs, 1)
        self.jobs.selected.connect(lambda job: self.logs.set_job(job and job["id"]))

    def refresh(self) -> None:
        super().refresh()
        self.logs.refresh()


class SettingsPage(Page):
    live = False

    def __init__(self, app):
        super().__init__(app, "settings")
        form = QFormLayout()
        self.language = ChoiceBox()
        self.language.setObjectName("settings_language")
        for code, label in LANGUAGES.items():
            self.language.addItem(label, code)
        self.language.setCurrentIndex(self.language.findData(app.language))
        self.url = QLineEdit(app.api.url)
        self.url.setObjectName("settings_url")
        self.token = QLineEdit(app.api.token)
        self.token.setObjectName("settings_token")
        self.token.setEchoMode(QLineEdit.Password)
        self.folder = QLineEdit(app.download_folder)
        self.folder.setObjectName("settings_folder")
        self.show_advanced = QCheckBox(tr("advanced"))
        self.show_advanced.setObjectName("settings_advanced")
        self.show_advanced.setChecked(app.advanced)
        self.show_advanced.toggled.connect(app.set_advanced)
        form.addRow(tr("language"), self.language)
        form.addRow(tr("api_url"), self.url)
        form.addRow(tr("api_token"), self.token)
        form.addRow(tr("download_folder"), self.folder)
        form.addRow(self.show_advanced)
        self.body.addLayout(form)
        self.body.addLayout(row(button("save", self.save, "settings_save", primary=True), None))
        self.body.addStretch()

    def save(self) -> None:
        self.app.apply_settings(self.language.currentData(), self.url.text().strip(), self.token.text(),
                                self.folder.text().strip())


def build_pages(app) -> list[Page]:
    voice = JobPage(app, "voice", "voice_preview", [
        Field("text", "text", "multiline", required=True),
        Field("model_id", "model", "choice", source="models:voice"),
        Field("voice", "voice_profile", "choice", options=VOICES),
        Field("speed", "speed", "float"),
        Field("semitones", "semitones", "float", advanced=True),
        Field("gain_db", "gain_db", "float", advanced=True)])
    asr = JobPage(app, "asr", "transcribe_audio", [
        Field("input", "input", "file", required=True),
        Field("model_id", "model", "choice", source="models:asr"),
        Field("profile", "profile", "choice", options=PROFILES, advanced=True),
        Field("beam_size", "num_beams", "int", advanced=True)])
    speaker = JobPage(app, "speaker", "diarize_audio", [
        Field("input", "input", "file", required=True), Field("num_speakers", "num_speakers", "int")])
    audio = JobPage(app, "audio", "separate_audio", [
        Field("input", "input", "file", required=True),
        Field("model_id", "model", "choice", source="models:audio")])
    return [Dashboard(app), ModelsPage(app), DatasetsPage(app), TrainingPage(app), OptimizationPage(app),
            TranslationPage(app), voice, asr, speaker, audio, MoviePage(app), EvaluationPage(app),
            BenchmarkPage(app), ReportsPage(app), JobsPage(app), SettingsPage(app)]
