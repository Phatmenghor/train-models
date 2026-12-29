"""Main window: Single-Page Unified Dashboard shell with compact header and on-demand ToolDialogs."""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

from PySide6.QtCore import QByteArray, QSettings, Qt, QTimer
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from desktop.client import Api
from desktop.dashboard_single import SinglePageDashboard
from desktop.i18n import set_language, tr
from desktop.pages import (
    BenchmarkPage,
    DatasetsPage,
    EvaluationPage,
    GeminiPage,
    JobPage,
    JobsPage,
    ModelsPage,
    MoviePage,
    OptimizationPage,
    PROFILES,
    Page,
    ReportsPage,
    SettingsPage,
    TrainingPage,
    TranslationPage,
    VOICES,
)
from desktop import theme
from desktop.hub.router_hub import RouterHub
from desktop.theme import ACCENTS, COLORS, STATE_COLORS, STYLESHEET, app_font
from desktop.widgets import ChoiceBox, Field, Form

REFRESH_INTERVALS: tuple[tuple[str, int], ...] = (
    ("1s", 1000),
    ("3s", 3000),
    ("5s", 5000),
    ("10s", 10000),
    ("15s", 15000),
    ("30s", 30000),
    ("60s", 60000),
    ("manual", 0),
)

_TOOL_ALIASES: dict[str, str] = {
    "optimize": "optimization",
}


def _create_tool_page(app: "MainWindow", key: str) -> Page | None:
    """Instantiate an existing desktop/pages.py page on demand."""
    norm = _TOOL_ALIASES.get(key, key)
    if norm == "models":
        return ModelsPage(app)
    if norm == "gemini":
        return GeminiPage(app)
    if norm == "datasets":
        return DatasetsPage(app)
    if norm == "training":
        return TrainingPage(app)
    if norm == "optimization":
        return OptimizationPage(app)
    if norm == "translation":
        return TranslationPage(app)
    if norm == "voice":
        return JobPage(app, "voice", "voice_preview", [
            Field("text", "text", "multiline", required=True),
            Field("model_id", "model", "choice", source="models:voice"),
            Field("voice", "voice_profile", "choice", options=VOICES),
            Field("speed", "speed", "float"),
            Field("semitones", "semitones", "float", advanced=True),
            Field("gain_db", "gain_db", "float", advanced=True),
        ])
    if norm == "asr":
        return JobPage(app, "asr", "transcribe_audio", [
            Field("input", "input", "file", required=True),
            Field("model_id", "model", "choice", source="models:asr"),
            Field("profile", "profile", "choice", options=PROFILES, advanced=True),
            Field("beam_size", "num_beams", "int", advanced=True),
        ])
    if norm == "speaker":
        return JobPage(app, "speaker", "diarize_audio", [
            Field("input", "input", "file", required=True),
            Field("num_speakers", "num_speakers", "int"),
        ])
    if norm == "audio":
        return JobPage(app, "audio", "separate_audio", [
            Field("input", "input", "file", required=True),
            Field("model_id", "model", "choice", source="models:audio"),
        ])
    if norm == "movie":
        return MoviePage(app)
    if norm == "evaluation":
        return EvaluationPage(app)
    if norm == "benchmarks":
        return BenchmarkPage(app)
    if norm == "reports":
        return ReportsPage(app)
    if norm == "jobs":
        return JobsPage(app)
    if norm == "settings":
        return SettingsPage(app)
    return None


_FORM_WIDGETS = (QLineEdit, QPlainTextEdit, QCheckBox, QComboBox)


def _form_values(page: QWidget) -> list:
    """What the person has typed or chosen on a page, in widget order, to survive a rebuild."""
    values = []
    for kind in _FORM_WIDGETS:
        for widget in page.findChildren(kind):
            if isinstance(widget, QLineEdit):
                values.append(widget.text())
            elif isinstance(widget, QPlainTextEdit):
                values.append(widget.toPlainText())
            elif isinstance(widget, QCheckBox):
                values.append(widget.isChecked())
            else:
                values.append(widget.currentIndex())
    return values


def _restore_form(page: QWidget, values: list) -> None:
    widgets = [w for kind in _FORM_WIDGETS for w in page.findChildren(kind)]
    if len(widgets) != len(values):
        return
    for widget, value in zip(widgets, values):
        if isinstance(widget, QLineEdit):
            widget.setText(value)
        elif isinstance(widget, QPlainTextEdit):
            widget.setPlainText(value)
        elif isinstance(widget, QCheckBox):
            widget.setChecked(value)
        elif 0 <= value < widget.count():
            widget.setCurrentIndex(value)


class ToolDialog(QDialog):
    """Clean resizable dialog hosting an existing desktop/pages.py page on demand."""

    def __init__(self, parent: "MainWindow", key: str, page: Page):
        super().__init__(parent)
        self.tool_key = key
        self.page = page
        self.setObjectName(f"tool_dialog_{key}")
        self.setWindowTitle(f"{tr('app')} — {tr(key)}")
        self.setMinimumSize(780, 520)
        self.resize(1060, 720)
        self.setAttribute(Qt.WA_DeleteOnClose)

        area = QScrollArea()
        area.setWidgetResizable(True)
        area.setFrameShape(QFrame.NoFrame)
        area.setWidget(page)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(area)

    def closeEvent(self, event) -> None:
        shutdown = getattr(self.page, "shutdown", None)
        if callable(shutdown):
            shutdown()
        super().closeEvent(event)


class MainWindow(QMainWindow):
    def __init__(self, api: Api | None = None, settings: QSettings | None = None, refresh_ms: int = 5000):
        super().__init__()
        self.settings = settings or QSettings("ShadowAIStudio", "desktop")
        stored_url = self.settings.value("url", "")
        self.api = api or Api()
        if not api and stored_url and not os.environ.get("SHADOW_API_URL"):
            self.api.url = stored_url
        self.language = str(self.settings.value("language", "en"))
        self.advanced = str(self.settings.value("advanced", "false")).lower() == "true"
        self.reviewer = str(self.settings.value("reviewer", ""))
        self.download_folder = str(self.settings.value("folder", str(Path.home() / "Downloads" / "ShadowStudio")))
        self._refresh_ms = int(refresh_ms)
        self._auto_refresh = self._refresh_ms > 0
        self._last_success_ts: float | None = None
        self._last_updated_clock: str = ""
        self._tool_dialogs: dict[str, ToolDialog] = {}
        self.dashboard: SinglePageDashboard | None = None

        self.local = bool(getattr(self.api, "local", False))
        self.theme = str(self.settings.value("hub/theme", "dark")) if self.local else "classic"
        self.runner = None
        self.hub = None
        self.setStyleSheet(theme.stylesheet(self.theme))
        self.setMinimumSize(960, 620)
        self.resize(1310, 820)
        saved_geo = self.settings.value("geometry")
        self._restored_geometry = False
        if isinstance(saved_geo, QByteArray) and not saved_geo.isEmpty():
            self._restored_geometry = bool(self.restoreGeometry(saved_geo))

        self._fullscreen_shortcut = QShortcut(QKeySequence(Qt.Key_F11), self)
        self._fullscreen_shortcut.activated.connect(self.toggle_fullscreen)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)

        self.api.failed.connect(self.notify_error)
        self.api.finished.connect(self._on_api_finished)
        self.build()
        if self._auto_refresh and self._refresh_ms > 0:
            self.timer.start(self._refresh_ms)

    def _make_badge(self, text: str, obj_name: str, color: str | None = None) -> QLabel:
        badge = QLabel(text)
        badge.setObjectName(obj_name)
        c = color or COLORS["text_muted"]
        badge.setStyleSheet(
            f"background-color: {COLORS['elevated']};"
            f" border: 1px solid {COLORS['control_border']};"
            " border-radius: 10px;"
            " padding: 2px 9px;"
            f" color: {c};"
            " font-size: 11px;"
            " font-weight: 600;"
        )
        return badge

    def _build_header(self) -> QFrame:
        bar = QFrame()
        bar.setObjectName("headerBar")
        bar.setFixedHeight(54)
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(14, 6, 14, 6)
        layout.setSpacing(8)

        # Left: Brand + compact status pills
        brand = QLabel(tr("app"))
        brand.setObjectName("brand")
        brand.setStyleSheet(f"font-size: 18px; font-weight: 650; color: {COLORS['brand']}; background: transparent;")
        layout.addWidget(brand)

        self.header_status = QLabel(tr("loading"))
        self.header_status.setObjectName("headerStatus")
        layout.addWidget(self.header_status)

        self.docker_badge = self._make_badge(tr("docker_badge_unknown"), "dockerBadge")
        layout.addWidget(self.docker_badge)

        self.mode_badge = self._make_badge(tr("mode_cpu"), "modeBadge", ACCENTS["cpu"])
        layout.addWidget(self.mode_badge)

        self.offline_badge = self._make_badge(tr("online_mode"), "offlineBadge")
        self.offline_badge.setVisible(False)
        layout.addWidget(self.offline_badge)

        layout.addStretch(1)

        # Right: inline refresh controls + EN/KM + Settings
        interval_lbl = QLabel(f"{tr('refresh_interval')}:")
        interval_lbl.setProperty("muted", True)
        layout.addWidget(interval_lbl)

        self.refresh_interval = ChoiceBox()
        self.refresh_interval.setObjectName("refresh_interval")
        self.refresh_interval.setFixedWidth(84)
        for label_key, ms in REFRESH_INTERVALS:
            label = tr("manual") if label_key == "manual" else label_key
            self.refresh_interval.addItem(label, ms)
        idx = self.refresh_interval.findData(self._refresh_ms)
        if idx < 0:
            idx = self.refresh_interval.findData(5000)
        self.refresh_interval.setCurrentIndex(max(idx, 0))
        self.refresh_interval.currentIndexChanged.connect(self._on_refresh_interval_changed)
        layout.addWidget(self.refresh_interval)

        self.auto_refresh_toggle = QCheckBox(tr("auto_short"))
        self.auto_refresh_toggle.setObjectName("auto_refresh_toggle")
        self.auto_refresh_toggle.setChecked(self._auto_refresh)
        self.auto_refresh_toggle.toggled.connect(self.set_auto_refresh)
        # The themed indicator is wider than Qt's size hint, which clipped the label on macOS.
        self.auto_refresh_toggle.setMinimumWidth(
            self.auto_refresh_toggle.fontMetrics().horizontalAdvance(self.auto_refresh_toggle.text()) + 40)
        layout.addWidget(self.auto_refresh_toggle)

        self.refresh_now_btn = QPushButton(tr("refresh_now"))
        self.refresh_now_btn.setObjectName("refresh_now_btn")
        self.refresh_now_btn.clicked.connect(self.refresh_now)
        layout.addWidget(self.refresh_now_btn)

        self.last_updated_label = QLabel(f"{tr('last_updated')}: {self._last_updated_clock or '—'}")
        self.last_updated_label.setObjectName("last_updated_label")
        self.last_updated_label.setProperty("muted", True)
        self.last_updated_label.setStyleSheet(f"color: {COLORS['text_muted']}; font-size: 11px; background: transparent;")
        layout.addWidget(self.last_updated_label)

        self.lang_toggle = QPushButton(tr("lang_toggle"))
        self.lang_toggle.setObjectName("header_lang_toggle")
        self.lang_toggle.clicked.connect(self.toggle_language)
        layout.addWidget(self.lang_toggle)

        self.header_settings = QPushButton(tr("settings"))
        self.header_settings.setObjectName("header_settings")
        self.header_settings.clicked.connect(lambda: self.open_tool("settings"))
        layout.addWidget(self.header_settings)
        return bar

    def build(self) -> None:
        """(Re)create the compact header and SinglePageDashboard (e.g. after language change)."""
        set_language(self.language)
        self.setWindowTitle(tr("app"))

        if self.dashboard is not None:
            self.dashboard.shutdown()

        central = QWidget()
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        if self.local:  # all-in-one: the hub is the whole window, with its own single slim bar
            if self.hub is not None:
                self.hub.timer.stop()
            self.header_bar = self._build_header()
            self.header_bar.setParent(central)  # never shown; keeps shared header updates harmless
            self.header_bar.hide()
            self.hub = RouterHub(self)
            root.addWidget(self.hub, 1)
            self.setCentralWidget(central)
            self.statusBar().hide()
            return

        self.header_bar = self._build_header()
        self.dashboard = SinglePageDashboard(self)
        root.addWidget(self.header_bar)
        root.addWidget(self.dashboard, 1)
        self.setCentralWidget(central)

        self.statusBar().showMessage(f"{self.api.url}")
        self.dashboard.activate()

    # --- On-demand ToolDialog navigation ---------------------------------------------------------

    def open_tool(self, key: str) -> ToolDialog | None:
        """Open any existing desktop/pages.py page inside a clean resizable ToolDialog."""
        norm = _TOOL_ALIASES.get(key, key)
        if norm == "dashboard":
            self.raise_()
            self.activateWindow()
            return None

        existing = self._tool_dialogs.get(norm)
        if existing is not None:
            try:
                if existing.isVisible():
                    existing.raise_()
                    existing.activateWindow()
                    existing.page.activate()
                    return existing
            except RuntimeError:
                self._tool_dialogs.pop(norm, None)

        page = _create_tool_page(self, norm)
        if page is None:
            return None

        dialog = ToolDialog(self, norm, page)
        self._tool_dialogs[norm] = dialog
        # A closed window is deleted later, after its replacement may already be listed under the same key.
        dialog.destroyed.connect(lambda _obj=None, k=norm, d=dialog:
                                 self._tool_dialogs.get(k) is d and self._tool_dialogs.pop(k))
        dialog.show()
        page.activate()
        return dialog

    def select_page(self, key: str) -> None:
        """Compatibility helper for pages/actions that request navigation by key."""
        if key == "dashboard":
            self.raise_()
            self.activateWindow()
            return
        self.open_tool(key)

    def page(self, key: str):
        """Return the SinglePageDashboard or an active/newly-opened tool page."""
        norm = _TOOL_ALIASES.get(key, key)
        if norm == "dashboard":
            return self.dashboard
        dlg = self._tool_dialogs.get(norm)
        if dlg is not None:
            try:
                return dlg.page
            except RuntimeError:
                self._tool_dialogs.pop(norm, None)
        dlg = self.open_tool(norm)
        return dlg.page if dlg is not None else None

    # --- Header status pills ---------------------------------------------------------------------

    def set_header_status(self, text: str, state: str = "ok") -> None:
        if not hasattr(self, "header_status"):
            return
        color = STATE_COLORS.get(state, COLORS["text_secondary"])
        self.header_status.setText(text)
        self.header_status.setStyleSheet(
            f"background-color: {COLORS['elevated']};"
            f" border: 1px solid {color};"
            f" border-radius: 6px;"
            f" padding: 3px 9px;"
            f" color: {color};"
            f" font-size: 11px;"
            f" font-weight: 600;"
        )

    def set_docker_status(self, running: bool) -> None:
        if not hasattr(self, "docker_badge"):
            return
        color = STATE_COLORS["ok"] if running else STATE_COLORS["warning"]
        self.docker_badge.setText(tr("docker_badge_running") if running else tr("docker_badge_stopped"))
        self.docker_badge.setStyleSheet(
            f"background-color: {COLORS['elevated']};"
            f" border: 1px solid {color};"
            " border-radius: 10px;"
            " padding: 2px 9px;"
            f" color: {color};"
            " font-size: 11px;"
            " font-weight: 600;"
        )

    def set_mode_status(self, gpu_active: bool) -> None:
        if not hasattr(self, "mode_badge"):
            return
        color = ACCENTS["gpu"] if gpu_active else ACCENTS["cpu"]
        self.mode_badge.setText(tr("mode_gpu") if gpu_active else tr("mode_cpu"))
        self.mode_badge.setStyleSheet(
            f"background-color: {COLORS['elevated']};"
            f" border: 1px solid {color};"
            " border-radius: 10px;"
            " padding: 2px 9px;"
            f" color: {color};"
            " font-size: 11px;"
            " font-weight: 600;"
        )

    def set_offline_status(self, offline: bool) -> None:
        if not hasattr(self, "offline_badge"):
            return
        if offline:
            self.offline_badge.setText(tr("offline_mode"))
            self.offline_badge.setStyleSheet(
                f"background-color: {COLORS['elevated']};"
                " border: 1px solid #5b9bff;"
                " border-radius: 10px;"
                " padding: 2px 9px;"
                " color: #5b9bff;"
                " font-size: 11px;"
                " font-weight: 600;"
            )
        else:
            self.offline_badge.setText(tr("online_mode"))
            self.offline_badge.setStyleSheet(
                f"background-color: {COLORS['elevated']};"
                f" border: 1px solid {COLORS['control_border']};"
                " border-radius: 10px;"
                " padding: 2px 9px;"
                f" color: {COLORS['text_muted']};"
                " font-size: 11px;"
            )
        self.offline_badge.setVisible(True)

    # --- Fullscreen, language, refresh timer -----------------------------------------------------

    def toggle_fullscreen(self) -> None:
        if self.isFullScreen():
            self.showNormal()
        else:
            self.showFullScreen()

    def toggle_language(self) -> None:
        next_lang = "km" if self.language == "en" else "en"
        self.apply_settings(next_lang, self.api.url, self.api.token, self.download_folder)

    def _on_refresh_interval_changed(self, _index: int) -> None:
        ms = self.refresh_interval.currentData()
        if ms is None:
            return
        self.set_refresh_interval(int(ms))

    def set_refresh_interval(self, ms: int) -> None:
        self._refresh_ms = max(0, int(ms))
        if self._refresh_ms <= 0:
            self.timer.stop()
            return
        self.timer.setInterval(self._refresh_ms)
        if self._auto_refresh and not self.timer.isActive():
            self.timer.start(self._refresh_ms)

    def set_auto_refresh(self, enabled: bool) -> None:
        self._auto_refresh = bool(enabled)
        if self._auto_refresh and self._refresh_ms > 0:
            self.timer.setInterval(self._refresh_ms)
            if not self.timer.isActive():
                self.timer.start(self._refresh_ms)
        else:
            self.timer.stop()

    def refresh_now(self) -> None:
        # Judged before the main screen adds its own requests, which would otherwise always starve open windows.
        idle = self.api.pending < 6
        if self.dashboard is not None and idle and not self.dashboard.is_refreshing():
            self.dashboard.refresh()
        for dlg in list(self._tool_dialogs.values()):
            try:
                if dlg.isVisible() and dlg.page.live and not dlg.page.is_refreshing():
                    dlg.page.refresh()
            except RuntimeError:
                pass

    def _on_api_finished(self, _callbacks, _result, error) -> None:
        if error is None:
            self.mark_updated()

    def mark_updated(self) -> None:
        self._last_success_ts = time.monotonic()
        self._last_updated_clock = time.strftime("%H:%M:%S")
        if hasattr(self, "last_updated_label"):
            self.last_updated_label.setText(f"{tr('last_updated')}: {self._last_updated_clock}")
            self.last_updated_label.setStyleSheet(f"color: {COLORS['text_muted']}; font-size: 11px; background: transparent;")

    def _check_stale(self) -> None:
        if not hasattr(self, "last_updated_label") or self._last_success_ts is None:
            return
        interval_s = (self._refresh_ms / 1000.0) if self._refresh_ms > 0 else 5.0
        threshold = max(15.0, 3.0 * interval_s)
        if (time.monotonic() - self._last_success_ts) > threshold:
            warn_color = STATE_COLORS["warning"]
            self.last_updated_label.setText(f"{tr('last_updated')}: {self._last_updated_clock} · {tr('stale')}")
            self.last_updated_label.setStyleSheet(
                f"color: {warn_color}; font-size: 11px; font-weight: 600; background: transparent;"
            )

    def tick(self) -> None:
        self._check_stale()
        if not self._auto_refresh or self._refresh_ms <= 0:
            return
        idle = self.api.pending < 6  # see refresh_now
        if self.dashboard is not None and idle and not self.dashboard.is_refreshing():
            self.dashboard.refresh()
        for dlg in list(self._tool_dialogs.values()):
            try:
                if dlg.isVisible() and dlg.page.live and idle and not dlg.page.is_refreshing():
                    dlg.page.refresh()
            except RuntimeError:
                pass

    def notify(self, message: str) -> None:
        if self.hub is not None:
            self.hub.say(message)
        else:
            self.statusBar().showMessage(message, 15000)

    def notify_error(self, message: str) -> None:
        self.notify(f"{tr('error')}: {message}")

    def set_reviewer(self, name: str) -> None:
        self.reviewer = name
        self.settings.setValue("reviewer", name)

    def set_advanced(self, visible: bool) -> None:
        self.advanced = visible
        self.settings.setValue("advanced", "true" if visible else "false")
        for form in self.findChildren(Form):
            form.set_advanced(visible)
        for dlg in list(self._tool_dialogs.values()):
            try:
                for form in dlg.findChildren(Form):
                    form.set_advanced(visible)
            except RuntimeError:
                pass

    def apply_settings(self, language: str, url: str, token: str, folder: str) -> None:
        self.api.url, self.api.token = url or self.api.url, token
        self.download_folder = folder or self.download_folder
        saved = [("language", language), ("folder", self.download_folder)]
        if not self.local:
            saved.insert(0, ("url", self.api.url))
        for key, value in saved:
            self.settings.setValue(key, value)  # the token is deliberately not written to disk
        lang_changed = language != self.language
        self.language = language

        def _rebuild():
            open_keys = list(self._tool_dialogs.keys())
            if lang_changed:
                typed = {k: _form_values(dlg.page) for k, dlg in self._tool_dialogs.items()}
                for dlg in list(self._tool_dialogs.values()):
                    try:
                        dlg.close()
                    except RuntimeError:
                        pass
                self._tool_dialogs.clear()
                self.build()
                for k in open_keys:
                    if k != "settings":
                        dialog = self.open_tool(k)
                        if dialog is not None:
                            _restore_form(dialog.page, typed.get(k, []))
            else:
                if self.dashboard is not None:
                    self.dashboard.refresh()
                for dlg in list(self._tool_dialogs.values()):
                    try:
                        if dlg.isVisible():
                            dlg.page.activate()
                    except RuntimeError:
                        pass

        QTimer.singleShot(0, _rebuild)

    def _stop_running_jobs_best_effort(self) -> None:
        try:
            active_jobs = self.api.request("GET", "/jobs", {"limit": 50}, timeout=3)
        except Exception:
            return
        if not isinstance(active_jobs, list):
            return
        for job in active_jobs:
            status = (job or {}).get("status")
            job_id = (job or {}).get("id")
            if job_id and status in ("pending", "queued", "preparing", "running", "pausing", "paused", "resuming"):
                try:
                    self.api.request("POST", f"/jobs/{job_id}/cancel", timeout=2)
                except Exception:
                    pass

    def apply_theme(self, mode: str) -> None:
        self.theme = mode
        sheet = theme.stylesheet(mode)
        QApplication.instance().setStyleSheet(sheet)
        self.setStyleSheet(sheet)
        QTimer.singleShot(0, self.build)  # inline styles are applied when widgets are built

    def closeEvent(self, event) -> None:
        if self.runner is not None:  # unfinished films stay queued and resume at the next start
            self.runner.shutdown()
        should_prompt = not self.local and (
            os.environ.get("SHADOW_NO_CLOSE_PROMPT") != "1"
            and os.environ.get("QT_QPA_PLATFORM") != "offscreen"
            and self.isVisible()
        )
        if should_prompt:
            box = QMessageBox(self)
            box.setObjectName("close_confirm_dialog")
            box.setIcon(QMessageBox.Question)
            box.setWindowTitle(tr("close_confirm_title"))
            box.setText(tr("close_confirm_text"))
            keep_btn = box.addButton(tr("close_keep_services"), QMessageBox.AcceptRole)
            stop_btn = box.addButton(tr("close_stop_jobs").replace("&", "&&"), QMessageBox.DestructiveRole)
            cancel_btn = box.addButton(tr("cancel"), QMessageBox.RejectRole)
            box.setDefaultButton(keep_btn)
            box.exec()
            clicked = box.clickedButton()
            if clicked is None or clicked is cancel_btn:
                event.ignore()
                return
            if clicked is stop_btn:
                self._stop_running_jobs_best_effort()

        self.settings.setValue("geometry", self.saveGeometry())
        self.timer.stop()
        for dlg in list(self._tool_dialogs.values()):
            try:
                dlg.close()
            except RuntimeError:
                pass
        self._tool_dialogs.clear()
        if self.dashboard is not None:
            self.dashboard.shutdown()
        self.api.pool.clear()
        self.api.pool.waitForDone(3000)
        super().closeEvent(event)


def configure(application: QApplication) -> None:
    application.setFont(app_font(10))


def main() -> int:
    application = QApplication.instance() or QApplication(sys.argv)
    configure(application)
    window = MainWindow()
    if not window._restored_geometry or window.isMaximized():
        window.showMaximized()
    else:
        window.show()
    return application.exec()
