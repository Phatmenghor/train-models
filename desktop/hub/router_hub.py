"""Router Connect Hub: master controls, the pipeline map, service health and the live log."""
from __future__ import annotations

import json
from html import escape
import re
import subprocess
import sys
import time
from pathlib import Path

import psutil

from PySide6.QtCore import QEasingCurve, Qt, QTimer, QUrl, QVariantAnimation
from PySide6.QtGui import QDesktopServices, QFontMetrics
from PySide6.QtWidgets import (
    QApplication, QButtonGroup, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QFrame, QHBoxLayout, QInputDialog, QLabel,
    QLineEdit, QMenu, QMessageBox, QPlainTextEdit, QProgressBar, QPushButton, QScrollArea, QSpinBox, QToolButton, QVBoxLayout,
    QAbstractItemView, QStackedWidget, QWidget, QWidgetAction,
)

from desktop import i18n, theme
from desktop.apple_hardware import gpu_sample
from desktop.khmer import localize, say
from desktop.hub import icons
from desktop.hub.outputs_tab import OutputsTab, newest, output_folder
from desktop.hub.queue_tab import natural
from desktop.hub.queue_tab import RUNNING, QueueTab, film_name, waiting_order
from shadow import deliver, gemini, queue_state, reference, voice_bank, voice_memory
from shadow.quota import badge
from desktop.hub.node_card import TEXT_SPACE, status_font
from desktop.hub.preview import Preview
from desktop.hub.config import HubConfig
from desktop.hub.connection_map import NODES, ORDER, ConnectionMap
from shadow import translation, voice_cast

VIDEO_SUFFIXES = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v"}
# pipeline stage -> node
STAGE_NODE = {"probe": "input", "extract": "ffmpeg", "scenes": "ffmpeg", "separate": "separator",
              "transcribe": "asr", "speakers": "speaker", "translate": "translator", "synthesize": "voice",
              "mix": "mux", "subtitles": "mux", "render": "mux", "validate": "output"}
NODE_MODEL = {"separator": "sep-uvr-kara2", "asr": "asr-whisper-small", "speaker": "spk-diarization"}
ACTIVE = ("preparing", "running", "pausing", "cancelling")
STYLES = ("", "calm", "serious", "happy", "sad", "excited", "gentle voice", "whisper")
DRAWER_WIDTH, TERMINAL_HEIGHT, SLIDE_MS = 280, 180, 200
CHEVRON = (Path(__file__).parent / 'chevron.svg').as_posix()
TITLES = {key: title for key, title, *_ in NODES}
# stage -> (what the card says while it runs, what the bottom bar says)
DOING = {"probe": ("INSPECTING", "Inspecting the video"), "extract": ("EXTRACTING", "Extracting audio tracks"),
         "scenes": ("SCENES", "Finding scene changes"), "separate": ("SPLITTING", "Separating voices from music"),
         "transcribe": ("TRANSCRIBING", "Transcribing Chinese speech"),
         "speakers": ("SPEAKERS", "Identifying speakers"), "translate": ("TRANSLATING", "Translating into Khmer"),
         "synthesize": ("VOICING", "Voicing Khmer lines"), "mix": ("MIXING", "Mixing the sound track"),
         "subtitles": ("SUBTITLES", "Writing subtitles"), "render": ("RENDERING", "Rendering the video"),
         "validate": ("CHECKING", "Checking the result")}
# what each node runs, and the pipeline stages it covers
ENGINES = {"input": ("Source film", ()), "ffmpeg": ("ffmpeg {ffmpeg}", ("probe", "extract", "scenes")),
           "queue": ("In-process job queue", ()), "folder": ("Where finished files are copied", ()),
           "separator": ("sep-uvr-kara2 (UVR MDX-Net)", ("separate",)), "asr": ("faster-whisper small", ("transcribe",)),
           "speaker": ("spk-diarization", ("speakers",)), "memory": ("Jobs, subtitles and cache", ()),
           "translator": ("", ("translate",)), "voice": ("", ("synthesize",)), "monitor": ("Live job monitor", ()),
           "mux": ("ffmpeg {ffmpeg}", ("mix", "subtitles", "render")),
           "output": ("Deliverables", ("validate",)), "ready": ("Finished film", ())}
FILTERS = ("All", "Pipeline", "Gemini", "VoxCPM2", "Err")
TEXT = {
    "en": {"start": "▶ START", "pause": "⏸ PAUSE", "batch": "BATCH", "stop": "■ STOP", "health": "Health Check", "tools": "Tools ▾",
           "output": "Output", "choose": "Choose folder…", "open": "Open folder", "forget": "Keep in app data only",
           "settings": "Settings", "terminal": "TERMINAL", "copy": "Copy", "clear": "Clear",
           "folder": "Open Folder", "idle": "IDLE", "active": "ACTIVE"},
    "km": {"pause": "⏸ ផ្អាក", "start": "▶ ចាប់ផ្តើម", "batch": "ជាបាច់", "stop": "■ បញ្ឈប់", "health": "ពិនិត្យសុខភាព",
           "tools": "ឧបករណ៍ ▾", "output": "លទ្ធផល", "choose": "ជ្រើសរើសថត…", "open": "បើកថត",
           "forget": "រក្សាទុកក្នុងកម្មវិធី", "settings": "ការកំណត់", "terminal": "កំណត់ហេតុ",
           "copy": "ចម្លង", "clear": "សម្អាត", "folder": "បើកថត", "idle": "ទំនេរ", "active": "កំពុងដំណើរការ"},
}
TOOLS = (("movie", "Subtitle Editor"), ("jobs", "Jobs"), ("models", "Models"), ("gemini", "Gemini Keys"),
         ("reports", "Reports"))


def ffmpeg_version() -> str:
    try:
        out = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True, timeout=10).stdout
        return out.split()[2]
    except (OSError, subprocess.SubprocessError, IndexError):
        return ""


def device_name(hardware: dict) -> str:
    kind = str(hardware.get("accelerator") or hardware.get("device") or "").lower()
    if "cuda" in kind or hardware.get("cuda"):
        return "CUDA"
    if "mps" in kind or "apple" in kind or hardware.get("mps"):
        return "MPS"
    return "CPU"


def asr_engine() -> tuple[str, str]:
    """(engine, device) the next transcription will use: the Apple GPU when an MLX Whisper is installed."""
    from shadow.components.asr import MLX_MODELS, mlx_runtime

    for model in MLX_MODELS:
        if mlx_runtime(model):
            return f"mlx-whisper {model.removeprefix('asr-whisper-')}", "MPS"
    return "faster-whisper small", "CPU"


class RouterHub(QWidget):
    def __init__(self, app, config: HubConfig | None = None):
        super().__init__()
        self.app = app
        self.text = TEXT.get(app.language, TEXT["en"])
        self.config = config or HubConfig.load(app.settings)
        self.models: dict[str, dict] = {}
        self.accounts: list[dict] = []
        self.hardware: dict = {}
        self.job: dict | None = None
        self.queued = self.movies = 0
        self.position = (0, 0)
        self.last_done: dict | None = None
        self.latency_ms: int | None = None
        self.log_rows: list[dict] = []
        self.ffmpeg = ""
        self.selected = ""
        self.watch = False
        self.exported: set[str] = set()
        self.watching: set[str] = set()
        self._cleared_at = 0.0

        self.message = ""
        self.setObjectName("router_hub")
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        outer.addWidget(self._top_bar())
        outer.addWidget(self._nav_bar())
        studio = QWidget()
        middle = QHBoxLayout(studio)
        middle.setContentsMargins(0, 0, 0, 0)
        middle.setSpacing(0)
        self.map = ConnectionMap(self._action_strip())
        self.map.setObjectName("connection_map")
        self.map.selected.connect(self.inspect)
        middle.addWidget(self.map, 1)
        middle.addWidget(self._inspector())
        self.pages = QStackedWidget()
        self.pages.setObjectName("hub_pages")
        self.queue_tab = QueueTab(self)
        self.outputs_tab = OutputsTab(self)
        for page in (studio, self.queue_tab, self.outputs_tab):
            self.pages.addWidget(page)
        outer.addWidget(self.pages, 1)
        outer.addWidget(self._footer())
        self.setStyleSheet(self._style())
        self.preview = Preview(self)
        self.map.hovered.connect(self.show_preview)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.timer.start(1500)
        localize(self)
        self._build_overlays()
        self.setAcceptDrops(True)
        self.show_tab(getattr(self.app, "hub_tab", 0))
        self.health_check()
        self.render_state()

    # --- building ---------------------------------------------------------------------------------
    def _style(self) -> str:
        c = theme.COLORS
        glass = "rgba(22, 30, 54, 0.72)"
        khmer = "QWidget { font-size: 14px; }" if i18n.language() == "km" else ""
        return khmer + f"""
        QFrame#hub_nav {{ background: {c['surface']}; border: none; border-bottom: 1px solid {c['border']}; }}
        QPushButton[tab="true"] {{ background: transparent; border: none; border-bottom: 2px solid transparent;
            border-radius: 0; padding: 6px 12px; min-height: 24px; color: {c['text_muted']}; font-weight: 600; }}
        QPushButton[tab="true"]:checked {{ color: {c['text']}; border-bottom-color: {c['focus']}; }}
        QFrame#output_card {{ background: {c['surface']}; border: 1px solid {c['border']}; border-radius: 12px; }}
        QFrame#output_card QLabel {{ background: transparent; }}
        QLabel#output_title {{ font-weight: 600; }}
        QLabel#queue_banner {{ background: {c['surface']}; border: 1px solid {c['border']}; border-radius: 12px;
            padding: 8px 12px; }}
        QTableWidget#queue_table {{ background: {c['surface']}; border: 1px solid {c['border']}; border-radius: 12px; }}
        QTableWidget#queue_table QWidget {{ background: transparent; }}
        QTableWidget#queue_table QProgressBar {{ background: {c['border']}; border: none; border-radius: 3px;
            min-height: 6px; max-height: 6px; }}
        QTableWidget#queue_table QProgressBar::chunk {{ background: {c['primary_border']}; border-radius: 3px; }}
        QTableWidget#queue_table QFrame#group_card {{ background: {c['elevated']}; border: 1px solid {c['border']};
            border-radius: 10px; }}
        QTableWidget#queue_table QLabel#group_name {{ font-weight: 700; }}
        QTableWidget#queue_table QLabel#group_count, QTableWidget#queue_table QLabel#group_ref {{ color: {c['text_muted']}; }}
        QTableWidget#queue_table QFrame#group_card QPushButton {{ background: {c['surface']}; padding: 1px 8px; }}
        QTableWidget#queue_table QToolButton {{ background: {c['elevated']}; padding: 3px 5px; }}
        QLabel#hub_drop {{ background: rgba(14, 17, 23, 0.86); color: #ffffff; font-size: 20px; font-weight: 600;
            border: 2px dashed {c['focus']}; border-radius: 16px; }}
        QLabel#hub_toast {{ background: {c['elevated']}; color: {c['text']}; border: 1px solid {c['focus']};
            border-radius: 10px; padding: 8px 14px; }}
        QFrame#hub_bar, QFrame#hub_footer {{ background: {c['surface']}; border: none;
            border-bottom: 1px solid {c['border']}; }}
        QFrame#hub_strip {{ background: {glass}; border: 1px solid rgba(110, 180, 255, 0.35); border-radius: 14px; }}
        QLabel#hub_studio_caption {{ color: {c['text_muted']}; letter-spacing: 2px; }}
        QFrame#hub_footer {{ border-top: 1px solid {c['border']}; border-bottom: none; }}
        QFrame#hub_inspector {{ background: {c['surface']}; border: none; border-left: 1px solid {c['border']}; }}
        QFrame#hub_bar QLabel, QFrame#hub_strip QLabel, QFrame#hub_footer QLabel,
        QFrame#hub_inspector QLabel {{ background: transparent; }}
        QLabel#hub_brand {{ color: {c['text']}; font-size: 15px; font-weight: 700; }}
        QLabel#hub_device, QLabel#hub_status {{ border: 1px solid {c['control_border']}; border-radius: 9px;
            padding: 1px 9px; }}
        QPushButton, QToolButton, QComboBox {{ min-height: 20px; padding: 2px 10px; }}
        QPushButton#hub_language {{ font-size: 15px; }}
        QPushButton#hub_start {{ background: {c['primary']}; border: 1px solid {c['primary_border']};
            color: #ffffff; font-weight: 700; }}
        QPushButton#hub_start:hover {{ background: {c['primary_hover']}; }}
        QToolButton {{ background: {c['elevated']}; border: 1px solid {c['control_border']}; border-radius: 6px;
            color: {c['text']}; }}
        QToolButton::menu-indicator {{ image: none; }}
        QComboBox {{ padding-right: 24px; }}
        QComboBox::drop-down {{ border: none; background: transparent; width: 22px; }}
        QComboBox::down-arrow {{ image: url({CHEVRON}); width: 12px; height: 12px; }}
        QPushButton[pill="true"] {{ background: transparent; border: 1px solid {c['control_border']};
            border-radius: 9px; padding: 0 9px; min-height: 17px; color: {c['text_muted']}; }}
        QPushButton[pill="true"]:checked {{ border-color: {c['focus']}; color: {c['focus']}; }}
        QProgressBar#hub_progress {{ background: {c['border']}; border: none; border-radius: 0;
            min-height: 3px; max-height: 3px; }}
        QProgressBar#hub_progress::chunk {{ background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
            stop:0 {theme.signal('cyan')}, stop:1 {theme.signal('violet')}); }}
        QPlainTextEdit#hub_log {{ background: {c['app_bg']}; border: none; border-top: 1px solid {c['border']}; }}
        """

    def _button(self, name: str, label: str, slot, primary: bool = False) -> QPushButton:
        button = QPushButton(label)
        button.setObjectName(name)
        button.setCursor(Qt.PointingHandCursor)
        button.clicked.connect(lambda _=False: slot())
        return button

    def _menu_button(self, name: str, label: str, entries) -> QToolButton:
        button = QToolButton()
        button.setObjectName(name)
        button.setText(label)
        button.setPopupMode(QToolButton.InstantPopup)
        button.setCursor(Qt.PointingHandCursor)
        menu = QMenu(button)
        for key, text, slot in entries:
            action = menu.addAction(text)
            action.setObjectName(f"action_{key}")
            action.triggered.connect(lambda _=False, run=slot: run())
        button.setMenu(menu)
        return button

    def _top_bar(self) -> QFrame:
        bar = QFrame()
        bar.setObjectName("hub_bar")
        bar.setFixedHeight(44)
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(14, 0, 10, 0)
        layout.setSpacing(10)
        emblem = QLabel()
        emblem.setObjectName("hub_emblem")
        emblem.setPixmap(icons.emblem(26, max(2.0, self.devicePixelRatioF())))
        layout.addWidget(emblem)
        brand = QLabel("Shadow AI Studio")
        brand.setObjectName("hub_brand")
        self.device = QLabel("")
        self.device.setObjectName("hub_device")
        self.device.setFont(theme.mono_font(11))
        self.status = QLabel("")
        self.status.setObjectName("hub_status")
        self.status.setFont(theme.mono_font(11))
        for widget in (self.device, self.status):
            widget.setFixedHeight(22)
        for widget in (brand, self.device, self.status):
            layout.addWidget(widget)
        layout.addStretch(1)
        language = self._button("hub_language", "EN / ខ្មែរ", self.app.toggle_language)
        language.ensurePolished()
        language.setMinimumWidth(language.sizeHint().width() + 18)  # Khmer glyphs are wider than their advance
        self.quota_button = QToolButton()
        self.quota_button.setObjectName("hub_quota")
        self.quota_button.setCursor(Qt.PointingHandCursor)
        self.quota_button.setPopupMode(QToolButton.InstantPopup)
        menu = QMenu(self.quota_button)
        holder = QWidgetAction(menu)
        self.quota_popup = QLabel("")
        self.quota_popup.setObjectName("hub_quota_popup")
        self.quota_popup.setMinimumWidth(260)
        self.quota_popup.setContentsMargins(10, 6, 10, 6)
        holder.setDefaultWidget(self.quota_popup)
        menu.addAction(holder)
        self.quota_button.setMenu(menu)
        layout.addWidget(self.quota_button)
        layout.addWidget(language)
        layout.addWidget(self._button("hub_settings", self.text["settings"], lambda: self.app.open_tool("settings")))
        return bar

    def _nav_bar(self) -> QFrame:
        bar = QFrame()
        bar.setObjectName("hub_nav")
        bar.setFixedHeight(42)
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(14, 0, 10, 0)
        layout.setSpacing(6)
        self.tab_buttons = []
        for index, name in enumerate(("STUDIO", "QUEUE", "OUTPUTS")):
            button = self._button(f"hub_tab_{name.lower()}", name, lambda i=index: self.show_tab(i))
            button.setCheckable(True)
            button.setProperty("tab", True)
            self.tab_buttons.append(button)
            layout.addWidget(button)
        layout.addStretch(1)
        layout.addWidget(self._button("hub_start", self.text["start"], self.start))
        layout.addWidget(self._button("hub_pause", self.text["pause"], self.pause_queue))
        layout.addWidget(self._button("hub_stop", self.text["stop"], self.stop_job))
        layout.addSpacing(10)
        self.output_button = self._menu_button("hub_output", "", [
            ("choose", self.text["choose"], self.choose_output), ("open", self.text["open"], self.open_output),
            ("forget", self.text["forget"], lambda: self.set_config(output_folder=""))])
        sidecars = self.output_button.menu().addAction(say("Also save subtitles (.srt)"))
        sidecars.setObjectName("action_sidecars")
        sidecars.setCheckable(True)
        sidecars.setChecked(self.config.sidecars)
        sidecars.toggled.connect(lambda on: self.set_config(sidecars=on))
        layout.addWidget(self.output_button)
        return bar

    def show_tab(self, index: int) -> None:
        self.app.hub_tab = index
        self.pages.setCurrentIndex(index)
        for number, button in enumerate(self.tab_buttons):
            button.setChecked(number == index)

    def _build_overlays(self) -> None:
        self.drop_overlay = QLabel(say("Drop videos or folders to add to queue"), self)
        self.drop_overlay.setObjectName("hub_drop")
        self.drop_overlay.setAlignment(Qt.AlignCenter)
        self.drop_overlay.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.drop_overlay.hide()
        self.toast_label = QLabel("", self)
        self.toast_label.setObjectName("hub_toast")
        self.toast_label.hide()
        self.toast_timer = QTimer(self)
        self.toast_timer.setSingleShot(True)
        self.toast_timer.timeout.connect(self.toast_label.hide)

    def toast(self, message: str) -> None:
        self.say(message)
        self.toast_label.setText(message)
        self.toast_label.adjustSize()
        self.toast_label.move((self.width() - self.toast_label.width()) // 2, self.height() - 92)
        self.toast_label.raise_()
        self.toast_label.show()
        self.toast_timer.start(5000)

    def dragEnterEvent(self, event) -> None:
        if not self.watch and any(url.isLocalFile() for url in event.mimeData().urls()):
            event.acceptProposedAction()
            self.drop_overlay.setGeometry(self.rect().adjusted(16, 16, -16, -16))
            self.drop_overlay.raise_()
            self.drop_overlay.show()

    def dragLeaveEvent(self, event) -> None:
        self.drop_overlay.hide()

    def dropEvent(self, event) -> None:
        self.drop_overlay.hide()
        paths = [Path(url.toLocalFile()) for url in event.mimeData().urls() if url.isLocalFile()]
        if paths and not self.watch:
            event.acceptProposedAction()
            self.add_paths(paths)

    def render_quota(self) -> None:
        found = self.quota()
        total = "∞" if found["total"] is None else f"{found['total']}%"
        shown = total if found["rows"] else "—"
        self.quota_button.setText(f"{say('Gemini Total')}: {shown} ▾")
        tone = badge(found)[1] if found["rows"] else None
        self.quota_button.setStyleSheet(f"color: {theme.signal(tone)};" if tone in ("mint", "amber", "coral") else "")
        self.quota_popup.setText(self.quota_table(found))

    def _action_strip(self) -> QFrame:
        strip = QFrame()
        strip.setObjectName("hub_strip")
        strip.setFixedHeight(46)
        layout = QHBoxLayout(strip)
        layout.setContentsMargins(14, 0, 10, 0)
        layout.setSpacing(8)
        caption = QLabel("STUDIO")
        caption.setObjectName("hub_studio_caption")
        caption.setFont(theme.mono_font(11))
        layout.addWidget(caption)
        layout.addSpacing(6)
        layout.addWidget(self._button("hub_batch", self.text["batch"], self.choose_folder))
        layout.addWidget(self._button("hub_health", self.text["health"], self.health_check))
        layout.addWidget(self._menu_button("hub_tools", self.text["tools"], [
            (key, label, lambda k=key: self.app.open_tool(k)) for key, label in TOOLS]))
        self.mode = QComboBox()
        self.mode.setObjectName("hub_output_mode")
        for value, label in (("full", "Dub + video"), ("dub", "Voice-over only"), ("subtitle", "Subtitles only")):
            self.mode.addItem(label, value)
        self.mode.setSizeAdjustPolicy(QComboBox.AdjustToContents)
        self.mode.setCurrentIndex(max(0, self.mode.findData(self.config.mode)))
        self.mode.currentIndexChanged.connect(lambda _: self.set_config(mode=self.mode.currentData()))
        layout.addWidget(self.mode)
        layout.addStretch(1)
        return strip

    @staticmethod
    def _fit(combo: QComboBox, characters: int) -> None:
        combo.setMinimumContentsLength(characters)
        combo.setSizeAdjustPolicy(QComboBox.AdjustToContents)

    def _footer(self) -> QFrame:
        footer = QFrame()
        footer.setObjectName("hub_footer")
        layout = QVBoxLayout(footer)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.progress = QProgressBar()
        self.progress.setObjectName("hub_progress")
        self.progress.setTextVisible(False)
        self.progress.setFixedHeight(3)
        layout.addWidget(self.progress)
        line = QWidget()
        line.setFixedHeight(29)
        row = QHBoxLayout(line)
        row.setContentsMargins(14, 0, 10, 0)
        self.summary = QLabel("")
        self.summary.setObjectName("hub_summary")
        self.summary.setFont(theme.mono_font(11))
        self.summary.setMinimumWidth(0)
        self.summary.setSizePolicy(self.summary.sizePolicy().horizontalPolicy().Ignored,
                                   self.summary.sizePolicy().verticalPolicy())
        row.addWidget(self.summary, 1)
        self.log_toggle = self._button("hub_log_toggle", "", self.toggle_terminal)
        self.log_toggle.setFont(theme.mono_font(11))
        self.log_toggle.setProperty("pill", True)
        row.addWidget(self.log_toggle)
        layout.addWidget(line)

        self.terminal = QWidget()
        self.terminal.setObjectName("hub_terminal")
        body = QVBoxLayout(self.terminal)
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(4)
        bar = QHBoxLayout()
        bar.setContentsMargins(14, 0, 10, 0)
        self.filters = QButtonGroup(self)
        for index, name in enumerate(FILTERS):
            pill = self._button(f"filter_{name.lower()}", name, self.render_logs)
            pill.setCheckable(True)
            pill.setChecked(index == 0)
            pill.setProperty("pill", True)
            self.filters.addButton(pill, index)
            bar.addWidget(pill)
        bar.addStretch(1)
        for name, label, slot in (
                ("hub_copy_logs", self.text["copy"],
                 lambda: QApplication.clipboard().setText(self.log_view.toPlainText())),
                ("hub_clear_logs", self.text["clear"], self.clear_logs),
                ("hub_open_output", self.text["folder"], self.open_output)):
            button = self._button(name, label, slot)
            button.setProperty("pill", True)
            bar.addWidget(button)
        body.addLayout(bar)
        self.log_view = QPlainTextEdit()
        self.log_view.setObjectName("hub_log")
        self.log_view.setReadOnly(True)
        self.log_view.setFont(theme.mono_font(10))
        body.addWidget(self.log_view, 1)
        self.terminal_open = False
        self.terminal.setFixedHeight(0)
        self.terminal.hide()
        layout.addWidget(self.terminal)
        self.terminal_slide = self._slide(self.terminal, b"slide_height", footer)
        return footer

    def _slide(self, target: QWidget, name: bytes, parent) -> QPropertyAnimation:
        """Animate a fixed width or height; a closed panel is hidden so it costs nothing."""
        set_size = target.setFixedWidth if name == b"slide_width" else target.setFixedHeight
        animation = QVariantAnimation(parent)
        animation.setDuration(SLIDE_MS)
        animation.setEasingCurve(QEasingCurve.OutCubic)
        animation.valueChanged.connect(lambda value: set_size(int(value)))
        animation.finished.connect(lambda: target.setVisible(animation.endValue() > 0))
        return animation

    def _run_slide(self, animation, target: QWidget, start: int, end: int) -> None:
        animation.stop()
        animation.setStartValue(start)
        animation.setEndValue(end)
        if end > 0:
            target.show()
        animation.start()

    def watch_only(self) -> None:
        """No controls that start or stop work, and the log open: this window follows another process's job."""
        self.watch = True
        for name in ("hub_start", "hub_pause", "hub_batch", "hub_stop", "queue_add", "queue_add_folder",
                     "queue_import", "queue_start", "queue_retry_failed", "queue_retry_selected", "queue_remove",
                     "queue_clear", "queue_top", "queue_up", "queue_down"):
            self.findChild(QPushButton, name).setEnabled(False)
        if not self.terminal_open:
            self.toggle_terminal()

    def toggle_terminal(self) -> None:
        self.terminal_open = not self.terminal_open
        height = self.terminal.height() if self.terminal.isVisible() else 0
        self._run_slide(self.terminal_slide, self.terminal, height, TERMINAL_HEIGHT if self.terminal_open else 0)
        self.render_footer()

    def close_drawer(self) -> None:
        if not self.selected:
            return
        self.drawer_open = False
        self.map.cards[self.selected].selected = False
        self.map.cards[self.selected].update()
        self._run_slide(self.drawer_slide, self.inspector, self.inspector.width(), 0)

    def _inspector(self) -> QFrame:
        panel = QFrame()
        panel.setObjectName("hub_inspector")
        frame = QVBoxLayout(panel)
        frame.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        content = QWidget()
        layout = QVBoxLayout(content)
        head = QHBoxLayout()
        self.inspector_title = QLabel("")
        self.inspector_title.setObjectName("inspector_title")
        self.inspector_title.setFont(theme.mono_font(13))
        head.addWidget(self.inspector_title, 1)
        head.addWidget(self._button("inspector_close", "×", self.close_drawer))
        layout.addLayout(head)
        self.inspector_info = QLabel("")
        self.inspector_info.setObjectName("inspector_info")
        self.inspector_info.setFont(theme.mono_font(10))
        self.inspector_info.setWordWrap(True)
        self.inspector_info.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(self.inspector_info)

        self.translator_box = QWidget()
        form = QFormLayout(self.translator_box)
        form.setContentsMargins(0, 0, 0, 0)
        form.setRowWrapPolicy(QFormLayout.WrapAllRows)
        self.translator_mode = self._combo("inspector_translator_mode", (("api", "Gemini API (Auto)"),
                                           ("web", "Gemini Web (Pro Bridge)")), "translator_mode")
        self.batch_size = QSpinBox()
        self.batch_size.setObjectName("inspector_batch_size")
        self.batch_size.setRange(20, 800)
        self.batch_size.setValue(self.config.batch_size)
        self.batch_size.valueChanged.connect(lambda value: self.set_config(batch_size=value))
        self.workers = QSpinBox()
        self.workers.setObjectName("inspector_workers")
        self.workers.setRange(1, 4)
        self.workers.setValue(self.config.workers)
        self.workers.valueChanged.connect(lambda value: self.set_config(workers=value))
        self.batch_status = QLabel("")
        self.batch_status.setObjectName("inspector_batches")
        self.batch_status.setWordWrap(True)
        for label, widget in (("Mode", self.translator_mode), ("Lines per request", self.batch_size),
                              ("Batches at once", self.workers), ("Progress", self.batch_status)):
            form.addRow(label, widget)
        self.quota_tier = QComboBox()
        self.quota_tier.setObjectName("inspector_quota_tier")
        for value, label in (("auto", "Automatic"), ("free", "Free tier"), ("tier1", "Tier 1 (paid)")):
            self.quota_tier.addItem(label, value)
        self._fit(self.quota_tier, 22)
        self.quota_tier.activated.connect(lambda _: self.set_quota_tier())
        self.quota_view = QLabel("")
        self.quota_view.setObjectName("inspector_quota")
        self.quota_view.setTextFormat(Qt.RichText)
        self.quota_view.setWordWrap(True)
        for label, widget in (("Quota tier", self.quota_tier), ("Quota left today (app's estimate)", self.quota_view)):
            form.addRow(label, widget)
        self.visual_hints = QCheckBox("Send frames to Gemini")
        self.visual_hints.setObjectName("inspector_visual_hints")
        self.visual_hints.setChecked(self.config.visual_hints)
        self.visual_hints.toggled.connect(lambda on: (self.set_config(visual_hints=on), self.render_inspector()))
        form.addRow(self.visual_hints)
        self.latency_button = self._button("hub_latency", "Check Gemini latency", self.check_latency)
        form.addRow(self.latency_button)
        self.web_box = QWidget()
        web = QVBoxLayout(self.web_box)
        web.setContentsMargins(0, 0, 0, 0)
        self.copy_button = self._button("web_copy", "Copy Compact Prompt", self.copy_batch)
        self.export_button = self._button("web_export", "Export All (.txt)", self.export_batches)
        self.paste = QPlainTextEdit()
        self.paste.setObjectName("web_paste")
        self.paste.setPlaceholderText("Gemini Web reply: id|khmer lines")
        self.paste.setFixedHeight(90)
        self.import_button = self._button("web_import", "Paste Reply && Merge", self.import_reply)
        self.web_result = QLabel("")
        self.web_result.setObjectName("web_result")
        self.web_result.setWordWrap(True)
        for widget in (self.copy_button, self.export_button,
                       self._button("web_open", "Open gemini.google.com", self.open_gemini),
                       self.paste, self.import_button, self.web_result):
            web.addWidget(widget)
        form.addRow(self.web_box)
        self.resume_button = self._button("translator_resume", "Resume dubbing", self.resume_job)
        form.addRow(self.resume_button)
        layout.addWidget(self.translator_box)

        self.voice_box = QWidget()
        form = QFormLayout(self.voice_box)
        form.setContentsMargins(0, 0, 0, 0)
        form.setRowWrapPolicy(QFormLayout.WrapAllRows)
        self.voice_mode = self._combo("inspector_voice_mode", (("design", "Voice Design"),
                                      ("clone", "Clone from Speaker Clip")), "voice_mode")
        self.style = QComboBox()
        self.style.setObjectName("inspector_style")
        self.style.setEditable(True)
        self.style.addItems(list(STYLES))
        self.style.setCurrentText(self.config.style)
        self.style.currentTextChanged.connect(lambda value: self.set_config(style=value.strip()))
        self.description = self._line("inspector_description", "description", "young woman, gentle voice")
        self.clip = self._line("inspector_clip", "clip", "a recording you may clone")
        self.clip_text = self._line("inspector_clip_text", "clip_text", "exact words in the clip (optional)")
        clip_row = QHBoxLayout()
        clip_row.addWidget(self.clip, 1)
        clip_row.addWidget(self._button("inspector_clip_choose", "…", self.choose_clip))
        self.cfg = QDoubleSpinBox()
        self.cfg.setObjectName("inspector_cfg")
        self.cfg.setRange(1.0, 5.0)
        self.cfg.setSingleStep(0.1)
        self.cfg.setValue(self.config.cfg_value)
        self.cfg.valueChanged.connect(lambda value: self.set_config(cfg_value=round(value, 2)))
        self.steps = QSpinBox()
        self.steps.setObjectName("inspector_steps")
        self.steps.setRange(4, 50)
        self.steps.setValue(self.config.inference_timesteps)
        self.steps.valueChanged.connect(lambda value: self.set_config(inference_timesteps=value))
        for label, widget in (("Voice Mode", self.voice_mode),
                              ("Voice design", self.description), ("Style / emotion", self.style),
                              ("Speaker clip", clip_row), ("Clip transcript", self.clip_text),
                              ("cfg_value", self.cfg), ("inference_timesteps", self.steps)):
            form.addRow(label, widget)
        self.cast_speaker = QComboBox()
        self.cast_speaker.setObjectName("cast_speaker")
        self._fit(self.cast_speaker, 22)
        self.cast_speaker.currentIndexChanged.connect(lambda _: self.render_cast())
        self.cast_preset = QComboBox()
        self.cast_preset.setObjectName("cast_preset")
        self.cast_preset.addItem("Automatic", "")
        for key, label in voice_cast.PRESET_LABELS.items():
            self.cast_preset.addItem(label, key)
        self._fit(self.cast_preset, 22)
        self.cast_preset.activated.connect(lambda _: self.set_preset())
        self.cast_play = self._button("cast_play", "Play actor's clip", self.play_clip)
        self.cast_note = QLabel("")
        self.cast_note.setObjectName("cast_note")
        self.cast_note.setWordWrap(True)
        self.clone_voices = QCheckBox("I may clone these actors")
        self.clone_voices.setObjectName("cast_clone")
        self.clone_voices.setChecked(self.config.clone_film_voices)
        self.clone_voices.toggled.connect(lambda on: self.set_config(clone_film_voices=on))
        for label, widget in (("Character", self.cast_speaker), ("Voice preset", self.cast_preset)):
            form.addRow(label, widget)
        for widget in (self.cast_play, self.cast_note, self.clone_voices):
            form.addRow(widget)
        # voices per character, remembered for reruns and later episodes
        self.cast_table = QLabel("")
        self.cast_table.setObjectName("cast_table")
        self.cast_table.setTextFormat(Qt.RichText)
        self.cast_table.setWordWrap(True)
        form.addRow(self.cast_table)
        self.bank_combos: dict[str, QComboBox] = {}
        for slot, label in (("primary_voice_id", "Bank voice"), ("angry", "When angry"), ("excited", "When excited"),
                            ("warm", "When warm"), ("fx", "Sound effect")):
            combo = QComboBox()
            combo.setObjectName(f"bank_{slot}")
            self._fit(combo, 22)
            combo.activated.connect(lambda _, name=slot: self.set_voice(name))
            self.bank_combos[slot] = combo
            form.addRow(label, combo)
        for name, label, slot in (("bank_play", "Play bank voice", self.play_bank),
                                  ("bank_import", "Import a voice…", self.import_voice),
                                  ("bank_revoice", "Re-voice this character", self.revoice)):
            button = self._button(name, label, slot)
            setattr(self, name, button)
            form.addRow(button)
        layout.addWidget(self.voice_box)
        self.node_actions: dict[str, QPushButton] = {}
        for key, label, slot in (("input", "Choose films…", self.choose_files),
                                 ("queue", "Add a folder of films…", self.choose_folder),
                                 ("folder", "Choose output folder…", self.choose_output),
                                 ("memory", "Open Subtitle Editor", lambda: self.app.open_tool("movie")),
                                 ("monitor", "Show terminal", self.show_terminal),
                                 ("output", "Open output folder", self.open_output),
                                 ("ready", "Open output folder", self.open_output)):
            button = self._button(f"inspector_action_{key}", label, slot)
            self.node_actions[key] = button
            layout.addWidget(button)
        layout.addStretch(1)
        scroll.setWidget(content)
        content.setFixedWidth(DRAWER_WIDTH - 2)
        frame.addWidget(scroll)
        self.inspector = panel
        self.drawer_open = False
        panel.setFixedWidth(0)
        panel.hide()
        self.drawer_slide = self._slide(panel, b"slide_width", self)
        return panel

    def _combo(self, name: str, options, key: str) -> QComboBox:
        combo = QComboBox()
        combo.setObjectName(name)
        for value, label in options:
            combo.addItem(label, value)
        self._fit(combo, 22)
        combo.setCurrentIndex(max(0, combo.findData(getattr(self.config, key))))
        combo.currentIndexChanged.connect(lambda _: self.set_config(**{key: combo.currentData()}))
        return combo

    def _line(self, name: str, key: str, hint: str) -> QLineEdit:
        line = QLineEdit(getattr(self.config, key))
        line.setObjectName(name)
        line.setPlaceholderText(hint)
        line.textChanged.connect(lambda value: self.set_config(**{key: value.strip()}))
        return line

    # --- translation ------------------------------------------------------------------------------
    def batch_counts(self) -> tuple[int, int, int]:
        """(finished batches, all batches, untranslated lines) of the shown film."""
        segments = self._read(self.job, "segments.json", [])
        size = (self.job or {}).get("params", {}).get("translate_batch") or self.config.batch_size
        groups = translation.batches(segments, int(size))
        return (sum(all(segments[i].get("km") for i in group) for group in groups), len(groups),
                sum(not segment.get("km") for segment in segments))

    def can_resume(self) -> bool:
        return bool(not self.watch and self.job and self.job["status"] == "paused")

    def ready_to_dub(self) -> bool:
        """A paused film with nothing left to translate: START carries on with it."""
        if not (self.can_resume() and self.job.get("stage") == "translate"):
            return False
        _, total, left = self.batch_counts()
        return bool(total) and not left

    def start(self) -> None:
        if self.ready_to_dub():
            self.resume_job()
        elif queue_state.load()["held"] and any(job["status"] in ("queued", "paused") for job in self.queue_tab.jobs):
            self.start_queue()
        else:
            self.choose_files()

    def resume_job(self) -> None:
        if self.can_resume():
            self.app.api.send("POST", f"/jobs/{self.job['id']}/resume", self.config.translate_params(),
                              ok=lambda _: self.refresh(), fail=self.app.notify_error, owner=self)

    def _export(self, use) -> None:
        if not self.job:
            self.app.notify_error("No film yet: run one until translation first")
            return
        self.app.api.send("POST", f"/movie/{self.job['id']}/web/export", {"translate_batch": self.config.batch_size},
                          ok=lambda reply: use(reply["prompts"]), fail=self.app.notify_error, owner=self)

    def copy_batch(self) -> None:
        def copy(prompts):
            if not prompts:
                self.web_result.setText(say("Every line is translated."))
                return
            QApplication.clipboard().setText(prompts[0])
            self.web_result.setText(f"Copied. {len(prompts)} batch(es) left. Paste it into Gemini, then paste "
                                    "the reply here.")

        self._export(copy)

    def export_batches(self) -> None:
        def save(prompts):
            if not prompts:
                self.web_result.setText(say("Every line is translated."))
                return
            path, _ = QFileDialog.getSaveFileName(self, "Export prompts",
                                                  str(Path.home() / "gemini_batches.txt"), "Text (*.txt)")
            if path:
                Path(path).write_text(("\n" + "=" * 60 + "\n\n").join(prompts), encoding="utf-8")
                self.web_result.setText(f"Saved {len(prompts)} batch(es). Paste them one at a time.")

        self._export(save)

    def open_gemini(self) -> None:
        QDesktopServices.openUrl(QUrl("https://gemini.google.com"))

    def import_reply(self) -> None:
        if not self.job or self.watch:
            return
        body = {"reply": self.paste.toPlainText(), "translate_batch": self.config.batch_size}

        def imported(report):
            notes = [f"Imported {report['imported']} lines; {report['untranslated']} left."]
            for label, ids in (("Missing", report["missing"]), ("Rejected", list(report["rejected"])),
                               ("Unknown IDs", report["unknown"]), ("Repeated IDs", report["duplicate"])):
                if ids:
                    notes.append(f"{label}: {', '.join(map(str, ids[:12]))}{'…' if len(ids) > 12 else ''}")
            self.web_result.setText("\n".join(notes))
            self.paste.clear()
            self.refresh()

        def failed(message):
            self.web_result.setText(str(message))

        self.app.api.send("POST", f"/movie/{self.job['id']}/web/import", body, ok=imported, fail=failed, owner=self)

    @staticmethod
    def _fit_height(label: QLabel) -> None:
        width = label.width() if label.isVisible() and label.width() > 60 else DRAWER_WIDTH - 48
        label.setContentsMargins(0, 2, 0, 4)
        label.setMinimumHeight(max(label.heightForWidth(width), label.fontMetrics().height()) + 6)

    def render_translator(self) -> None:
        done, total, left = self.batch_counts()
        note = (self.job or {}).get("message") or ""
        retry = note.split(" · ", 2)[2] if note.startswith("batch ") and note.count(" · ") > 1 else ""
        text = say(f"{done}/{total} batches cached · {left} lines left" if total else "No transcript yet")
        self.batch_status.setText(text + (f"\n{retry}" if retry else ""))
        self._fit_height(self.batch_status)
        from shadow import quota

        self.quota_tier.setCurrentIndex(max(0, self.quota_tier.findData(quota.chosen_tier())))
        self.quota_view.setText(self.quota_table(self.quota()))
        self._fit_height(self.quota_view)
        web = self.config.translator_mode == "web"
        self.web_box.setVisible(web)
        self.latency_button.setVisible(not web)
        stopped = bool(self.job) and self.job["status"] not in (*ACTIVE, "queued")
        for button in (self.copy_button, self.export_button, self.import_button):
            button.setEnabled(stopped and bool(total) and not self.watch)
        self.resume_button.setEnabled(self.can_resume())

    def set_quota_tier(self) -> None:
        from shadow import quota

        quota.set_tier(self.quota_tier.currentData())
        self.render_state()

    # --- character voices -------------------------------------------------------------------------
    def render_cast(self) -> None:
        profiles = self._read(self.job, "speakers.json", {})
        cast = self._read(self.job, "voice_cast.json", {"speakers": {}, "similar": []})
        names = sorted(profiles, key=lambda n: (len(n), n))
        if names != [self.cast_speaker.itemData(i) for i in range(self.cast_speaker.count())]:
            self.cast_speaker.blockSignals(True)
            self.cast_speaker.clear()
            for name in names:
                self.cast_speaker.addItem(profiles[name].get("name") or name, name)
            self.cast_speaker.blockSignals(False)
        speaker = self.cast_speaker.currentData()
        self.cast_preset.setCurrentIndex(max(0, self.cast_preset.findData(profiles.get(speaker, {}).get("preset", ""))))
        stopped = bool(self.job) and self.job["status"] not in (*ACTIVE, "queued") and not self.watch
        self.cast_preset.setEnabled(stopped and bool(speaker))
        self.cast_play.setEnabled(bool(cast["speakers"].get(speaker, {}).get("reference")))
        alike = [next(n for n in pair["speakers"] if n != speaker) for pair in cast["similar"]
                 if speaker in pair["speakers"]]
        self.cast_note.setText(f"Sounds like {', '.join(alike[:4])}: merge them in Review, or give them "
                               "different presets." if alike else "" if names else say("No characters yet"))
        self.render_bank()

    def _memory(self) -> tuple[str, str]:
        """(project, remembered character) of the speaker shown, empty when there is no film."""
        speaker = self.cast_speaker.currentData()
        if not self.job or not speaker:
            return "", ""
        cast = self._read(self.job, "voice_cast.json", {}).get("speakers", {})
        return voice_memory.project(self.job["params"]), cast.get(speaker, {}).get("memory_id") or speaker

    def render_bank(self) -> None:
        project, character = self._memory()
        bank = voice_bank.voices()
        entry = voice_memory.load(project).get(character, {}) if project else {}
        for slot, combo in self.bank_combos.items():
            if slot == "fx":
                options = [(say(label), key) for key, label in (("", "Automatic"), ("phone", "Telephone"),
                           ("pa_reverb", "Loudspeaker hall"), ("indoor_warm", "Room"))]
                value = entry.get("fx", "")
            else:
                first = "Automatic" if slot == "primary_voice_id" else "Same as usual"
                options = [(say(first), "")] + [(voice["name"], key) for key, voice in bank.items()]
                value = (entry.get(slot, "") if slot == "primary_voice_id"
                         else entry.get("emotions", {}).get(slot, ""))
            if [combo.itemData(i) for i in range(combo.count())] != [key for _, key in options]:
                combo.clear()
                for label, key in options:
                    combo.addItem(label, key)
            combo.setCurrentIndex(max(0, combo.findData(value)))
            combo.setEnabled(bool(project) and not self.watch)
        chosen = voice_bank.get(entry.get("primary_voice_id"))
        self.bank_play.setEnabled(bool(chosen and chosen["file"].is_file()))
        self.bank_revoice.setEnabled(bool(project) and not self.watch and self.job["status"] not in (*ACTIVE, "queued"))
        self.cast_table.setText(self.cast_summary(project, bank))

    def cast_summary(self, project: str, bank: dict) -> str:
        segments = self._read(self.job, "segments.json", []) if project else []
        if not segments:
            return ""
        cast = self._read(self.job, "voice_cast.json", {}).get("speakers", {})
        memory, counts = voice_memory.load(project), {}
        for segment in segments:
            counts[segment.get("speaker", "S1")] = counts.get(segment.get("speaker", "S1"), 0) + 1
        rows = []
        for speaker, lines in sorted(counts.items(), key=lambda item: -item[1]):
            entry = memory.get(cast.get(speaker, {}).get("memory_id") or speaker, {})
            voice = bank.get(entry.get("primary_voice_id"), {}).get("name") or say("Automatic")
            age = (entry.get("gender_age") or "").replace("_", " ")
            rows.append(f"<tr><td>{escape(entry.get('display_name') or speaker)}<br><small>{escape(age)} · "
                        f"{escape(voice)}</small></td><td align='right'>{lines}</td></tr>")
        return f"<table width='100%' cellspacing='2'>{''.join(rows)}</table>"

    def set_voice(self, slot: str) -> None:
        project, character = self._memory()
        if not project:
            return
        value = self.bank_combos[slot].currentData()
        change = {slot: value} if slot in ("primary_voice_id", "fx") else {"emotions": {slot: value}}
        voice_memory.update(project, character, **change)
        self.render_state()

    def play_bank(self) -> None:
        if voice := voice_bank.get(self.bank_combos["primary_voice_id"].currentData()):
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(voice["file"])))

    def import_voice(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, say("Choose a 3 to 8 second recording"), "",
                                              "Audio (*.wav *.mp3 *.m4a *.flac)")
        if not path:
            return
        name, ok = QInputDialog.getText(self, say("Import a voice…"), say("Voice name"), text=Path(path).stem)
        if not ok:
            return
        age, ok = QInputDialog.getItem(self, say("Import a voice…"), say("Age and sex"),
                                       list(gemini.ARCHETYPES), 0, False)
        if not ok:
            return
        allowed = QMessageBox.question(self, say("Import a voice…"),
                                       say("Do you have permission from this person to use their voice?"))
        try:
            voice_bank.add(Path(path), name, age, permission=allowed == QMessageBox.Yes)
        except (ValueError, RuntimeError, OSError) as error:
            self.app.notify_error(str(error))
        self.render_state()

    def revoice(self) -> None:
        speaker = self.cast_speaker.currentData()
        if not self.job or not speaker or self.job["status"] in (*ACTIVE, "queued"):
            return
        from shadow import config as paths

        voice_memory.revoice(paths.JOBS / self.job["id"], speaker)
        action = "resume" if self.job["status"] == "paused" else "retry"
        self.app.api.send("POST", f"/jobs/{self.job['id']}/{action}", {}, ok=lambda _: self.refresh(),
                          fail=self.app.notify_error, owner=self)

    def set_preset(self) -> None:
        if self.job and (speaker := self.cast_speaker.currentData()):
            self.app.api.send("PATCH", f"/movie/{self.job['id']}/speakers/{speaker}",
                              {"preset": self.cast_preset.currentData()}, ok=lambda _: self.refresh(),
                              fail=self.app.notify_error, owner=self)

    def play_clip(self) -> None:
        from shadow import config as paths

        clip = paths.JOBS / self.job["id"] / "voice_cast" / f"{self.cast_speaker.currentData()}.wav"
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(clip)))

    # --- actions ----------------------------------------------------------------------------------
    def set_config(self, **changes) -> None:
        for key, value in changes.items():
            setattr(self.config, key, value)
        self.config.save(self.app.settings)
        self.render_state()

    def inspect(self, key: str) -> None:
        if self.selected:
            self.map.cards[self.selected].selected = False
            self.map.cards[self.selected].update()
        self.show_tab(0)
        self.selected = key
        self.map.cards[key].selected = True
        self.translator_box.setVisible(key == "translator")
        self.voice_box.setVisible(key == "voice")
        for name, button in self.node_actions.items():
            button.setVisible(name == key)
        if not self.drawer_open:
            self.drawer_open = True
            width = self.inspector.width() if self.inspector.isVisible() else 0
            self._run_slide(self.drawer_slide, self.inspector, width, DRAWER_WIDTH)
        self.render_inspector()

    def show_terminal(self) -> None:
        if not self.terminal_open:
            self.toggle_terminal()

    def say(self, message: str) -> None:
        """The window's notices appear on the terminal bar."""
        self.message = message
        self.render_footer()

    def choose_files(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(self, say("Choose films"), str(Path.home()),
                                                "Video (*.mp4 *.mkv *.mov *.avi *.webm *.m4v)")
        self.queue([Path(path) for path in paths])

    def folder_dialog(self) -> QFileDialog:
        """The system's own dialog picks one folder only; this one takes several."""
        dialog = QFileDialog(self, say("Folders of films"), str(Path.home()))
        dialog.setOption(QFileDialog.DontUseNativeDialog, True)
        dialog.setFileMode(QFileDialog.Directory)
        for view in dialog.findChildren(QAbstractItemView):
            if view.objectName() in ("listView", "treeView"):
                view.setSelectionMode(QAbstractItemView.ExtendedSelection)
        return dialog

    def choose_folder(self) -> None:
        dialog = self.folder_dialog()
        if dialog.exec():
            self.add_paths([Path(path) for path in dialog.selectedFiles()])

    def choose_list(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, say("Import List (.txt)"), str(Path.home()), "Text (*.txt)")
        if path:
            self.import_list(Path(path))

    def import_list(self, listing: Path) -> None:
        """One video or folder path per line."""
        lines = listing.read_text(encoding="utf-8-sig", errors="replace").splitlines()
        paths = [Path(line.strip().strip('"')).expanduser() for line in lines if line.strip()]
        self.add_paths([p if p.is_absolute() else listing.parent / p for p in paths])

    @staticmethod
    def scan(paths: list[Path]) -> list[tuple[Path, str, str]]:
        """(video, its folder to mirror, the folder it is grouped under) for everything among `paths`."""
        found: list[tuple[Path, str, str]] = []
        for path in paths:
            if path.is_dir():
                root = path.resolve()
                for child in sorted(root.rglob("*"), key=lambda p: natural(p.relative_to(root).as_posix())):
                    inside = child.relative_to(root)
                    if (child.is_file() and child.suffix.lower() in VIDEO_SUFFIXES
                            and not any(part.startswith(".") for part in inside.parts)):
                        found.append((child, (Path(root.name) / inside.parent).as_posix(), str(root)))
            elif path.is_file() and path.suffix.lower() in VIDEO_SUFFIXES:
                parent = path.resolve().parent
                found.append((path, parent.name, str(parent)))
        return found

    def add_paths(self, paths: list[Path]) -> None:
        found = self.scan(paths)
        if not found:
            self.toast(say("No videos found"))
            return
        self.queue([source for source, _, _ in found], [(sub, group) for _, sub, group in found])

    def choose_output(self) -> None:
        if folder := QFileDialog.getExistingDirectory(self, self.text["output"], str(Path.home())):
            self.set_config(output_folder=folder)

    def choose_clip(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Speaker clip", str(Path.home()), "Audio (*.wav *.mp3 *.m4a *.flac)")
        if path:
            self.clip.setText(path)

    def ask_output(self) -> bool:
        """One folder for every finished film, asked once. Cancelling adds nothing."""
        if not self.config.output_folder:
            self.choose_output()
        if not self.config.output_folder:
            self.toast(say("Choose where finished videos go, then add them again"))
        return bool(self.config.output_folder)

    def queue(self, sources: list[Path], places: list[tuple[str, str]] | None = None) -> None:
        if not sources or self.watch or not self.ask_output():
            return
        config = HubConfig(**vars(self.config))  # later changes must not alter queued films
        if places is None:
            places = [(Path(s).resolve().parent.name, str(Path(s).resolve().parent)) for s in sources]

        def work():
            clip = ""
            if config.voice_mode == "clone":
                if not config.clip or not Path(config.clip).is_file():
                    raise ValueError("Choose a speaker clip in the Voice Router first")
                clip = self.app.api.upload_now(Path(config.clip))
            state = queue_state.load()
            jobs = [j for j in self.app.api.request("GET", "/jobs", query={"limit": 500})
                    if j["type"] == "movie" and j["id"] not in state["hidden"]]
            taken = {}
            for job in jobs:
                if job["status"] in ("failed", "cancelled") or (job["status"] == "completed"
                                                                and not state["skip_finished"]):
                    continue
                params = job["params"]
                if params.get("source"):
                    taken[params["source"]] = True
                else:  # queued before the source was recorded
                    size = state["info"].get(params.get("input"), {}).get("size")
                    taken[(Path(params.get("input", "")).name, size)] = True
            if not any(j["status"] in ("queued", "paused") for j in jobs):
                queue_state.save(held=False, only_groups=[])
            created, duplicates, unreadable = [], 0, 0
            for source, (subfolder, group) in zip(sources, places):
                source = Path(source).resolve()
                key = (source.name, source.stat().st_size)
                film = {"source": str(source), "source_name": source.name, "subfolder": subfolder, "group": group}
                done = state["skip_finished"] and config.output_folder \
                    and deliver.target(film, config.output_folder).is_file()
                if str(source) in taken or key in taken or done:
                    duplicates += 1
                    continue
                info = queue_state.video_info(source)
                if info.get("problem"):
                    unreadable += 1
                    continue
                path = self.app.api.upload_now(source)
                queue_state.remember(path, info)
                name = queue_state.series_name(group)
                params = {**config.job_params(path, clip), **reference.settings(name), **film, "series": name,
                          "output_root": config.output_folder, "sidecars": config.sidecars}
                created.append(self.app.api.request("POST", "/jobs", body={"type": "movie", "params": params})["id"])
                taken[str(source)] = True
            return created, duplicates, unreadable

        def queued(result):
            ids, duplicates, unreadable = result
            self.watching.update(ids)
            note = [f"{say('Added')} {len(ids)} {say('videos')}"]
            if duplicates:
                note.append(f"{duplicates} {say('duplicates skipped')}")
            if unreadable:
                note.append(f"{unreadable} {say('unreadable')}")
            self.toast(" · ".join(note))
            self.refresh()

        self.app.api.run(work, queued, self.app.notify_error, self)

    # --- groups -------------------------------------------------------------------------------
    def start_group(self, group: str) -> None:
        """Run this folder's films, and any other folder already started, and nothing else."""
        if self.watch:
            return
        state = queue_state.load()
        chosen = [*state["only_groups"]] if not state["held"] else []
        queue_state.save(held=False, only_groups=sorted({*chosen, group}))
        for job in self.queue_tab.jobs:
            if job["status"] == "paused" and queue_state.group_of(job) == group:
                self._post(job["id"], "resume")
        self.refresh()

    def export_reference(self, group: str, destination: Path | None = None) -> None:
        name = queue_state.series_name(group)
        if not reference.active(name):
            self.app.notify_error("This folder has no reference yet: finish one episode first")
            return
        if destination is None:
            chosen, _ = QFileDialog.getSaveFileName(self, say("Export Reference"),
                                                    str(Path.home() / f"{name}{reference.SUFFIX}"),
                                                    "Reference (*.json)")
            if not chosen:
                return
            destination = Path(chosen)
        settings = self.config.job_params("")
        reference.export(name, destination, settings)
        self.toast(say("Reference saved"))

    def select_reference(self, group: str, source: Path | None = None) -> None:
        if source is None:
            chosen, _ = QFileDialog.getOpenFileName(self, say("Select Reference File"), str(Path.home()),
                                                    "Reference (*.json)")
            if not chosen:
                return
            source = Path(chosen)
        if any(j["status"] in RUNNING and queue_state.group_of(j) == group for j in self.queue_tab.jobs):
            self.app.notify_error("Stop this folder's running episode before changing its reference")
            return
        try:
            reference.load(source, queue_state.series_name(group))
        except (OSError, ValueError) as error:
            self.app.notify_error(str(error))
            return
        self.toast(say("Reference applied"))
        self.queue_tab.fill()

    def open_group_output(self, group: str) -> None:
        jobs = [j for j in self.queue_tab.jobs if queue_state.group_of(j) == group]
        root = (jobs and jobs[0]["params"].get("output_root")) or self.config.output_folder
        if not root:
            self.app.notify_error("Choose an output folder first (Output, top right)")
            return
        folder = Path(root) / (Path(group).name if group else "")
        folder.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))

    def _post(self, job_id: str, action: str) -> None:
        self.app.api.send("POST", f"/jobs/{job_id}/{action}", {}, ok=lambda _: self.refresh(),
                          fail=self.app.notify_error, owner=self)

    def start_queue(self) -> None:
        if self.watch:
            return
        stopped = queue_state.load()["paused_by_queue"]
        queue_state.save(held=False, paused_by_queue=[], only_groups=[])
        for job in self.queue_tab.jobs:  # other paused films are resumed from their own row
            if job["status"] == "paused" and job["id"] in stopped:
                if self.job and job["id"] == self.job["id"]:
                    self.app.api.send("POST", f"/jobs/{job['id']}/resume", self.config.translate_params(),
                                      ok=lambda _: self.refresh(), fail=self.app.notify_error, owner=self)
                else:
                    self._post(job["id"], "resume")
        self.refresh()

    def pause_queue(self) -> None:
        """Pause the running film at its next safe point and start no other."""
        if self.watch:
            return
        queue_state.save(held=True)
        if self.job and self.job["status"] in ("preparing", "running"):
            queue_state.save(paused_by_queue=[self.job["id"]])
            self._post(self.job["id"], "pause")
        self.toast(say("Queue paused"))
        self.queue_tab.fill()

    def stop_job(self) -> None:
        """Cancel the film on screen and hold the rest until START."""
        if self.job and self.job["status"] in (*ACTIVE, "queued"):
            queue_state.save(held=True)
            self._post(self.job["id"], "cancel")

    def check_latency(self) -> None:
        account = next((a for a in self.accounts if a.get("enabled", True)), None)
        if account is None:
            self.app.notify_error("Add a Gemini key first (Gemini Keys)")
            return
        started = time.monotonic()
        self.app.api.send("POST", f"/gemini/accounts/{account['id']}/test", owner=self, fail=self.app.notify_error,
                          ok=lambda _: self._measured(time.monotonic() - started))

    def _measured(self, seconds: float) -> None:
        self.latency_ms = int(seconds * 1000)
        self.app.notify(f"Gemini answered in {self.latency_ms} ms")

    def open_output(self) -> None:
        from shadow import config as paths

        folder = self.config.output_folder
        if not folder:  # the film's own folder when there is one, not the list of every run
            done = self.last_done
            found = next(paths.OUTPUTS.glob(f"*-{done['id']}"), None) if done else None
            folder = str(found or paths.OUTPUTS)
        QDesktopServices.openUrl(QUrl.fromLocalFile(folder))

    # --- finished films ---------------------------------------------------------------------------
    def open_file(self, path: Path | None) -> None:
        if path and Path(path).exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))
        else:
            self.app.notify_error("The file is no longer there")

    def play(self, job: dict) -> None:
        folder = output_folder(job)
        self.open_file(folder and newest(folder, "movie_khmer", ".mp4"))

    def reveal(self, job: dict) -> None:
        folder = output_folder(job)
        video = folder and newest(folder, "movie_khmer", ".mp4")
        if video and sys.platform == "darwin":
            subprocess.Popen(["open", "-R", str(video)])
        else:
            self.open_file(folder)

    def redub(self, job: dict) -> None:
        """Voice every line again from the saved translation. Gemini is not asked."""
        from shadow import config as paths

        folder = paths.JOBS / job["id"]
        if self.watch or not (folder / "segments.json").is_file():
            self.app.notify_error("This film's working files are gone, so it cannot be re-voiced")
            return
        voice_memory.revoice(folder, None)
        self.watching.add(job["id"])
        self._post(job["id"], "retry")
        self.toast(say("Re-voicing queued"))

    def clear_logs(self) -> None:
        self._cleared_at = max((row.get("ts", 0) for row in self.log_rows), default=self._cleared_at)
        self.render_logs()

    # --- data -------------------------------------------------------------------------------------
    def health_check(self) -> None:
        self.ffmpeg = ffmpeg_version()
        api = self.app.api
        api.get("/models", self.apply_models, self.app.notify_error, self)
        api.get("/gemini/accounts", self.apply_accounts, self.app.notify_error, self)
        api.get("/hardware", self.apply_hardware, self.app.notify_error, self)
        self.refresh()

    def refresh(self) -> None:
        self.app.api.get("/jobs", self.apply_jobs, lambda _: None, self, limit=500)

    def apply_models(self, models) -> None:
        self.models = {model["id"]: model for model in models or []}
        self.render_state()

    def apply_accounts(self, data) -> None:
        self.accounts = data.get("accounts", []) if isinstance(data, dict) else list(data or [])
        self.render_state()

    def apply_hardware(self, data) -> None:
        self.hardware = (data or {}).get("hardware", {})
        self.render_state()

    def apply_jobs(self, rows) -> None:
        every = [job for job in rows or [] if job.get("type") == "movie"]
        hidden = set(queue_state.load()["hidden"])
        movies = [job for job in every if job["id"] not in hidden or job["status"] in ACTIVE]
        for job in movies:
            if job["id"] in self.watching and job["status"] == "completed":
                self.watching.discard(job["id"])
                self.export(job)
        active = [job for job in movies if job["status"] in ACTIVE]
        queued = waiting_order([job for job in movies if job["status"] == "queued"])
        self.job = (active or queued or movies or [None])[0]
        self.queued, self.movies = len(queued), len(movies)
        self.last_done = next((job for job in movies if job["status"] == "completed"), None)
        done = sum(job["status"] == "completed" for job in movies)
        self.position = (min(len(movies), done + 1), len(movies))
        self.queue_tab.apply(movies)
        self.outputs_tab.apply(movies)
        self.outputs_tab.measure()
        self.queue_tab.inspect_missing()
        self.tab_buttons[1].setText(f"{say('QUEUE')} ({len(self.queue_tab.jobs)})")
        self.tab_buttons[2].setText(f"{say('OUTPUTS')} ({len(self.outputs_tab.films)})")
        self.render_state()
        if self.job:
            job_id = self.job["id"]
            self.app.api.get(f"/jobs/{job_id}/logs", self.apply_logs, lambda _: None, self, limit=300)

    def export(self, job: dict) -> None:
        """A film queued before an output folder was chosen is saved there when it finishes."""
        folder = self.config.output_folder
        if not folder or job["id"] in self.exported or job["params"].get("output_root"):
            return  # a job that knows its folder saves itself
        self.exported.add(job["id"])
        self.app.api.run(lambda: deliver.deliver(job["id"], job["params"], folder, self.config.sidecars),
                         lambda made: self.app.notify(f"Saved {len(made)} files to {folder}"),
                         self.app.notify_error)

    def apply_logs(self, rows) -> None:
        self.log_rows = list(rows or [])
        self.render_logs()

    # --- rendering --------------------------------------------------------------------------------
    def installed(self, model_id: str) -> bool:
        return bool(self.models.get(model_id, {}).get("installed"))

    def gemini_ready(self) -> bool:
        return any(account.get("enabled", True) for account in self.accounts)

    def quota(self) -> dict:
        """The app's estimate of what the first Gemini key has left today."""
        from shadow import gemini, quota

        try:
            return quota.summary(gemini.first_key())
        except Exception:  # no readable key store: show nothing rather than a number
            return {"total": 0, "status": "", "tier": "free", "active": "", "rows": []}

    def quota_table(self, found: dict) -> str:
        if not found["rows"]:
            return say("No models listed yet")
        cells = []
        for row in found["rows"]:
            limit = "∞" if row["limit"] is None else str(row["limit"])
            left = "∞" if row["percent"] is None else f"{row['percent']}%"
            name = row["model"].removeprefix("gemini-").removesuffix("-preview")
            cells.append(f"<tr><td>{name}<br><small>{row['status']} · {row['used']}/{limit}</small></td>"
                         f"<td align='right'>{left}</td></tr>")
        total = "∞" if found["total"] is None else f"{found['total']}%"
        cells.append(f"<tr><td><b>{say('Total')}</b></td><td align='right'><b>{total}</b></td></tr>")
        return f"<table width='100%' cellspacing='2'>{''.join(cells)}</table>"

    def node_states(self) -> dict[str, tuple[str, str]]:
        states = self._stage_states()
        state = states["translator"][0]
        card = self.map.cards["translator"] if hasattr(self, "map") else None
        if card:
            card.tone = None
        if state not in ("running", "error", "missing") and (found := self.quota())["rows"]:
            text, tone = badge(found)
            states["translator"] = (state, text)
            if card:
                card.tone = tone
        return states

    def _stage_states(self) -> dict[str, tuple[str, str]]:
        """(state, one short status line) for every node, from what is installed and what the job is doing."""
        version = f"READY · {self.ffmpeg}" if self.ffmpeg else "MISSING"
        states = {"input": ("idle", "NO FILE"), "output": ("idle", "WAITING")}
        for key in ("ffmpeg", "mux"):
            states[key] = ("ready" if self.ffmpeg else "missing", version)
        for key, model_id in NODE_MODEL.items():
            label = ("sep-uvr · CPU" if key == "separator"
                     else f"READY · {asr_engine()[1]}" if key == "asr" else "READY · CPU")
            states[key] = ("ready", label) if self.installed(model_id) else ("missing", "MISSING")
        states["translator"] = ("ready", "READY") if self.gemini_ready() else ("missing", "NO KEY")
        states["voice"] = (("ready", f"48kHz · {device_name(self.hardware)}")
                           if self.installed("tts-voxcpm2") else ("missing", "NOT INSTALLED"))
        folder = Path(self.config.output_folder).name if self.config.output_folder else "NOT CHOSEN"
        states["folder"] = ("ready", self._short(folder, "CUSTOM FOLDER"))
        states["queue"] = ("ready" if self.queued else "idle", f"{self.queued} QUEUED")
        states["memory"] = ("ready" if self.movies else "idle",
                            f"{self.movies} FILM{'' if self.movies == 1 else 'S'}")
        states["monitor"] = ("idle", "IDLE")
        states["ready"] = ("idle", "WAITING")
        job = self.job
        if not job:
            return states
        if job["status"] in ACTIVE:
            states["monitor"] = ("ready", "WATCHING")
        current = STAGE_NODE.get(job.get("stage") or "", "input")
        status = job["status"]
        if status in (*ACTIVE, "failed", "paused", "completed"):
            reached = len(ORDER) if status == "completed" else ORDER.index(current)
            reused = self.reused_stages(job)
            for key in ORDER[:reached]:
                stages = ENGINES[key][1]
                detail = states[key][1]
                if stages:
                    detail = "CACHED" if reused.issuperset(stages) else "DONE"
                states[key] = ("done", detail)
            if status in ACTIVE:
                batch = re.match(r"batch (\d+/\d+) · (\dx)", job.get("message") or "")
                doing = DOING.get(job.get("stage"), ("STARTING",))[0]
                if current == "translator" and batch:  # a short film goes to Gemini in one request
                    doing = f"1-SHOT · {batch[1]}" if batch[1].endswith("/1") else f"BATCH {batch[1]} · {batch[2]}"
                states[current] = ("running", doing)
            elif status in ("failed", "paused"):
                states[current] = ("error", status.upper())
        path = Path(job["params"]["input"])
        states["input"] = ("idle" if status == "queued" else states["input"][0],
                           self._short(path.name, f"{path.suffix[1:].upper()} SELECTED"))
        if status == "completed":
            states["output"] = ("done", "COMPLETE")
            states["ready"] = ("done", "FINAL READY")
        return states

    def reused_stages(self, job: dict) -> set[str]:
        """Stages of this job that were copied from an earlier job on the same film."""
        from shadow import jobs

        try:
            rows = jobs.logs(job["id"], search="reused the result")
        except Exception:  # no job database yet: nothing to call cached
            return set()
        return {row["message"].split(":", 1)[0] for row in rows}

    def _short(self, text: str, otherwise: str) -> str:
        """A name is shown in full or not at all; the hover preview always has the whole of it."""
        space = self.map.cards["input"].width() if hasattr(self, "map") else 0
        fits = QFontMetrics(status_font()).horizontalAdvance(text) <= max(space, 180) - TEXT_SPACE - 9
        return text if fits else otherwise

    def stage_fraction(self) -> float | None:
        """The running stage's own progress, when the pipeline reports it."""
        message = (self.job or {}).get("message") or ""
        if (batch := re.match(r"batch (\d+)/(\d+)", message)) and self.job.get("stage") == "translate":
            return int(batch[1]) / max(int(batch[2]), 1)
        match = re.fullmatch(r"(\w+) (\d+)%", message)
        return int(match[2]) / 100 if match and match[1] == self.job.get("stage") else None

    def render_state(self) -> None:
        if not hasattr(self, "map"):
            return
        for key, title in TITLES.items():
            self.map.cards[key].title = say(title)
        fraction = self.stage_fraction()
        for key, (state, detail) in self.node_states().items():
            self.map.cards[key].fraction = fraction if state == "running" else None
            self.map.set_state(key, state, say(detail))
        busy = bool(self.job and self.job["status"] in ACTIVE)
        device = device_name(self.hardware)
        if busy:  # one pill: the device, with memory in use while a film is processed
            memory = psutil.virtual_memory()
            if device == "MPS" and (load := gpu_sample().get("utilization_pct")) is not None:
                device = f"MPS {load:.0f}%"
            device = f"RAM {(memory.total - memory.available) / 2**30:.1f}/{memory.total / 2**30:.0f} GB | {device}"
        self.device.setText(device)
        word = self.text["active" if busy else "idle"]
        self.status.setText(f"● {word}")
        self.status.setStyleSheet(f"color: {theme.signal('cyan' if busy else 'mint')};")
        chosen = Path(self.config.output_folder).name
        self.output_button.setText(f"{self.text['output']}: {chosen or say('choose folder')} ▾")
        self.output_button.setStyleSheet("" if chosen else f"color: {theme.signal('amber')};")
        self.output_button.setToolTip(self.config.output_folder)
        self.findChild(QPushButton, "hub_start").setText("▶ RESUME" if self.ready_to_dub() else self.text["start"])
        self.render_quota()
        self.render_footer()
        self.render_inspector()

    def media_duration(self) -> float:
        if not self.job:
            return 0.0
        from shadow import config as paths

        try:
            state = json.loads((paths.JOBS / self.job["id"] / "state.json").read_text(encoding="utf-8"))
            return float(state["done"]["probe"]["duration"])
        except (OSError, ValueError, KeyError, TypeError):
            return 0.0

    def timing(self) -> list[str]:
        job = self.job
        if not job or job["status"] not in ACTIVE or not job.get("started_at"):
            return []
        fraction = self.fraction()
        elapsed = time.time() - job["started_at"]
        parts = [f"{elapsed:.0f}s"]
        if duration := self.media_duration():
            parts.append(f"RTF {elapsed / duration:.2f}")
        if fraction > 0.02:
            parts.append(f"ETA ~{elapsed * (1 - fraction) / fraction / 60:.0f}m")
        return parts

    def fraction(self) -> float:
        progress = float(self.job.get("progress") or 0) if self.job else 0.0
        return min(1.0, progress / 100 if progress > 1 else progress)

    def render_footer(self) -> None:
        if not hasattr(self, "summary"):
            return
        busy = bool(self.job and self.job["status"] in ACTIVE)
        percent = int(self.fraction() * 100) if busy or (self.job and self.job["status"] == "completed") else 0
        self.progress.setValue(percent)
        word = self.text["active" if busy else "idle"]
        if busy:
            doing = say(DOING.get(self.job.get("stage"), ("", "Starting"))[1])
            where = [f"{say('Video')} {self.position[0]}/{self.position[1]}: {film_name(self.job)[:34]}"] \
                if self.position[1] > 1 else []
            parts = [f"[● {word}]", *where, f"{doing}... [{percent}%]", *self.timing()]
        else:
            readable = [row["message"] for row in self.log_rows if "{" not in row["message"]]  # not raw data
            last = say(self.message or (readable[-1] if readable else "Ready: choose a film"))
            parts = [f"[● {word}]  {percent}%", last.replace("\n", " ")[:160]]
        self.summary.setText("  |  ".join(parts))
        self.log_toggle.setText(f"{'▼' if self.terminal_open else '▲'} {self.text['terminal']}")

    def filtered_logs(self) -> list[dict]:
        choice = FILTERS[max(0, self.filters.checkedId())]
        rows = [row for row in self.log_rows if not self._cleared_at or row.get("ts", 0) > self._cleared_at]
        if choice == "Err":
            return [r for r in rows if r.get("level") in ("error", "warning")]
        if choice == "Gemini":
            return [r for r in rows if "gemini" in r["message"].lower()]
        if choice == "VoxCPM2":
            return [r for r in rows if "voxcpm" in r["message"].lower() or "synthesi" in r["message"].lower()]
        if choice == "Pipeline":
            return [r for r in rows if "gemini" not in r["message"].lower()]
        return rows

    def render_logs(self) -> None:
        text = "\n".join(f"{time.strftime('%H:%M:%S', time.localtime(r.get('ts', 0)))} "
                         f"{r.get('level', 'info')[:4].upper()} {r['message']}" for r in self.filtered_logs())
        if text != self.log_view.toPlainText():
            self.log_view.setPlainText(text)
            bar = self.log_view.verticalScrollBar()
            bar.setValue(bar.maximum())
        self.render_footer()

    def render_inspector(self) -> None:
        if not self.selected:
            return
        card = self.map.cards[self.selected]
        self.inspector_title.setText(say(TITLES[self.selected]))
        model_id = NODE_MODEL.get(self.selected)
        if self.selected == "voice":
            model_id = "tts-voxcpm2"
        device = device_name(self.hardware)
        lines = [f"{say('Status')}: {say(card.state.title())}", card.status]
        if model_id:
            model = self.models.get(model_id, {})
            lines += [f"{say('Device')}: {device if self.selected == 'voice' else 'CPU'}",
                      f"{say('Model')}: {model_id}",
                      f"{say('Version')}: {(model.get('revision_installed') or '—')[:12]}"]
            if model.get("installed"):
                from shadow import config as paths

                lines.append(f"{say('Path')}: {paths.MODELS / model_id}")
        if self.job and self.job.get("error") and card.state == "error":
            lines.append(self.job["error"][:300])
        if self.selected == "translator":
            lines.append(say("Text and one small frame per line are sent to Gemini; audio and video files stay on "
                             "this computer." if self.config.visual_hints and self.config.translator_mode == "api"
                             else "Only text is sent to Gemini; audio and video stay on this computer."))
        if self.selected == "voice" and self.config.voice_mode == "clone":
            lines.append(say("Only clone a voice you have permission to use."))
        self.inspector_info.setText("\n".join(line for line in lines if line))
        if self.selected == "translator":
            self.render_translator()
        if self.selected == "voice":
            self.render_cast()

    # --- hover preview ----------------------------------------------------------------------------
    def show_preview(self, key: str, on: bool) -> None:
        if not on:
            self.preview.hide()
            return
        card = self.map.cards[key]
        self.preview.show_for(card, card.title, self.preview_rows(key))

    def _read(self, job: dict | None, name: str, default):
        from shadow import config as paths

        if not job:
            return default
        try:
            return json.loads((paths.JOBS / job["id"] / name).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return default

    def preview_rows(self, key: str) -> list[tuple[str, str]]:
        """Only measured or recorded values; anything not measured says so."""
        engine, stages = ENGINES[key]
        if key == "translator":
            engine = "Google Gemini API"
        if key == "voice":
            engine = "openbmb/VoxCPM2 4-bit · 48 kHz"
        if key == "asr":
            engine = asr_engine()[0]
        rows = [("Engine", engine.format(ffmpeg=self.ffmpeg or "missing")), ("Status", self.map.cards[key].status)]
        if key == "input" and self.job:
            rows.append(("File", Path(self.job["params"]["input"]).name))
        if key == "folder":
            from shadow import config as paths

            rows.append(("Path", self.config.output_folder or str(paths.OUTPUTS)))
        if key == "queue":
            rows.append(("Waiting", str(self.queued)))
        if key == "memory":
            rows.append(("Film jobs", str(self.movies)))
        if not stages:
            if key == "monitor" and self.timing():
                rows.append(("Now", " · ".join(self.timing())))
            return rows
        if key == "translator" and (found := self.quota())["rows"]:
            rows.append(("Quota left", badge(found)[0].removeprefix("Total: ")))
            if found["active"]:
                rows.append(("Last answered", found["active"]))
        cloud = key == "translator"
        accelerated = key == "voice"
        device = device_name(self.hardware) if accelerated else asr_engine()[1] if key == "asr" else "CPU"
        rows.append(("Device", "Google cloud" if cloud else device))
        report = self._read(self.job, "processing_report.json", None) or self._read(
            self.last_done, "processing_report.json", {})
        measured = [report.get("stages", {}).get(stage) for stage in stages]
        measured = [stage for stage in measured if stage]
        if measured:
            seconds = sum(stage.get("seconds", 0) for stage in measured)
            rows.append(("Memory", f"peak {max(stage.get('rss_mb', 0) for stage in measured):.0f} MB (last run)"))
            if duration := report.get("media_seconds"):
                rows.append(("Speed", f"RTF {seconds / duration:.2f} · {seconds:.0f} s (last run)"))
        else:
            rows.append(("Memory", "not measured yet"))
        if cloud:
            rows.append(("Latency", f"{self.latency_ms} ms" if self.latency_ms else "not checked"))
        if self.map.cards[key].state == "running" and self.job.get("started_at"):
            rows.append(("Job elapsed", f"{time.time() - self.job['started_at']:.0f} s"))
        if field := {"asr": "zh", "translator": "km", "voice": "km"}.get(key):
            lines = [line[field] for line in self._read(self.job, "segments.json", []) if line.get(field)]
            if lines:
                rows.append(("Last line", lines[-1][:90]))
        return rows
