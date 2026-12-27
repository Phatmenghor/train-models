"""Shadow Translator-aligned dark design system for Shadow AI Studio."""
from __future__ import annotations

import re
import sys

from PySide6.QtGui import QFont

FONT_FAMILIES = [
    "Segoe UI",
    "Noto Sans Khmer",
    "Khmer OS",
    "Leelawadee UI",
    "Microsoft YaHei",
    "Noto Sans CJK SC",
    "DejaVu Sans",
]

COLORS = {
    "app_bg": "#121417",
    "surface": "#1a1d23",
    "elevated": "#222733",
    "table_alt": "#20252e",
    "table_header": "#262c38",
    "combo_popup": "#20242d",
    "combo_border": "#62548e",
    "combo_hover": "#3a3152",
    "combo_selected": "#514078",
    "tooltip_bg": "#252a37",
    "tooltip_border": "#4e586e",
    "accent_surface": "#252033",
    "accent_border": "#41345d",
    "primary": "#6947d6",
    "primary_border": "#a18afa",
    "primary_hover": "#7456e9",
    "primary_disabled": "#343049",
    "primary_disabled_border": "#443a65",
    "danger_bg": "#3b1f27",
    "danger_border": "#e5636b",
    "danger_text": "#ff9ead",
    "danger_hover": "#4f2732",
    "focus": "#a58bff",
    "active_tab": "#a78bfa",
    "selection": "#403361",
    "border": "#2a2f3a",
    "control_border": "#373e50",
    "tab_border": "#303648",
    "header_sep": "#566177",
    "gridline": "#333a47",
    "text": "#eef1f6",
    "brand": "#ddd3ff",
    "heading": "#ded6ff",
    "subheading": "#e6dfff",
    "text_secondary": "#d2d9e7",
    "text_muted": "#aeb9cb",
    "text_disabled": "#737e90",
    "scroll_track": "#16191e",
    "scroll_handle": "#414957",
}

STATE_COLORS = {
    "completed": "#4cc38a",
    "ready": "#4cc38a",
    "approved": "#4cc38a",
    "ok": "#4cc38a",
    "running": "#a78bfa",
    "preparing": "#a78bfa",
    "resuming": "#a78bfa",
    "downloading": "#5b9bff",
    "queued": "#5b9bff",
    "paused": "#e5a33d",
    "pausing": "#e5a33d",
    "warning": "#e5a33d",
    "pending": "#e5a33d",
    "failed": "#e5636b",
    "error": "#e5636b",
    "cancelled": "#8b93a5",
    "cancelling": "#8b93a5",
    "unavailable": "#8b93a5",
    "unapproved": "#8b93a5",
}

ACCENTS = {
    "cpu": "#5b9bff",
    "ram": "#a78bfa",
    "gpu": "#4cc38a",
    "vram": "#f59e42",
    "disk": "#f59e42",
    "train_loss": "#ad93ff",
    "val_loss": "#61d9ba",
}

# Insert zero-width spaces before Khmer base consonants / independent vowels when preceded by another
# Khmer character (other than coeng U+17D2) so QLabel word-wrap breaks syllables cleanly.
_KHMER_BOUNDARY = re.compile(r"(?<=[\u1780-\u17d1\u17d3-\u17ff])(?=[\u1780-\u17b3])")

_SECRET_PATTERNS = (
    (re.compile(r"(?i)(authorization\s*[:=]\s*bearer\s+)([^\s,;\"']+)"), r"\1[REDACTED]"),
    (re.compile(r"(?i)(bearer\s+)([A-Za-z0-9._\-]{8,})"), r"\1[REDACTED]"),
    (re.compile(r"(?i)((?:api[_-]?key|token|secret|password|passwd|access[_-]?token)\s*[:=]\s*[\"']?)([^\s,;\"']+)"), r"\1[REDACTED]"),
    (re.compile(r"\b(hf_[A-Za-z0-9]{10,}|sk-[A-Za-z0-9_-]{12,}|ghp_[A-Za-z0-9]{16,})\b"), "[REDACTED]"),
)


def breakable(text: str) -> str:
    """Insert zero-width spaces at Khmer syllable boundaries for clean wrapping."""
    if not text:
        return text
    return _KHMER_BOUNDARY.sub("\u200b", text)


def redact_secrets(text: str) -> str:
    """Mask bearer tokens, API keys, and credential assignments in log text."""
    if not text:
        return text
    out = text
    for pattern, repl in _SECRET_PATTERNS:
        out = pattern.sub(repl, out)
    return out


def state_color(status: str | None) -> str | None:
    """Return the hex color for a known status string, or None."""
    if not status:
        return None
    return STATE_COLORS.get(str(status).strip().lower())


def app_font(point_size: int = 10) -> QFont:
    font = QFont()
    families = ["Helvetica Neue", "Khmer Sangam MN", "PingFang SC"] if sys.platform == "darwin" else FONT_FAMILIES
    font.setFamilies(families)
    font.setPointSize(point_size)
    font.setWeight(QFont.Normal)
    return font


STYLESHEET = """
QMainWindow, QDialog {
    background-color: #121417;
    color: #eef1f6;
    font-size: 13px;
    font-weight: 400;
}

QWidget {
    color: #eef1f6;
    font-size: 13px;
    font-weight: 400;
}

QScrollArea {
    background-color: #121417;
    border: none;
}

QScrollArea > QWidget > QWidget {
    background-color: #121417;
}

/* Header bar */
QFrame#headerBar {
    background-color: #1a1d23;
    border: none;
    border-bottom: 1px solid #2a2f3a;
}

QLabel#brand {
    font-size: 22px;
    font-weight: 650;
    color: #ddd3ff;
    background: transparent;
}

QLabel#subtitle {
    font-size: 12px;
    font-weight: 400;
    color: #aeb9cb;
    background: transparent;
}

QLabel#headerStatus {
    background-color: #222733;
    border: 1px solid #373e50;
    border-radius: 6px;
    padding: 4px 10px;
    color: #d2d9e7;
    font-size: 12px;
}

/* Typography roles */
QLabel[title="true"] {
    font-size: 18px;
    font-weight: 600;
    color: #ded6ff;
    margin-bottom: 4px;
    background: transparent;
}

QLabel[heading="true"] {
    font-size: 14px;
    font-weight: 600;
    color: #e6dfff;
    margin-top: 8px;
    background: transparent;
}

QLabel[muted="true"] {
    color: #aeb9cb;
    background: transparent;
}

/* Sidebar */
QListWidget#sidebar {
    background-color: #1a1d23;
    border: none;
    border-right: 1px solid #2a2f3a;
    outline: none;
    padding: 6px 8px;
}

QListWidget#sidebar::item {
    color: #d2d9e7;
    padding: 7px 10px;
    border-radius: 6px;
    margin: 1px 0px;
    border-left: 3px solid transparent;
}

QListWidget#sidebar::item:hover:!disabled {
    background-color: #222733;
    color: #eef1f6;
}

QListWidget#sidebar::item:selected {
    background-color: #252033;
    color: #ddd3ff;
    border-left: 3px solid #a78bfa;
}

QListWidget#sidebar::item:disabled {
    color: #737e90;
    background-color: transparent;
    padding: 12px 10px 3px 8px;
    font-size: 11px;
    font-weight: 600;
    border-left: none;
}

/* Cards & GroupBoxes */
QGroupBox {
    background-color: #1a1d23;
    border: 1px solid #2a2f3a;
    border-radius: 8px;
    margin-top: 18px;
    padding: 14px 12px 12px 12px;
    font-weight: 400;
}

QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 10px;
    padding: 0 6px;
    color: #ded6ff;
    font-size: 13px;
    font-weight: 600;
    background-color: #121417;
}

QFrame#metricCard {
    background-color: #1a1d23;
    border: 1px solid #2a2f3a;
    border-radius: 8px;
}

QFrame#accentCard {
    background-color: #252033;
    border: 1px solid #41345d;
    border-radius: 8px;
}

/* Buttons */
QPushButton {
    background-color: #222733;
    color: #eef1f6;
    border: 1px solid #373e50;
    border-radius: 6px;
    padding: 5px 12px;
    font-size: 13px;
    font-weight: 400;
}

QPushButton:hover {
    border-color: #a58bff;
    background-color: #282e3d;
}

QPushButton:pressed {
    background-color: #252033;
    border-color: #a78bfa;
}

QPushButton:disabled {
    background-color: #1a1d23;
    color: #737e90;
    border-color: #2a2f3a;
}

QPushButton#primary, QPushButton[primary="true"] {
    background-color: #6947d6;
    border: 1px solid #a18afa;
    color: #ffffff;
    font-weight: 500;
}

QPushButton#primary:hover, QPushButton[primary="true"]:hover {
    background-color: #7456e9;
    border-color: #b7a3ff;
}

QPushButton#primary:pressed, QPushButton[primary="true"]:pressed {
    background-color: #5b3cc4;
}

QPushButton#primary:disabled, QPushButton[primary="true"]:disabled {
    background-color: #343049;
    border-color: #443a65;
    color: #737e90;
}

QPushButton[danger="true"] {
    background-color: #3b1f27;
    border: 1px solid #e5636b;
    color: #ff9ead;
}

QPushButton[danger="true"]:hover {
    background-color: #4f2732;
    border-color: #ff858d;
}

QPushButton[danger="true"]:disabled {
    background-color: #24191d;
    border-color: #4a2a31;
    color: #737e90;
}

/* Inputs & Controls */
QLineEdit, QPlainTextEdit, QTextEdit, QSpinBox, QDoubleSpinBox, QComboBox {
    background-color: #222733;
    color: #eef1f6;
    border: 1px solid #373e50;
    border-radius: 6px;
    padding: 5px 8px;
    selection-background-color: #403361;
    selection-color: #ffffff;
}

QLineEdit:hover, QPlainTextEdit:hover, QTextEdit:hover,
QSpinBox:hover, QDoubleSpinBox:hover, QComboBox:hover {
    border-color: #566177;
}

QLineEdit:focus, QPlainTextEdit:focus, QTextEdit:focus,
QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {
    border-color: #a58bff;
}

QLineEdit:disabled, QPlainTextEdit:disabled, QSpinBox:disabled,
QDoubleSpinBox:disabled, QComboBox:disabled {
    background-color: #1a1d23;
    color: #737e90;
    border-color: #2a2f3a;
}

QComboBox::drop-down {
    subcontrol-origin: padding;
    subcontrol-position: top right;
    width: 24px;
    border-left: 1px solid #373e50;
}

QComboBox QAbstractItemView {
    background-color: #20242d;
    color: #eef1f6;
    border: 1px solid #62548e;
    selection-background-color: #514078;
    selection-color: #ffffff;
    outline: none;
    padding: 2px;
}

QComboBox QAbstractItemView::item {
    padding: 5px 8px;
    border-radius: 4px;
}

QComboBox QAbstractItemView::item:hover {
    background-color: #3a3152;
}

QComboBox QAbstractItemView::item:selected {
    background-color: #514078;
    color: #ffffff;
}

QCheckBox {
    spacing: 8px;
    padding-right: 8px;
    color: #d2d9e7;
    background: transparent;
}

QCheckBox::indicator {
    width: 16px;
    height: 16px;
    border-radius: 4px;
    border: 1px solid #373e50;
    background-color: #222733;
}

QCheckBox::indicator:hover {
    border-color: #a58bff;
}

QCheckBox::indicator:checked {
    background-color: #6947d6;
    border-color: #a18afa;
}

/* Tables, Trees, Lists */
QTableWidget, QTreeWidget, QListWidget {
    background-color: #1a1d23;
    alternate-background-color: #20252e;
    color: #eef1f6;
    border: 1px solid #2a2f3a;
    border-radius: 6px;
    gridline-color: #2a2f3a;
    selection-background-color: #403361;
    selection-color: #ffffff;
    outline: none;
}

QTableWidget::item, QTreeWidget::item {
    padding: 4px 6px;
}

QTableWidget::item:selected, QTreeWidget::item:selected {
    background-color: #403361;
    color: #ffffff;
}

QHeaderView::section {
    background-color: #262c38;
    color: #d2d9e7;
    border: none;
    border-right: 1px solid #566177;
    border-bottom: 1px solid #2a2f3a;
    padding: 6px 8px;
    font-weight: 500;
}

QTableCornerButton::section {
    background-color: #262c38;
    border: none;
    border-right: 1px solid #566177;
    border-bottom: 1px solid #2a2f3a;
}

/* Tabs */
QTabWidget::pane {
    background-color: #1a1d23;
    border: 1px solid #303648;
    border-radius: 6px;
    top: -1px;
    padding: 6px;
}

QTabBar::tab {
    background-color: #1a1d23;
    color: #aeb9cb;
    border: 1px solid #2a2f3a;
    border-bottom: none;
    padding: 7px 14px;
    margin-right: 2px;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    font-weight: 400;
}

QTabBar::tab:hover:!selected {
    background-color: #20252e;
    color: #eef1f6;
}

QTabBar::tab:selected {
    background-color: #222733;
    color: #eef1f6;
    border-color: #303648;
    border-bottom: 2px solid #a78bfa;
}

/* Progress bars */
QProgressBar {
    background-color: #222733;
    border: 1px solid #373e50;
    border-radius: 5px;
    text-align: center;
    color: #eef1f6;
    min-height: 18px;
}

QProgressBar::chunk {
    background-color: #6947d6;
    border-radius: 4px;
}

/* Log viewer */
QPlainTextEdit#log_text, QPlainTextEdit#monitor_log_viewer {
    background-color: #1a1d23;
    border: 1px solid #2a2f3a;
    color: #d2d9e7;
    font-family: "Cascadia Mono", "Consolas", "DejaVu Sans Mono", monospace;
    font-size: 12px;
}

/* Scrollbars */
QScrollBar:vertical {
    background: #16191e;
    width: 9px;
    margin: 0px;
}

QScrollBar::handle:vertical {
    background: #414957;
    min-height: 24px;
    border-radius: 4px;
}

QScrollBar::handle:vertical:hover {
    background: #566177;
}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {
    background: none;
    height: 0px;
}

QScrollBar:horizontal {
    background: #16191e;
    height: 9px;
    margin: 0px;
}

QScrollBar::handle:horizontal {
    background: #414957;
    min-width: 24px;
    border-radius: 4px;
}

QScrollBar::handle:horizontal:hover {
    background: #566177;
}

QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal,
QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {
    background: none;
    width: 0px;
}

/* Tooltips & StatusBar & MessageBox */
QToolTip {
    background-color: #252a37;
    color: #ffffff;
    border: 1px solid #4e586e;
    padding: 4px 8px;
    border-radius: 4px;
}

QStatusBar {
    background-color: #1a1d23;
    color: #aeb9cb;
    border-top: 1px solid #2a2f3a;
    font-size: 12px;
}

QMessageBox {
    background-color: #1a1d23;
}
"""
