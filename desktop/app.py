"""Main window: sidebar navigation, settings, periodic refresh of the visible page."""
from __future__ import annotations

import os
import sys
from pathlib import Path

from PySide6.QtCore import QSettings, QTimer
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (QApplication, QHBoxLayout, QListWidget, QMainWindow, QScrollArea, QStackedWidget,
                               QWidget)

from desktop.client import Api
from desktop.i18n import set_language, tr
from desktop.pages import build_pages
from desktop.widgets import Form

# Qt falls back through this list per glyph, so Khmer and Chinese render wherever one of them exists.
FONT_FAMILIES = ["Segoe UI", "DejaVu Sans", "Noto Sans Khmer", "Khmer OS", "Leelawadee UI",
                 "Microsoft YaHei", "Noto Sans CJK SC"]
STYLE = """
QLabel[heading="true"] { font-weight: bold; margin-top: 6px; }
QLabel[title="true"] { font-size: 17pt; }
QPushButton { padding: 5px 12px; }
QGroupBox { margin-top: 26px; font-weight: bold; }
QGroupBox::title { subcontrol-origin: margin; subcontrol-position: top left; padding: 0 2px; }
QListWidget#sidebar { border: none; background: palette(alternate-base); }
QListWidget#sidebar::item { padding: 7px 10px; }
QListWidget#sidebar::item:selected { background: palette(highlight); color: palette(highlighted-text); }
"""


class MainWindow(QMainWindow):
    def __init__(self, api: Api | None = None, settings: QSettings | None = None, refresh_ms: int = 2000):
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
        self.setStyleSheet(STYLE)
        self.resize(1200, 820)
        self.api.failed.connect(self.notify_error)
        self.build()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(refresh_ms)

    def build(self) -> None:
        """(Re)create every widget, e.g. after a language change."""
        set_language(self.language)
        self.setWindowTitle(tr("app"))
        self.sidebar = QListWidget()
        self.sidebar.setObjectName("sidebar")
        self.stack = QStackedWidget()
        self.pages = build_pages(self)
        for page in self.pages:
            self.sidebar.addItem(tr(page.key))
            area = QScrollArea()
            area.setWidgetResizable(True)
            area.setWidget(page)
            self.stack.addWidget(area)
        self.sidebar.setFixedWidth(max(220, self.sidebar.sizeHintForColumn(0) + 24))
        central = QWidget()
        layout = QHBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.sidebar)
        layout.addWidget(self.stack, 1)
        self.setCentralWidget(central)
        self.sidebar.currentRowChanged.connect(self.show_page)
        self.sidebar.setCurrentRow(0)

    def show_page(self, index: int) -> None:
        self.stack.setCurrentIndex(index)
        self.pages[index].activate()

    def page(self, key: str):
        return next(p for p in self.pages if p.key == key)

    def tick(self) -> None:
        page = self.pages[self.stack.currentIndex()]
        if page.live and self.api.pending < 4:  # a slow server must not pile up requests
            page.refresh()

    def notify(self, message: str) -> None:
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

    def apply_settings(self, language: str, url: str, token: str, folder: str) -> None:
        self.api.url, self.api.token = url or self.api.url, token
        self.download_folder = folder or self.download_folder
        for key, value in (("url", self.api.url), ("language", language), ("folder", self.download_folder)):
            self.settings.setValue(key, value)  # the token is deliberately not written to disk
        self.language = language
        index = self.stack.currentIndex()
        QTimer.singleShot(0, lambda: (self.build(), self.sidebar.setCurrentRow(index)))

    def closeEvent(self, event) -> None:
        self.timer.stop()
        self.api.pool.clear()
        self.api.pool.waitForDone(3000)
        super().closeEvent(event)


def configure(application: QApplication) -> None:
    font = QFont()
    font.setFamilies(FONT_FAMILIES)
    font.setPointSize(11)
    application.setFont(font)


def main() -> int:
    application = QApplication.instance() or QApplication(sys.argv)
    configure(application)
    window = MainWindow()
    window.show()
    return application.exec()
