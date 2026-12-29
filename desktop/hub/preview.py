"""The floating glass card shown while a node is hovered."""
from __future__ import annotations

from html import escape

from PySide6.QtCore import QPoint, Qt
from PySide6.QtWidgets import QFrame, QLabel, QVBoxLayout

from desktop import theme

WIDTH = 290


class Preview(QFrame):
    def __init__(self, parent):
        super().__init__(parent)
        self.setObjectName("hub_preview")
        self.setAttribute(Qt.WA_TransparentForMouseEvents)  # it must never steal the hover
        self.setFixedWidth(WIDTH)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 10, 12, 10)
        self.label = QLabel()
        self.label.setTextFormat(Qt.RichText)
        self.label.setWordWrap(True)
        layout.addWidget(self.label)
        self.hide()

    def show_for(self, card, title: str, rows: list[tuple[str, str]]) -> None:
        c = theme.COLORS
        glass = "rgba(255, 255, 255, 0.97)" if theme.is_light() else "rgba(22, 30, 54, 0.96)"
        self.setStyleSheet(f"QFrame#hub_preview {{ background: {glass}; border: 1px solid {theme.signal('hover')};"
                           f" border-radius: 12px; }} QLabel {{ background: transparent; border: none; }}")
        body = "".join(f"<tr><td style='color:{c['text_muted']}; padding-right:8px'>{escape(key)}</td>"
                       f"<td style='color:{c['text']}'>{escape(value)}</td></tr>" for key, value in rows)
        self.label.setText(f"<div style='color:{theme.signal('cyan')}; font-weight:600'>{escape(title)}</div>"
                           f"<table cellspacing='1' style='font-size:11px'>{body}</table>")
        self.adjustSize()
        parent = self.parentWidget()
        below = card.mapTo(parent, QPoint(0, card.height() + 4))
        y = below.y()
        if y + self.height() > parent.height() - 36:  # no room underneath: open above the card
            y = card.mapTo(parent, QPoint(0, 0)).y() - self.height() - 4
        x = max(8, min(below.x() + (card.width() - WIDTH) // 2, parent.width() - WIDTH - 8))
        self.move(x, max(48, y))
        self.show()
        self.raise_()
