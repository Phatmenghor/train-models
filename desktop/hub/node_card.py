"""A frosted-glass node: line icon, title and one mono status line, with a glow in its state colour."""
from __future__ import annotations

from PySide6.QtCore import QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QFontMetrics, QLinearGradient, QPainter, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget

from desktop import theme
from desktop.hub import icons

# state -> (signal colour, word)
STATES = {"ready": ("mint", "Ready"), "running": ("cyan", "Running"), "done": ("mint", "Done"),
          "idle": ("idle", "Idle"), "missing": ("coral", "Missing"), "error": ("coral", "Error")}
CARD_HEIGHT = 58


class NodeCard(QWidget):
    clicked = Signal(str)

    def __init__(self, key: str, title: str, parent=None):
        super().__init__(parent)
        self.key, self.title, self.state, self.status = key, title, "idle", ""
        self.phase = 0.0  # breathing glow, advanced by the map while something runs
        self.selected = self.hovered = False
        self.setObjectName(f"node_{key}")
        self.setAttribute(Qt.WA_Hover)
        self.setCursor(Qt.PointingHandCursor)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setMinimumSize(150, CARD_HEIGHT)
        self.setMaximumSize(232, CARD_HEIGHT)
        self.set_state("idle")

    def sizeHint(self) -> QSize:
        return QSize(216, CARD_HEIGHT)

    def title_font(self) -> QFont:
        font = QFont(self.font())
        font.setPointSize(11)
        font.setWeight(QFont.DemiBold)
        return font

    def title_fits(self) -> bool:
        return QFontMetrics(self.title_font()).horizontalAdvance(self.title) <= self.width() - 68

    def set_state(self, state: str, status: str | None = None) -> None:
        self.state = state
        if status is not None:
            self.status = status
        word = STATES[state][1]
        self.setToolTip(f"{self.title}: {word}. {self.status}")
        self.setAccessibleName(f"{self.title}: {word}")
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        light = theme.is_light()
        colour = QColor(theme.signal(STATES[self.state][0]))
        box = QRectF(self.rect()).adjusted(4, 4, -4, -4)
        running = self.state == "running"
        breath = self.phase if running else 0.0
        hover = self.hovered or self.selected or self.hasFocus()

        glow = QColor(theme.signal("violet") if running else theme.signal("hover"))
        if running or hover:
            for spread, alpha in ((7, 26), (4, 48)):
                glow.setAlpha(int(alpha * (0.4 + 0.6 * (breath if running else 0.7))))
                painter.setPen(QPen(glow, spread))
                painter.setBrush(Qt.NoBrush)
                painter.drawRoundedRect(box, 13, 13)
        else:  # soft drop shadow
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor(0, 0, 0, 18 if light else 60))
            painter.drawRoundedRect(box.translated(0, 2.5), 13, 13)

        fill = QLinearGradient(box.topLeft(), box.bottomRight())
        fill.setColorAt(0, QColor(255, 255, 255, 235) if light else QColor(34, 45, 78, 188))
        fill.setColorAt(1, QColor(246, 248, 255, 215) if light else QColor(20, 26, 50, 184))
        painter.setBrush(fill)
        border = QColor(110, 180, 255, 90)
        if hover:
            border = QColor(theme.signal("hover"))
        elif self.state in ("running", "missing", "error"):
            border = colour
        painter.setPen(QPen(border, 1.2))
        painter.drawRoundedRect(box, 13, 13)

        tile = QRectF(box.left() + 8, box.center().y() - 15, 30, 30)
        tint = QColor(colour)
        tint.setAlpha(int(28 + 50 * breath))
        painter.setPen(Qt.NoPen)
        painter.setBrush(tint)
        painter.drawRoundedRect(tile, 9, 9)
        icons.draw(painter, self.key, tile.adjusted(5, 5, -5, -5),
                   QColor(theme.signal("cyan")) if self.state != "idle" else QColor(theme.COLORS["text_muted"]))

        left, width = tile.right() + 9, box.right() - tile.right() - 14
        painter.setFont(self.title_font())
        painter.setPen(QColor(theme.COLORS["text"]))
        painter.drawText(QRectF(left, box.top() + 6, width, 20), Qt.AlignVCenter | Qt.AlignLeft,
                         painter.fontMetrics().elidedText(self.title, Qt.ElideRight, int(width)))
        painter.setPen(Qt.NoPen)
        painter.setBrush(colour)
        painter.drawEllipse(QRectF(left, box.top() + 32, 5, 5))
        painter.setFont(theme.mono_font(10))
        painter.setPen(colour)
        painter.drawText(QRectF(left + 9, box.top() + 25, width - 9, 19), Qt.AlignVCenter | Qt.AlignLeft,
                         painter.fontMetrics().elidedText(self.status, Qt.ElideRight, int(width - 9)))

    def event(self, event) -> bool:
        if event.type() in (event.Type.HoverEnter, event.Type.HoverLeave):
            self.hovered = event.type() == event.Type.HoverEnter
            self.update()
        return super().event(event)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.LeftButton:
            self.clicked.emit(self.key)

    def keyPressEvent(self, event) -> None:
        if event.key() in (Qt.Key_Return, Qt.Key_Enter, Qt.Key_Space):
            self.clicked.emit(self.key)
        else:
            super().keyPressEvent(event)
