"""A frosted-glass node: SVG icon, title and one mono status line, with hover lift and live progress."""
from __future__ import annotations

from PySide6.QtCore import QEasingCurve, QRectF, QSize, Qt, QVariantAnimation, Signal
from PySide6.QtGui import QColor, QFont, QFontMetrics, QLinearGradient, QPainter, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget

from desktop import theme
from desktop.hub import icons

# state -> (signal colour, word)
STATES = {"ready": ("mint", "Ready"), "running": ("cyan", "Running"), "done": ("mint", "Done"),
          "idle": ("idle", "Idle"), "missing": ("coral", "Missing"), "error": ("coral", "Error")}
CARD_WIDTH, CARD_HEIGHT = 200, 58
TEXT_LEFT, TEXT_SPACE = 50, 62  # where text starts, and the width the icon and padding take


def title_font() -> QFont:
    font = QFont()
    font.setPixelSize(13)
    font.setWeight(QFont.DemiBold)
    return font


def status_font() -> QFont:
    font = theme.mono_font()
    font.setPixelSize(11)
    return font


class NodeCard(QWidget):
    clicked = Signal(str)
    hovered = Signal(str, bool)

    def __init__(self, key: str, title: str, parent=None):
        super().__init__(parent)
        self.key, self.title, self.state, self.status = key, title, "idle", ""
        self.phase = 0.0  # breathing glow and sweep, advanced by the map while something runs
        self.fraction: float | None = None  # progress of the running stage, when the pipeline reports it
        self.selected = False
        self.tone: str | None = None  # a signal colour for the status line, when it differs from the state's
        self.lift = 0.0
        self.setObjectName(f"node_{key}")
        self.setAttribute(Qt.WA_Hover)
        self.setCursor(Qt.PointingHandCursor)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setMinimumSize(180, CARD_HEIGHT)
        self.setMaximumSize(210, CARD_HEIGHT)
        self.hover = QVariantAnimation(self)
        self.hover.setDuration(150)
        self.hover.setEasingCurve(QEasingCurve.OutCubic)
        self.hover.valueChanged.connect(self._lifted)
        self.set_state("idle")

    def sizeHint(self) -> QSize:
        return QSize(CARD_WIDTH, CARD_HEIGHT)

    def text_fits(self) -> bool:
        """Whether the title and status are shown in full at the current width."""
        space = self.width() - TEXT_SPACE
        return (QFontMetrics(title_font()).horizontalAdvance(self.title) <= space
                and QFontMetrics(status_font()).horizontalAdvance(self.status) <= space - 9)

    def set_state(self, state: str, status: str | None = None) -> None:
        self.state = state
        if status is not None:
            self.status = status
        self.setAccessibleName(f"{self.title}: {STATES[state][1]}. {self.status}")
        self.update()

    def set_hover(self, on: bool) -> None:
        self.hover.stop()
        self.hover.setStartValue(self.lift)
        self.hover.setEndValue(1.0 if on else 0.0)
        self.hover.start()
        self.hovered.emit(self.key, on)

    def _lifted(self, value) -> None:
        self.lift = float(value)
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        light = theme.is_light()
        colour = QColor(theme.signal(STATES[self.state][0]))
        running = self.state == "running"
        breath = self.phase if running else 0.0
        lift = max(self.lift, 0.7 if self.selected or self.hasFocus() else 0.0)
        box = QRectF(self.rect()).adjusted(4, 4, -4, -4).translated(0, -1.5 * self.lift)

        glow = QColor(theme.signal("violet") if running else theme.signal("hover"))
        strength = max(lift, 0.4 + 0.6 * breath if running else 0.0)
        painter.setBrush(Qt.NoBrush)
        if strength > 0.01:
            for spread, alpha in ((7, 28), (4, 52)):
                glow.setAlpha(int(alpha * strength))
                painter.setPen(QPen(glow, spread))
                painter.drawRoundedRect(box, 13, 13)
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(0, 0, 0, int((18 if light else 60) * (1 + self.lift))))
        painter.drawRoundedRect(box.translated(0, 2.5 + 1.5 * self.lift), 13, 13)

        extra = int(24 * lift)
        fill = QLinearGradient(box.topLeft(), box.bottomRight())
        fill.setColorAt(0, QColor(255, 255, 255) if light else QColor(34 + extra, 45 + extra, 78 + extra, 225))
        fill.setColorAt(1, QColor(244, 247, 255) if light else QColor(20, 26, 50 + extra, 222))
        painter.setBrush(fill)
        border = QColor(110, 180, 255, 90)
        if lift > 0.05:
            border = QColor(theme.signal("hover"))
        elif self.state in ("running", "missing", "error") or (self.key == "ready" and self.state == "done"):
            border = colour
        painter.setPen(QPen(border, 1.2))
        painter.drawRoundedRect(box, 13, 13)

        tile = QRectF(box.left() + 7, box.center().y() - 16, 32, 32)
        tint = QColor(colour)
        tint.setAlpha(int(30 + 50 * max(breath, lift * 0.6)))
        painter.setPen(Qt.NoPen)
        painter.setBrush(tint)
        painter.drawRoundedRect(tile, 10, 10)
        icon = theme.signal("violet" if self.key == "translator" else "cyan")
        if self.key == "ready" and self.state == "done":
            icon = theme.signal("mint")
        icons.draw(painter, self.key, tile.adjusted(4, 4, -4, -4),
                   QColor(icon if self.state != "idle" else theme.COLORS["text_muted"]))

        left, width = box.left() + TEXT_LEFT - 4, box.width() - TEXT_SPACE + 8
        painter.setFont(title_font())
        painter.setPen(QColor(theme.COLORS["text"]))
        painter.drawText(QRectF(left, box.top() + 6, width, 20), Qt.AlignVCenter | Qt.AlignLeft, self.title)
        painter.setPen(Qt.NoPen)
        line = QColor(theme.signal(self.tone)) if self.tone else colour
        painter.setBrush(line)
        painter.drawEllipse(QRectF(left, box.top() + 32, 5, 5))
        painter.setFont(status_font())
        painter.setPen(line)
        painter.drawText(QRectF(left + 9, box.top() + 25, width, 19), Qt.AlignVCenter | Qt.AlignLeft, self.status)

        if running:  # 2px bar along the bottom inside edge: the stage's progress, or a sweep
            track = QRectF(box.left() + 12, box.bottom() - 4, box.width() - 24, 2)
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor(110, 180, 255, 45))
            painter.drawRoundedRect(track, 1, 1)
            if self.fraction is None:
                span = track.width() * 0.3
                start = track.left() + (track.width() - span) * self.phase
                bar = QRectF(start, track.top(), span, 2)
            else:
                bar = QRectF(track.left(), track.top(), track.width() * self.fraction, 2)
            ramp = QLinearGradient(track.topLeft(), track.topRight())
            ramp.setColorAt(0, QColor(theme.signal("cyan")))
            ramp.setColorAt(1, QColor(theme.signal("violet")))
            painter.setBrush(ramp)
            painter.drawRoundedRect(bar, 1, 1)

    def event(self, event) -> bool:
        if event.type() == event.Type.HoverEnter:
            self.set_hover(True)
        elif event.type() == event.Type.HoverLeave:
            self.set_hover(False)
        return super().event(event)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.LeftButton:
            self.clicked.emit(self.key)

    def keyPressEvent(self, event) -> None:
        if event.key() in (Qt.Key_Return, Qt.Key_Enter, Qt.Key_Space):
            self.clicked.emit(self.key)
        else:
            super().keyPressEvent(event)
