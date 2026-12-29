"""The architecture blueprint: five rows of glass nodes joined by neon pipes.

The pipes animate only while a node is running; an idle map is never repainted.
"""
from __future__ import annotations

import math

from PySide6.QtCore import QPointF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QLinearGradient, QPainter, QPainterPath, QPen, QPolygonF, QRadialGradient
from PySide6.QtWidgets import QGridLayout, QWidget

from desktop import theme
from desktop.hub.node_card import NodeCard

# key, title, grid row, first column, column span (12 columns). Row 0 is the Studio control panel.
NODES = (
    ("input", "Input Video", 1, 0, 3), ("ffmpeg", "FFmpeg Inspect", 1, 3, 3), ("queue", "Batch Queue", 1, 6, 3),
    ("folder", "Output Folder", 1, 9, 3),
    ("separator", "Vocal Split", 2, 0, 4), ("asr", "Whisper ASR", 2, 4, 4),
    ("speaker", "Diarization", 2, 8, 4),
    ("memory", "Memory & Jobs", 3, 0, 4), ("translator", "Gemini Translate", 3, 4, 4),
    ("voice", "VoxCPM2 Voice", 3, 8, 4),
    ("monitor", "Live Monitor", 4, 0, 3), ("mux", "FFmpeg Mux", 4, 3, 3), ("output", "Export Output", 4, 6, 3),
    ("ready", "Final Ready", 4, 9, 3),
)
# The stages a film passes through, in order.
ORDER = ("input", "ffmpeg", "separator", "asr", "speaker", "translator", "voice", "mux", "output")
# Only real data or control flow is drawn.
PIPES = (("studio", "input"), ("input", "ffmpeg"), ("queue", "ffmpeg"), ("ffmpeg", "separator"),
         ("separator", "asr"), ("asr", "speaker"), ("speaker", "translator"), ("memory", "translator"),
         ("translator", "voice"), ("voice", "mux"), ("monitor", "mux"), ("mux", "output"), ("output", "ready"))
LOOPS = (("monitor", "left"), ("ready", "right"))  # feedback from the bottom row up to the Studio panel
FRAME_MS = 33  # 30 frames a second, only while running
MARGIN = 30


def rounded(points: list[QPointF], radius: float = 11) -> QPainterPath:
    """A pipe through right-angled corners, each rounded."""
    path = QPainterPath(points[0])
    for before, corner, after in zip(points, points[1:], points[2:]):
        def toward(other):
            dx, dy = other.x() - corner.x(), other.y() - corner.y()
            length = math.hypot(dx, dy) or 1
            step = min(radius, length / 2)
            return QPointF(corner.x() + dx / length * step, corner.y() + dy / length * step)

        path.lineTo(toward(before))
        path.quadTo(corner, toward(after))
    path.lineTo(points[-1])
    return path


class ConnectionMap(QWidget):
    selected = Signal(str)
    hovered = Signal(str, bool)

    def __init__(self, studio: QWidget, parent=None):
        super().__init__(parent)
        self.studio = studio
        layout = QGridLayout(self)
        layout.setContentsMargins(MARGIN, 10, MARGIN, 10)
        layout.setHorizontalSpacing(14)
        layout.setVerticalSpacing(0)
        layout.addWidget(studio, 0, 0, 1, 12)
        self.cards: dict[str, NodeCard] = {}
        for key, title, row, column, span in NODES:
            card = NodeCard(key, title)
            card.clicked.connect(self.selected)
            card.hovered.connect(self._hover)
            layout.addWidget(card, row * 2, column, 1, span, Qt.AlignCenter)
            self.cards[key] = card
        for column in range(12):
            layout.setColumnStretch(column, 1)
        for gap in (1, 3, 5, 7):  # the space the pipes run through grows with the window
            layout.setRowMinimumHeight(gap, 20)
            layout.setRowStretch(gap, 2)
        layout.setRowStretch(9, 1)
        self.tick = 0
        self.hover_key = ""
        self.animation = QTimer(self)
        self.animation.setInterval(FRAME_MS)
        self.animation.timeout.connect(self._step)

    def _hover(self, key: str, on: bool) -> None:
        self.hover_key = key if on else ""
        self.update()
        self.hovered.emit(key, on)

    @property
    def running(self) -> bool:
        return any(card.state == "running" for card in self.cards.values())

    def set_state(self, key: str, state: str, status: str | None = None) -> None:
        self.cards[key].set_state(state, status)
        self._sync_animation()
        self.update()

    def _sync_animation(self) -> None:
        wanted = self.running and self.isVisible()
        if wanted and not self.animation.isActive():
            self.animation.start()
        elif not wanted and self.animation.isActive():
            self.animation.stop()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._sync_animation()

    def hideEvent(self, event) -> None:
        super().hideEvent(event)
        self.animation.stop()

    def _step(self) -> None:
        self.tick += 1
        phase = 0.5 + 0.5 * math.sin(self.tick * FRAME_MS / 1000 * math.pi * 1.6)
        for card in self.cards.values():
            if card.state == "running":
                card.phase = phase
                card.update()
        self.update()

    def pipe(self, source: str, target: str) -> QPainterPath:
        a = self.studio.geometry() if source == "studio" else self.cards[source].geometry()
        b = self.cards[target].geometry()
        if a.bottom() < b.top():  # down to a lower row
            x = b.center().x() if source == "studio" else a.center().x()
            middle = (a.bottom() + b.top()) / 2
            return rounded([QPointF(x, a.bottom() - 2), QPointF(x, middle), QPointF(b.center().x(), middle),
                            QPointF(b.center().x(), b.top() + 3)])
        forward = a.center().x() < b.center().x()
        return rounded([QPointF(a.right() - 3 if forward else a.left() + 3, a.center().y()),
                        QPointF(b.left() + 3 if forward else b.right() - 3, b.center().y())])

    def loop(self, source: str, side: str) -> QPainterPath:
        card, studio = self.cards[source].geometry(), self.studio.geometry()
        left = side == "left"
        x = MARGIN / 2 if left else self.width() - MARGIN / 2
        return rounded([QPointF(card.left() + 3 if left else card.right() - 3, card.center().y()),
                        QPointF(x, card.center().y()), QPointF(x, studio.center().y()),
                        QPointF(studio.left() + 1 if left else studio.right() - 1, studio.center().y())])

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        self._background(painter)
        for source, target in PIPES:
            state = self.cards[target].state
            flowed = state == "done" and (source == "studio" or self.cards[source].state == "done")
            self._draw_pipe(painter, self.pipe(source, target), state == "running", flowed,
                            self.hover_key in (source, target))
        for source, side in LOOPS:
            self._draw_pipe(painter, self.loop(source, side), False, self.cards[source].state == "done",
                            self.hover_key == source)

    def _background(self, painter: QPainter) -> None:
        sky = QLinearGradient(0, 0, self.width(), self.height())
        for stop, name in ((0, "bg_top"), (0.55, "bg_middle"), (1, "bg_bottom")):
            sky.setColorAt(stop, QColor(theme.signal(name)))
        painter.fillRect(self.rect(), sky)
        for x, y, radius, name, alpha in ((0.16, 0.30, 0.30, "cyan", 30), (0.82, 0.22, 0.28, "violet", 40),
                                          (0.60, 0.78, 0.34, "violet", 28), (0.30, 0.92, 0.24, "cyan", 22)):
            centre = QPointF(self.width() * x, self.height() * y)
            blob = QRadialGradient(centre, self.width() * radius)
            colour = QColor(theme.signal(name))
            colour.setAlpha(alpha)
            blob.setColorAt(0, colour)
            colour.setAlpha(0)
            blob.setColorAt(1, colour)
            painter.setPen(Qt.NoPen)
            painter.setBrush(blob)
            painter.drawEllipse(centre, self.width() * radius, self.width() * radius)
        painter.setBrush(Qt.NoBrush)

    def _draw_pipe(self, painter: QPainter, path: QPainterPath, running: bool, flowed: bool,
                   lit: bool = False) -> None:
        start, end = path.pointAtPercent(0), path.pointAtPercent(1)
        strength = 255 if running or lit else 215 if flowed else 115
        ends = [QColor(theme.signal("cyan")), QColor(theme.signal("violet"))]
        core = QLinearGradient(start, end)
        for stop, colour in enumerate(ends):
            colour.setAlpha(strength)
            core.setColorAt(stop, colour)
        painter.setBrush(Qt.NoBrush)
        for width, alpha in ((9, 30), (5, 55)) if running or lit else ((6, 22),) if flowed else ((5, 12),):
            glow = QColor(theme.signal("violet"))
            glow.setAlpha(alpha)
            painter.setPen(QPen(glow, width, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
            painter.drawPath(path)
        painter.setPen(QPen(core, 2, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        painter.drawPath(path)
        # arrowhead along the last straight piece
        tail = path.pointAtPercent(max(0.0, 1 - 4 / max(path.length(), 4)))
        dx, dy = end.x() - tail.x(), end.y() - tail.y()
        length = math.hypot(dx, dy) or 1
        ux, uy = dx / length, dy / length
        painter.setPen(Qt.NoPen)
        painter.setBrush(ends[1])
        painter.drawPolygon(QPolygonF([end, QPointF(end.x() - 7 * ux + 4 * uy, end.y() - 7 * uy - 4 * ux),
                                       QPointF(end.x() - 7 * ux - 4 * uy, end.y() - 7 * uy + 4 * ux)]))
        if running:
            for packet in range(2):
                point = path.pointAtPercent((self.tick * 0.025 + packet / 2) % 1.0)
                halo = QColor(theme.signal("cyan"))
                halo.setAlpha(90)
                painter.setBrush(halo)
                painter.drawEllipse(point, 7, 7)
                painter.setBrush(QColor("#ffffff" if not theme.is_light() else theme.signal("cyan")))
                painter.drawEllipse(point, 2.8, 2.8)
        painter.setBrush(Qt.NoBrush)
