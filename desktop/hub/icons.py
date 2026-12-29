"""Thin-line vector icons drawn with QPainter, so they stay crisp and follow the theme."""
from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen

# Strokes on a 20x20 grid: "l" polyline, "e" ellipse (x, y, w, h), "r" rounded rectangle.
FILM = [("r", 2, 4, 16, 12), ("l", 6, 4, 6, 16), ("l", 14, 4, 14, 16), ("l", 8, 7, 12, 10, 8, 13, 8, 7)]
WAVE = [("l", 2, 10, 2, 10), ("l", 5, 7, 5, 13), ("l", 8, 3, 8, 17), ("l", 11, 6, 11, 14), ("l", 14, 8, 14, 12),
        ("l", 17, 5, 17, 15)]
TEXT = [("l", 3, 5, 17, 5), ("l", 3, 9, 17, 9), ("l", 3, 13, 13, 13), ("l", 3, 17, 10, 17)]
PEOPLE = [("e", 4, 3, 6, 6), ("e", 12, 5, 4, 4), ("l", 2, 17, 3, 12, 11, 12, 12, 17), ("l", 13, 12, 17, 12, 18, 16)]
GLOBE = [("e", 2, 2, 16, 16), ("e", 6, 2, 8, 16), ("l", 2, 10, 18, 10)]
MIC = [("r", 7, 2, 6, 10), ("l", 4, 10, 6, 14, 10, 15, 14, 14, 16, 10), ("l", 10, 15, 10, 18), ("l", 7, 18, 13, 18)]
STACK = [("l", 10, 2, 18, 6, 10, 10, 2, 6, 10, 2), ("l", 2, 10, 10, 14, 18, 10), ("l", 2, 14, 10, 18, 18, 14)]
FOLDER = [("l", 2, 5, 8, 5, 10, 7, 18, 7, 18, 16, 2, 16, 2, 5)]
PULSE = [("l", 1, 11, 6, 11, 8, 4, 12, 17, 14, 11, 19, 11)]
MERGE = [("l", 2, 4, 8, 10, 18, 10), ("l", 2, 16, 8, 10), ("l", 15, 7, 18, 10, 15, 13)]
EXPORT = [("l", 10, 13, 10, 2), ("l", 6, 6, 10, 2, 14, 6), ("l", 3, 12, 3, 18, 17, 18, 17, 12)]
CHECK = [("e", 2, 2, 16, 16), ("l", 6, 10, 9, 13, 14, 7)]
CHIP = [("r", 5, 5, 10, 10), ("l", 8, 2, 8, 5), ("l", 12, 2, 12, 5), ("l", 8, 15, 8, 18), ("l", 12, 15, 12, 18),
        ("l", 2, 8, 5, 8), ("l", 2, 12, 5, 12), ("l", 15, 8, 18, 8), ("l", 15, 12, 18, 12)]
ICONS = {"input": FILM, "ffmpeg": CHIP, "queue": STACK, "folder": FOLDER, "separator": WAVE, "asr": TEXT,
         "speaker": PEOPLE, "memory": STACK, "translator": GLOBE, "voice": MIC, "monitor": PULSE, "mux": MERGE,
         "output": EXPORT, "ready": CHECK}


def draw(painter: QPainter, name: str, box: QRectF, colour: QColor) -> None:
    painter.save()
    painter.translate(box.topLeft())
    painter.scale(box.width() / 20, box.height() / 20)
    painter.setPen(QPen(colour, 1.4, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
    painter.setBrush(Qt.NoBrush)
    for kind, *n in ICONS.get(name, CHIP):
        if kind == "l":
            path = QPainterPath(QPointF(n[0], n[1]))
            for x, y in zip(n[2::2], n[3::2]):
                path.lineTo(x, y)
            painter.drawPath(path)
        elif kind == "e":
            painter.drawEllipse(QRectF(*n))
        else:
            painter.drawRoundedRect(QRectF(*n), 2.5, 2.5)
    painter.restore()
