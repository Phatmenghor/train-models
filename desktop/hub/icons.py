"""24x24 thin-stroke SVG icons and the Shadow AI emblem, rendered at the screen's own resolution."""
from __future__ import annotations

from functools import lru_cache

from PySide6.QtCore import QByteArray, QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer

_SLIDERS = ('<path d="M4 6h9M17 6h3M4 12h3M11 12h9M4 18h11M19 18h1"/>'
            '<circle cx="15" cy="6" r="2"/><circle cx="9" cy="12" r="2"/><circle cx="17" cy="18" r="2"/>')
SHAPES = {
    "input": '<rect x="3" y="6" width="13" height="12" rx="2.5"/><path d="M16 10.5l5-3v9l-5-3"/>'
             '<circle cx="7.5" cy="10" r="1.3"/>',
    "ffmpeg": _SLIDERS,
    "mux": '<path d="M12 3l9 4.5-9 4.5-9-4.5z"/><path d="M3 12l9 4.5 9-4.5M3 16.5L12 21l9-4.5"/>',
    "queue": '<rect x="4" y="13" width="16" height="7" rx="2"/><path d="M6 9.5h12M8 6h8"/>',
    "folder": '<path d="M3 17V6.5a1.5 1.5 0 0 1 1.5-1.5H9l2 2.5h7.5A1.5 1.5 0 0 1 20 9v1.5"/>'
              '<path d="M3 17.5L5.8 11h15.7L19 18.2a1.2 1.2 0 0 1-1.1.8H4.5A1.5 1.5 0 0 1 3 17.5z"/>',
    "separator": '<path d="M3 10v4M6 7v10M9 9v6"/><path d="M12 3v18" stroke-dasharray="2 2.5"/>'
                 '<path d="M15 9v6M18 6v12M21 10v4"/>',
    "asr": '<rect x="3" y="5" width="18" height="14" rx="3"/><path d="M7 11h4M13.5 11H17M7 15h7M16.5 15h.5"/>',
    "speaker": '<circle cx="9" cy="8.5" r="3.5"/><path d="M3 20a6 6 0 0 1 12 0"/>'
               '<path d="M15 5.3a3.5 3.5 0 0 1 0 6.4M17 14.6A6 6 0 0 1 21 20"/>',
    "memory": '<ellipse cx="12" cy="5.5" rx="8" ry="2.8"/><path d="M4 5.5v13c0 1.5 3.6 2.8 8 2.8s8-1.3 8-2.8v-13"/>'
              '<path d="M4 12c0 1.5 3.6 2.8 8 2.8s8-1.3 8-2.8"/>',
    "translator": '<path d="M9.5 3l1.6 4.9L16 9.5l-4.9 1.6L9.5 16l-1.6-4.9L3 9.5l4.9-1.6z"/>'
                  '<path d="M13 21l3.5-8 3.5 8M14.2 18.3h4.6"/>',
    "voice": '<rect x="9" y="3" width="6" height="11" rx="3"/><path d="M6 11a6 6 0 0 0 12 0M12 17v4M9 21h6"/>'
             '<path d="M3.5 8a9 9 0 0 0 0 6M20.5 8a9 9 0 0 1 0 6"/>',
    "monitor": '<path d="M2 12h4l2.5-7 4 14 2.8-9 1.7 2h5"/>',
    "output": '<path d="M12 15V3M7.5 7.5L12 3l4.5 4.5"/><path d="M4 14v4.5A2.5 2.5 0 0 0 6.5 21h11a2.5 2.5 0 0 0 2.5-2.5V14"/>',
    "ready": '<path d="M12 3l8 3v5.5c0 5-3.4 8.2-8 9.5-4.6-1.3-8-4.5-8-9.5V6z"/><path d="M8.5 12l2.5 2.5 4.5-5"/>',
}
EMBLEM = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">
<defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1">
<stop offset="0" stop-color="#38E8FF"/><stop offset="1" stop-color="#9D7BFF"/></linearGradient></defs>
<g fill="none" stroke="url(#g)" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round">
<path d="M12 1.8l9.2 5.3v9.8L12 22.2l-9.2-5.3V7.1z"/><path d="M7 11v2M9.5 8.5v7M12 6.5v11M14.5 9v6M17 11v2"/></g></svg>"""


@lru_cache(maxsize=256)
def _renderer(svg: str) -> QSvgRenderer:
    return QSvgRenderer(QByteArray(svg.encode()))


def svg(name: str, colour: str) -> str:
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="{colour}" '
            f'stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round">{SHAPES[name]}</svg>')


def draw(painter: QPainter, name: str, box: QRectF, colour: QColor) -> None:
    _renderer(svg(name, colour.name())).render(painter, box)


def emblem(size: int, ratio: float = 2.0) -> QPixmap:
    pixmap = QPixmap(int(size * ratio), int(size * ratio))
    pixmap.fill(Qt.transparent)
    painter = QPainter(pixmap)
    _renderer(EMBLEM).render(painter)
    painter.end()
    pixmap.setDevicePixelRatio(ratio)
    return pixmap
