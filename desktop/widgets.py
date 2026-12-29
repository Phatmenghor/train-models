"""Reusable pieces: dark-theme KPI cards, data table with states, result view, schema-driven form, job table."""
from __future__ import annotations

import json
import math
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import (QBrush, QColor, QDesktopServices, QLinearGradient, QPainter, QPainterPath, QPen,
                           QSyntaxHighlighter, QTextCharFormat)
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDialog, QFileDialog, QFormLayout, QFrame,
                               QHBoxLayout, QHeaderView, QLabel, QLineEdit, QListWidget, QListWidgetItem,
                               QPlainTextEdit, QProgressBar, QPushButton, QTableWidget, QTableWidgetItem,
                               QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget)

from desktop.khmer import say
from desktop.i18n import tr
from desktop.theme import ACCENTS, COLORS, breakable, redact_secrets, state_color

ACTIONS = {  # job action -> states in which the API accepts it
    "pause": ("queued", "preparing", "running"),
    "resume": ("paused",),
    "cancel": ("pending", "queued", "preparing", "running", "pausing", "paused", "resuming"),
    "retry": ("failed", "cancelled", "completed"),
}
STATUSES = ("queued", "preparing", "running", "pausing", "paused", "cancelling", "cancelled", "failed", "completed")
OUTPUT_ROOTS = ("outputs/", "reports/", "jobs/", "inputs/")


def show(value) -> str:
    """One table cell of text for any JSON value."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return tr("yes") if value else tr("no")
    if isinstance(value, float):
        return f"{value:.4g}" if abs(value) < 10000 else f"{value:.0f}"
    if isinstance(value, list):
        return ", ".join(show(v) for v in value)
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


def when(stamp) -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(stamp)) if stamp else ""


def megabytes(size) -> str:
    return "" if size is None else f"{size / 1e6:.1f} MB"


def parameters(count) -> str:
    if count is None:
        return ""
    if count >= 1e9:
        return f"{count / 1e9:.3g}B"
    if count >= 1e6:
        return f"{count / 1e6:.3g}M"
    if count >= 1e3:
        return f"{count / 1e3:.3g}K"
    return str(count)


def commercial(value) -> str:
    if value is None:
        return ""
    return tr("commercial") if value else tr("research_only")


def button(key: str, slot=None, name: str | None = None, *, primary: bool = False, danger: bool = False) -> QPushButton:
    widget = QPushButton(tr(key).replace("&", "&&"))  # a lone & is a shortcut mark and vanishes
    widget.setObjectName(name or key)
    if primary:
        widget.setProperty("primary", True)
    if danger:
        widget.setProperty("danger", True)
    if slot:
        widget.clicked.connect(lambda _=False: slot())
    return widget


def row(*widgets) -> QHBoxLayout:
    layout = QHBoxLayout()
    for widget in widgets:
        if widget is None:
            layout.addStretch()
        else:
            layout.addWidget(widget)
    return layout


def heading(key: str) -> QLabel:
    label = QLabel(breakable(tr(key)))
    label.setProperty("heading", True)
    return label


class ChoiceBox(QComboBox):
    """QComboBox that ignores mouse wheel events unless it has explicit focus."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setFocusPolicy(Qt.StrongFocus)

    def wheelEvent(self, event) -> None:
        if not self.hasFocus():
            event.ignore()
            return
        super().wheelEvent(event)


class TraceSparkline(QWidget):
    """Compact 28px QPainter sparkline for live hardware or metric traces."""

    def __init__(self, accent: str = ACCENTS["cpu"], max_points: int = 30, parent: QWidget | None = None):
        super().__init__(parent)
        self.accent = QColor(accent)
        self.max_points = max_points
        self.samples: list[float] = []
        self.setFixedHeight(28)

    def push(self, value: float) -> None:
        if not isinstance(value, (int, float)) or not math.isfinite(value):
            return
        self.samples.append(float(value))
        if len(self.samples) > self.max_points:
            self.samples = self.samples[-self.max_points:]
        self.update()

    def clear(self) -> None:
        if self.samples:
            self.samples.clear()
            self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        rect = self.rect().adjusted(1, 2, -1, -2)
        if len(self.samples) < 2:
            painter.setPen(QPen(QColor(COLORS["border"]), 1))
            y = rect.bottom() - 2
            painter.drawLine(QPointF(rect.left(), y), QPointF(rect.right(), y))
            painter.end()
            return

        lo = min(self.samples)
        hi = max(self.samples)
        span = hi - lo
        if span < 1e-6:
            lo, hi = max(0.0, lo - 1.0), hi + 1.0
            span = hi - lo

        pts: list[QPointF] = []
        count = len(self.samples)
        for i, val in enumerate(self.samples):
            x = rect.left() + (i / (count - 1)) * rect.width()
            y = rect.bottom() - ((val - lo) / span) * rect.height()
            pts.append(QPointF(x, y))

        fill_path = QPainterPath()
        fill_path.moveTo(pts[0].x(), rect.bottom())
        for pt in pts:
            fill_path.lineTo(pt)
        fill_path.lineTo(pts[-1].x(), rect.bottom())
        fill_path.closeSubpath()

        fill_color = QColor(self.accent)
        fill_color.setAlpha(42)
        painter.fillPath(fill_path, QBrush(fill_color))

        line_path = QPainterPath(pts[0])
        for pt in pts[1:]:
            line_path.lineTo(pt)
        painter.setPen(QPen(self.accent, 1.8))
        painter.drawPath(line_path)

        painter.setBrush(self.accent)
        painter.setPen(Qt.NoPen)
        painter.drawEllipse(pts[-1], 2.5, 2.5)
        painter.end()


class MetricCard(QFrame):
    """Compact Shadow-style KPI card with accent top border, value, detail, and optional sparkline."""

    def __init__(self, title_key: str, accent: str = ACCENTS["cpu"], show_sparkline: bool = True,
                 name: str | None = None, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName(name or f"metric_{title_key}")
        self.setMinimumWidth(0)
        self.accent = accent
        self.setStyleSheet(
            f"QFrame#{self.objectName()} {{"
            f" background-color: {COLORS['surface']};"
            f" border: 1px solid {COLORS['border']};"
            f" border-top: 3px solid {accent};"
            f" border-radius: 8px;"
            f"}}"
        )
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(4)

        self.title_label = QLabel(tr(title_key).upper())
        self.title_label.setStyleSheet(
            f"color: {COLORS['text_muted']}; font-size: 11px; font-weight: 600; background: transparent;"
        )
        self.value_label = QLabel(tr("unavailable"))
        self.value_label.setObjectName(f"{self.objectName()}_value")
        self.value_label.setStyleSheet(
            f"color: {COLORS['text_muted']}; font-size: 20px; font-weight: 600; background: transparent;"
        )
        self.detail_label = QLabel("")
        self.detail_label.setObjectName(f"{self.objectName()}_detail")
        self.detail_label.setWordWrap(True)
        self.detail_label.setMinimumHeight(32)  # two lines, or a wrapped detail draws over itself
        self.detail_label.setAlignment(Qt.AlignTop)
        self.detail_label.setStyleSheet(
            f"color: {COLORS['text_muted']}; font-size: 12px; background: transparent;"
        )

        layout.addWidget(self.title_label)
        layout.addWidget(self.value_label)
        layout.addWidget(self.detail_label)

        self.sparkline: TraceSparkline | None = None
        if show_sparkline:
            self.sparkline = TraceSparkline(accent)
            layout.addWidget(self.sparkline)

    def set_metric(self, value: str | None, detail: str = "", sample: float | None = None) -> None:
        if value is None or str(value).strip() == "":
            self.value_label.setText(tr("unavailable"))
            self.value_label.setStyleSheet(
                f"color: {COLORS['text_muted']}; font-size: 20px; font-weight: 600; background: transparent;"
            )
            self.detail_label.setText(breakable(detail))
            if self.sparkline:
                self.sparkline.clear()
            return
        self.value_label.setText(str(value))
        self.value_label.setStyleSheet(
            f"color: {COLORS['text']}; font-size: 20px; font-weight: 600; background: transparent;"
        )
        self.detail_label.setText(breakable(detail))
        if self.sparkline and sample is not None:
            self.sparkline.push(sample)


_UNSET = object()


class DataTable(QWidget):
    """Rows of dicts with loading, empty and error states, status coloring, and optional inline filter."""
    selected = Signal(object)  # the current row dict, or None
    edited = Signal(object, str, str)  # row, column key, new text

    def __init__(self, columns: list[tuple], key: str = "id", editable: tuple = (), name: str = "table",
                 searchable: bool = False):
        super().__init__()
        self.columns, self.key, self.editable = columns, key, editable
        self.rows: list[dict] = []
        self._visible_rows: list[dict] = []
        self._filter_text: str = ""
        self._filter_predicate = None
        self._current = None
        self._loaded = False

        self.filter_input: QLineEdit | None = None
        if searchable:
            self.filter_input = QLineEdit()
            self.filter_input.setObjectName(f"{name}_filter")
            self.filter_input.setPlaceholderText(tr("search"))
            self.filter_input.textChanged.connect(self.set_filter)

        self.state = QLabel(tr("loading"))
        self.state.setObjectName(f"{name}_state")
        self.state.setProperty("muted", True)
        self.state.setWordWrap(True)

        self.table = QTableWidget(0, len(columns))
        self.table.setObjectName(name)
        self.table.setHorizontalHeaderLabels([tr(c[1]) for c in columns])
        self.table.setAlternatingRowColors(True)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.ExtendedSelection)
        if not editable:
            self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeToContents)
        header.setStretchLastSection(True)
        header.setMaximumSectionSize(420)
        self.table.verticalHeader().setVisible(False)
        self.table.setMinimumHeight(140)
        self.table.itemSelectionChanged.connect(self._selection)
        self.table.itemChanged.connect(self._changed)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        if self.filter_input is not None:
            layout.addWidget(self.filter_input)
        layout.addWidget(self.state)
        layout.addWidget(self.table)

    def set_filter(self, text: str = "", predicate=_UNSET) -> None:
        self._filter_text = text.strip().lower()
        if predicate is not _UNSET:
            self._filter_predicate = predicate
        if self._loaded:
            self._render_rows()

    def set_predicate(self, predicate) -> None:
        self._filter_predicate = predicate
        if self._loaded:
            self._render_rows()

    def loading(self) -> None:
        if not self._loaded:
            self.state.setText(tr("loading"))
            self.state.show()

    def error(self, message: str) -> None:
        self.state.setText(f"{tr('error')}: {message}")
        self.state.show()

    def _matches(self, record: dict) -> bool:
        if self._filter_predicate and not self._filter_predicate(record):
            return False
        if not self._filter_text:
            return True
        needle = self._filter_text
        for column in self.columns:
            val = record.get(column[0])
            if needle in show(val).lower():
                return True
        return False

    def set_rows(self, rows: list[dict], force: bool = False) -> None:
        if self.table.state() == QAbstractItemView.EditingState:
            return  # never pull a cell editor from under the user
        if self._loaded and rows == self.rows and not force:
            self.state.setText(tr("empty"))
            self.state.setVisible(not self._visible_rows)
            return
        self._loaded = True
        self.rows = rows
        self._render_rows()

    def _render_rows(self) -> None:
        visible = [r for r in self.rows if self._matches(r)]
        self.state.setText(tr("empty"))
        self.state.setVisible(not visible)
        chosen = {r.get(self.key) for r in self.selection()}
        vbar = self.table.verticalScrollBar()
        hbar = self.table.horizontalScrollBar()
        saved_vscroll = vbar.value() if vbar is not None else 0
        saved_hscroll = hbar.value() if hbar is not None else 0
        self._visible_rows = visible
        self.table.setUpdatesEnabled(False)
        self.table.blockSignals(True)
        try:
            self.table.clearContents()
            self.table.setRowCount(len(visible))
            for r, record in enumerate(visible):
                for c, column in enumerate(self.columns):
                    name, formatter = column[0], column[2] if len(column) > 2 else show
                    value = record.get(name)
                    if name == "progress":
                        bar = QProgressBar()
                        bar.setValue(int(round(100 * (value or 0))))
                        self.table.setCellWidget(r, c, bar)
                        continue
                    item = QTableWidgetItem(formatter(value))
                    item.setToolTip(item.text())
                    if name in ("status", "approval"):
                        color = state_color(value)
                        if color:
                            item.setForeground(QColor(color))
                    if name not in self.editable:
                        item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                    self.table.setItem(r, c, item)
                if record.get(self.key) in chosen:
                    for c in range(len(self.columns)):
                        if self.table.item(r, c):
                            self.table.item(r, c).setSelected(True)
        finally:
            self.table.blockSignals(False)
            self.table.setUpdatesEnabled(True)
        if vbar is not None:
            vbar.setValue(min(saved_vscroll, vbar.maximum()))
        if hbar is not None:
            hbar.setValue(min(saved_hscroll, hbar.maximum()))
        self._selection()

    def selection(self) -> list[dict]:
        indexes = sorted({i.row() for i in self.table.selectedIndexes()})
        return [self._visible_rows[i] for i in indexes if i < len(self._visible_rows)]

    def current(self) -> dict | None:
        chosen = self.selection()
        return chosen[0] if chosen else None

    def _selection(self) -> None:
        current = self.current()
        if current != self._current:
            self._current = current
            self.selected.emit(current)

    def _changed(self, item: QTableWidgetItem) -> None:
        if item.row() < len(self._visible_rows):
            self.edited.emit(self._visible_rows[item.row()], self.columns[item.column()][0], item.text())


class ResultView(QTreeWidget):
    """Any JSON value as a readable tree. Lists of records become one branch per record."""

    def __init__(self, name: str = "result_view"):
        super().__init__()
        self.setObjectName(name)
        self.setAlternatingRowColors(True)
        self.setHeaderLabels([tr("key"), tr("value")])
        self.header().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.setMinimumHeight(140)
        self._value = object()

    def set_value(self, value) -> None:
        if value == self._value:
            return
        self._value = value
        self.clear()
        if value in (None, {}, []):
            self.addTopLevelItem(QTreeWidgetItem([tr("empty")]))
            return
        self._add(self.invisibleRootItem(), value)
        self.expandToDepth(1)

    def _add(self, parent: QTreeWidgetItem, value) -> None:
        pairs = value.items() if isinstance(value, dict) else enumerate(value, 1)
        for key, child in pairs:
            nested = isinstance(child, dict) or (isinstance(child, list) and any(isinstance(c, dict) for c in child))
            item = QTreeWidgetItem([str(key), "" if nested else show(child)])
            item.setToolTip(1, item.text(1))
            parent.addChild(item)
            if nested:
                self._add(item, child)

    def text_dump(self) -> str:
        def walk(item):
            yield f"{item.text(0)} {item.text(1)}"
            for i in range(item.childCount()):
                yield from walk(item.child(i))

        return "\n".join(walk(self.invisibleRootItem()))


@dataclass
class Field:
    key: str
    label: str
    kind: str = "text"  # text multiline int float bool choice multi file glossary
    default: object = None
    options: tuple = ()
    source: str = ""  # options loaded from the API: models:<component>, catalog, datasets, versions ...
    required: bool = False
    advanced: bool = False
    numeric_text: bool = False  # text field whose digits are sent as a number (batch_size: auto|N)
    extra: dict = field(default_factory=dict)
    translated: bool = False  # show each choice in the interface language, not as its raw value


def load_options(api, source: str, done, fail, owner) -> None:
    kind, _, argument = source.partition(":")
    if kind == "models":
        api.get("/models", lambda models: done([m["id"] for m in models if m.get("installed")
                                                and argument in ("", m.get("component"))]), fail, owner)
    elif kind == "datasets":
        api.get("/datasets", lambda rows: done([d["name"] for d in rows]), fail, owner)
    elif kind == "sources":
        api.get("/datasets/sources",
                lambda rows: done([s["id"] for s in rows if s.get("files") or s.get("sample")]), fail, owner)
    elif kind == "operations":
        api.get("/optimize/operations", lambda data: done(data["operations"]), fail, owner)
    elif kind == "versions":
        def fetch():
            return [f"{d['name']}/{v['version']}" for d in api.request("GET", "/datasets")
                    for v in api.request("GET", f"/datasets/{d['name']}/versions")]

        api.run(fetch, done, fail, owner)


class Form(QWidget):
    """Builds inputs from a list of Field, uploads chosen files, then calls `submit(values)`."""

    def __init__(self, app, fields: list[Field], submit, button_key: str = "start", name: str = "form"):
        super().__init__()
        self.app, self.fields, self.submit_values = app, fields, submit
        self.setObjectName(name)
        self.inputs: dict[str, QWidget] = {}
        self.layout_ = QFormLayout(self)
        self.layout_.setRowWrapPolicy(QFormLayout.WrapLongRows)
        self.layout_.setContentsMargins(0, 0, 0, 0)
        for item in fields:
            widget, holder = self._make(item)
            widget.setObjectName(f"{name}_{item.key}")
            widget.setAccessibleName(tr(item.label))
            self.inputs[item.key] = widget
            self.layout_.addRow(tr(item.label), holder)
            item.extra["holder"] = holder
        self.button = button(button_key, self._submit, f"{name}_submit", primary=True)
        self.message = QLabel()
        self.message.setObjectName(f"{name}_message")
        self.message.setWordWrap(True)
        line = row(self.button, self.message)
        line.setStretch(1, 1)
        self.layout_.addRow(line)
        self.set_advanced(app.advanced)

    def _make(self, item: Field):
        if item.kind in ("multiline", "glossary"):
            widget = QPlainTextEdit(str(item.default or ""))
            widget.setFixedHeight(90 if item.kind == "multiline" else 60)
        elif item.kind == "bool":
            widget = QCheckBox()
            widget.setChecked(bool(item.default))
        elif item.kind == "choice":
            widget = ChoiceBox()
            self._fill(widget, item, item.options)
        elif item.kind == "multi":
            widget = QListWidget()
            widget.setFixedHeight(90)
        else:
            widget = QLineEdit("" if item.default is None else str(item.default))
            if item.default is None and not item.required and item.kind != "file":
                widget.setPlaceholderText(tr("default"))
            if item.kind == "file":
                holder = QWidget()
                layout = row(widget, button("browse", lambda w=widget: self._browse(w), f"browse_{item.key}"))
                layout.setContentsMargins(0, 0, 0, 0)
                holder.setLayout(layout)
                return widget, holder
        return widget, widget

    def _browse(self, target: QLineEdit) -> None:
        dialog = QFileDialog(self)
        dialog.setFileMode(QFileDialog.ExistingFile)
        dialog.fileSelected.connect(target.setText)
        dialog.open()

    def _fill(self, combo: QComboBox, item: Field, options) -> None:
        chosen = combo.currentData() if combo.count() else item.default
        combo.clear()
        if not item.required:
            combo.addItem(tr("default"), None)
        for option in options:
            combo.addItem(tr(option) if item.translated else str(option), option)
        index = combo.findData(chosen)
        combo.setCurrentIndex(max(index, 0))

    def reload(self) -> None:
        for item in self.fields:
            if not item.source:
                continue
            widget = self.inputs[item.key]

            def done(options, widget=widget, item=item):
                if item.kind == "multi":
                    checked = set(self._checked(widget))
                    if [widget.item(i).text() for i in range(widget.count())] == options:
                        return
                    widget.clear()
                    for option in options:
                        entry = QListWidgetItem(option, widget)
                        entry.setFlags(entry.flags() | Qt.ItemIsUserCheckable)
                        entry.setCheckState(Qt.Checked if option in checked else Qt.Unchecked)
                elif [widget.itemData(i) for i in range(widget.count()) if widget.itemData(i) is not None] != options:
                    self._fill(widget, item, options)

            load_options(self.app.api, item.source, done, self.fail, self)

    def set_advanced(self, visible: bool) -> None:
        for item in self.fields:
            if item.advanced:
                self.layout_.setRowVisible(item.extra["holder"], visible)

    @staticmethod
    def _checked(widget: QListWidget) -> list[str]:
        return [widget.item(i).text() for i in range(widget.count()) if widget.item(i).checkState() == Qt.Checked]

    def values(self) -> dict:
        """Only what the user set; empty optional fields are left to the server's defaults."""
        result = {}
        for item in self.fields:
            widget = self.inputs[item.key]
            if item.kind == "bool":
                value = widget.isChecked()
                if value == bool(item.default):
                    continue
            elif item.kind == "choice":
                value = widget.currentData()
            elif item.kind == "multi":
                value = self._checked(widget)
            elif item.kind in ("multiline", "glossary"):
                value = widget.toPlainText().strip()
            else:
                value = widget.text().strip()
            if value in (None, "", []):
                if item.required:
                    raise ValueError(f"{tr(item.label)}: {tr('required')}")
                continue
            if item.kind == "int" or (item.numeric_text and str(value).isdigit()):
                value = int(value)
            elif item.kind == "float":
                value = float(value)
            elif item.kind == "glossary":
                pairs = [line.split("=", 1) for line in value.splitlines() if line.strip()]
                if any(len(p) != 2 or not p[0].strip() or not p[1].strip() for p in pairs):
                    raise ValueError(tr("glossary_bad"))
                value = {a.strip(): b.strip() for a, b in pairs}
            result[item.key] = value
        return result

    def fail(self, message: str) -> None:
        self.button.setEnabled(True)
        self.message.setText(f"{tr('error')}: {message}")

    def done(self, message: str = "") -> None:
        self.button.setEnabled(True)
        self.message.setText(message or tr("done"))

    def _submit(self) -> None:
        try:
            values = self.values()
        except ValueError as error:
            return self.fail(str(error))
        # A file field holds a local path (uploaded first) or a path that already exists on the server.
        local = {f.key: Path(values[f.key]) for f in self.fields
                 if f.kind == "file" and f.key in values and Path(values[f.key]).is_file()}
        self.button.setEnabled(False)
        if not local:
            self.message.setText("")
            return self.submit_values(values)
        self.message.setText(tr("uploading"))
        api = self.app.api

        def uploaded(paths: dict) -> None:
            self.button.setEnabled(False)
            self.submit_values({**values, **paths})

        api.run(lambda: {key: api.upload_now(path) for key, path in local.items()}, uploaded, self.fail, self)


def output_files(job: dict) -> list[str]:
    """Every data-relative file path mentioned in a job result."""
    found: list[str] = []

    def walk(value):
        if isinstance(value, str) and value.startswith(OUTPUT_ROOTS) and value not in found:
            found.append(value)
        elif isinstance(value, dict):
            for child in value.values():
                walk(child)
        elif isinstance(value, list):
            for child in value:
                walk(child)

    walk(job.get("result"))
    return found


def save_file(app, path: str, open_after: bool = True) -> None:
    folder = Path(app.download_folder)

    def saved(target: str) -> None:
        app.notify(f"{tr('saved_to')} {target}")
        if open_after:
            QDesktopServices.openUrl(QUrl.fromLocalFile(target))

    app.api.run(lambda: app.api.download_now(path, folder), saved, app.notify_error)


class _LogHighlighter(QSyntaxHighlighter):
    """Colorizes log lines by severity and dims leading timestamps."""
    _TS = re.compile(r"^\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}")
    # "failed=0" and "0 failed" report success, so they are not coloured as errors.
    _ERR = re.compile(r"(?i)\b(error|exception|traceback|critical|(?<!\b0 )failed(?![=:] ?0\b))\b")
    _WARN = re.compile(r"(?i)\b(warn|warning)\b")

    def __init__(self, document):
        super().__init__(document)
        self.ts_fmt = QTextCharFormat()
        self.ts_fmt.setForeground(QColor(COLORS["text_disabled"]))
        self.err_fmt = QTextCharFormat()
        self.err_fmt.setForeground(QColor("#e5636b"))
        self.warn_fmt = QTextCharFormat()
        self.warn_fmt.setForeground(QColor("#e5a33d"))

    def highlightBlock(self, text: str) -> None:
        if self._ERR.search(text):
            self.setFormat(0, len(text), self.err_fmt)
        elif self._WARN.search(text):
            self.setFormat(0, len(text), self.warn_fmt)
        match = self._TS.match(text)
        if match:
            self.setFormat(match.start(), match.end() - match.start(), self.ts_fmt)


class LogViewer(QPlainTextEdit):
    """Colorized, secret-redacting log viewer that follows tail only when user is at bottom."""

    def __init__(self, name: str = "log_text", parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName(name)
        self.setReadOnly(True)
        self.setMinimumHeight(120)
        self._warnings_errors_only = False
        self._level_filter = ""
        self._search_filter = ""
        self._auto_scroll = True
        self._raw_text = ""
        self._highlighter = _LogHighlighter(self.document())

    def set_warnings_errors_only(self, enabled: bool) -> None:
        if enabled != self._warnings_errors_only:
            self._warnings_errors_only = enabled
            self._apply_text(self._raw_text)

    def set_level_filter(self, level: str) -> None:
        norm = (level or "").strip().lower()
        if norm != self._level_filter:
            self._level_filter = norm
            self._apply_text(self._raw_text)

    def set_search_filter(self, query: str) -> None:
        norm = (query or "").strip().lower()
        if norm != self._search_filter:
            self._search_filter = norm
            self._apply_text(self._raw_text)

    def set_auto_scroll(self, enabled: bool) -> None:
        self._auto_scroll = bool(enabled)

    def set_log_text(self, text: str) -> None:
        self._raw_text = text or ""
        self._apply_text(self._raw_text)

    def append_log_text(self, chunk: str) -> None:
        if not chunk:
            return
        self._raw_text = f"{self._raw_text}\n{chunk}" if self._raw_text else chunk
        self._apply_text(self._raw_text)

    def clear_logs(self) -> None:
        self._raw_text = ""
        self._apply_text("")

    def _apply_text(self, raw: str) -> None:
        redacted = redact_secrets(raw)
        if redacted and (self._warnings_errors_only or self._level_filter or self._search_filter):
            lines = redacted.splitlines()
            if self._warnings_errors_only:
                lines = [
                    line for line in lines
                    if _LogHighlighter._ERR.search(line) or _LogHighlighter._WARN.search(line)
                ]
            if self._level_filter == "error":
                lines = [line for line in lines if _LogHighlighter._ERR.search(line)]
            elif self._level_filter == "warning":
                lines = [
                    line for line in lines
                    if _LogHighlighter._WARN.search(line) or _LogHighlighter._ERR.search(line)
                ]
            if self._search_filter:
                needle = self._search_filter
                lines = [line for line in lines if needle in line.lower()]
            display = "\n".join(lines) or tr("empty")
        else:
            display = redacted or tr("empty")
        if display == self.toPlainText():
            return
        bar = self.verticalScrollBar()
        at_bottom = bar.value() >= bar.maximum() - 4 or not self.toPlainText()
        previous = bar.value()
        self.setPlainText(display)
        if self._auto_scroll and at_bottom:
            bar.setValue(bar.maximum())
        else:
            bar.setValue(min(previous, bar.maximum()))


class LogView(QWidget):
    def __init__(self, app):
        super().__init__()
        self.app, self.job_id = app, None
        self.level = ChoiceBox()
        self.level.setObjectName("log_level")
        for value in ("", "info", "warning", "error"):
            self.level.addItem(value or tr("all"), value)
        self.query = QLineEdit()
        self.query.setObjectName("log_search")
        self.query.setPlaceholderText(tr("search"))
        self.warn_only = QCheckBox(tr("warnings_errors_only"))
        self.warn_only.setObjectName("log_warn_only")
        self.text = LogViewer("log_text")
        self.level.currentIndexChanged.connect(self.refresh)
        self.query.returnPressed.connect(self.refresh)
        self.warn_only.toggled.connect(self.text.set_warnings_errors_only)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(row(QLabel(tr("logs")), self.level, self.query, self.warn_only))
        layout.addWidget(self.text)

    def set_job(self, job_id: str | None) -> None:
        if job_id != self.job_id:
            self.job_id = job_id
            self.text.clear()
        self.refresh()

    def refresh(self, *_) -> None:
        job_id = self.job_id
        if not job_id:
            return

        def done(lines):
            if job_id != self.job_id:
                return
            content = "\n".join(f"{when(x['ts'])} {x['level']}: {x['message']}" for x in lines) or tr("empty")
            self.text.set_log_text(content)

        self.app.api.get(f"/jobs/{job_id}/logs", done, self.app.notify_error, self,
                         level=self.level.currentData(), search=self.query.text())


class JobTable(QWidget):
    """Jobs of the given types with search, status filter, paging and every job action."""
    selected = Signal(object)
    PAGE = 15

    def __init__(self, app, types: tuple = (), name: str = "jobs"):
        super().__init__()
        self.app, self.types, self.offset = app, types, 0
        self.follow_id = None  # job to select as soon as it is listed
        self.table = DataTable([("id", "id"), ("type", "type", say), ("status", "status", tr), ("progress", "progress"),
                                ("stage", "stage", say), ("message", "message", say), ("created_at", "created_at", when)],
                               name=f"{name}_table")
        self.table.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.query = QLineEdit()
        self.query.setObjectName(f"{name}_search")
        self.query.setPlaceholderText(tr("search"))
        self.query.returnPressed.connect(self._filtered)
        self.query.textChanged.connect(lambda _: self._filtered())
        self.status = ChoiceBox()
        self.status.setObjectName(f"{name}_status")
        self.status.addItem(tr("all"), "")
        for value in STATUSES:
            self.status.addItem(tr(value), value)
        self.status.currentIndexChanged.connect(lambda _: self._filtered())
        filters = [self.query, self.status]
        self.kind = None
        if len(types) > 1:
            self.kind = ChoiceBox()
            self.kind.setObjectName(f"{name}_type")
            for value in types:
                self.kind.addItem(value or tr("all"), value)
            self.kind.currentIndexChanged.connect(lambda _: self._filtered())
            filters.append(self.kind)
        self.buttons = {
            a: button(a, lambda a=a: self.act(a), f"{name}_{a}", danger=(a == "cancel"))
            for a in ACTIONS
        }
        self.buttons.update({k: button(k, getattr(self, f"show_{k}"), f"{name}_{k}")
                             for k in ("logs", "result", "open_output")})
        self.previous = button("previous", lambda: self._move(-1), f"{name}_previous")
        self.following = button("next", lambda: self._move(1), f"{name}_next")
        self.page_label = QLabel()
        self.page_label.setProperty("muted", True)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(row(*filters))
        layout.addWidget(self.table)
        layout.addLayout(row(*self.buttons.values(), None, self.previous, self.page_label, self.following))
        self.table.selected.connect(self._selection)
        self._selection(None)
        self.previous.setEnabled(False)
        self.following.setEnabled(False)

    def _type(self) -> str:
        if self.kind:
            return self.kind.currentData()
        return self.types[0] if self.types else ""

    def _filtered(self) -> None:
        self.offset = 0
        self.refresh()

    def _move(self, direction: int) -> None:
        self.offset = max(0, self.offset + direction * self.PAGE)
        self.refresh()

    def refresh(self) -> None:
        self.table.loading()
        query = {"type": self._type(), "status": self.status.currentData(), "search": self.query.text(),
                 "offset": self.offset}

        def done(rows):
            current = {"type": self._type(), "status": self.status.currentData(), "search": self.query.text(),
                       "offset": self.offset}
            if current != query:
                return  # an answer for filters the user has since changed
            self.table.set_rows(rows[:self.PAGE])
            for index, job in enumerate(rows[:self.PAGE]):
                if job["id"] == self.follow_id:
                    self.table.table.selectRow(index)
                    self.follow_id = None
            self.previous.setEnabled(self.offset > 0)
            self.following.setEnabled(len(rows) > self.PAGE)
            self.page_label.setText(f"{tr('page')} {self.offset // self.PAGE + 1}")

        # one extra row tells whether there is a next page
        self.app.api.get("/jobs", done, self.table.error, self, limit=self.PAGE + 1, **query)

    def _selection(self, job) -> None:
        status = job["status"] if job else None
        for action, states in ACTIONS.items():
            self.buttons[action].setEnabled(status in states)
        self.buttons["logs"].setEnabled(bool(job))
        self.buttons["result"].setEnabled(bool(job and (job["result"] or job["error"])))
        self.buttons["open_output"].setEnabled(bool(job and output_files(job)))
        self.selected.emit(job)

    def act(self, action: str, params: dict | None = None, job: dict | None = None) -> None:
        job = job or self.table.current()
        if not job:
            return self.app.notify(tr("select_row"))
        self.app.api.send("POST", f"/jobs/{job['id']}/{action}", params,
                          lambda _: self.refresh(), self.app.notify_error, self)

    def _dialog(self, title: str, content: QWidget) -> QDialog:
        dialog = QDialog(self)
        dialog.setAttribute(Qt.WA_DeleteOnClose)
        dialog.setWindowTitle(title)
        dialog.resize(760, 480)
        layout = QVBoxLayout(dialog)
        layout.addWidget(content)
        layout.addLayout(row(None, button("close", dialog.close)))
        dialog.open()
        return dialog

    def show_logs(self) -> None:
        job = self.table.current()
        view = LogView(self.app)
        self._dialog(f"{tr('logs')} {job['id']}", view).setObjectName("log_dialog")
        view.set_job(job["id"])

    def show_result(self) -> None:
        job = self.table.current()
        view = ResultView("dialog_result")
        view.set_value({"error": job["error"]} if job["error"] else job["result"])
        self._dialog(f"{tr('result')} {job['id']}", view).setObjectName("result_dialog")

    def show_open_output(self) -> None:
        listing = QListWidget()
        listing.setObjectName("output_list")
        files = output_files(self.table.current())
        listing.addItems(files)
        # The finished video is what people come here for; subtitles and reports are listed around it.
        listing.setCurrentRow(next((i for i, f in enumerate(files) if f.endswith((".mp4", ".mkv"))), 0))
        holder = QWidget()
        layout = QVBoxLayout(holder)
        layout.addWidget(listing)
        layout.addLayout(row(button("open", lambda: save_file(self.app, listing.currentItem().text()),
                                    "output_open", primary=True), None))
        self._dialog(tr("open_output"), holder).setObjectName("output_dialog")


def submit_job(app, form: Form, jobs_table: JobTable | None, job_type: str, params: dict,
               path: str = "/jobs", body: dict | None = None, after=None) -> None:
    def queued(job):
        form.done(f"{tr('queued_job')}: {job['id']}")
        if jobs_table:
            jobs_table.follow_id, jobs_table.offset = job["id"], 0
            jobs_table.refresh()
        if after:
            after(job)

    app.api.send("POST", path, body if body is not None else {"type": job_type, "params": params},
                 queued, form.fail, form)


class LossChartWidget(QWidget):
    """Dark Shadow-styled QPainter line chart plotting training and validation loss over steps."""
    TRAIN_COLOR = QColor(ACCENTS["train_loss"])
    EVAL_COLOR = QColor(ACCENTS["val_loss"])
    BG_COLOR = QColor(COLORS["surface"])
    BORDER_COLOR = QColor(COLORS["border"])
    GRID_COLOR = QColor(COLORS["gridline"])
    TEXT_COLOR = QColor(COLORS["text_muted"])

    def __init__(self, name: str = "loss_chart"):
        super().__init__()
        self.setObjectName(name)
        self.setMinimumHeight(180)
        self.train_points: list[tuple[float, float]] = []
        self.eval_points: list[tuple[float, float]] = []

    def set_history(self, history: list[dict]) -> None:
        train: list[tuple[float, float]] = []
        eval_: list[tuple[float, float]] = []
        for entry in history:
            step, loss = entry.get("step"), entry.get("loss")
            if not isinstance(step, (int, float)) or not isinstance(loss, (int, float)):
                continue
            if not (math.isfinite(step) and math.isfinite(loss)):
                continue
            point = (float(step), float(loss))
            if entry.get("type") == "train":
                train.append(point)
            elif entry.get("type") == "eval":
                eval_.append(point)
        train.sort(key=lambda p: p[0])
        eval_.sort(key=lambda p: p[0])
        self.train_points, self.eval_points = train, eval_
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        rect = self.rect().adjusted(1, 1, -1, -1)
        painter.fillRect(rect, self.BG_COLOR)
        painter.setPen(QPen(self.BORDER_COLOR, 1))
        painter.drawRoundedRect(rect, 6, 6)

        all_points = self.train_points + self.eval_points
        if not all_points:
            painter.setPen(self.TEXT_COLOR)
            painter.drawText(rect, Qt.AlignCenter, tr("no_metrics"))
            painter.end()
            return

        left, top, right, bottom = 56, 28, 16, 26
        plot = QRectF(left, top, max(10, self.width() - left - right), max(10, self.height() - top - bottom))
        xs = [p[0] for p in all_points]
        ys = [p[1] for p in all_points]
        min_x, max_x = min(xs), max(xs)
        if min_x == max_x:
            min_x, max_x = max(0.0, min_x - 1.0), max_x + 1.0
        min_y, max_y = min(ys), max(ys)
        if min_y == max_y:
            pad = max(0.1, abs(min_y) * 0.1)
            min_y, max_y = min_y - pad, max_y + pad
        else:
            pad = (max_y - min_y) * 0.05
            min_y, max_y = min_y - pad, max_y + pad

        def to_point(x: float, y: float) -> QPointF:
            px = plot.left() + (x - min_x) / (max_x - min_x) * plot.width()
            py = plot.bottom() - (y - min_y) / (max_y - min_y) * plot.height()
            return QPointF(px, py)

        # Horizontal grid lines and Y-axis ticks
        for idx in range(4):
            frac = idx / 3
            y_val = min_y + frac * (max_y - min_y)
            py = plot.bottom() - frac * plot.height()
            painter.setPen(QPen(self.GRID_COLOR, 1, Qt.DashLine))
            painter.drawLine(QPointF(plot.left(), py), QPointF(plot.right(), py))
            painter.setPen(self.TEXT_COLOR)
            painter.drawText(QRectF(4, py - 8, left - 10, 16), Qt.AlignRight | Qt.AlignVCenter, f"{y_val:.3g}")

        # Axes border
        painter.setPen(QPen(self.GRID_COLOR, 1))
        painter.drawLine(plot.bottomLeft(), plot.bottomRight())
        painter.drawLine(plot.topLeft(), plot.bottomLeft())

        # X-axis labels
        painter.setPen(self.TEXT_COLOR)
        raw_min_x, raw_max_x = min(xs), max(xs)
        if raw_min_x == raw_max_x:
            cx = to_point(raw_min_x, min_y).x()
            painter.drawText(QRectF(cx - 30, plot.bottom() + 4, 60, 18), Qt.AlignCenter, f"{int(round(raw_min_x))}")
        else:
            painter.drawText(QRectF(plot.left() - 20, plot.bottom() + 4, 60, 18), Qt.AlignLeft | Qt.AlignVCenter,
                             f"{int(round(raw_min_x))}")
            painter.drawText(QRectF(plot.right() - 60, plot.bottom() + 4, 60, 18), Qt.AlignRight | Qt.AlignVCenter,
                             f"{int(round(raw_max_x))}")

        # Legend
        legend_x = plot.right()
        for series, color, label_key in ((self.eval_points, self.EVAL_COLOR, "val_loss"),
                                         (self.train_points, self.TRAIN_COLOR, "train_loss")):
            if not series:
                continue
            label = tr(label_key)
            width = painter.fontMetrics().horizontalAdvance(label)
            legend_x -= width
            painter.setPen(QColor(COLORS["text_secondary"]))
            painter.drawText(QRectF(legend_x, 5, width + 2, 18), Qt.AlignLeft | Qt.AlignVCenter, label)
            legend_x -= 18
            painter.setPen(QPen(color, 2.5))
            painter.drawLine(QPointF(legend_x, 14), QPointF(legend_x + 12, 14))
            legend_x -= 12

        # Series polylines, translucent area fill, & end markers
        def draw_series(points: list[tuple[float, float]], color: QColor, always_dots: bool) -> None:
            if not points:
                return
            mapped = [to_point(x, y) for x, y in points]
            if len(mapped) >= 2:
                area = QPainterPath()
                area.moveTo(mapped[0].x(), plot.bottom())
                for pt in mapped:
                    area.lineTo(pt)
                area.lineTo(mapped[-1].x(), plot.bottom())
                area.closeSubpath()
                grad = QLinearGradient(0, plot.top(), 0, plot.bottom())
                top_c = QColor(color)
                top_c.setAlpha(52)
                bot_c = QColor(color)
                bot_c.setAlpha(4)
                grad.setColorAt(0.0, top_c)
                grad.setColorAt(1.0, bot_c)
                painter.fillPath(area, QBrush(grad))

            painter.setPen(QPen(color, 2.0))
            for a, b in zip(mapped, mapped[1:]):
                painter.drawLine(a, b)

            painter.setBrush(color)
            if always_dots or len(mapped) <= 24:
                radius = 3.5 if len(mapped) <= 20 else 2.5
                for pt in mapped:
                    painter.drawEllipse(pt, radius, radius)
            else:
                painter.drawEllipse(mapped[-1], 3.5, 3.5)
            painter.setBrush(Qt.NoBrush)

        draw_series(self.train_points, self.TRAIN_COLOR, always_dots=False)
        draw_series(self.eval_points, self.EVAL_COLOR, always_dots=True)
        painter.end()


def debounce(owner: QWidget, slot, milliseconds: int = 300) -> QTimer:
    timer = QTimer(owner)
    timer.setSingleShot(True)
    timer.setInterval(milliseconds)
    timer.timeout.connect(slot)
    return timer
