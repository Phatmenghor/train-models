"""Reusable pieces: data table with states, result view, schema-driven form, job table."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

from PySide6.QtCore import Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDialog, QFileDialog, QFormLayout,
                               QHBoxLayout, QHeaderView, QLabel, QLineEdit, QListWidget, QListWidgetItem,
                               QPlainTextEdit, QProgressBar, QPushButton, QTableWidget, QTableWidgetItem,
                               QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget)

from desktop.i18n import tr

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


def button(key: str, slot=None, name: str | None = None) -> QPushButton:
    widget = QPushButton(tr(key))
    widget.setObjectName(name or key)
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
    label = QLabel(tr(key))
    label.setProperty("heading", True)
    return label


class DataTable(QWidget):
    """Rows of dicts with loading, empty and error states. Selection survives refreshes."""
    selected = Signal(object)  # the current row dict, or None
    edited = Signal(object, str, str)  # row, column key, new text

    def __init__(self, columns: list[tuple], key: str = "id", editable: tuple = (), name: str = "table"):
        super().__init__()
        self.columns, self.key, self.editable = columns, key, editable
        self.rows: list[dict] = []
        self._current = None
        self._loaded = False
        self.state = QLabel(tr("loading"))
        self.state.setObjectName(f"{name}_state")
        self.state.setWordWrap(True)
        self.table = QTableWidget(0, len(columns))
        self.table.setObjectName(name)
        self.table.setHorizontalHeaderLabels([tr(c[1]) for c in columns])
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
        layout.addWidget(self.state)
        layout.addWidget(self.table)

    def loading(self) -> None:
        if not self._loaded:
            self.state.setText(tr("loading"))
            self.state.show()

    def error(self, message: str) -> None:
        self.state.setText(f"{tr('error')}: {message}")
        self.state.show()

    def set_rows(self, rows: list[dict], force: bool = False) -> None:
        self.state.setText(tr("empty"))
        self.state.setVisible(not rows)
        if self.table.state() == QAbstractItemView.EditingState:
            return  # never pull a cell editor from under the user
        if self._loaded and rows == self.rows and not force:
            return
        self._loaded = True
        chosen = {r.get(self.key) for r in self.selection()}
        self.rows = rows
        self.table.blockSignals(True)
        self.table.clearContents()
        self.table.setRowCount(len(rows))
        for r, record in enumerate(rows):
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
                if name not in self.editable:
                    item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                self.table.setItem(r, c, item)
            if record.get(self.key) in chosen:
                for c in range(len(self.columns)):
                    if self.table.item(r, c):
                        self.table.item(r, c).setSelected(True)
        self.table.blockSignals(False)
        self._selection()

    def selection(self) -> list[dict]:
        indexes = sorted({i.row() for i in self.table.selectedIndexes()})
        return [self.rows[i] for i in indexes if i < len(self.rows)]

    def current(self) -> dict | None:
        chosen = self.selection()
        return chosen[0] if chosen else None

    def _selection(self) -> None:
        current = self.current()
        if current != self._current:
            self._current = current
            self.selected.emit(current)

    def _changed(self, item: QTableWidgetItem) -> None:
        self.edited.emit(self.rows[item.row()], self.columns[item.column()][0], item.text())


class ResultView(QTreeWidget):
    """Any JSON value as a readable tree. Lists of records become one branch per record."""

    def __init__(self, name: str = "result_view"):
        super().__init__()
        self.setObjectName(name)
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


def load_options(api, source: str, done, fail, owner) -> None:
    kind, _, argument = source.partition(":")
    if kind == "models":
        api.get("/models", lambda models: done([m["id"] for m in models if m.get("installed")
                                                and argument in ("", m.get("component"))]), fail, owner)
    elif kind == "datasets":
        api.get("/datasets", lambda rows: done([d["name"] for d in rows]), fail, owner)
    elif kind == "sources":
        api.get("/datasets/sources", lambda rows: done([s["id"] for s in rows if s.get("files")]), fail, owner)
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
            self.inputs[item.key] = widget
            self.layout_.addRow(tr(item.label), holder)
            item.extra["holder"] = holder
        self.button = button(button_key, self._submit, f"{name}_submit")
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
            widget = QComboBox()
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
            combo.addItem(str(option), option)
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


class LogView(QWidget):
    def __init__(self, app):
        super().__init__()
        self.app, self.job_id = app, None
        self.level = QComboBox()
        self.level.setObjectName("log_level")
        for value in ("", "info", "warning", "error"):
            self.level.addItem(value or tr("all"), value)
        self.query = QLineEdit()
        self.query.setObjectName("log_search")
        self.query.setPlaceholderText(tr("search"))
        self.text = QPlainTextEdit()
        self.text.setObjectName("log_text")
        self.text.setReadOnly(True)
        self.text.setMinimumHeight(120)
        self.level.currentIndexChanged.connect(self.refresh)
        self.query.returnPressed.connect(self.refresh)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(row(QLabel(tr("logs")), self.level, self.query))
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
            if content != self.text.toPlainText():
                self.text.setPlainText(content)
                self.text.verticalScrollBar().setValue(self.text.verticalScrollBar().maximum())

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
        self.table = DataTable([("id", "id"), ("type", "type"), ("status", "status", tr), ("progress", "progress"),
                                ("stage", "stage"), ("message", "message"), ("created_at", "created_at", when)],
                               name=f"{name}_table")
        self.table.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.query = QLineEdit()
        self.query.setObjectName(f"{name}_search")
        self.query.setPlaceholderText(tr("search"))
        self.query.returnPressed.connect(self._filtered)
        self.query.textChanged.connect(lambda _: self._filtered())
        self.status = QComboBox()
        self.status.setObjectName(f"{name}_status")
        self.status.addItem(tr("all"), "")
        for value in STATUSES:
            self.status.addItem(tr(value), value)
        self.status.currentIndexChanged.connect(lambda _: self._filtered())
        filters = [self.query, self.status]
        self.kind = None
        if len(types) > 1:
            self.kind = QComboBox()
            self.kind.setObjectName(f"{name}_type")
            for value in types:
                self.kind.addItem(value or tr("all"), value)
            self.kind.currentIndexChanged.connect(lambda _: self._filtered())
            filters.append(self.kind)
        self.buttons = {a: button(a, lambda a=a: self.act(a), f"{name}_{a}") for a in ACTIONS}
        self.buttons.update({k: button(k, getattr(self, f"show_{k}"), f"{name}_{k}")
                             for k in ("logs", "result", "open_output")})
        self.previous = button("previous", lambda: self._move(-1), f"{name}_previous")
        self.following = button("next", lambda: self._move(1), f"{name}_next")
        self.page_label = QLabel()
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
        listing.addItems(output_files(self.table.current()))
        listing.setCurrentRow(0)
        holder = QWidget()
        layout = QVBoxLayout(holder)
        layout.addWidget(listing)
        layout.addLayout(row(button("open", lambda: save_file(self.app, listing.currentItem().text()),
                                    "output_open"), None))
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


def debounce(owner: QWidget, slot, milliseconds: int = 300) -> QTimer:
    timer = QTimer(owner)
    timer.setSingleShot(True)
    timer.setInterval(milliseconds)
    timer.timeout.connect(slot)
    return timer
