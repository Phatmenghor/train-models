"""The QUEUE tab: every film waiting, running or finished, with bulk actions."""
from __future__ import annotations

import time
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QAbstractItemView, QButtonGroup, QCheckBox, QHBoxLayout, QHeaderView, QLabel,
                               QLineEdit, QProgressBar, QPushButton, QStyle, QTableWidget, QTableWidgetItem,
                               QToolButton, QVBoxLayout, QWidget)

from desktop import theme
from desktop.khmer import localize, say
from shadow import config, queue_state

FILTERS = ("All", "Waiting", "Running", "Done", "Failed")
RUNNING = ("preparing", "running", "pausing", "cancelling")
# job status -> (pill, signal colour, filter)
PILLS = {"queued": ("WAITING", "idle", "Waiting"), "paused": ("PAUSED", "amber", "Waiting"),
         "preparing": ("RUNNING", "cyan", "Running"), "running": ("RUNNING", "cyan", "Running"),
         "pausing": ("RUNNING", "amber", "Running"), "cancelling": ("RUNNING", "amber", "Running"),
         "completed": ("DONE", "mint", "Done"), "failed": ("FAILED", "coral", "Failed"),
         "cancelled": ("CANCELLED", "idle", "Failed")}
STAGE_NAMES = {"probe": "Inspect", "extract": "Extract audio", "scenes": "Scenes", "separate": "Vocal split",
               "transcribe": "Speech to text", "speakers": "Speakers", "translate": "Translate",
               "synthesize": "Voice", "mix": "Mix", "subtitles": "Subtitles", "render": "Mux", "validate": "Checks"}
STAGE_MODELS = {"separate": "sep-uvr-kara2", "transcribe": "Whisper", "speakers": "Diarization",
                "translate": "Gemini", "synthesize": "VoxCPM2", "mix": "FFmpeg", "render": "FFmpeg"}
COLUMNS = ("", "#", "Video", "Stage", "Progress", "Model", "Status", "Actions")
WIDTHS = {0: 34, 1: 36, 3: 110, 4: 130, 5: 100, 6: 104, 7: 156}


def clock(seconds: float) -> str:
    seconds = int(seconds or 0)
    hours, rest = divmod(seconds, 3600)
    return f"{hours}:{rest // 60:02d}:{rest % 60:02d}" if hours else f"{rest // 60}:{rest % 60:02d}"


def film_name(job: dict) -> str:
    return Path(job["params"].get("source_name") or job["params"].get("input") or job["id"]).name


def waiting_order(jobs: list[dict]) -> list[dict]:
    return sorted(jobs, key=lambda j: (j.get("priority", 5), j.get("created_at", 0)))


class QueueTab(QWidget):
    def __init__(self, hub):
        super().__init__()
        self.hub = hub
        self.jobs: list[dict] = []
        self.shown: list[str] = []
        self.checked: set[str] = set()
        self._filling = False
        self.inspecting: set[str] = set()
        self.setObjectName("queue_tab")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(10)

        top = QHBoxLayout()
        self.filters = QButtonGroup(self)
        for index, name in enumerate(FILTERS):
            button = QPushButton(name)
            button.setObjectName(f"queue_filter_{name.lower()}")
            button.setCheckable(True)
            button.setProperty("pill", True)
            button.setChecked(index == 0)
            self.filters.addButton(button, index)
            top.addWidget(button)
        self.filters.idClicked.connect(lambda _: self.fill())
        self.search = QLineEdit()
        self.search.setObjectName("queue_search")
        self.search.setPlaceholderText("Search videos")
        self.search.textChanged.connect(lambda _: self.fill())
        self.search.setMaximumWidth(220)
        top.addWidget(self.search)
        top.addStretch(1)
        for name, label, slot in (("queue_add", "+ Add Videos", hub.choose_files),
                                  ("queue_add_folder", "+ Add Folder", hub.choose_folder),
                                  ("queue_import", "Import List (.txt)", hub.choose_list)):
            top.addWidget(self._button(name, label, slot))
        layout.addLayout(top)

        self.banner = QLabel("")
        self.banner.setObjectName("queue_banner")
        layout.addWidget(self.banner)

        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setObjectName("queue_table")
        self.table.setHorizontalHeaderLabels([say(name) for name in COLUMNS])
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(46)
        self.table.setSelectionMode(QAbstractItemView.NoSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setShowGrid(False)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(2, QHeaderView.Stretch)
        for column, width in WIDTHS.items():
            header.setSectionResizeMode(column, QHeaderView.Fixed)
            self.table.setColumnWidth(column, width)
        self.table.itemChanged.connect(self._ticked)
        layout.addWidget(self.table, 1)

        bottom = QHBoxLayout()
        self.select_all = QCheckBox("Select All")
        self.select_all.setObjectName("queue_select_all")
        self.select_all.clicked.connect(self.tick_all)
        bottom.addWidget(self.select_all)
        for name, label, slot in (("queue_remove", "Remove Selected", self.remove_selected),
                                  ("queue_retry_selected", "Retry Selected", self.retry_selected),
                                  ("queue_top", "Move to Top", lambda: self.move(None)),
                                  ("queue_up", "↑", lambda: self.move(-1)),
                                  ("queue_down", "↓", lambda: self.move(1))):
            bottom.addWidget(self._button(name, label, slot))
        bottom.addStretch(1)
        self.skip = QCheckBox("Skip already finished")
        self.skip.setObjectName("queue_skip")
        self.skip.setChecked(queue_state.load()["skip_finished"])
        self.skip.toggled.connect(lambda on: queue_state.save(skip_finished=on))
        bottom.addWidget(self.skip)
        self.subfolders = QCheckBox("Keep subfolders")
        self.subfolders.setObjectName("queue_subfolders")
        self.subfolders.setChecked(queue_state.load()["keep_subfolders"])
        self.subfolders.toggled.connect(lambda on: queue_state.save(keep_subfolders=on))
        bottom.addWidget(self.subfolders)
        for name, label, slot in (("queue_start", "Start Queue", hub.start_queue),
                                  ("queue_retry_failed", "Retry Failed", self.retry_failed),
                                  ("queue_clear", "Clear Done", self.clear_done)):
            bottom.addWidget(self._button(name, label, slot))
        layout.addLayout(bottom)
        localize(self)

    def _button(self, name: str, label: str, slot) -> QPushButton:
        button = QPushButton(label)
        button.setObjectName(name)
        button.setCursor(Qt.PointingHandCursor)
        button.clicked.connect(lambda _=False: slot())
        return button

    # --- data -------------------------------------------------------------------------------------
    def apply(self, jobs: list[dict]) -> None:
        hidden = set(queue_state.load()["hidden"])
        movies = [j for j in jobs if j["id"] not in hidden]
        running = [j for j in movies if j["status"] in RUNNING]
        waiting = waiting_order([j for j in movies if j["status"] in ("queued", "paused")])
        finished = sorted((j for j in movies if j not in running and j not in waiting),
                          key=lambda j: j.get("created_at", 0), reverse=True)
        self.jobs = running + waiting + finished
        self.checked &= {j["id"] for j in self.jobs}
        self.fill()

    def inspect_missing(self) -> None:
        """Films queued before this screen existed: read their length and size once, one at a time."""
        known = queue_state.load()["info"]
        for job in self.jobs:
            source = job["params"].get("input")
            if not source or source in known or source in self.inspecting:
                continue
            path = config.DATA / source
            if not path.is_file():
                continue
            self.inspecting.add(source)

            def done(info, source=source):
                queue_state.remember(source, info)
                self.fill()

            self.hub.app.api.run(lambda path=path: queue_state.video_info(path), done, lambda _: None, self)
            return

    def visible_jobs(self) -> list[dict]:
        wanted, text = FILTERS[max(0, self.filters.checkedId())], self.search.text().strip().lower()
        return [j for j in self.jobs
                if (wanted == "All" or PILLS[j["status"]][2] == wanted) and text in film_name(j).lower()]

    def banner_text(self) -> str:
        if not self.jobs:
            return say("Drop videos or folders here, or press + Add Videos")
        done = sum(j["status"] == "completed" for j in self.jobs)
        parts = [f"{done} / {len(self.jobs)} {say('done')}"]
        active = next((j for j in self.jobs if j["status"] in RUNNING), None)
        waiting = sum(j["status"] == "queued" for j in self.jobs)
        if active:
            parts.append(f"{say('Active')}: {film_name(active)}")
        times = [j["finished_at"] - j["started_at"] for j in self.jobs
                 if j["status"] == "completed" and j.get("finished_at") and j.get("started_at")]
        if (active or waiting) and times:
            each = sum(times) / len(times)
            left = each * waiting + (each * (1 - self.fraction(active)) if active else 0)
            parts.append(f"ETA ~{max(1, round(left / 60))}m")
        if waiting and queue_state.load()["held"]:
            parts.append(say("Queue paused"))
        return "  ·  ".join(parts)

    @staticmethod
    def fraction(job: dict) -> float:
        value = float(job.get("progress") or 0)
        return min(1.0, value / 100 if value > 1 else value)

    def fill(self) -> None:
        rows = self.visible_jobs()
        identifiers = [j["id"] for j in rows]
        self._filling = True
        if identifiers != self.shown:
            self.shown = identifiers
            self.table.setRowCount(0)
            self.table.setRowCount(len(rows))
            for row, job in enumerate(rows):
                self._build_row(row, job)
        info = queue_state.load()["info"]
        for row, job in enumerate(rows):
            self._update_row(row, job, info.get(job["params"].get("input"), {}))
        self.banner.setText(self.banner_text())
        self.select_all.setChecked(bool(identifiers) and set(identifiers) <= self.checked)
        self._filling = False

    def _build_row(self, row: int, job: dict) -> None:
        tick = QTableWidgetItem()
        tick.setFlags(Qt.ItemIsEnabled | Qt.ItemIsUserCheckable)
        tick.setData(Qt.UserRole, job["id"])
        self.table.setItem(row, 0, tick)
        for column in (1, 2, 3, 5):
            self.table.setItem(row, column, QTableWidgetItem())
        bar = QProgressBar()
        bar.setRange(0, 100)
        bar.setTextVisible(False)
        bar.setFixedHeight(6)
        holder = QWidget()
        box = QHBoxLayout(holder)
        box.setContentsMargins(6, 0, 6, 0)
        box.addWidget(bar)
        self.table.setCellWidget(row, 4, holder)
        pill = QLabel()
        pill.setAlignment(Qt.AlignCenter)
        holder = QWidget()
        box = QHBoxLayout(holder)
        box.setContentsMargins(4, 0, 4, 0)
        box.addWidget(pill, 0, Qt.AlignCenter)
        self.table.setCellWidget(row, 6, holder)
        actions = QWidget()
        box = QHBoxLayout(actions)
        box.setContentsMargins(2, 0, 2, 0)
        box.setSpacing(4)
        for key, icon, tip in (("play", QStyle.SP_MediaPlay, "Play"), ("folder", QStyle.SP_DirOpenIcon, "Folder"),
                               ("retry", QStyle.SP_BrowserReload, "Retry"), ("remove", QStyle.SP_TrashIcon,
                                                                             "Remove from list")):
            button = QToolButton()
            button.setObjectName(f"row_{key}")
            if key == "remove":
                button.setText("✕")  # the system's bin icon disappears on the light theme
            else:
                button.setIcon(self.style().standardIcon(icon))
            button.setToolTip(say(tip))
            button.clicked.connect(lambda _=False, k=key, i=job["id"]: self.act(k, i))
            box.addWidget(button)
        self.table.setCellWidget(row, 7, actions)

    def _update_row(self, row: int, job: dict, info: dict) -> None:
        pill, colour, _ = PILLS[job["status"]]
        if job["status"] == "queued" and info.get("cached"):
            pill, colour = "CACHED", "violet"
        self.table.item(row, 0).setCheckState(Qt.Checked if job["id"] in self.checked else Qt.Unchecked)
        self.table.item(row, 1).setText(str(row + 1))
        details = [clock(info["duration"]) if info.get("duration") else "",
                   f"{info['width']}×{info['height']}" if info.get("width") else "",
                   f"{info['size'] / 2**20:.0f} MB" if info.get("size") else ""]
        name = self.table.item(row, 2)
        name.setText("\n".join(filter(None, [film_name(job), " · ".join(filter(None, details))])))
        name.setToolTip(job.get("error") or job["params"].get("source") or job["params"].get("input") or "")
        stage = job.get("stage") or ""
        self.table.item(row, 3).setText(say(STAGE_NAMES.get(stage, stage)) if job["status"] != "completed" else "—")
        self.table.item(row, 5).setText(STAGE_MODELS.get(stage, "—") if job["status"] in RUNNING else "—")
        percent = 100 if job["status"] == "completed" else int(self.fraction(job) * 100)
        self.table.cellWidget(row, 4).findChild(QProgressBar).setValue(percent)
        label = self.table.cellWidget(row, 6).findChild(QLabel)
        label.setText(say(pill))
        tint = theme.signal(colour)
        red, green, blue = (int(tint[i:i + 2], 16) for i in (1, 3, 5))
        label.setStyleSheet(f"color: {tint}; background: rgba({red}, {green}, {blue}, 40); border-radius: 9px;"
                            " padding: 2px 9px; font-size: 11px; font-weight: 600;")
        buttons = {b.objectName(): b for b in self.table.cellWidget(row, 7).findChildren(QToolButton)}
        buttons["row_play"].setEnabled(job["status"] == "completed")
        buttons["row_folder"].setEnabled(job["status"] == "completed")
        buttons["row_retry"].setEnabled(job["status"] in ("failed", "cancelled", "completed", "paused"))

    def _ticked(self, item) -> None:
        if self._filling or item.column() != 0:
            return
        identifier = item.data(Qt.UserRole)
        (self.checked.add if item.checkState() == Qt.Checked else self.checked.discard)(identifier)

    def tick_all(self, on: bool) -> None:
        shown = {j["id"] for j in self.visible_jobs()}
        self.checked = self.checked | shown if on else self.checked - shown
        self.fill()

    # --- actions ----------------------------------------------------------------------------------
    def _send(self, job_id: str, action: str) -> None:
        self.hub.app.api.send("POST", f"/jobs/{job_id}/{action}", {}, ok=lambda _: self.hub.refresh(),
                              fail=self.hub.app.notify_error, owner=self.hub)

    def _job(self, job_id: str) -> dict | None:
        return next((j for j in self.jobs if j["id"] == job_id), None)

    def act(self, key: str, job_id: str) -> None:
        job = self._job(job_id)
        if not job:
            return
        if key == "play":
            self.hub.play(job)
        elif key == "folder":
            self.hub.reveal(job)
        elif key == "retry":
            self.retry([job])
        else:
            self.remove([job])

    def retry(self, jobs: list[dict]) -> None:
        for job in jobs:
            if job["status"] in ("failed", "cancelled", "completed"):
                self._send(job["id"], "retry")
            elif job["status"] == "paused":
                self._send(job["id"], "resume")

    def remove(self, jobs: list[dict]) -> None:
        """Take films off the list. Nothing is deleted from disk; a film not finished is also cancelled."""
        for job in jobs:
            if job["status"] in (*RUNNING, "queued", "paused"):
                self._send(job["id"], "cancel")
        gone = {j["id"] for j in jobs}
        queue_state.hide(gone)
        self.checked -= gone
        self.apply([j for j in self.jobs])
        self.hub.refresh()

    def remove_selected(self) -> None:
        self.remove([j for j in self.jobs if j["id"] in self.checked])

    def retry_selected(self) -> None:
        self.retry([j for j in self.jobs if j["id"] in self.checked])

    def retry_failed(self) -> None:
        self.retry([j for j in self.jobs if j["status"] in ("failed", "cancelled")])

    def clear_done(self) -> None:
        self.remove([j for j in self.jobs if j["status"] == "completed"])

    def move(self, step: int | None) -> None:
        """Reorder waiting films: the ticked ones go to the top (step None) or one place up or down."""
        order = [j["id"] for j in waiting_order([j for j in self.jobs if j["status"] in ("queued", "paused")])]
        chosen = [i for i in order if i in self.checked]
        if not chosen:
            return
        if step is None:
            order = chosen + [i for i in order if i not in self.checked]
        else:
            for identifier in chosen if step < 0 else reversed(chosen):
                place = order.index(identifier)
                other = place + step
                if 0 <= other < len(order) and order[other] not in self.checked:
                    order[place], order[other] = order[other], order[place]
        for job in self.jobs:
            if job["id"] in order:
                job["priority"] = order.index(job["id"]) - len(order)
        self.hub.app.api.send("POST", "/queue/order", {"ids": order}, ok=lambda _: self.hub.refresh(),
                              fail=self.hub.app.notify_error, owner=self.hub)
        self.apply(self.jobs)
