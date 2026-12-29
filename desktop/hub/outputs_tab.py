"""The OUTPUTS tab: every finished film with its numbers and the things to do with it."""
from __future__ import annotations

import os
import time
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QScrollArea, QVBoxLayout, QWidget

from desktop.hub.queue_tab import clock, film_name
from desktop.khmer import say
from shadow import config, queue_state

MAX_CARDS = 60


def newest(folder: Path, stem: str, suffix: str) -> Path | None:
    """A rerun writes `movie_khmer (2).mp4` beside the first; the latest one counts."""
    found = [p for p in folder.glob(f"{stem}*{suffix}")
             if p.stem == stem or p.stem.startswith(f"{stem} (")]
    return max(found, key=lambda p: p.stat().st_mtime, default=None)


def output_folder(job: dict) -> Path | None:
    return next(config.OUTPUTS.glob(f"*-{job['id']}"), None)


class OutputsTab(QWidget):
    def __init__(self, hub):
        super().__init__()
        self.hub = hub
        self.films: list[dict] = []
        self.signature: list = []
        self.measuring: set[str] = set()
        self.setObjectName("outputs_tab")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 12)
        area = QScrollArea()
        area.setWidgetResizable(True)
        area.setFrameShape(QFrame.NoFrame)
        body = QWidget()
        self.cards = QVBoxLayout(body)
        self.cards.setContentsMargins(0, 0, 0, 0)
        self.cards.setSpacing(10)
        area.setWidget(body)
        layout.addWidget(area)
        self.render_cards()

    def apply(self, jobs: list[dict]) -> None:
        hidden = set(queue_state.load()["hidden"])
        films = []
        for job in jobs:
            if job["status"] != "completed" or job["id"] in hidden or not (folder := output_folder(job)):
                continue
            video = newest(folder, "movie_khmer", ".mp4") or newest(folder, "movie_khmer_audio", ".wav")
            subtitles = newest(folder, "movie_khmer", ".srt")
            if video or subtitles:
                films.append({"job": job, "folder": folder, "video": video, "subtitles": subtitles})
        self.films = sorted(films, key=lambda f: f["job"].get("finished_at") or 0, reverse=True)
        signature = [(str(f["video"]), str(f["subtitles"])) for f in self.films]
        if signature != self.signature:
            self.signature = signature
            self.render_cards()

    def facts(self, film: dict) -> str:
        job, video, state = film["job"], film["video"], queue_state.load()
        parts = []
        if duration := state["info"].get(job["params"].get("input"), {}).get("duration"):
            parts.append(clock(duration))
        if video:
            parts.append(f"{video.stat().st_size / 2**20:.0f} MB")
            key = f"{video}:{int(video.stat().st_mtime)}"
            if (level := state["loudness"].get(key)) is not None:
                parts.append(f"{level:.1f} LUFS")
        if job.get("finished_at") and job.get("started_at"):
            parts.append(f"{say('render')} {clock(job['finished_at'] - job['started_at'])}")
        if job.get("finished_at"):
            parts.append(time.strftime("%d %b %H:%M", time.localtime(job["finished_at"])))
        return "  ·  ".join(parts)

    def render_cards(self) -> None:
        while self.cards.count():
            if widget := self.cards.takeAt(0).widget():
                widget.hide()
                widget.deleteLater()
        if not self.films:
            empty = QLabel(say("Finished videos appear here."))
            empty.setObjectName("outputs_empty")
            self.cards.addWidget(empty)
        for film in self.films[:MAX_CARDS]:
            self.cards.addWidget(self._card(film))
        self.cards.addStretch(1)

    def _card(self, film: dict) -> QFrame:
        card = QFrame()
        card.setObjectName("output_card")
        row = QHBoxLayout(card)
        row.setContentsMargins(14, 10, 14, 10)
        text = QVBoxLayout()
        title = QLabel(film_name(film["job"]))
        title.setObjectName("output_title")
        facts = QLabel(self.facts(film))
        facts.setObjectName("output_facts")
        facts.setProperty("muted", True)
        text.addWidget(title)
        text.addWidget(facts)
        row.addLayout(text, 1)
        for name, label, ready, slot in (
                ("output_play", "Play", film["video"], lambda f=film: self.hub.open_file(f["video"])),
                ("output_srt", "Open .srt", film["subtitles"], lambda f=film: self.hub.open_file(f["subtitles"])),
                ("output_reveal", "Reveal in Finder", True, lambda f=film: self.hub.reveal(f["job"])),
                ("output_redub", "Re-dub Voices (0 API)", not self.hub.watch,
                 lambda f=film: self.hub.redub(f["job"]))):
            button = QPushButton(say(label))
            button.setObjectName(name)
            button.setEnabled(bool(ready))
            button.setCursor(Qt.PointingHandCursor)
            button.clicked.connect(lambda _=False, run=slot: run())
            row.addWidget(button)
        return card

    def measure(self) -> None:
        """Read the loudness of the shown films once each, away from the window's thread."""
        state = queue_state.load()
        for film in self.films[:MAX_CARDS]:
            video = film["video"]
            if not video or not video.is_file():
                continue
            key = f"{video}:{int(video.stat().st_mtime)}"
            if key in state["loudness"] or key in self.measuring or os.environ.get("SHADOW_NO_MEASURE"):
                continue
            self.measuring.add(key)

            def work(path=video, key=key):
                return key, queue_state.loudness(path)

            def done(result):
                queue_state.measured(*result)
                self.render_cards()

            self.hub.app.api.run(work, done, lambda _: None, self)
            return  # one at a time
