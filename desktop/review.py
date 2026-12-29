"""Local playback and segment correction for persisted movie jobs."""
from __future__ import annotations

import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices, QPixmap
from PySide6.QtWidgets import (QComboBox, QDialog, QFileDialog, QHBoxLayout, QLabel,
                               QLineEdit, QListWidget, QMessageBox, QPushButton,
                               QSlider, QSplitter, QVBoxLayout, QWidget)
from desktop.i18n import language, tr
from desktop.docker_ctrl import local_data_root
from desktop.widgets import load_options


def label(en, km):
    return km if language() == "km" else en


def local_file(root, path):
    target = (root / path).resolve()
    if not target.is_relative_to(root.resolve()):
        raise ValueError("Media path outside the local data directory")
    return target


class Review(QDialog):
    def __init__(self, parent, job):
        super().__init__(parent)
        from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
        from PySide6.QtMultimedia import QVideoSink
        from PySide6.QtWidgets import QSizePolicy

        self.setAttribute(Qt.WA_DeleteOnClose)
        self.setWindowTitle(f"{tr('review_results')}  ·  {job['id']}")
        self.resize(1170, 730)
        self.api, self.job = parent.api, job
        self.rows, self.pending_seek = [], None
        self.stale = True
        self.default_voice = ""
        self.root = local_data_root()
        self.folder = local_file(self.root, "jobs/" + job["id"])
        self.outputs = [local_file(self.root, f) for f in (job.get("result") or {}).get("outputs", [])]
        self.player = QMediaPlayer(self)
        self.audio = QAudioOutput(self)
        self.player.setAudioOutput(self.audio)
        video = self.video = QLabel()
        video.setAlignment(Qt.AlignCenter)
        video.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.sink = QVideoSink(self)
        self.sink.videoFrameChanged.connect(self.frame)
        self.player.setVideoSink(self.sink)
        layout = QVBoxLayout(self)
        split = QSplitter()
        layout.addWidget(split, 1)
        left, right = QWidget(), QWidget()
        split.addWidget(left)
        split.addWidget(right)
        split.setSizes([630, 490])
        main, side = QVBoxLayout(left), QVBoxLayout(right)
        self.sources = QComboBox()
        main.addWidget(self.sources)
        suffix = ".mkv" if job["params"].get("container") == "mkv" else ".mp4"
        self.dub = next((f for f in self.outputs if f.suffix == suffix and f.is_file()), self.folder / ("movie_khmer" + suffix))
        # Languages already drawn into the dubbed picture; the player must not draw them a second time.
        self.burned = {"khmer": ("km",), "bilingual": ("km", "zh"), "chinese": ("zh",)}.get(job["params"].get("caption"), ())
        self.sources.addItem(label("Khmer dub", "ភាពយន្តភាសាខ្មែរ"), self.dub)
        for title, path in [
            (label("Original", "ភាពយន្តដើម"), local_file(self.root, job["params"]["input"])),
            (label("Original dialogue", "សន្ទនាដើម"), self.folder / "original_dialogue.wav"),
            (label("Khmer dialogue", "សន្ទនាខ្មែរ"), self.folder / "khmer_dialogue.wav"),
            (label("Background", "សំឡេងផ្ទៃខាងក្រោយ"), self.folder / "background.wav"),
            (label("Khmer mix", "សំឡេងចម្រុះខ្មែរ"), self.folder / "movie_khmer_audio.wav")]:
            if path.is_file():
                self.sources.addItem(title, path)
        if not self.sources.itemData(0).is_file():
            self.sources.removeItem(0)
        if not self.sources.count():
            self.sources.setEnabled(False)
            video.setText(label("Media files are missing from the local data directory.",
                                "រកមិនឃើញឯកសារមេឌៀក្នុងថតទិន្នន័យក្នុងម៉ាស៊ីន។"))
        main.addWidget(video, 1)
        self.caption = QLabel()
        self.caption.setTextFormat(Qt.PlainText)
        self.caption.setWordWrap(True)
        self.caption.setMinimumHeight(70)
        self.caption.setAlignment(Qt.AlignCenter)
        main.addWidget(self.caption)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.sliderMoved.connect(self.player.setPosition)
        main.addWidget(self.slider)
        controls = QHBoxLayout()
        main.addLayout(controls)
        self.play = QPushButton("▶ / Ⅱ")
        self.play.setEnabled(bool(self.sources.count()))
        controls.addWidget(self.play)
        self.play.clicked.connect(self.toggle)
        self.time = QLabel()
        controls.addWidget(self.time)
        self.lang = QComboBox()
        self.lang.addItems(["中文 + ខ្មែរ", "中文", "ខ្មែរ", label("Off", "បិទ")])
        controls.addWidget(self.lang)
        self.lang.currentIndexChanged.connect(lambda: self.sync(self.player.position()))
        self.search = QLineEdit()
        self.search.setPlaceholderText(label("Search dialogue or speaker", "ស្វែងរកសន្ទនា ឬអ្នកនិយាយ"))
        self.lines = QListWidget()
        self.lines.setWordWrap(True)
        self.search.textChanged.connect(self.filter)
        self.lines.currentRowChanged.connect(self.select)
        self.lines.itemClicked.connect(lambda _: self.seek_line(self.lines.currentRow()))
        self.lines.itemDoubleClicked.connect(lambda: self.player.play())
        side.addWidget(self.search)
        side.addWidget(self.lines, 1)
        self.km, self.speaker = QLineEdit(), QLineEdit()
        self.speaker.setMaximumWidth(98)
        edit = QHBoxLayout()
        edit.addWidget(self.speaker)
        edit.addWidget(self.km)
        side.addLayout(edit)
        self.voice = QComboBox()
        self.voice.addItem(label("Keep speaker voice", "រក្សាសំឡេងដដែល"), None)
        self.voice.setEnabled(False)
        side.addWidget(self.voice)
        self.variant = QComboBox()
        self.variant.setObjectName("line_variant")
        self.variant.addItem(label("Line sound: unchanged", "សំឡេងឃ្លា៖ ដដែល"), None)
        for key, title in (("neutral", label("Calm", "ស្ងប់")), ("angry", label("Angry", "ខឹង")),
                           ("excited", label("Excited", "រំភើប")), ("warm", label("Warm", "កក់ក្តៅ"))):
            self.variant.addItem(title, {"emotion": key})
        for key, title in (("phone", label("Telephone", "ទូរស័ព្ទ")),
                           ("pa_reverb", label("Loudspeaker hall", "ឧបករណ៍បំពងសំឡេង")),
                           ("indoor_warm", label("Room", "ក្នុងបន្ទប់")),
                           ("", label("Automatic effect", "បែបផែនស្វ័យប្រវត្តិ"))):
            self.variant.addItem(title, {"fx": key})
        side.addWidget(self.variant)
        self.save = QPushButton(label("Save line", "រក្សាទុកឃ្លា"))
        self.save.clicked.connect(self.save_line)
        self.render = QPushButton(label("Regenerate && render", "បង្កើតសំឡេង និងវីដេអូឡើងវិញ"))
        self.render.clicked.connect(self.regenerate)
        actions = QHBoxLayout()
        actions.addWidget(self.save)
        actions.addWidget(self.render)
        side.addLayout(actions)
        self.note = QLabel()
        self.note.setWordWrap(True)
        layout.addWidget(self.note)
        footer = QHBoxLayout()
        layout.addLayout(footer)
        for title, callback in [(label("Output folder", "ថតលទ្ធផល"), self.show_folder),
                                (label("Export reports", "នាំចេញរបាយការណ៍"), self.export),
                                (tr("close"), self.close)]:
            button = QPushButton(title)
            button.clicked.connect(callback)
            footer.addWidget(button)
        self.player.positionChanged.connect(self.sync)
        self.player.durationChanged.connect(self.slider.setMaximum)
        self.player.errorOccurred.connect(lambda *_: self.note.setText(self.player.errorString()))
        self.player.mediaStatusChanged.connect(self.loaded)
        self.sources.currentIndexChanged.connect(self.switch)
        self.switch()
        self.api.get("/movie/" + job["id"], self.populate, self.note.setText, self)
        if job["params"].get("mode") != "subtitle":
            load_options(self.api, "models:voice", self.populate_voices, self.note.setText, self)

    def populate_voices(self, models):
        for model in models:
            if "voxcpm" in model:
                self.voice.addItem("VoxCPM2", model)

    def frame(self, frame):
        if frame.isValid() and self.video.isVisible():
            picture = frame.toImage()
            if not picture.isNull():
                self.video.setPixmap(QPixmap.fromImage(picture).scaled(
                    self.video.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def switch(self):
        path = self.sources.currentData()
        if path:
            self.video.clear()
            self.pending_seek = self.player.position()
            self.player.setSource(QUrl.fromLocalFile(str(path)))

    def loaded(self, status):
        if status == self.player.MediaStatus.LoadedMedia and self.pending_seek is not None:
            self.player.setPosition(self.pending_seek)
            self.pending_seek = None

    def toggle(self):
        if self.player.isPlaying():
            self.player.pause()
        else:
            self.player.play()

    def sync(self, ms):
        if not self.slider.isSliderDown():
            self.slider.setValue(ms)
        self.time.setText(f"{ms//60000:02}:{ms//1000%60:02}")
        current = next((s for s in self.rows if s["start"] <= ms/1000 < s["end"]), {})
        hidden = self.burned if self.sources.currentData() == self.dub else ()
        self.caption.setText("\n".join(current.get(k) or "" for k in
                            (("zh", "km"), ("zh",), ("km",), ())[self.lang.currentIndex()] if k not in hidden))

    def populate(self, data):
        self.rows = data["segments"]
        self.stale = not data.get("quality")
        self.default_voice = (data.get("processing") or {}).get("models", {}).get("voice", "")
        for row in self.rows:
            self.lines.addItem(self.description(row))
        if self.rows:
            self.lines.setCurrentRow(0)
        self.filter(self.search.text())

    @staticmethod
    def description(row):
        return (f"{row['start']:.2f}s   {row.get('speaker', '')}   {row['zh']}\n"
                f"{row.get('km') or ''}   {' '.join(row.get('translation_flags', []))}")

    def filter(self, text):
        for i in range(self.lines.count()):
            item = self.lines.item(i)
            item.setHidden(text.casefold() not in item.text().casefold())
        if self.lines.currentItem() is not None and self.lines.currentItem().isHidden():
            self.lines.setCurrentRow(-1)

    def select(self, i):
        self.voice.setEnabled(i >= 0 and self.job["params"].get("mode") != "subtitle"
                              and bool(self.rows[i].get("speaker")))
        if i < 0:
            self.speaker.clear()
            self.km.clear()
            return
        row = self.rows[i]
        self.speaker.setText(row.get("speaker", ""))
        self.km.setText(row.get("km") or "")
        self.voice.setCurrentIndex(0)
        self.variant.setCurrentIndex(0)
        self.note.setText(str(row.get("audio", {}).get("model") or self.default_voice))
        self.seek_line(i)

    def seek_line(self, i):
        if i < 0:
            return
        ms = round(self.rows[i]["start"] * 1000)
        if self.pending_seek is not None:
            self.pending_seek = ms
        else:
            self.player.setPosition(ms)

    def save_line(self):
        i = self.lines.currentRow()
        if i < 0:
            return self.note.setText(tr("required"))
        row = self.rows[i]
        patch = {}
        km = self.km.text().strip()
        if km != (row.get("km") or ""):
            if not km:
                return self.note.setText(tr("required"))
            patch["km"] = km
        if self.speaker.text().strip() and self.speaker.text().strip() != row.get("speaker", ""):
            patch["speaker"] = self.speaker.text().strip()
        patch.update(self.variant.currentData() or {})

        if not patch:
            return self.note.setText(tr("done"))

        def done(updated):
            self.rows[i] = updated
            self.stale = True
            if self.lines.currentRow() == i:
                self.km.setText(updated.get("km") or "")
                self.speaker.setText(updated.get("speaker", ""))
            self.variant.setCurrentIndex(0)
            self.lines.item(i).setText(self.description(updated))
            self.filter(self.search.text())
            self.render.setEnabled(True)
            self.save.setEnabled(True)
            self.note.setText(tr("done"))

        def failed(message):
            self.render.setEnabled(True)
            self.save.setEnabled(True)
            self.note.setText(message)

        self.render.setEnabled(False)
        self.save.setEnabled(False)
        self.api.send("PATCH", f"/movie/{self.job['id']}/segments/{row['id']}", patch, done, failed, self)

    def regenerate(self):
        i = self.lines.currentRow()
        if i < 0:
            return
        row = self.rows[i]
        if (self.km.text().strip(), self.speaker.text().strip()) != (row.get("km") or "", row.get("speaker") or ""):
            return self.note.setText(label("Save the line first.", "រក្សាទុកឃ្លាជាមុន។"))
        params = {"from_stage": "synthesize" if row.get("km") else "translate", "segment_ids": [row["id"]]}
        if self.job["params"].get("mode") == "subtitle":
            if row.get("km"):
                params["from_stage"] = "subtitles"
        self.player.stop()
        self.player.setSource(QUrl())
        self.render.setEnabled(False)
        self.api.send("POST", f"/jobs/{self.job['id']}/retry", params, lambda _: self.close(),
                      lambda msg: (self.render.setEnabled(True), self.note.setText(msg), self.switch()), self)

    def show_folder(self):
        path = self.outputs[0].parent if self.outputs else self.folder
        if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(path))):
            self.note.setText(str(path))

    def export(self):
        if self.stale:
            return self.note.setText(label("Render changes before exporting.", "បង្កើតវីដេអូឡើងវិញមុនពេលនាំចេញ។"))
        path, _ = QFileDialog.getSaveFileName(self, tr("export"), f"{self.job['id']}.zip", "ZIP (*.zip)")
        if path:
            target = Path(path)
            try:
                with TemporaryDirectory(dir=target.parent) as folder:
                    draft = Path(folder) / target.name
                    with zipfile.ZipFile(draft, "w", zipfile.ZIP_DEFLATED) as archive:
                        for source in self.outputs:
                            if source.suffix in (".json", ".srt", ".ass"):
                                archive.write(source, source.name)
                    draft.replace(target)
                self.note.setText(path)
            except OSError as error:
                self.note.setText(str(error))

    def closeEvent(self, event):
        self.player.stop()
        self.player.setSource(QUrl())
        self.player.setVideoSink(None)
        super().closeEvent(event)


def open_review(parent, job):
    try:
        dialog = Review(parent, job)
    except (ImportError, ValueError, OSError) as error:
        QMessageBox.warning(parent, tr("review_results"), str(error))
        return None
    dialog.show()
    return dialog
