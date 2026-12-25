"""The pages. Each one is a composition of the widgets in `widgets`; only real server state is shown."""
from __future__ import annotations

from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QGroupBox,
                               QHBoxLayout, QLabel, QLineEdit, QMessageBox, QProgressBar, QTableWidget,
                               QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget)

from desktop.i18n import LANGUAGES, tr
from desktop.widgets import (DataTable, Field, Form, JobTable, LogView, ResultView, button, debounce, heading,
                             megabytes, row, save_file, show, submit_job, when)

PROFILES = ("ultralite", "lite", "standard", "professional")
VOICES = ("neutral", "lower", "low", "higher", "high")
JOB_TYPES = ("model_download", "export_package", "dataset_download", "dataset_import", "dataset_clean",
             "dataset_validate", "train", "distill", "optimize", "evaluate", "movie", "translate_text",
             "voice_preview", "transcribe_audio", "diarize_audio", "separate_audio", "benchmark")


class Page(QWidget):
    live = True  # refreshed periodically while visible

    def __init__(self, app, key: str):
        super().__init__()
        self.app, self.key = app, key
        self.setObjectName(f"page_{key}")
        self.body = QVBoxLayout(self)
        title = heading(key)
        title.setProperty("title", True)
        self.body.addWidget(title)

    def activate(self) -> None:
        """Called when the page becomes visible: reload option lists, then data."""
        for form in self.findChildren(Form):
            form.reload()
        self.refresh()

    def refresh(self) -> None:
        for table in self.findChildren(JobTable):
            table.refresh()


class JobPage(Page):
    """A form that creates a job, the jobs of that type, and the selected job's result."""

    def __init__(self, app, key: str, job_type: str, fields: list[Field]):
        super().__init__(app, key)
        self.job_type = job_type
        self.form = Form(app, fields, self.submit, name=key)
        self.jobs = JobTable(app, (job_type,), name=f"{key}_jobs")
        self.body.addWidget(self.form)
        self.body.addWidget(self.jobs)
        self.body.addWidget(heading("result"))
        self.detail = self.make_detail()
        self.body.addWidget(self.detail, 1)
        self.jobs.selected.connect(self.show_job)

    def make_detail(self) -> QWidget:
        return ResultView(f"{self.key}_result")

    def submit(self, values: dict) -> None:
        submit_job(self.app, self.form, self.jobs, self.job_type, values)

    def show_job(self, job) -> None:
        self.detail.set_value(None if not job else {"error": job["error"]} if job["error"] else job["result"])


class TranslationPage(JobPage):
    """Side-by-side comparison of the same lines through several models."""

    def __init__(self, app):
        super().__init__(app, "translation", "translate_text", [
            Field("text", "text", "multiline", required=True),
            Field("models", "compare_models", "multi", source="models:translate"),
            Field("glossary", "glossary", "glossary"),
            Field("profile", "profile", "choice", options=PROFILES, advanced=True),
            Field("num_beams", "num_beams", "int", advanced=True)])

    def make_detail(self) -> QWidget:
        holder = QWidget()
        layout = QVBoxLayout(holder)
        layout.setContentsMargins(0, 0, 0, 0)
        self.timing = QLabel(tr("empty"))
        self.timing.setObjectName("translation_timing")
        self.timing.setWordWrap(True)
        self.compare = QTableWidget()
        self.compare.setObjectName("translation_compare")
        self.compare.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.compare.horizontalHeader().setStretchLastSection(True)
        self.compare.setMinimumHeight(160)
        layout.addWidget(self.timing)
        layout.addWidget(self.compare)
        return holder

    def show_job(self, job) -> None:
        results = (job and job["result"] or {}).get("results", [])
        self.compare.clear()
        self.compare.setRowCount(len(results[0]["lines"]) if results else 0)
        self.compare.setColumnCount(1 + 2 * len(results) if results else 0)
        headers = [tr("zh")]
        for column, result in enumerate(results):
            headers += [f"{tr('km')} · {result['model_id']}", f"{tr('flags')} · {result['model_id']}"]
            for index, line in enumerate(result["lines"]):
                self.compare.setItem(index, 0, QTableWidgetItem(line["zh"]))
                self.compare.setItem(index, 1 + 2 * column, QTableWidgetItem(line["km"]))
                self.compare.setItem(index, 2 + 2 * column, QTableWidgetItem(show(line["flags"])))
        self.compare.setHorizontalHeaderLabels(headers)
        self.compare.resizeColumnsToContents()
        self.compare.resizeRowsToContents()
        self.timing.setText("\n".join(f"{r['model_id']}: {r['seconds']} s, RSS {show(r['rss_mb'])} MB" for r in results)
                            or (job and job["error"]) or tr("empty"))


class BenchmarkPage(JobPage):
    def __init__(self, app):
        super().__init__(app, "benchmarks", "benchmark", [
            Field("models", "bench_models", "multi", source="models:"),
            Field("input", "input", "file"),
            Field("repeats", "repeats", "int", advanced=True),
            Field("threads", "threads", "int", advanced=True)])

    def show_job(self, job) -> None:
        path = (job and job["result"] or {}).get("report")
        if not path:
            return super().show_job(job)
        self.app.api.get("/files/download", self.detail.set_value, self.app.notify_error, self, path=path)


class Dashboard(Page):
    def __init__(self, app):
        super().__init__(app, "dashboard")
        self.health = QLabel(tr("loading"))
        self.health.setObjectName("health")
        self.worker = QLabel()
        self.worker.setObjectName("worker")
        self.problem = QLabel()
        self.problem.setObjectName("dashboard_error")
        self.problem.setWordWrap(True)
        service = QGroupBox(tr("health"))
        layout = QVBoxLayout(service)
        layout.addWidget(self.health)
        layout.addWidget(self.worker)
        layout.addWidget(self.problem)
        usage = QGroupBox(tr("usage"))
        form = QFormLayout(usage)
        self.bars = {}
        for key in ("cpu", "ram", "disk"):
            self.bars[key] = QProgressBar()
            self.bars[key].setObjectName(f"usage_{key}")
            self.bars[key].setTextVisible(True)
            form.addRow(tr(key), self.bars[key])
        self.gpu = QLabel()
        self.gpu.setWordWrap(True)
        form.addRow(tr("gpu"), self.gpu)
        self.hardware = ResultView("hardware")
        for widget in (service, usage, heading("hardware")):
            self.body.addWidget(widget)
        self.body.addWidget(self.hardware, 1)

    def refresh(self) -> None:
        api = self.app.api

        def health(data):
            self.health.setText(tr("api_ok"))
            self.worker.setText(tr("worker_up" if data["worker_alive"] else "worker_down"))

        def down(error):
            self.health.setText(f"{tr('api_down')}: {error}")
            self.worker.clear()

        def failed(error):  # /health needs no token, so other requests can fail while it succeeds
            self.problem.setText(f"{tr('error')}: {error}")

        def usage(data):
            self.problem.clear()
            for key, field in (("cpu", "cpu_percent"), ("ram", "ram_percent"), ("disk", "disk_used_percent")):
                self.bars[key].setValue(int(round(data[field])))
            self.bars["ram"].setFormat(f"%p%  ({data['ram_used_gb']} GB)")
            self.gpu.setText("\n".join(f"{g['name']}: {g['utilization']}%, {g['vram_used_mb']}/{g['vram_total_mb']} MB"
                                       for g in data["gpus"]) or tr("no_gpu"))

        api.get("/health", health, down, self)
        api.get("/usage", usage, failed, self)
        api.get("/hardware", self.hardware.set_value, failed, self)


class ModelsPage(Page):
    def __init__(self, app):
        super().__init__(app, "models")
        self.table = DataTable([("id", "id"), ("component", "component"), ("installed", "installed"),
                                ("size_bytes", "size", megabytes), ("revision_installed", "revision"),
                                ("approval", "approval", tr), ("license", "license")], name="models_table")
        self.table.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.buttons = {k: button(k, getattr(self, k), f"models_{k}")
                        for k in ("download", "verify", "rollback", "export_package", "delete")}
        self.message = QLabel()
        self.message.setObjectName("models_message")
        self.message.setWordWrap(True)
        self.jobs = JobTable(app, ("model_download", "export_package"), name="models_jobs")
        self.body.addWidget(self.table, 2)
        self.body.addLayout(row(*self.buttons.values(), None))
        self.body.addWidget(self.message)
        self.body.addWidget(self.jobs, 1)
        self.table.selected.connect(self._enable)
        self._enable(None)

    def _enable(self, model) -> None:
        for name, widget in self.buttons.items():
            widget.setEnabled(bool(model) and (not model["installed"]) == (name == "download"))

    def refresh(self) -> None:
        super().refresh()
        self.table.loading()
        self.app.api.get("/models", self.table.set_rows, self.table.error, self)

    def _job(self, kind: str) -> None:
        def queued(job):
            self.message.setText(f"{tr('queued_job')}: {job['id']}")
            self.jobs.follow_id = job["id"]
            self.jobs.kind.setCurrentIndex(self.jobs.kind.findData(kind))
            self.jobs.refresh()

        self.app.api.send("POST", "/jobs", {"type": kind, "params": {"model_id": self.table.current()["id"]}},
                          queued, self.message.setText, self)

    def download(self) -> None:
        self._job("model_download")

    def export_package(self) -> None:
        self._job("export_package")

    def _call(self, method: str, path: str, done) -> None:
        self.message.setText(tr("loading"))
        self.app.api.send(method, path, None, lambda data: (done(data), self.refresh()), self.message.setText, self)

    def verify(self) -> None:
        def done(data):
            self.message.setText(tr("verify_ok", files=data["files"]) if data["ok"]
                                 else tr("verify_bad", files=", ".join(data["bad"])))

        self._call("POST", f"/models/{self.table.current()['id']}/verify", done)

    def rollback(self) -> None:
        self._call("POST", f"/models/{self.table.current()['id']}/rollback",
                   lambda data: self.message.setText(f"{tr('revision')}: {data['revision']}"))

    def delete(self) -> None:
        model = self.table.current()["id"]
        box = QMessageBox(QMessageBox.Warning, tr("delete"), tr("confirm_delete", name=model),
                          QMessageBox.Yes | QMessageBox.Cancel, self)
        box.setObjectName("confirm_delete")
        box.setDefaultButton(QMessageBox.Cancel)

        def finished(_):
            if box.clickedButton() is box.button(QMessageBox.Yes):
                self._call("DELETE", f"/models/{model}", lambda _: self.message.setText(tr("done")))
            box.deleteLater()

        box.finished.connect(finished)
        box.open()


class DatasetsPage(Page):
    def __init__(self, app):
        super().__init__(app, "datasets")
        self.tabs = QTabWidget()
        self.tabs.setObjectName("dataset_tabs")
        self.jobs = JobTable(app, ("dataset_import", "dataset_clean", "dataset_validate", "dataset_download"),
                             name="dataset_jobs")
        self.tabs.addTab(self._overview(), tr("datasets"))
        self.tabs.addTab(self._import(), tr("import"))
        self.tabs.addTab(self._review(), tr("review"))
        self.tabs.addTab(self.jobs, tr("jobs"))
        self.body.addWidget(self.tabs, 1)

    def _overview(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        self.table = DataTable([("name", "name"), ("kind", "kind"), ("records", "records"),
                                ("created_at", "created_at", when)], key="name", name="datasets_table")
        self.table.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.selected.connect(self._dataset_changed)
        actions = [button(k, lambda k=k: self._job(k), f"datasets_{k}") for k in ("clean", "validate")]
        actions += [button("statistics", self.statistics, "datasets_statistics"),
                    button("create_version", self.create_version, "datasets_create_version")]
        self.version = QComboBox()
        self.version.setObjectName("datasets_version")
        self.format = QComboBox()
        self.format.addItems(["zip", "jsonl", "csv", "tsv"])
        self.message = QLabel()
        self.message.setObjectName("datasets_message")
        self.message.setWordWrap(True)
        self.stats = ResultView("datasets_stats")
        layout.addWidget(self.table)
        layout.addLayout(row(*actions, None))
        layout.addLayout(row(QLabel(tr("version")), self.version, QLabel(tr("format")), self.format,
                             button("export", self.export, "datasets_export"), None))
        layout.addWidget(self.message)
        layout.addWidget(self.stats, 1)
        return page

    def _import(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        self.import_form = Form(self.app, [
            Field("dataset", "dataset", required=True),
            Field("path", "file", "file", required=True),
            Field("kind", "kind", "choice", default="translation", options=("translation", "voice"), required=True),
            Field("km_path", "km_file", "file"),
            Field("license", "license"),
            Field("source", "source"),
            Field("consent", "consent", advanced=True),
            Field("speaker", "speaker_name", advanced=True)], self._submit_import, "import", "dataset_import")
        self.source_form = Form(self.app, [Field("source_id", "source_id", "choice", source="sources", required=True)],
                                lambda v: submit_job(self.app, self.source_form, self.jobs, "dataset_download", v),
                                "download", "dataset_source")
        layout.addWidget(self.import_form)
        layout.addWidget(heading("download_source"))
        layout.addWidget(self.source_form)
        layout.addStretch()
        return page

    def _submit_import(self, values: dict) -> None:
        submit_job(self.app, self.import_form, self.jobs, "dataset_import", values)

    def _review(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        self.offset = 0
        self.review_dataset = QLabel()
        self.query = QLineEdit()
        self.query.setObjectName("review_search")
        self.query.setPlaceholderText(tr("search"))
        self.status = QComboBox()
        self.status.setObjectName("review_status")
        for value in ("", "new", "approved", "corrected", "rejected"):
            self.status.addItem(tr(value) if value else tr("all"), value)
        self.reviewer = QLineEdit(self.app.reviewer)
        self.reviewer.setObjectName("review_reviewer")
        self.reviewer.setPlaceholderText(tr("reviewer"))
        self.reviewer.textChanged.connect(self.app.set_reviewer)
        self.records = DataTable([("id", "id"), ("zh", "zh"), ("km", "km"), ("speaker", "speaker_name"),
                                  ("status", "status", tr), ("score", "score"), ("issues", "issues"),
                                  ("source", "source")], editable=("zh", "km", "speaker"), name="records_table")
        self.records.edited.connect(lambda record, key, text: self._review_record(record, {key: text}))
        self.page_label = QLabel()
        pause = debounce(self, self.load_records)
        self.query.textChanged.connect(lambda _: (setattr(self, "offset", 0), pause.start()))
        self.status.currentIndexChanged.connect(lambda _: (setattr(self, "offset", 0), self.load_records()))
        self.records.set_rows([])  # filled when a dataset is selected
        layout.addLayout(row(self.review_dataset, self.query, self.status, self.reviewer))
        layout.addWidget(self.records, 1)
        layout.addLayout(row(button("approve", lambda: self._mark("approved"), "review_approve"),
                             button("reject", lambda: self._mark("rejected"), "review_reject"), None,
                             button("previous", lambda: self._move(-50), "review_previous"), self.page_label,
                             button("next", lambda: self._move(50), "review_next")))
        return page

    def _name(self) -> str | None:
        current = self.table.current()
        return current["name"] if current else None

    def _dataset_changed(self, record) -> None:
        self.offset = 0
        self.review_dataset.setText(record["name"] if record else "")
        self.records.set_rows([], force=True)
        self.stats.set_value(None)
        self.load_versions()
        self.load_records()

    def refresh(self) -> None:
        super().refresh()
        self.table.loading()
        self.app.api.get("/datasets", self.table.set_rows, self.table.error, self)

    def load_versions(self) -> None:
        name = self._name()
        self.version.clear()
        if name:
            self.app.api.get(f"/datasets/{name}/versions",
                             lambda items: self._versions(name, items), self.message.setText, self)

    def _versions(self, name: str, items: list) -> None:
        if name == self._name():
            self.version.clear()
            self.version.addItems([v["version"] for v in items])

    def load_records(self) -> None:
        name = self._name()
        if not name:
            return

        def done(data):
            self.records.set_rows(data["items"])
            last = self.offset + len(data["items"])
            self.page_label.setText(f"{min(self.offset + 1, last)}–{last} / {data['total']}")

        self.app.api.get(f"/datasets/{name}/records", done, self.records.error, self, q=self.query.text(),
                         status=self.status.currentData(), limit=50, offset=self.offset)

    def _move(self, step: int) -> None:
        if step < 0 or len(self.records.rows) == 50:
            self.offset = max(0, self.offset + step)
            self.load_records()

    def _review_record(self, record: dict, changes: dict) -> None:
        def done(updated):
            rows = [updated if r["id"] == updated["id"] else r for r in self.records.rows]
            self.records.set_rows(rows, force=True)

        def failed(error):
            self.app.notify_error(error)
            self.records.set_rows(self.records.rows, force=True)  # show the stored value again

        self.app.api.send("PATCH", f"/datasets/records/{record['id']}",
                          {"reviewer": self.reviewer.text(), **changes}, done, failed, self)

    def _mark(self, status: str) -> None:
        if not self.records.selection():
            return self.app.notify(tr("select_row"))
        for record in self.records.selection():
            self._review_record(record, {"status": status})

    def _job(self, kind: str) -> None:
        if not self._name():
            return self.message.setText(tr("select_row"))

        def queued(job):
            self.message.setText(f"{tr('queued_job')}: {job['id']}")
            self.jobs.follow_id = job["id"]
            self.jobs.kind.setCurrentIndex(self.jobs.kind.findData(f"dataset_{kind}"))
            self.jobs.refresh()

        self.app.api.send("POST", "/jobs", {"type": f"dataset_{kind}", "params": {"dataset": self._name()}},
                          queued, self.message.setText, self)

    def statistics(self) -> None:
        if not self._name():
            return self.message.setText(tr("select_row"))
        self.app.api.get(f"/datasets/{self._name()}/stats", self.stats.set_value, self.message.setText, self)

    def create_version(self) -> None:
        if not self._name():
            return self.message.setText(tr("select_row"))

        def done(manifest):
            self.message.setText(f"{tr('done')}: {manifest['version']}")
            self.stats.set_value(manifest)
            self.load_versions()

        self.app.api.send("POST", f"/datasets/{self._name()}/versions", {}, done, self.message.setText, self)

    def export(self) -> None:
        name, version = self._name(), self.version.currentText()
        if not name or not version:
            return self.message.setText(tr("select_row"))
        self.app.api.send("POST", f"/datasets/{name}/versions/{version}/export", None,
                          lambda data: (self.message.setText(data["path"]), save_file(self.app, data["path"], False)),
                          self.message.setText, self, format=self.format.currentText())


class TrainingPage(Page):
    """The form is generated from the server's TrainConfig JSON schema."""
    BASIC = ("name", "method", "base_model", "dataset", "register_as", "epochs", "batch_size", "teacher_model")
    SOURCES = {"base_model": "models:", "teacher_model": "models:translate", "student_model": "models:translate",
               "dataset": "versions"}

    def __init__(self, app):
        super().__init__(app, "training")
        self.tabs = QTabWidget()
        self.tabs.setObjectName("training_tabs")
        setup = QWidget()
        self.setup = QVBoxLayout(setup)
        self.form = None
        self.note = QLabel(tr("loading"))
        self.note.setWordWrap(True)
        self.jobs = JobTable(app, ("train", "distill"), name="training_jobs")
        self.setup.addWidget(heading("new_run"))
        self.setup.addWidget(self.note)
        self.setup.addStretch()
        metrics = QWidget()
        layout = QVBoxLayout(metrics)
        self.runs = DataTable([("run", "run"), ("status", "status"), ("method", "method"), ("steps", "step"),
                               ("best_chrf", "chrf"), ("final_loss", "loss")], key="run", name="runs_table")
        self.runs.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.history = DataTable([("type", "type"), ("step", "step"), ("epoch", "epoch"), ("loss", "loss"),
                                  ("chrf", "chrf")], key="step", name="history_table")
        self.run_detail = ResultView("run_detail")
        layout.addWidget(self.runs)
        layout.addWidget(self.history, 1)
        layout.addWidget(self.run_detail, 1)
        self.runs.selected.connect(lambda _: self.load_run())
        self.tabs.addTab(setup, tr("training"))
        self.tabs.addTab(metrics, tr("metrics"))
        self.body.addWidget(self.tabs)
        self.body.addWidget(self.jobs)

    def activate(self) -> None:
        if not self.form:
            self.app.api.get("/training/options", self.build_form, self.note.setText, self)
        super().activate()

    def build_form(self, options: dict) -> None:
        if self.form:
            return
        schema, fields = options["schema"], []
        required = set(schema.get("required", ()))
        for key, spec in schema["properties"].items():
            types = [a for a in spec.get("anyOf", [spec]) if a.get("type") != "null"]
            first, kind, choices, numeric = types[0], "text", (), False
            if "enum" in first:
                kind, choices = "choice", tuple(first["enum"])
            elif len(types) > 1:
                numeric = any(t.get("type") == "integer" for t in types)
            else:
                kind = {"integer": "int", "number": "float", "boolean": "bool"}.get(first.get("type"), "text")
            source = self.SOURCES.get(key, "")
            default = spec.get("default")
            if source:
                kind, default = "choice", None
            elif kind not in ("choice", "bool"):
                default = None  # leave the server's default unless the user types something
            fields.append(Field(key, key, kind, default=default, options=choices, source=source,
                                required=key in required or key == "method", advanced=key not in self.BASIC,
                                numeric_text=numeric))
        fields.sort(key=lambda f: self.BASIC.index(f.key) if f.key in self.BASIC else len(self.BASIC))
        self.form = Form(self.app, fields, self.submit, name="train")
        self.setup.insertWidget(2, self.form)
        self.form.show()  # added after the page was shown, so Qt will not do it for us reliably
        batch = options["batch_size"].get("lora", {})
        self.note.setText(f"{tr('batch_size')} (LoRA): {batch.get('batch_size')} · {batch.get('basis')}")
        self.form.reload()

    def submit(self, values: dict) -> None:
        submit_job(self.app, self.form, self.jobs, "train", values, "/training/jobs", values)

    def refresh(self) -> None:
        super().refresh()
        self.runs.loading()
        self.app.api.get("/training/runs", lambda runs: self.runs.set_rows(
            [{**(r["report"] or {}), "run": r["run"]} for r in runs]), self.runs.error, self)
        self.load_run()

    def load_run(self) -> None:
        run = self.runs.current()
        if not run:
            self.history.set_rows([])
            return

        def done(data):
            self.history.set_rows(list(reversed(data["history"])))
            if not data["history"]:
                self.history.state.setText(tr("no_metrics"))
            self.app.api.get("/files", lambda files: self.run_detail.set_value(
                {"config": data["config"], "report": data["report"],
                 "checkpoints": [f["path"] for f in files]}),
                self.app.notify_error, self, folder=f"checkpoints/{run['run']}")

        self.app.api.get(f"/training/runs/{run['run']}", done, self.history.error, self)


class OptimizationPage(JobPage):
    def __init__(self, app):
        super().__init__(app, "optimization", "optimize", [
            Field("model", "model", "choice", source="models:", required=True),
            Field("operation", "operation", "choice", source="operations", required=True),
            Field("dataset", "dataset", "choice", source="versions"),
            Field("register_as", "register_as"),
            Field("samples", "samples", "int", advanced=True),
            Field("max_chrf_drop", "max_chrf_drop", "float", advanced=True),
            Field("accept_unverified", "accept_unverified", "bool", default=False, advanced=True)])
        self.reports = DataTable([("source_model", "model"), ("operation", "operation"), ("status", "status"),
                                  ("created_at", "created_at", when)], key="created_at", name="optimize_reports")
        self.report_detail = ResultView("optimize_report")
        self.reports.selected.connect(self.report_detail.set_value)
        self.body.addWidget(heading("reports_list"))
        self.body.addWidget(self.reports)
        self.body.addWidget(self.report_detail)

    def submit(self, values: dict) -> None:
        submit_job(self.app, self.form, self.jobs, "optimize", values, "/optimize/jobs", values)

    def refresh(self) -> None:
        super().refresh()
        self.app.api.get("/optimize/reports", self.reports.set_rows, self.reports.error, self)


class MoviePage(Page):
    def __init__(self, app):
        super().__init__(app, "movie")
        self.form = Form(app, [
            Field("input", "input", "file", required=True),
            Field("mode", "mode", "choice", default="full", options=("subtitle", "dub", "full"), required=True),
            Field("profile", "profile", "choice", options=PROFILES),
            Field("subtitles", "subtitles", "file"),
            Field("num_speakers", "num_speakers", "int", advanced=True),
            Field("glossary", "glossary", "glossary", advanced=True)], self.submit, name="movie")
        self.jobs = JobTable(app, ("movie",), name="movie_jobs")
        self.tabs = QTabWidget()
        self.tabs.setObjectName("movie_tabs")
        self.tabs.setMinimumHeight(340)
        segments = QWidget()
        layout = QVBoxLayout(segments)
        self.segments = DataTable([("id", "id"), ("start", "start_time"), ("end", "end_time"),
                                   ("speaker", "speaker_name"), ("zh", "zh"), ("km", "km"),
                                   ("warnings", "flags")], editable=("zh", "km", "speaker"), name="segments_table")
        self.segments.edited.connect(self.edit_segment)
        hint = QLabel(tr("edit_hint"))
        hint.setWordWrap(True)
        layout.addWidget(hint)
        layout.addWidget(self.segments)
        layout.addLayout(row(button("retry_segments", self.retry_segments, "movie_retry_segments"),
                             button("apply_edits", self.apply_edits, "movie_apply_edits"), None))
        speakers = QWidget()
        layout = QVBoxLayout(speakers)
        self.speakers = DataTable([("id", "id"), ("name", "name"), ("voice", "voice_profile"), ("speed", "speed"),
                                   ("gain_db", "gain_db")], editable=("name", "voice", "speed", "gain_db"),
                                  name="speakers_table")
        self.speakers.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.speakers.edited.connect(self.edit_speaker)
        self.merge_into = QComboBox()
        self.merge_into.setObjectName("movie_merge_into")
        layout.addWidget(self.speakers)
        layout.addWidget(QLabel(f"{tr('voice_profile')}: {', '.join(VOICES)}"))
        layout.addLayout(row(QLabel(tr("merge")), self.merge_into, button("apply", self.merge, "movie_merge"), None))
        self.quality = ResultView("movie_quality")
        self.tabs.addTab(segments, tr("segments"))
        self.tabs.addTab(speakers, tr("speakers"))
        self.tabs.addTab(self.quality, tr("quality"))
        self.message = QLabel(tr("pick_job"))
        self.message.setObjectName("movie_detail_message")
        self.message.setWordWrap(True)
        for widget in (self.form, self.jobs, self.message, self.tabs):
            self.body.addWidget(widget)
        self.job_id, self.mode = None, "full"
        for table in (self.segments, self.speakers):
            table.set_rows([])  # nothing is being loaded until a run is selected
        self.jobs.selected.connect(self.show_job)

    def submit(self, values: dict) -> None:
        submit_job(self.app, self.form, self.jobs, "movie", values)

    def show_job(self, job) -> None:
        changed = (job and job["id"]) != self.job_id
        self.job_id = job["id"] if job else None
        self.mode = job["params"].get("mode", "full") if job else "full"
        if changed:
            self.segments.set_rows([], force=True)
            self.speakers.set_rows([], force=True)
            self.quality.set_value(None)
            self.message.setText("" if job else tr("pick_job"))
        self.load(force=False)

    def load(self, force: bool = True) -> None:
        job_id = self.job_id
        if not job_id:
            return

        def done(data):
            if job_id != self.job_id:
                return
            rows = [{**s, "warnings": s.get("flags", []) + s.get("translation_flags", [])} for s in data["segments"]]
            self.segments.set_rows(rows, force)
            profiles = [{**p, "id": k} for k, p in data["speakers"].items()]
            names = [p["id"] for p in profiles]
            if [self.merge_into.itemText(i) for i in range(self.merge_into.count())] != names:
                self.merge_into.clear()
                self.merge_into.addItems(names)
            self.speakers.set_rows(profiles, force)
            self.quality.set_value({k: data[k] for k in ("quality", "processing") if data[k]})

        self.app.api.get(f"/movie/{job_id}", done, self.message.setText, self)

    def _patch(self, path: str, body: dict) -> None:
        def done(_):
            self.message.setText(tr("done"))
            self.load()

        def failed(error):
            self.message.setText(error)
            self.load()

        self.app.api.send("PATCH", f"/movie/{self.job_id}/{path}", body, done, failed, self)

    def edit_segment(self, segment: dict, key: str, text: str) -> None:
        self._patch(f"segments/{segment['id']}", {key: text})

    def edit_speaker(self, speaker: dict, key: str, text: str) -> None:
        try:
            value = float(text) if key in ("speed", "gain_db") else text
        except ValueError as error:
            self.message.setText(str(error))
            return self.load()
        self._patch(f"speakers/{speaker['id']}", {key: value})

    def merge(self) -> None:
        speaker = self.speakers.current()
        if not speaker:
            return self.message.setText(tr("select_row"))
        self._patch(f"speakers/{speaker['id']}", {"merge_into": self.merge_into.currentText()})

    def _rerun(self, params: dict) -> None:
        self.app.api.send("POST", f"/jobs/{self.job_id}/retry", params,
                          lambda job: (self.message.setText(f"{tr('queued_job')}: {job['id']}"), self.jobs.refresh()),
                          self.message.setText, self)

    def retry_segments(self) -> None:
        ids = [s["id"] for s in self.segments.selection()]
        if not ids:
            return self.message.setText(tr("select_row"))
        self._rerun({"segment_ids": ids, "from_stage": None})

    def apply_edits(self) -> None:
        """Retranslate lines whose Chinese changed; otherwise rebuild from speech (or subtitles)."""
        if not self.job_id:
            return self.message.setText(tr("pick_job"))
        missing = [s["id"] for s in self.segments.rows if not s.get("km")]
        stage = None if missing else "subtitles" if self.mode == "subtitle" else "synthesize"
        self._rerun({"segment_ids": missing or None, "from_stage": stage})


class EvaluationPage(Page):
    def __init__(self, app):
        super().__init__(app, "evaluation")
        self.form = Form(app, [
            Field("model_id", "model", "choice", source="models:", required=True),
            Field("dataset", "dataset", "choice", source="versions"),
            Field("scope", "scope", "choice", default="translation", options=("translation", "voice", "movie"),
                  required=True),
            Field("split", "split", "choice", options=("test", "validation", "train"), advanced=True),
            Field("test_set", "file", "file", advanced=True)], self.submit, "run_eval", "evaluation")
        self.jobs = JobTable(app, ("evaluate",), name="evaluation_jobs")
        self.reports = DataTable([("report_id", "report_id"), ("model_id", "model_id"), ("scope", "scope"),
                                  ("final_score", "final_score"), ("passed", "passed"),
                                  ("human_reviewed", "reviewed")], key="report_id", name="eval_reports")
        self.reports.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.reports.selected.connect(self.show_report)
        automatic = QGroupBox(tr("automatic"))
        automatic.setObjectName("automatic_box")
        layout = QVBoxLayout(automatic)
        self.automatic = ResultView("eval_automatic")
        layout.addWidget(self.automatic)
        human = QGroupBox(tr("human"))
        human.setObjectName("human_box")
        layout = QVBoxLayout(human)
        self.reviewer = QLineEdit(app.reviewer)
        self.reviewer.setObjectName("rating_reviewer")
        self.reviewer.setPlaceholderText(tr("reviewer"))
        self.reviewer.textChanged.connect(app.set_reviewer)
        self.ratings = QFormLayout()
        self.spins: dict[str, QDoubleSpinBox] = {}
        self.comment = QLineEdit()
        self.comment.setPlaceholderText(tr("comment"))
        self.message = QLabel()
        self.message.setObjectName("eval_message")
        self.message.setWordWrap(True)
        layout.addWidget(self.reviewer)
        layout.addLayout(self.ratings)
        layout.addWidget(self.comment)
        layout.addLayout(row(button("submit_ratings", self.rate, "eval_submit"),
                             button("approve_model", self.approve, "eval_approve"), None))
        layout.addWidget(self.message)
        layout.addStretch()
        panels = QHBoxLayout()
        panels.addWidget(automatic, 1)
        panels.addWidget(human, 1)
        for widget in (self.form, self.jobs, self.reports):
            self.body.addWidget(widget)
        self.body.addLayout(panels, 1)
        self.report_id = None

    def submit(self, values: dict) -> None:
        if "dataset" in values:
            values["dataset"], values["version"] = values["dataset"].split("/", 1)
        submit_job(self.app, self.form, self.jobs, "evaluate", values)

    def refresh(self) -> None:
        super().refresh()
        self.reports.loading()
        self.app.api.get("/evaluation/reports", lambda rows: self.reports.set_rows(rows[::-1]), self.reports.error,
                         self)

    def show_report(self, report) -> None:
        self.automatic.set_value(report and {**report["automatic"], "blockers": report["blockers"]})
        if (report and report["report_id"]) == self.report_id:
            return
        self.report_id = report and report["report_id"]
        while self.ratings.rowCount():
            self.ratings.removeRow(0)
        self.spins = {}
        self.message.clear()
        for item, data in (report["human"]["items"] if report else {}).items():
            spin = QDoubleSpinBox()
            spin.setObjectName(f"rate_{item}")
            spin.setRange(-1, data["max"])
            spin.setDecimals(1)
            spin.setSpecialValueText(tr("not_rated"))
            spin.setValue(-1)
            spin.setSuffix(f" / {data['max']}")
            self.spins[item] = spin
            label = tr("translation_quality" if item == "translation" else item)
            self.ratings.addRow(f"{label} ({show(data['mean']) or '–'})", spin)

    def rate(self) -> None:
        if not self.report_id:
            return self.message.setText(tr("select_row"))
        scores = {k: s.value() for k, s in self.spins.items() if s.value() >= 0}

        def done(report):
            rows = [report if r["report_id"] == report["report_id"] else r for r in self.reports.rows]
            self.report_id = None  # rebuild the rating inputs with the new averages
            self.reports.set_rows(rows, force=True)
            self.show_report(report)
            self.message.setText(tr("done"))

        self.app.api.send("POST", f"/evaluation/reports/{self.report_id}/ratings",
                          {"reviewer": self.reviewer.text(), "scores": scores, "comment": self.comment.text()},
                          done, self.message.setText, self)

    def approve(self) -> None:
        if not self.report_id:
            return self.message.setText(tr("select_row"))
        self.app.api.send("POST", f"/evaluation/reports/{self.report_id}/approve", None,
                          lambda d: self.message.setText(f"{d['model_id']}: {tr(d['approval'])}"),
                          self.message.setText, self)


class ReportsPage(Page):
    def __init__(self, app):
        super().__init__(app, "reports")
        self.folder = QComboBox()
        self.folder.setObjectName("reports_folder")
        self.folder.addItems(["reports", "outputs"])
        self.table = DataTable([("path", "path"), ("size_bytes", "size", megabytes), ("modified", "modified", when)],
                               key="path", name="files_table")
        self.folder.currentIndexChanged.connect(lambda _: self.refresh())
        self.body.addLayout(row(QLabel(tr("folder")), self.folder, button("refresh", self.refresh), None))
        self.body.addWidget(self.table, 1)
        self.body.addLayout(row(button("save", lambda: self._save(False), "files_save"),
                                button("open", lambda: self._save(True), "files_open"), None))

    def refresh(self) -> None:
        self.table.loading()
        self.app.api.get("/files", self.table.set_rows, self.table.error, self, folder=self.folder.currentText())

    def _save(self, open_after: bool) -> None:
        if not self.table.selection():
            return self.app.notify(tr("select_row"))
        for item in self.table.selection():
            save_file(self.app, item["path"], open_after)


class JobsPage(Page):
    def __init__(self, app):
        super().__init__(app, "jobs")
        self.jobs = JobTable(app, ("",) + JOB_TYPES, name="all_jobs")
        self.logs = LogView(app)
        self.body.addWidget(self.jobs, 1)
        self.body.addWidget(self.logs, 1)
        self.jobs.selected.connect(lambda job: self.logs.set_job(job and job["id"]))

    def refresh(self) -> None:
        super().refresh()
        self.logs.refresh()


class SettingsPage(Page):
    live = False

    def __init__(self, app):
        super().__init__(app, "settings")
        form = QFormLayout()
        self.language = QComboBox()
        self.language.setObjectName("settings_language")
        for code, label in LANGUAGES.items():
            self.language.addItem(label, code)
        self.language.setCurrentIndex(self.language.findData(app.language))
        self.url = QLineEdit(app.api.url)
        self.url.setObjectName("settings_url")
        self.token = QLineEdit(app.api.token)
        self.token.setObjectName("settings_token")
        self.token.setEchoMode(QLineEdit.Password)
        self.folder = QLineEdit(app.download_folder)
        self.folder.setObjectName("settings_folder")
        self.show_advanced = QCheckBox(tr("advanced"))
        self.show_advanced.setObjectName("settings_advanced")
        self.show_advanced.setChecked(app.advanced)
        self.show_advanced.toggled.connect(app.set_advanced)
        form.addRow(tr("language"), self.language)
        form.addRow(tr("api_url"), self.url)
        form.addRow(tr("api_token"), self.token)
        form.addRow(tr("download_folder"), self.folder)
        form.addRow(self.show_advanced)
        self.body.addLayout(form)
        self.body.addLayout(row(button("save", self.save, "settings_save"), None))
        self.body.addStretch()

    def save(self) -> None:
        self.app.apply_settings(self.language.currentData(), self.url.text().strip(), self.token.text(),
                                self.folder.text().strip())


def build_pages(app) -> list[Page]:
    voice = JobPage(app, "voice", "voice_preview", [
        Field("text", "text", "multiline", required=True),
        Field("model_id", "model", "choice", source="models:voice"),
        Field("voice", "voice_profile", "choice", options=VOICES),
        Field("speed", "speed", "float"),
        Field("semitones", "semitones", "float", advanced=True),
        Field("gain_db", "gain_db", "float", advanced=True)])
    asr = JobPage(app, "asr", "transcribe_audio", [
        Field("input", "input", "file", required=True),
        Field("model_id", "model", "choice", source="models:asr"),
        Field("profile", "profile", "choice", options=PROFILES, advanced=True),
        Field("beam_size", "num_beams", "int", advanced=True)])
    speaker = JobPage(app, "speaker", "diarize_audio", [
        Field("input", "input", "file", required=True), Field("num_speakers", "num_speakers", "int")])
    audio = JobPage(app, "audio", "separate_audio", [
        Field("input", "input", "file", required=True),
        Field("model_id", "model", "choice", source="models:audio")])
    return [Dashboard(app), ModelsPage(app), DatasetsPage(app), TrainingPage(app), OptimizationPage(app),
            TranslationPage(app), voice, asr, speaker, audio, MoviePage(app), EvaluationPage(app),
            BenchmarkPage(app), ReportsPage(app), JobsPage(app), SettingsPage(app)]
