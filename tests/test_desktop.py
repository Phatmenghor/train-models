"""Desktop UI tests using Qt and the real API.

The main suite uses a loopback server and invokes the worker for submitted jobs. Focused regressions
use in-process API calls and control response timing where needed. Movie review tests seed job files
because generating them requires speech models.
"""
from __future__ import annotations

import json
import os
import shutil
import tempfile
import threading
import time
from pathlib import Path

import pytest

_TMP = Path(tempfile.mkdtemp(prefix="shadow-desktop-"))
os.environ["SHADOW_DATA"] = str(_TMP / "data")
os.environ.pop("SHADOW_DB", None)
os.environ["SHADOW_CATALOG"] = str(_TMP / "models.yaml")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
(_TMP / "models.yaml").write_text(
    "models:\n"
    "  mt-catalog-entry:\n"
    "    roles: [pretrained, production_candidate]\n"
    "    component: translate\n"
    "    adapter: ct2-translation\n"
    "    source: url\n"
    "    license: MIT\n"
    "    commercial_use: true\n"
    "    parameters: 418000000\n"
    "    format: CTranslate2\n"
    "    files: []\n"
    "  asr-research-entry:\n"
    "    roles: [student, teacher]\n"
    "    component: asr\n"
    "    adapter: hf-whisper\n"
    "    source: url\n"
    "    license: CC-BY-NC-4.0\n"
    "    commercial_use: false\n"
    "    parameters: 1550000000\n"
    "    format: PyTorch\n"
    "    files: []\n", encoding="utf-8")

pytest.importorskip("PySide6")
pytest.importorskip("pytestqt")

import uvicorn  # noqa: E402
from PySide6.QtCore import QSettings, Qt  # noqa: E402
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QLabel, QLineEdit,  # noqa: E402
                               QListWidget, QMessageBox, QPlainTextEdit, QPushButton, QTableWidget, QWidget)

from desktop.app import MainWindow, configure  # noqa: E402
from desktop.client import Api  # noqa: E402
from desktop.i18n import TEXT, set_language  # noqa: E402
from shadow import config, jobs, registry  # noqa: E402
from shadow.api import app as api_app  # noqa: E402

TOKEN = "desktop-test-token"
MODEL = "mt-desktop-test"
LINES = [("你到底是谁？", "តើអ្នកជានរណា?"), ("师父，弟子知错了。", "លោកគ្រូ សិស្សដឹងខុសហើយ។"),
         ("我们明天早上八点出发。", "យើងចេញដំណើរម៉ោងប្រាំបីព្រឹកស្អែក។")]


@pytest.fixture(scope="module")
def server():
    previous = os.environ.get("SHADOW_API_TOKEN")
    os.environ["SHADOW_API_TOKEN"] = TOKEN
    catalog, config.CATALOG = config.CATALOG, _TMP / "models.yaml"  # config may already be imported
    service = uvicorn.Server(uvicorn.Config(api_app, host="127.0.0.1", port=0, log_level="warning"))
    thread = threading.Thread(target=service.run, daemon=True)
    thread.start()
    deadline = time.time() + 30
    while not service.started:
        assert thread.is_alive() and time.time() < deadline, "API server did not start"
        time.sleep(0.05)
    folder = _TMP / "weights"
    folder.mkdir()
    (folder / "weights.txt").write_text("not a real network: registry and packaging tests only", encoding="utf-8")
    registry.register_local(MODEL, folder, {"component": "translate", "adapter": "ct2-translation",
                                            "license": "test-only"})
    yield f"http://127.0.0.1:{service.servers[0].sockets[0].getsockname()[1]}"
    service.should_exit = True
    thread.join(10)
    config.CATALOG = catalog
    if previous is None:
        del os.environ["SHADOW_API_TOKEN"]
    else:
        os.environ["SHADOW_API_TOKEN"] = previous


@pytest.fixture
def window(qtbot, server, tmp_path):
    for leftover in jobs.list_jobs(status="queued", limit=1000):  # other test files share this database
        jobs.cancel(leftover["id"])
    configure(QApplication.instance())
    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.IniFormat)
    settings.setValue("folder", str(tmp_path / "downloads"))
    main = MainWindow(Api(server, TOKEN), settings, refresh_ms=300)
    qtbot.addWidget(main)
    main.resize(1280, 860)
    main.show()
    yield main
    main.close()
    set_language("en")


# --- helpers: everything goes through mouse and keyboard events -------------------------------

def find(window, kind, name):
    # Check active tool dialogs first (most recently opened), then main window
    for dlg in reversed(list(getattr(window, "_tool_dialogs", {}).values())):
        try:
            widget = dlg.findChild(kind, name)
            if widget is not None:
                return widget
        except RuntimeError:
            pass
    widget = (window.centralWidget().findChild(kind, name) if window.centralWidget() else None) or window.findChild(kind, name)
    assert widget is not None, f"no {kind.__name__} named {name}"
    return widget


def wait(qtbot, condition, timeout=20000):
    qtbot.waitUntil(lambda: bool(condition()), timeout=timeout)


def click(qtbot, window, name):
    target = find(window, QPushButton, name)
    wait(qtbot, target.isEnabled)
    qtbot.mouseClick(target, Qt.LeftButton)


def open_page(qtbot, window, key):
    if key == "dashboard":
        for dlg in list(getattr(window, "_tool_dialogs", {}).values()):
            try:
                dlg.close()
            except RuntimeError:
                pass
        window.raise_()
        return window.dashboard
    dlg = window.open_tool(key)
    assert dlg is not None, f"could not open tool {key}"
    return dlg.page


def open_tab(qtbot, window, tabs_name, index):
    from PySide6.QtWidgets import QTabWidget

    bar = find(window, QTabWidget, tabs_name).tabBar()
    qtbot.mouseClick(bar, Qt.LeftButton, pos=bar.tabRect(index).center())


def cells(table, column=0):
    return [table.item(r, column).text() if table.item(r, column) else "" for r in range(table.rowCount())]


def pick_row(qtbot, window, table_name, text, column=0):
    table = find(window, QTableWidget, table_name)
    wait(qtbot, lambda: text in cells(table, column))
    item = table.item(cells(table, column).index(text), column)
    table.scrollToItem(item)
    qtbot.mouseClick(table.viewport(), Qt.LeftButton, pos=table.visualItemRect(item).center())
    return table


def paste(qtbot, widget, text):
    """Khmer and Chinese cannot be typed key by key through QTest, so paste like a user would."""
    qtbot.mouseClick(widget.viewport() if isinstance(widget, QPlainTextEdit) else widget, Qt.LeftButton)
    qtbot.keyClick(widget, Qt.Key_A, Qt.ControlModifier)
    QApplication.clipboard().setText(text)
    qtbot.keyClick(widget, Qt.Key_V, Qt.ControlModifier)


def type_into(qtbot, window, name, text):
    paste(qtbot, find(window, QWidget, name), text)


def choose(qtbot, window, name, value):
    combo = find(window, QComboBox, name)
    wait(qtbot, lambda: combo.findData(value) >= 0 or combo.findText(value) >= 0)
    target = combo.findData(value) if combo.findData(value) >= 0 else combo.findText(value)
    combo.setFocus()
    qtbot.keyClick(combo, Qt.Key_Home)
    for _ in range(target):
        qtbot.keyClick(combo, Qt.Key_Down)
    assert combo.currentIndex() == target


def edit_cell(qtbot, table, row, column, text):
    item = table.item(row, column)
    table.scrollToItem(item)
    centre = table.visualItemRect(item).center()
    qtbot.mouseClick(table.viewport(), Qt.LeftButton, pos=centre)
    qtbot.mouseDClick(table.viewport(), Qt.LeftButton, pos=centre)
    wait(qtbot, lambda: table.viewport().findChild(QLineEdit))
    editor = table.viewport().findChild(QLineEdit)
    paste(qtbot, editor, text)
    qtbot.keyClick(editor, Qt.Key_Return)


def job_id_from(qtbot, window, label_name):
    label = find(window, QLabel, label_name)
    wait(qtbot, lambda: "Job queued" in label.text())
    return label.text().rsplit(" ", 1)[1]


def work():
    while job_id := jobs.claim_next():
        jobs.run_job(job_id)


def jsonl(path: Path, rows: list[dict]) -> Path:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return path


# --- tests --------------------------------------------------------------------------------------

def test_dashboard_shows_real_state(qtbot, window):
    wait(qtbot, lambda: find(window, QLabel, "health").text() == "API is running")
    assert "Worker is not running" in find(window, QLabel, "worker").text()
    wait(qtbot, lambda: "ram_total_gb" in (window.dashboard._hardware_data.get("hardware") or window.dashboard._hardware_data))
    assert window.dashboard.cpu_card.value_label.text() != ""


def test_wrong_token_is_reported_and_fixed_in_settings(qtbot, window):
    open_page(qtbot, window, "settings")
    type_into(qtbot, window, "settings_token", "wrong")
    click(qtbot, window, "settings_save")
    qtbot.wait(100)
    open_page(qtbot, window, "dashboard")
    wait(qtbot, lambda: "401" in find(window, QLabel, "dashboard_error").text())
    open_page(qtbot, window, "models")
    wait(qtbot, lambda: "401" in find(window, QLabel, "models_table_state").text())
    open_page(qtbot, window, "settings")
    type_into(qtbot, window, "settings_token", TOKEN)
    click(qtbot, window, "settings_save")
    qtbot.wait(100)
    open_page(qtbot, window, "dashboard")
    wait(qtbot, lambda: find(window, QLabel, "health").text() == "API is running")


def test_models_verify_export_and_delete(qtbot, window):
    folder = _TMP / "weights"
    registry.register_local("mt-to-delete", folder, {"component": "translate", "adapter": "ct2-translation"})
    open_page(qtbot, window, "models")
    table = pick_row(qtbot, window, "models_table", "mt-catalog-entry")
    assert find(window, QPushButton, "models_download").isEnabled()
    assert not find(window, QPushButton, "models_delete").isEnabled()

    pick_row(qtbot, window, "models_table", MODEL)
    click(qtbot, window, "models_verify")
    wait(qtbot, lambda: "match their checksums" in find(window, QLabel, "models_message").text())

    click(qtbot, window, "models_export_package")
    job_id = job_id_from(qtbot, window, "models_message")
    work()
    assert jobs.get(job_id)["status"] == "completed", jobs.get(job_id)["error"]
    pick_row(qtbot, window, "models_jobs_table", job_id)
    click(qtbot, window, "models_jobs_open_output")
    listing = find(window, QListWidget, "output_list")
    assert listing.count() == 1 and listing.currentItem().text().endswith(".zip")
    import desktop.widgets

    opened = []
    original = desktop.widgets.QDesktopServices.openUrl
    desktop.widgets.QDesktopServices.openUrl = opened.append  # no file manager in the container
    try:
        click(qtbot, window, "output_open")
        wait(qtbot, lambda: opened)
    finally:
        desktop.widgets.QDesktopServices.openUrl = original
    saved = list(Path(window.download_folder).glob("*.zip"))
    assert len(saved) == 1 and saved[0].stat().st_size > 1000
    listing.window().close()

    def answer(choice):
        click(qtbot, window, "models_delete")
        box = find(window, QMessageBox, "confirm_delete")
        qtbot.mouseClick(box.button(choice), Qt.LeftButton)
        qtbot.wait(200)

    pick_row(qtbot, window, "models_table", "mt-to-delete")
    answer(QMessageBox.Cancel)
    assert registry.get("mt-to-delete")
    answer(QMessageBox.Yes)
    wait(qtbot, lambda: "mt-to-delete" not in cells(table))
    with pytest.raises(registry.ModelNotInstalled):
        registry.get("mt-to-delete")


def test_dataset_import_review_version_export(qtbot, window, tmp_path):
    source = jsonl(tmp_path / "lines.jsonl", [
        {"zh": zh, "km": km, "source": f"film{i}", "license": "test"} for i, (zh, km) in enumerate(LINES)])
    open_page(qtbot, window, "datasets")
    open_tab(qtbot, window, "dataset_tabs", 1)
    click(qtbot, window, "dataset_import_submit")
    assert "required" in find(window, QLabel, "dataset_import_message").text()
    type_into(qtbot, window, "dataset_import_dataset", "desk")
    type_into(qtbot, window, "dataset_import_path", str(source))
    click(qtbot, window, "dataset_import_submit")
    job_id = job_id_from(qtbot, window, "dataset_import_message")

    open_tab(qtbot, window, "dataset_tabs", 3)
    pick_row(qtbot, window, "dataset_jobs_table", job_id)
    click(qtbot, window, "dataset_jobs_pause")
    wait(qtbot, lambda: jobs.get(job_id)["status"] == "paused")
    click(qtbot, window, "dataset_jobs_resume")
    wait(qtbot, lambda: jobs.get(job_id)["status"] == "queued")
    work()
    assert jobs.get(job_id)["status"] == "completed", jobs.get(job_id)["error"]

    open_tab(qtbot, window, "dataset_tabs", 0)
    pick_row(qtbot, window, "datasets_table", "desk")
    click(qtbot, window, "datasets_validate")
    wait(qtbot, lambda: "Job queued" in find(window, QLabel, "datasets_message").text())
    work()
    click(qtbot, window, "datasets_statistics")
    from desktop.widgets import ResultView

    wait(qtbot, lambda: "records 3" in find(window, ResultView, "datasets_stats").text_dump())

    open_tab(qtbot, window, "dataset_tabs", 2)
    records = find(window, QTableWidget, "records_table")
    wait(qtbot, lambda: records.rowCount() == 3)
    type_into(qtbot, window, "review_reviewer", "Sok")
    corrected = "លោកគ្រូ ខ្ញុំដឹងខុសហើយ។"
    record_id = int(records.item(1, 0).text())
    edit_cell(qtbot, records, 1, 2, corrected)
    from shadow.datasets import store

    wait(qtbot, lambda: store.record(record_id)["km"] == corrected)
    assert store.record(record_id)["reviewer"] == "Sok"
    pick_row(qtbot, window, "records_table", str(record_id))
    click(qtbot, window, "review_approve")
    wait(qtbot, lambda: store.record(record_id)["status"] == "approved")

    open_tab(qtbot, window, "dataset_tabs", 0)
    click(qtbot, window, "datasets_create_version")
    version = find(window, QComboBox, "datasets_version")
    wait(qtbot, lambda: version.currentText() == "v1")
    click(qtbot, window, "datasets_export")
    wait(qtbot, lambda: list(Path(window.download_folder).glob("desk-v1*.zip")))


def test_training_form_comes_from_server_schema(qtbot, window):
    open_page(qtbot, window, "training")
    wait(qtbot, lambda: window.findChild(QLineEdit, "train_name"))
    assert find(window, QLineEdit, "train_name").isVisible()
    assert not find(window, QLineEdit, "train_learning_rate").isVisible()  # advanced is hidden
    open_page(qtbot, window, "settings")
    qtbot.keyClick(find(window, QCheckBox, "settings_advanced"), Qt.Key_Space)
    assert window.advanced
    open_page(qtbot, window, "training")
    assert find(window, QLineEdit, "train_learning_rate").isVisible()

    type_into(qtbot, window, "train_name", "desk-run")
    choose(qtbot, window, "train_base_model", MODEL)
    choose(qtbot, window, "train_dataset", "desk/v1")
    choose(qtbot, window, "train_method", "distill_sequence")
    click(qtbot, window, "train_submit")  # no teacher: the server explains why
    wait(qtbot, lambda: "teacher_model" in find(window, QLabel, "train_message").text())
    choose(qtbot, window, "train_method", "lora")
    click(qtbot, window, "train_submit")
    job_id = job_id_from(qtbot, window, "train_message")
    assert jobs.get(job_id)["type"] == "train" and jobs.get(job_id)["params"]["dataset"] == "desk/v1"
    pick_row(qtbot, window, "training_jobs_table", job_id)
    click(qtbot, window, "training_jobs_cancel")
    wait(qtbot, lambda: jobs.get(job_id)["status"] == "cancelled")


def test_translation_form_and_real_failure_is_shown(qtbot, window):
    open_page(qtbot, window, "translation")
    type_into(qtbot, window, "translation_text", LINES[0][0])
    type_into(qtbot, window, "translation_glossary", "no-equals-sign")
    click(qtbot, window, "translation_submit")
    assert "Chinese=Khmer" in find(window, QLabel, "translation_message").text()
    type_into(qtbot, window, "translation_glossary", "师父=លោកគ្រូ")
    models = find(window, QListWidget, "translation_models")
    names = lambda: [models.item(i).text() for i in range(models.count())]  # noqa: E731
    wait(qtbot, lambda: MODEL in names())
    item = models.item(names().index(MODEL))
    models.setCurrentItem(item)
    qtbot.keyClick(models, Qt.Key_Space)
    assert item.checkState() == Qt.Checked
    click(qtbot, window, "translation_submit")
    job_id = job_id_from(qtbot, window, "translation_message")
    assert jobs.get(job_id)["params"] == {"text": LINES[0][0], "models": [MODEL], "glossary": {"师父": "លោកគ្រូ"}}
    work()  # the test model is not a network, so the real adapter fails
    assert jobs.get(job_id)["status"] == "failed"
    table = find(window, QTableWidget, "translation_jobs_table")
    wait(qtbot, lambda: "Failed" in cells(table, 2))
    pick_row(qtbot, window, "translation_jobs_table", job_id)
    assert jobs.get(job_id)["error"] in find(window, QLabel, "translation_timing").text()
    click(qtbot, window, "translation_jobs_retry")
    wait(qtbot, lambda: jobs.get(job_id)["status"] == "queued")
    jobs.cancel(job_id)


def test_jobs_page_filters_paging_and_logs(qtbot, window):
    for index in range(20):
        jobs.create("voice_preview", {"text": f"paging-{index}"})
    jobs.add_log(jobs.list_jobs(search="paging-19")[0]["id"], "hello from the log", "warning")
    dashboard_log = window.dashboard.log_viewer
    wait(qtbot, lambda: "hello from the log" in dashboard_log.toPlainText())
    open_page(qtbot, window, "jobs")
    table = find(window, QTableWidget, "all_jobs_table")
    wait(qtbot, lambda: table.rowCount() == 15)
    first = cells(table)
    click(qtbot, window, "all_jobs_next")
    wait(qtbot, lambda: cells(table) and cells(table) != first)
    click(qtbot, window, "all_jobs_previous")
    wait(qtbot, lambda: cells(table) == first)
    type_into(qtbot, window, "all_jobs_search", "paging-19")
    wait(qtbot, lambda: table.rowCount() == 1)
    job_id = cells(table)[0]
    pick_row(qtbot, window, "all_jobs_table", job_id)
    log = find(window, QPlainTextEdit, "log_text")
    wait(qtbot, lambda: "hello from the log" in log.toPlainText())
    click(qtbot, window, "all_jobs_logs")
    wait(qtbot, lambda: any("hello from the log" in w.toPlainText() and w is not log
                            for w in window.findChildren(QPlainTextEdit, "log_text")))
    choose(qtbot, window, "all_jobs_status", "completed")
    wait(qtbot, lambda: table.rowCount() == 0)
    assert find(window, QLabel, "all_jobs_table_state").text() == "Nothing here yet."
    assert dashboard_log.toPlainText().count("hello from the log") == 1
    for job in jobs.list_jobs(status="queued", search="paging-", limit=100):
        jobs.cancel(job["id"])


def test_evaluation_keeps_automatic_and_human_apart_and_guards_approval(qtbot, window, tmp_path):
    # hypothesis given in the file: real chrF/BLEU and rule checks without loading a network
    test_set = jsonl(tmp_path / "test.jsonl", [{"zh": zh, "km": km, "hypothesis": km} for zh, km in LINES])
    open_page(qtbot, window, "settings")
    qtbot.keyClick(find(window, QCheckBox, "settings_advanced"), Qt.Key_Space)
    open_page(qtbot, window, "evaluation")
    choose(qtbot, window, "evaluation_model_id", MODEL)
    type_into(qtbot, window, "evaluation_test_set", str(test_set))
    click(qtbot, window, "evaluation_submit")
    job_id = job_id_from(qtbot, window, "evaluation_message")
    work()
    job = jobs.get(job_id)
    assert job["status"] == "completed", job["error"]
    report_id = job["result"]["report_id"]
    pick_row(qtbot, window, "eval_reports", report_id)
    from desktop.widgets import ResultView

    wait(qtbot, lambda: "chrf" in find(window, ResultView, "eval_automatic").text_dump())
    click(qtbot, window, "eval_approve")  # not rated yet: refused by the server
    wait(qtbot, lambda: "human-reviewed" in find(window, QLabel, "eval_message").text())
    type_into(qtbot, window, "rating_reviewer", "Sok")
    for name in ("translation", "natural_khmer", "context"):
        spin = find(window, QDoubleSpinBox, f"rate_{name}")
        paste(qtbot, spin.findChild(QLineEdit), str(spin.maximum()))
        qtbot.keyClick(spin, Qt.Key_Return)
    click(qtbot, window, "eval_submit")
    table = find(window, QTableWidget, "eval_reports")
    wait(qtbot, lambda: "100" in cells(table, 3))
    click(qtbot, window, "eval_approve")  # still refused: the translations came from the file, not the model
    wait(qtbot, lambda: "passing" in find(window, QLabel, "eval_message").text())
    assert registry.get(MODEL)["approval"] == "unapproved"


def test_movie_review_edits_reach_the_server(qtbot, window):
    job = jobs.create("movie", {"input": "inputs/clip.mp4", "mode": "dub"})
    jobs.transition(job["id"], "preparing")
    jobs.transition(job["id"], "running")
    jobs.transition(job["id"], "completed", progress=1.0)
    folder = config.JOBS / job["id"]
    folder.mkdir(parents=True, exist_ok=True)
    segments = [{"id": i, "start": i * 2.0, "end": i * 2.0 + 1.5, "zh": zh, "km": km,
                 "speaker": f"S{i % 2 + 1}"} for i, (zh, km) in enumerate(LINES)]
    (folder / "segments.json").write_text(json.dumps(segments, ensure_ascii=False), encoding="utf-8")
    (folder / "speakers.json").write_text(json.dumps(
        {s: {"name": s, "voice": "neutral"} for s in ("S1", "S2")}), encoding="utf-8")

    def stored(name):
        return json.loads((folder / name).read_text(encoding="utf-8"))

    open_page(qtbot, window, "movie")
    pick_row(qtbot, window, "movie_jobs_table", job["id"])
    table = find(window, QTableWidget, "segments_table")
    wait(qtbot, lambda: table.rowCount() == 3)
    edit_cell(qtbot, table, 0, 5, "អ្នកជានរណា?")
    wait(qtbot, lambda: stored("segments.json")[0].get("km_manual"))

    open_tab(qtbot, window, "movie_tabs", 1)
    speakers = find(window, QTableWidget, "speakers_table")
    wait(qtbot, lambda: speakers.rowCount() == 2)
    edit_cell(qtbot, speakers, 0, 1, "ព្រះអង្គម្ចាស់")
    wait(qtbot, lambda: stored("speakers.json")["S1"]["name"] == "ព្រះអង្គម្ចាស់")
    pick_row(qtbot, window, "speakers_table", "S2")
    choose(qtbot, window, "movie_merge_into", "S1")
    click(qtbot, window, "movie_merge")
    wait(qtbot, lambda: list(stored("speakers.json")) == ["S1"])

    open_tab(qtbot, window, "movie_tabs", 0)
    wait(qtbot, lambda: cells(table, 3) == ["S1"] * 3)
    pick_row(qtbot, window, "segments_table", "2")
    click(qtbot, window, "movie_retry_segments")
    wait(qtbot, lambda: jobs.get(job["id"])["status"] == "queued")
    assert jobs.get(job["id"])["params"]["segment_ids"] == [2]
    jobs.cancel(job["id"])


def test_every_string_has_both_languages_and_screenshots(qtbot, window, tmp_path):
    SHOTS = tmp_path / "screenshots"
    assert all(english and khmer for english, khmer in TEXT.values())
    SHOTS.mkdir(parents=True)
    pages = ("dashboard", "models", "datasets", "translation", "movie", "evaluation", "settings")
    for code in ("en", "km"):
        open_page(qtbot, window, "settings")
        choose(qtbot, window, "settings_language", code)
        click(qtbot, window, "settings_save")
        qtbot.wait(250)
        for key in pages:
            open_page(qtbot, window, key)
            wait(qtbot, lambda: window.api.pending == 0)
            target_widget = window if key == "dashboard" else window._tool_dialogs[key]
            if key in ("movie", "evaluation"):  # show a selected run or report when one exists
                name = "movie_jobs_table" if key == "movie" else "eval_reports"
                table = find(window, QTableWidget, name)
                if table.rowCount():
                    pick_row(qtbot, window, name, cells(table)[0])
                    wait(qtbot, lambda: window.api.pending == 0)
            qtbot.wait(100)
            assert target_widget.grab().save(str(SHOTS / f"{key}_{code}.png"))
    open_page(qtbot, window, "dashboard")
    assert find(window, QPushButton, "btn_continue_workflow").text() == TEXT["continue_workflow"][1]
    assert len(list(SHOTS.glob("*.png"))) == 2 * len(pages)


def test_models_page_shows_classification_columns(qtbot, window):
    open_page(qtbot, window, "models")
    table = pick_row(qtbot, window, "models_table", "mt-catalog-entry")
    headers = [table.horizontalHeaderItem(c).text() for c in range(table.columnCount())]
    for expected in ("Roles", "Format", "Parameters", "Commercial use"):
        assert expected in headers

    def row_values(model_id: str) -> dict[str, str]:
        row_index = cells(table, 0).index(model_id)
        return {headers[c]: table.item(row_index, c).text() for c in range(table.columnCount())}

    mt_row = row_values("mt-catalog-entry")
    assert mt_row["Roles"] == "pretrained, production_candidate"
    assert mt_row["Format"] == "CTranslate2"
    assert mt_row["Parameters"] == "418M"
    assert mt_row["Commercial use"] == "Commercial"

    wait(qtbot, lambda: "asr-research-entry" in cells(table, 0))
    asr_row = row_values("asr-research-entry")
    assert asr_row["Roles"] == "student, teacher"
    assert asr_row["Format"] == "PyTorch"
    assert asr_row["Parameters"] == "1.55B"
    assert asr_row["Commercial use"] == "Research-only"


def test_loss_chart_renders_empty_single_and_multi_point(qtbot):
    from desktop.widgets import LossChartWidget

    chart = LossChartWidget("test_loss_chart")
    qtbot.addWidget(chart)
    chart.resize(480, 220)
    chart.show()

    chart.set_history([])
    assert chart.train_points == [] and chart.eval_points == []
    empty_img = chart.grab().toImage()
    assert not empty_img.isNull()

    chart.set_history([{"type": "train", "step": 1, "loss": 2.5}])
    assert chart.train_points == [(1.0, 2.5)] and chart.eval_points == []
    single_img = chart.grab().toImage()
    assert not single_img.isNull()
    assert single_img != empty_img

    chart.set_history([
        {"type": "eval", "step": 0, "loss": 3.1, "cer": 0.18},
        {"type": "train", "step": 1, "loss": 2.8},
        {"type": "train", "step": 2, "loss": 2.2},
        {"type": "train", "step": 3, "loss": 1.7},
        {"type": "eval", "step": 3, "loss": 1.9, "cer": 0.067},
    ])
    assert len(chart.train_points) == 3 and len(chart.eval_points) == 2
    multi_img = chart.grab().toImage()
    assert not multi_img.isNull()
    assert multi_img != single_img


def test_training_page_displays_asr_cer_and_loss_chart(qtbot, window):
    from desktop.widgets import LossChartWidget

    asr_dir = config.CHECKPOINTS / "asr-desktop-run"
    mt_dir = config.CHECKPOINTS / "mt-desktop-run"
    try:
        asr_dir.mkdir(parents=True, exist_ok=True)
        (asr_dir / "config.json").write_text(json.dumps({"name": "asr-desktop-run", "task": "asr"}), encoding="utf-8")
        (asr_dir / "report.json").write_text(json.dumps({
            "run": "asr-desktop-run", "status": "completed", "task": "asr", "method": "lora",
            "steps": 20, "best_cer": 0.067, "final_loss": 1.12,
        }), encoding="utf-8")
        jsonl(asr_dir / "metrics.jsonl", [
            {"type": "eval", "step": 0, "loss": 2.4, "cer": 0.145},
            {"type": "train", "step": 10, "epoch": 0, "loss": 1.8},
            {"type": "train", "step": 20, "epoch": 1, "loss": 1.2},
            {"type": "eval", "step": 20, "loss": 1.12, "cer": 0.067},
        ])

        mt_dir.mkdir(parents=True, exist_ok=True)
        (mt_dir / "config.json").write_text(json.dumps({"name": "mt-desktop-run", "task": "translation"}), encoding="utf-8")
        (mt_dir / "report.json").write_text(json.dumps({
            "run": "mt-desktop-run", "status": "completed", "task": "translation", "method": "lora",
            "steps": 15, "best_chrf": 38.8, "final_loss": 0.95,
        }), encoding="utf-8")
        jsonl(mt_dir / "metrics.jsonl", [
            {"type": "eval", "step": 15, "loss": 0.95, "chrf": 38.8},
        ])

        open_page(qtbot, window, "training")
        open_tab(qtbot, window, "training_tabs", 1)
        runs = pick_row(qtbot, window, "runs_table", "asr-desktop-run")
        wait(qtbot, lambda: "mt-desktop-run" in cells(runs, 0))

        asr_idx = cells(runs, 0).index("asr-desktop-run")
        mt_idx = cells(runs, 0).index("mt-desktop-run")
        assert runs.item(asr_idx, 4).text() == "CER 6.7%"
        assert runs.item(mt_idx, 4).text() == "chrF 38.8"

        history = find(window, QTableWidget, "history_table")
        wait(qtbot, lambda: history.rowCount() == 4)
        assert "CER 6.7%" in cells(history, 4)
        assert "CER 14.5%" in cells(history, 4)

        chart = find(window, LossChartWidget, "loss_chart")
        assert len(chart.train_points) == 2 and len(chart.eval_points) == 2
        assert not chart.grab().isNull()
    finally:
        shutil.rmtree(asr_dir, ignore_errors=True)
        shutil.rmtree(mt_dir, ignore_errors=True)


def test_datasets_page_includes_sample_sources(qtbot, window):
    open_page(qtbot, window, "datasets")
    open_tab(qtbot, window, "dataset_tabs", 1)
    combo = find(window, QComboBox, "dataset_source_source_id")
    wait(qtbot, lambda: combo.findData("fleurs") >= 0)
    options = [combo.itemData(i) for i in range(combo.count())]
    assert "fleurs" in options
    assert "ntrex128-zh-km" in options
    assert "flores-plus" not in options
    assert "aishell1" not in options


def test_single_page_dashboard_layout_no_sidebar_and_six_actions(qtbot, window, monkeypatch):
    from PySide6.QtWidgets import QProgressBar, QTreeWidget
    from desktop import docker_ctrl

    qss = window.styleSheet()
    assert "#121417" in qss
    assert "#6947d6" in qss
    assert find(window, QLabel, "brand").text() == "Shadow AI Studio"
    assert find(window, QLabel, "headerStatus") is not None
    assert find(window, QLabel, "dockerBadge") is not None
    assert find(window, QLabel, "modeBadge") is not None
    assert find(window, QLabel, "offlineBadge") is not None

    # NO permanent sidebar
    assert window.findChild(QListWidget, "sidebar") is None

    # 10 workflow groups in unified expandable tree
    tree = find(window, QTreeWidget, "workflow_tree")
    assert tree.topLevelItemCount() == 10

    # Exactly the 6 main actions
    for btn_name in (
        "btn_continue_workflow",
        "btn_test_movie",
        "btn_start_training",
        "btn_review_results",
        "btn_tools_menu",
        "btn_settings",
    ):
        assert find(window, QPushButton, btn_name) is not None

    # Overall readiness bar & 5 colored status pills
    assert find(window, QProgressBar, "overallProgress") is not None
    for pill_name in ("pill_environment", "pill_models", "pill_testing", "pill_training", "pill_export"):
        assert find(window, QLabel, pill_name) is not None

    # Header Settings & Start Training buttons open clean ToolDialogs
    click(qtbot, window, "header_settings")
    assert "settings" in window._tool_dialogs
    window._tool_dialogs["settings"].close()

    click(qtbot, window, "btn_start_training")
    assert "training" in window._tool_dialogs
    window._tool_dialogs["training"].close()

    # Normal 5s refresh makes ZERO calls to docker_ctrl.docker_status
    calls: list[dict] = []
    monkeypatch.setattr(docker_ctrl, "docker_status", lambda *a, **kw: calls.append({"a": a, "kw": kw}) or {})
    window.dashboard.refresh()
    qtbot.wait(150)
    assert calls == []


def test_metric_card_renders_values_and_unavailable(qtbot):
    from desktop.widgets import MetricCard

    card = MetricCard("cpu", "#5b9bff", show_sparkline=True, name="test_cpu_card")
    qtbot.addWidget(card)
    card.show()
    assert card.value_label.text() == "Unavailable"

    card.set_metric("42%", "8 cores", sample=42.0)
    card.set_metric("55%", "8 cores", sample=55.0)
    assert card.value_label.text() == "55%"
    assert card.detail_label.text() == "8 cores"
    assert card.sparkline is not None and len(card.sparkline.samples) == 2
    assert not card.grab().isNull()

    card.set_metric(None, "No NVIDIA GPU detected")
    assert card.value_label.text() == "Unavailable"
    assert card.sparkline.samples == []


def test_models_page_filter_and_details_dialog(qtbot, window):
    from PySide6.QtWidgets import QDialog

    open_page(qtbot, window, "models")
    table = find(window, QTableWidget, "models_table")
    wait(qtbot, lambda: "mt-catalog-entry" in cells(table, 0) and "asr-research-entry" in cells(table, 0))

    type_into(qtbot, window, "models_search", "asr-research")
    wait(qtbot, lambda: cells(table, 0) == ["asr-research-entry"])

    type_into(qtbot, window, "models_search", "")
    wait(qtbot, lambda: "mt-catalog-entry" in cells(table, 0))

    choose(qtbot, window, "models_component_filter", "asr")
    wait(qtbot, lambda: cells(table, 0) == ["asr-research-entry"])
    choose(qtbot, window, "models_component_filter", "")
    wait(qtbot, lambda: "mt-catalog-entry" in cells(table, 0))

    pick_row(qtbot, window, "models_table", "mt-catalog-entry")
    click(qtbot, window, "models_details")
    wait(qtbot, lambda: window.findChild(QDialog, "model_details_dialog"))
    dialog = window.findChild(QDialog, "model_details_dialog")
    from desktop.widgets import ResultView
    tree = dialog.findChild(ResultView, "model_details_tree")
    assert "MIT" in tree.text_dump()
    assert "CTranslate2" in tree.text_dump()
    dialog.close()


def test_job_monitor_dialog_displays_metrics_and_redacted_logs(qtbot, window):
    from PySide6.QtWidgets import QDialog, QProgressBar
    from desktop.widgets import LogViewer, LossChartWidget

    open_page(qtbot, window, "training")
    click(qtbot, window, "training_monitor")
    wait(qtbot, lambda: window.findChild(QDialog, "job_monitor_dialog"))
    dialog = window.findChild(QDialog, "job_monitor_dialog")
    assert not dialog.isModal()

    dialog.set_job({"id": "job-mon-1", "status": "running", "stage": "train", "message": "epoch 1", "progress": 0.65})
    dialog.set_history([
        {"type": "train", "step": 1, "loss": 2.4},
        {"type": "train", "step": 2, "loss": 1.8},
        {"type": "eval", "step": 2, "loss": 1.9},
    ])
    dialog.set_logs([
        {"ts": 1700000000, "level": "info", "message": "Authorization: Bearer supersecrettoken12345"},
        {"ts": 1700000005, "level": "warning", "message": "Learning rate warmup active"},
        {"ts": 1700000010, "level": "error", "message": "CUDA OOM recovered"},
    ])

    assert "job-mon-1" in dialog.findChild(QLabel, "monitor_status").text()
    assert dialog.findChild(QProgressBar, "monitor_progress").value() == 65
    chart = dialog.findChild(LossChartWidget, "monitor_loss_chart")
    assert len(chart.train_points) == 2 and len(chart.eval_points) == 1

    viewer = dialog.findChild(LogViewer, "monitor_log_viewer")
    log_text = viewer.toPlainText()
    assert "supersecrettoken12345" not in log_text
    assert "[REDACTED]" in log_text
    assert "Learning rate warmup active" in log_text

    warn_box = dialog.findChild(QCheckBox, "monitor_warn_only")
    warn_box.setChecked(True)
    filtered = viewer.toPlainText()
    assert "Learning rate warmup active" in filtered
    assert "CUDA OOM recovered" in filtered
    assert "[REDACTED]" not in filtered
    dialog.close()


def test_offline_badge_and_dashboard_storage_payloads(qtbot, window):
    badge = find(window, QLabel, "offlineBadge")

    window.set_offline_status(True)
    assert badge.isVisible()
    assert badge.text() == "Offline"
    assert "#5b9bff" in badge.styleSheet()

    window.set_offline_status(False)
    assert badge.isVisible()
    assert badge.text() == "Local / Online"
    assert "#5b9bff" not in badge.styleSheet()

    dashboard = window.page("dashboard")

    # Old /health + /usage payloads (without "offline" or "storage") remain 100% compatible
    dashboard.apply_health({"ok": True, "worker_alive": True})
    assert badge.text() == "Local / Online"
    dashboard.apply_usage({
        "cpu_percent": 25.0,
        "ram_used_gb": 8.0,
        "ram_percent": 50.0,
        "disk_free_gb": 120.5,
        "disk_used_percent": 42.0,
    })
    assert dashboard.disk_card.value_label.text() == "120.5 GB"
    assert dashboard.disk_card.detail_label.text() == "42% used"

    # New /health + /usage payloads (with "offline": True and "storage" breakdown)
    dashboard.apply_health({"ok": True, "worker_alive": False, "offline": True})
    assert badge.text() == "Offline"
    dashboard.apply_usage({
        "cpu_percent": 30.0,
        "ram_used_gb": 9.0,
        "ram_percent": 55.0,
        "disk_free_gb": 115.2,
        "disk_used_percent": 44.0,
        "storage": {
            "models": int(5.2 * (1024 ** 3)),
            "datasets": 250 * (1024 ** 2),
            "checkpoints": 0,
            "outputs": int(1.8 * (1024 ** 3)),
            "cache": 64 * (1024 ** 2),
        },
    })
    assert dashboard.disk_card.value_label.text() == "115.2 GB"
    assert dashboard.disk_card.detail_label.text() == "Models 5.2 GB · Outputs 1.8 GB"

    # Empty/zero storage dict falls back cleanly to "% used"
    dashboard.apply_usage({
        "disk_free_gb": 115.2,
        "disk_used_percent": 44.0,
        "storage": {"models": 0, "datasets": 0, "checkpoints": 0, "outputs": 0, "cache": 0},
    })
    assert dashboard.disk_card.detail_label.text() == "44% used"


def test_live_refresh_default_5s_and_interval_updates_single_timer(qtbot, server, tmp_path):
    from PySide6.QtCore import QTimer

    settings = QSettings(str(tmp_path / "refresh.ini"), QSettings.IniFormat)
    win = MainWindow(Api(server, TOKEN), settings)
    qtbot.addWidget(win)
    win.show()
    try:
        # Default refresh interval is 5000 ms (5s)
        assert win.timer.interval() == 5000
        assert win.timer.isActive()
        combo = find(win, QComboBox, "refresh_interval")
        assert combo.currentData() == 5000
        toggle = find(win, QCheckBox, "auto_refresh_toggle")
        assert toggle.isChecked()
        assert find(win, QPushButton, "refresh_now_btn") is not None
        assert find(win, QLabel, "last_updated_label") is not None

        timer_id = id(win.timer)
        direct_timers_before = [c for c in win.children() if isinstance(c, QTimer)]

        # Changing interval updates the same QTimer without creating duplicates
        choose(qtbot, win, "refresh_interval", 10000)
        assert win.timer.interval() == 10000
        assert win.timer.isActive()
        assert id(win.timer) == timer_id
        assert len([c for c in win.children() if isinstance(c, QTimer)]) == len(direct_timers_before)

        # Manual (0) stops the timer
        choose(qtbot, win, "refresh_interval", 0)
        assert not win.timer.isActive()

        # Switching back to 3s restarts the same timer
        choose(qtbot, win, "refresh_interval", 3000)
        assert win.timer.interval() == 3000
        assert win.timer.isActive()

        # Unchecking Auto Refresh stops the timer; re-checking restarts it
        toggle.setChecked(False)
        assert not win.timer.isActive()
        toggle.setChecked(True)
        assert win.timer.isActive()
        assert win.timer.interval() == 3000
    finally:
        win.close()


def test_datatable_preserves_selection_and_scroll_across_refreshes(qtbot):
    from desktop.widgets import DataTable

    dt = DataTable([("id", "id"), ("name", "name")], key="id", name="scroll_test")
    qtbot.addWidget(dt)
    dt.resize(400, 180)
    dt.show()

    initial_rows = [{"id": f"row-{i}", "name": f"Item {i}"} for i in range(60)]
    dt.set_rows(initial_rows)
    qtbot.wait(30)

    # Select a middle row and scroll down
    dt.table.selectRow(35)
    vbar = dt.table.verticalScrollBar()
    assert vbar.maximum() > 0
    target_scroll = min(20, vbar.maximum())
    vbar.setValue(target_scroll)
    assert dt.current()["id"] == "row-35"
    assert vbar.value() == target_scroll

    # Trigger a refresh with updated data (same IDs, modified names)
    updated_rows = [{"id": f"row-{i}", "name": f"Item {i} updated"} for i in range(60)]
    dt.set_rows(updated_rows)
    assert dt.current() is not None
    assert dt.current()["id"] == "row-35"
    assert vbar.value() == target_scroll


def test_workflow_tree_preserves_expand_selection_and_scroll(qtbot, window):
    from PySide6.QtWidgets import QTreeWidget

    tree = find(window, QTreeWidget, "workflow_tree")
    tree.setFixedHeight(160)
    assert tree.topLevelItemCount() == 10

    # Expand group 3 (core_models, which has 5 children) and select a child
    models_group = tree.topLevelItem(2)
    assert models_group.childCount() >= 3
    models_group.setExpanded(True)
    target_child = models_group.child(2)
    target_id = target_child.data(0, Qt.UserRole)
    tree.setCurrentItem(target_child)

    vbar = tree.verticalScrollBar()
    qtbot.wait(30)
    if vbar.maximum() > 0:
        vbar.setValue(min(3, vbar.maximum()))
    saved_scroll = vbar.value()

    # Re-apply workflow state (simulating 5-second refresh)
    window.dashboard.apply_workflow_state(window.dashboard._workflow_state)

    refreshed_group = tree.topLevelItem(2)
    assert refreshed_group.isExpanded()
    assert tree.currentItem() is not None
    assert tree.currentItem().data(0, Qt.UserRole) == target_id
    assert vbar.value() == saved_scroll


def test_gpu_reconciliation_displays_physical_gpu_and_worker_mode(qtbot, window):
    window.dashboard._docker_info = {
        "running": True,
        "containers": [{"name": "shadow-worker", "state": "running"}],
        "gpu": {"name": "NVIDIA GeForce GTX 1660 SUPER", "memory_mb": 6144},
    }
    window.dashboard.apply_usage({"cpu_percent": 18.0, "ram_percent": 40.0, "ram_used_gb": 6.4})
    assert window.dashboard.gpu_card.value_label.text() == "GTX 1660 SUPER (6 GB)"
    assert "Worker: CPU" in window.dashboard.gpu_card.detail_label.text()
    assert "No NVIDIA GPU detected" not in window.dashboard.gpu_card.detail_label.text()


def test_result_review_dialog_renders_movie_outputs(qtbot, window, tmp_path):
    from desktop.dashboard_single import ResultReviewDialog
    from desktop.widgets import ResultView

    run_dir = tmp_path / "sample_movie_run"
    run_dir.mkdir()
    (run_dir / "movie_khmer.mp4").write_bytes(b"fake-mp4")
    (run_dir / "movie_khmer_audio.wav").write_bytes(b"fake-wav")
    (run_dir / "movie_khmer.srt").write_text("1\n00:00:00,000 --> 00:00:02,000\nសួស្តី\n", encoding="utf-8")
    (run_dir / "processing_report.json").write_text(json.dumps({
        "mode": "full",
        "profile": "performance",
        "models": {"translate": "mt-nllb-600m"},
        "stages": {
            "transcribe": {"seconds": 12.5, "rss_mb": 340.0, "segments": 2},
            "translate": {"seconds": 4.2, "rss_mb": 410.0, "translated": 2},
        },
    }), encoding="utf-8")
    (run_dir / "quality_report.json").write_text(json.dumps({
        "segments": 2,
        "flagged_translation": {"1": ["not_khmer"]},
        "problems": ["timing overrun on line 2"],
        "audio": {"peak_dbfs": -1.2, "rms_dbfs": -19.8},
    }), encoding="utf-8")
    (run_dir / "translation.json").write_text(json.dumps([
        {"id": 1, "start": 0.0, "end": 2.5, "speaker": "S1", "zh": "你好", "km": "សួស្តី", "translation_flags": []},
        {"id": 2, "start": 3.0, "end": 5.5, "speaker": "S2", "zh": "谢谢", "km": "អរគុណ", "translation_flags": ["short"]},
    ], ensure_ascii=False), encoding="utf-8")

    dlg = ResultReviewDialog(window, outputs_root=tmp_path)
    qtbot.addWidget(dlg)
    dlg.show()
    try:
        assert dlg.btn_play_movie.isEnabled()
        assert dlg.btn_play_audio.isEnabled()
        assert dlg.btn_open_subtitles.isEnabled()
        assert dlg.btn_open_folder.isEnabled()

        trans_table = dlg.findChild(QTableWidget, "review_translation_table")
        assert trans_table.rowCount() == 2
        search = dlg.findChild(QLineEdit, "review_translation_search")
        search.setText("谢谢")
        assert trans_table.rowCount() == 1
        assert trans_table.item(0, 4).text() == "អរគុណ"

        stages_table = dlg.findChild(QTableWidget, "review_stages_table")
        assert stages_table.rowCount() == 2
        quality_view = dlg.findChild(ResultView, "review_quality_view")
        assert "timing overrun" in quality_view.text_dump()
    finally:
        dlg.close()


@pytest.mark.parametrize("suffix", ["", " (2)"])
def test_result_review_uses_movie_attempt_companions(qtbot, tmp_path, monkeypatch, suffix):
    from desktop.dashboard_single import QDesktopServices, ResultReviewDialog

    run_dir = tmp_path / "movie_run"
    run_dir.mkdir()
    movie = run_dir / f"movie_khmer{suffix}.mp4"
    movie.write_bytes(b"movie")
    (run_dir / f"translation{suffix}.json").write_text('[{"zh":"matched translation"}]')
    (run_dir / f"processing_report{suffix}.json").write_text('{"mode":"matched processing"}')
    (run_dir / f"quality_report{suffix}.json").write_text('{"segments":42}')
    (run_dir / "translation (10).json").write_text('[{"zh":"other translation"}]')
    (run_dir / "processing_report (10).json").write_text('{"mode":"other processing"}')
    (run_dir / "quality_report (10).json").write_text('{"segments":100}')

    dlg = ResultReviewDialog(outputs_root=tmp_path)
    qtbot.addWidget(dlg)
    opened = []
    monkeypatch.setattr(QDesktopServices, "openUrl", lambda url: opened.append(Path(url.toLocalFile())))
    assert dlg.trans_table.item(0, 3).text() == "matched translation"
    assert "matched processing" in dlg.stages_summary.text()
    assert "Segments: 42" in dlg.quality_summary.text()
    dlg.btn_play_movie.click()
    assert opened == [movie]

    (run_dir / f"quality_report{suffix}.json").unlink()
    dlg._load_run(run_dir)
    assert "Segments:" not in dlg.quality_summary.text()


def test_tools_menu_and_open_tool_dialog(qtbot, window):
    from desktop.pages import ModelsPage

    tools_btn = find(window, QPushButton, "btn_tools_menu")
    menu = tools_btn.menu()
    assert menu is not None
    assert len(menu.actions()) == 13
    assert any(action.text() == "Gemini" for action in menu.actions())

    dlg = window.open_tool("models")
    assert dlg is not None
    assert isinstance(dlg.page, ModelsPage)
    assert dlg.isVisible()
    dlg.close()


@pytest.mark.parametrize("lang", ["en", "km"])
def test_readiness_strip_renders_independent_movie_statuses(qtbot, tmp_path, lang, request):
    from desktop.dashboard_single import SinglePageDashboard, _normalize_workflow_state
    from desktop.i18n import language
    from desktop.workflow import build_workflow_snapshot

    previous_language = language()
    request.addfinalizer(lambda: set_language(previous_language))
    set_language(lang)
    for seconds in (30, 120, 300, 900):
        folder = tmp_path / "data" / "outputs" / f"movie-{seconds}s"
        folder.mkdir(parents=True)
        (folder / "movie_khmer.mp4").write_bytes(b"fixture")
        (folder / "processing_report.json").write_text(json.dumps({"media_seconds": seconds}))
        quality = {"delayed_lines": {"1": 0.5, "2": 0.6}, "timing_overruns": [3]} if seconds == 120 else {"ok": True}
        (folder / "quality_report.json").write_text(json.dumps(quality))

    raw = build_workflow_snapshot(project_root=tmp_path)
    state = _normalize_workflow_state(raw)
    assert state["movie_summary"] == raw["movie_summary"]
    assert state["readiness_dimensions"] == raw["readiness_dimensions"]
    dashboard = SinglePageDashboard(app=None)
    qtbot.addWidget(dashboard)
    dashboard.resize(1280, 860)
    dashboard.show()
    dashboard.apply_workflow_state(state)
    for dimension in raw["readiness_dimensions"]:
        assert dashboard.findChild(QLabel, f"readiness_{dimension['id']}").isVisible()
    processing = dashboard.findChild(QLabel, "readiness_processing")
    quality = dashboard.findChild(QLabel, "readiness_automated_quality")
    warnings = dashboard.findChild(QLabel, "movie_warning_counts")
    assert warnings.isVisible()
    if lang == "en":
        assert processing.text() == "Movie Processing: 4/4 completed"
        assert quality.text() == "Movie Quality: 1 requires review"
        assert warnings.text() == (
            "2 delayed · 0 early · 1 overruns · 0 accelerated · 0 translation flags · 0 transcription flags"
        )
    else:
        assert processing.text().startswith("ដំណើរការភាពយន្ត: 4/4 ")
        assert quality.text().startswith("គុណភាពភាពយន្ត: 1 ")
        assert "2 ឃ្លាយឺត" in warnings.text()
    assert "#e5a33d" in quality.styleSheet()


@pytest.fixture
def ui_window(qtbot, tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from desktop import dashboard_single
    from desktop.client import ApiError
    from shadow import hardware

    monkeypatch.setenv("SHADOW_API_TOKEN", TOKEN)
    monkeypatch.setattr(config, "CATALOG", _TMP / "models.yaml")
    monkeypatch.setattr(hardware, "_mps_available", lambda: False)
    monkeypatch.setattr(dashboard_single, "_import_docker_ctrl", lambda: None)
    with TestClient(api_app) as client:
        class InProcessApi(Api):
            def request(self, method, path, query=None, body=None, timeout=60):
                response = client.request(method, path, json=body, headers={"x-shadow-token": self.token},
                                          params={k: v for k, v in (query or {}).items() if v not in (None, "")})
                if response.is_error:
                    raise ApiError(f"{response.status_code}: {response.text}")
                return response.json()

        configure(QApplication.instance())
        settings = QSettings(str(tmp_path / "settings.ini"), QSettings.IniFormat)
        main = MainWindow(InProcessApi("http://testserver", TOKEN), settings, refresh_ms=0)
        qtbot.addWidget(main)
        main.resize(1280, 860)
        main.show()
        try:
            yield main
        finally:
            main.close()
            wait(qtbot, lambda: main.api.pending == 0)
            set_language("en")


@pytest.fixture
def completed_movie(qtbot, ui_window, monkeypatch):
    from desktop import review

    monkeypatch.setattr(review, "local_data_root", lambda: config.DATA)
    job = jobs.create("movie", {"input": "inputs/review-test.mp4", "mode": "subtitle"})
    job_id = job["id"]
    folder = config.JOBS / job_id
    folder.mkdir(parents=True, exist_ok=True)
    segments = [{"id": 0, "start": 0.0, "end": 1.5, "zh": LINES[0][0], "km": LINES[0][1], "speaker": "S1"},
                {"id": 1, "start": 2.0, "end": 3.5, "zh": LINES[1][0], "km": None, "speaker": "S2"}]
    (folder / "segments.json").write_text(json.dumps(segments), encoding="utf-8")
    report = folder / "quality_report.json"
    report.write_text('{"segments": 2}', encoding="utf-8")
    jobs.transition(job_id, "preparing")
    jobs.transition(job_id, "running")
    return jobs.transition(job_id, "completed", result=json.dumps(
        {"outputs": [report.relative_to(config.DATA).as_posix()]}))


@pytest.fixture
def movie_review(qtbot, ui_window, completed_movie):
    pytest.importorskip("PySide6.QtMultimedia")  # the player needs it; the Docker image has no video module
    from shiboken6 import isValid

    from desktop.review import Review

    dialog = Review(ui_window, completed_movie)
    dialog.show()
    try:
        wait(qtbot, lambda: dialog.lines.count() == 2)
        yield dialog
    finally:
        if isValid(dialog):
            dialog.close()


def test_movie_tool_opens_review_for_subtitle_only_result(qtbot, ui_window, completed_movie):
    pytest.importorskip("PySide6.QtMultimedia")  # the player needs it; the Docker image has no video module
    from desktop.review import Review

    open_page(qtbot, ui_window, "movie")
    pick_row(qtbot, ui_window, "movie_jobs_table", completed_movie["id"])
    click(qtbot, ui_window, "movie_review_results")
    wait(qtbot, lambda: ui_window.findChild(Review) is not None)
    ui_window.findChild(Review).close()


def test_review_search_clears_hidden_line_before_saving(qtbot, movie_review):
    dialog = movie_review
    assert dialog.lines.currentRow() == 0
    dialog.search.setText("S2")
    assert dialog.lines.item(0).isHidden()
    assert dialog.lines.currentRow() == -1
    assert dialog.km.text() == ""
    assert dialog.speaker.text() == ""


def test_review_can_save_speaker_before_translation_exists(qtbot, movie_review):
    dialog = movie_review
    dialog.lines.setCurrentRow(1)
    dialog.speaker.setText("S3")
    qtbot.mouseClick(dialog.save, Qt.LeftButton)
    wait(qtbot, lambda: dialog.rows[1]["speaker"] == "S3")
    assert not dialog.km.text()
    assert dialog.stale


def test_review_regenerates_line_with_missing_translation(qtbot, movie_review):
    dialog = movie_review
    job_id = dialog.job["id"]
    dialog.lines.setCurrentRow(1)
    qtbot.mouseClick(dialog.render, Qt.LeftButton)
    assert "Save the line first" not in dialog.note.text()
    dialog.sync(2000)
    assert LINES[1][0] in dialog.caption.text()
    wait(qtbot, lambda: jobs.get(job_id)["status"] == "queued")
    assert jobs.get(job_id)["params"]["from_stage"] == "translate"
    assert jobs.get(job_id)["params"]["segment_ids"] == [1]
    jobs.cancel(job_id)


def test_review_voice_choices_use_installed_models(qtbot, ui_window, completed_movie, tmp_path):
    pytest.importorskip("PySide6.QtMultimedia")  # the player needs it; the Docker image has no video module
    from desktop.review import Review

    weights = tmp_path / "voice"
    weights.mkdir()
    (weights / "weights.txt").write_text("test registry entry", encoding="utf-8")
    voice_id = "tts-desktop-trained"
    registry.register_local(voice_id, weights, {"component": "voice", "adapter": "vits", "license": "test-only"})
    try:
        job = {**completed_movie, "params": {**completed_movie["params"], "mode": "full"}}
        dialog = Review(ui_window, job)
        dialog.show()
        wait(qtbot, lambda: ui_window.api.pending == 0 and dialog.lines.count() == 2)
        assert dialog.voice.findData("tts-khm-male-vits") == -1
        assert dialog.voice.findData(voice_id) > 0
        dialog.voice.setCurrentIndex(dialog.voice.findData(voice_id))
        qtbot.mouseClick(dialog.render, Qt.LeftButton)
        wait(qtbot, lambda: jobs.get(job["id"])["status"] == "queued")
        assert jobs.get(job["id"])["params"]["speaker_models"] == {"S1": voice_id}
        jobs.cancel(job["id"])
    finally:
        registry.delete(voice_id)


@pytest.mark.parametrize("missing_report", [False, True])
def test_review_export_replaces_confirmed_zip(movie_review, monkeypatch, tmp_path, missing_report):
    from zipfile import ZipFile

    from PySide6.QtWidgets import QFileDialog

    target = tmp_path / "review.zip"
    target.write_bytes(b"previous export")
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args: (str(target), "ZIP (*.zip)"))
    if missing_report:
        movie_review.outputs.append(tmp_path / "missing.json")
    movie_review.export()
    if missing_report:
        assert "missing.json" in movie_review.note.text()
        assert target.read_bytes() == b"previous export"
        return
    with ZipFile(target) as archive:
        assert archive.namelist() == ["quality_report.json"]
        assert json.loads(archive.read("quality_report.json")) == {"segments": 2}


def test_models_reset_filter_when_selected_component_disappears(qtbot, ui_window, monkeypatch):
    page = open_page(qtbot, ui_window, "models")
    wait(qtbot, lambda: ui_window.api.pending == 0)
    get = ui_window.api.get
    models = [{"id": "custom-voice", "component": "voice", "installed": True, "approval": "unapproved"},
              {"id": "text-model", "component": "translate", "installed": False, "approval": "unapproved"}]

    def respond(path, ok=None, fail=None, owner=None, **query):
        if path == "/models":
            ok(models.copy())
        else:
            get(path, ok, fail, owner, **query)

    monkeypatch.setattr(ui_window.api, "get", respond)
    page.refresh()
    choose(qtbot, ui_window, "models_component_filter", "voice")
    assert cells(page.table.table) == ["custom-voice"]
    models.pop(0)
    page.refresh()
    assert page.component_filter.currentData() == ""
    assert cells(page.table.table) == ["text-model"]


def test_dataset_ignores_previous_dataset_response(qtbot, ui_window, monkeypatch):
    page = open_page(qtbot, ui_window, "datasets")
    ui_window.set_auto_refresh(False)
    wait(qtbot, lambda: ui_window.api.pending == 0)
    replies = {}

    def defer(path, ok=None, fail=None, owner=None, **query):
        if path.endswith("/records"):
            replies[path] = ok

    monkeypatch.setattr(ui_window.api, "get", defer)
    page.table.set_rows([{"name": "first"}, {"name": "second"}], force=True)
    page.table.table.selectRow(0)
    page.table.table.selectRow(1)
    replies["/datasets/second/records"]({"items": [{"id": 2, "status": "new"}], "total": 8})
    replies["/datasets/first/records"]({"items": [{"id": 1, "status": "new"}], "total": 1})
    assert cells(page.records.table) == ["2"]
    assert page.page_label.text() == "1–1 / 8"


def test_training_task_can_be_set_in_basic_config(qtbot, ui_window):
    page = open_page(qtbot, ui_window, "training")
    wait(qtbot, lambda: page.form is not None)
    task = find(ui_window, QComboBox, "train_task")
    assert not ui_window.advanced
    assert task.isVisible()
    choose(qtbot, ui_window, "train_task", "asr")
    assert task.currentData() == "asr"


def test_language_switch_preserves_movie_glossary(qtbot, ui_window):
    ui_window.set_advanced(True)
    page = open_page(qtbot, ui_window, "movie")
    glossary = "师父=លោកគ្រូ"
    paste(qtbot, page.form.inputs["glossary"], glossary)
    assert page.form.inputs["glossary"].toPlainText() == glossary
    ui_window.toggle_language()
    wait(qtbot, lambda: ui_window.page("movie") is not page)
    assert ui_window.page("movie").form.inputs["glossary"].toPlainText() == glossary


def test_button_labels_keep_their_ampersand(qtbot):
    from desktop.widgets import button

    widget = button("toggle_drawer")
    qtbot.addWidget(widget)
    assert widget.text() == "Logs && Results"  # shown as "Logs & Results", not as a shortcut mark


def test_gemini_account_actions(qtbot, ui_window, monkeypatch):
    from PySide6.QtWidgets import QDialog, QSpinBox

    from desktop.client import ApiError

    base = "/gemini/accounts"
    path = f"{base}/account-1"
    account = {}
    original_request = ui_window.api.request
    added = "fake-first-key-12345678"
    replacement = "fake-next-key-87654321"

    def request(method, url, query=None, body=None, timeout=60):
        if not url.startswith(base):
            return original_request(method, url, query, body, timeout)
        if (method, url) == ("GET", base):
            return [account.copy()] if account else []
        if (method, url) == ("POST", base):
            assert body == {"name": "Studio", "priority": 1, "concurrency": 2, "key": added}
            account.update(id="account-1", name="Studio", priority=1, concurrency=2, enabled=True,
                           state="cooling", cooldown_seconds=20, key_hint="…5678", requests=0,
                           failures=0, tokens=0)
        elif (method, url) == ("PATCH", path):
            if body == {"key": replacement}:
                account.update(key_hint="…4321", state="available", cooldown_seconds=0)
            elif body == {"key": "invalid"}:
                raise ApiError("422: invalid key")
            elif "enabled" in body:
                assert set(body) == {"enabled"}
                account.update(enabled=body["enabled"], state="bad_key" if body["enabled"] else "disabled")
            else:
                assert body == {"name": "Film", "priority": 3, "concurrency": 4}
                account.update(body)
        elif (method, url) == ("POST", f"{path}/test"):
            assert body is None
            if account["state"] == "bad_key":
                raise ApiError("403: Gemini rejected the connection")
            return {"ok": True, "models": ["gemini-2.5-flash", "gemini-2.5-flash-lite"],
                    "selected": "gemini-2.5-flash"}
        else:
            assert (method, url, body) == ("DELETE", path, None)
            account.clear()
            return {}
        return account.copy()

    monkeypatch.setattr(ui_window.api, "request", request)
    page = open_page(qtbot, ui_window, "gemini")
    assert not find(ui_window, QPushButton, "gemini_edit").isEnabled()
    next_key = added
    key_inputs = []

    def edit_dialog(dialog):
        key = dialog.findChild(QLineEdit, "gemini_key_input")
        name = dialog.findChild(QLineEdit, "gemini_name_input")
        if key is not None:
            assert key.echoMode() == QLineEdit.Password
            assert key.text() == ""
            key.setText(next_key)
            key_inputs.append(key)
        if name is not None:
            assert name.text() == ("Studio" if key is None else "")
            name.setText("Film" if key is None else "Studio")
        if key is None:
            dialog.findChild(QSpinBox, "gemini_priority_input").setValue(3)
            dialog.findChild(QSpinBox, "gemini_concurrency_input").setValue(4)
        return QDialog.Accepted

    monkeypatch.setattr(QDialog, "exec", edit_dialog)
    click(qtbot, ui_window, "gemini_add")
    assert key_inputs[-1].text() == ""
    table = pick_row(qtbot, ui_window, "gemini_accounts", "Studio")
    assert cells(table, 2) == ["Waiting to retry"]
    click(qtbot, ui_window, "gemini_edit")
    wait(qtbot, lambda: cells(table) == ["Film"])
    assert cells(table, 4) == ["3"]
    assert cells(table, 5) == ["4"]

    click(qtbot, ui_window, "gemini_toggle")
    wait(qtbot, lambda: cells(table, 2) == ["Disabled"])
    click(qtbot, ui_window, "gemini_toggle")
    wait(qtbot, lambda: cells(table, 2) == ["Key rejected"])
    click(qtbot, ui_window, "gemini_test")
    wait(qtbot, lambda: "Gemini rejected the connection" in page.message.text())

    next_key = "invalid"
    click(qtbot, ui_window, "gemini_reconnect")
    assert key_inputs[-1].text() == ""
    wait(qtbot, lambda: "Could not save the account" in page.message.text())
    assert "invalid" not in page.message.text()

    next_key = replacement
    click(qtbot, ui_window, "gemini_reconnect")
    assert key_inputs[-1].text() == ""
    wait(qtbot, lambda: cells(table, 2) == ["Available"])
    assert cells(table, 1) == ["…4321"]
    click(qtbot, ui_window, "gemini_test")
    wait(qtbot, page.models.isVisible)
    assert "gemini-2.5-flash" in page.message.text()
    assert page.models.toPlainText().splitlines() == ["gemini-2.5-flash", "gemini-2.5-flash-lite"]

    monkeypatch.setattr(QMessageBox, "exec", lambda dialog: QMessageBox.No)
    click(qtbot, ui_window, "gemini_remove")
    assert cells(table) == ["Film"]
    monkeypatch.setattr(QMessageBox, "exec", lambda dialog: QMessageBox.Yes)
    click(qtbot, ui_window, "gemini_remove")
    wait(qtbot, lambda: table.rowCount() == 0)


def test_movie_translator_choice_reaches_api(qtbot, ui_window, monkeypatch):
    request = ui_window.api.request
    submitted = []

    def fake_request(method, url, query=None, body=None, timeout=60):
        if (method, url) == ("POST", "/jobs"):
            submitted.append(body)
            return {"id": "fake-movie"}
        return request(method, url, query, body, timeout)

    monkeypatch.setattr(ui_window.api, "request", fake_request)
    open_page(qtbot, ui_window, "movie")
    type_into(qtbot, ui_window, "movie_input", "inputs/clip.mp4")
    choice = find(ui_window, QComboBox, "movie_translator")
    assert choice.currentData() == "auto"
    assert [choice.itemData(i) for i in range(choice.count())] == ["auto", "gemini", "local"]
    click(qtbot, ui_window, "movie_submit")
    wait(qtbot, lambda: len(submitted) == 1)
    choose(qtbot, ui_window, "movie_translator", "gemini")
    click(qtbot, ui_window, "movie_submit")
    wait(qtbot, lambda: len(submitted) == 2)
    assert [job["params"]["translator"] for job in submitted] == ["auto", "gemini"]
    ui_window.toggle_language()
    wait(qtbot, lambda: find(ui_window, QComboBox, "movie_translator") is not choice)
    translated = find(ui_window, QComboBox, "movie_translator")
    assert translated.itemText(translated.findData("local")) == TEXT["local"][1]
    assert translated.currentData() == "gemini"
