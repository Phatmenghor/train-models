"""Desktop UI tests: real clicks and key presses against a real API server in this process.

Jobs are executed by calling the real worker function; nothing is mocked. The only hand-written
server state is the movie run in `test_movie_review`, because producing one needs speech models.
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
    "models:\n  mt-catalog-entry:\n    component: translate\n    adapter: ct2-translation\n"
    "    source: url\n    license: test\n    files: []\n", encoding="utf-8")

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
SHOTS = Path(__file__).resolve().parent.parent / "docs" / "screenshots"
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
    widget = window.centralWidget().findChild(kind, name) or window.findChild(kind, name)
    assert widget is not None, f"no {kind.__name__} named {name}"
    return widget


def wait(qtbot, condition, timeout=20000):
    qtbot.waitUntil(lambda: bool(condition()), timeout=timeout)


def click(qtbot, window, name):
    target = find(window, QPushButton, name)
    wait(qtbot, target.isEnabled)
    qtbot.mouseClick(target, Qt.LeftButton)


def open_page(qtbot, window, key):
    index = [p.key for p in window.pages].index(key)
    item = window.sidebar.item(index)
    window.sidebar.scrollToItem(item)
    qtbot.mouseClick(window.sidebar.viewport(), Qt.LeftButton, pos=window.sidebar.visualItemRect(item).center())
    assert window.stack.currentIndex() == index
    return window.pages[index]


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
    from desktop.widgets import ResultView

    hardware = find(window, ResultView, "hardware")
    wait(qtbot, lambda: "ram_total_gb" in hardware.text_dump())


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


def test_every_string_has_both_languages_and_screenshots(qtbot, window):
    assert all(english and khmer for english, khmer in TEXT.values())
    shutil.rmtree(SHOTS, ignore_errors=True)
    SHOTS.mkdir(parents=True)
    pages = ("dashboard", "models", "datasets", "translation", "movie", "evaluation", "settings")
    for code in ("en", "km"):
        open_page(qtbot, window, "settings")
        choose(qtbot, window, "settings_language", code)
        click(qtbot, window, "settings_save")
        qtbot.wait(200)
        for key in pages:
            open_page(qtbot, window, key)
            wait(qtbot, lambda: window.api.pending == 0)
            if key in ("movie", "evaluation"):  # show a selected run or report when one exists
                name = "movie_jobs_table" if key == "movie" else "eval_reports"
                table = find(window, QTableWidget, name)
                if table.rowCount():
                    pick_row(qtbot, window, name, cells(table)[0])
                    wait(qtbot, lambda: window.api.pending == 0)
                    bar = window.stack.currentWidget().verticalScrollBar()
                    bar.setValue(bar.maximum())
            qtbot.wait(150)
            assert window.grab().save(str(SHOTS / f"{key}_{code}.png"))
    assert window.sidebar.item(0).text() == TEXT["dashboard"][1]
    assert len(list(SHOTS.glob("*.png"))) == 2 * len(pages)
