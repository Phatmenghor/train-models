"""The queue and outputs tabs: importing many films, bulk actions, saved state and the small-screen fit."""
import json
import shutil
import subprocess

import pytest
from PySide6.QtCore import QMimeData, QPointF, QSettings, Qt, QUrl
from PySide6.QtGui import QDropEvent
from PySide6.QtWidgets import QAbstractButton, QToolButton

from desktop import theme
from desktop.app import MainWindow
from desktop.hub.queue_tab import film_name
from desktop.runner import JobRunner
from desktop.service import LocalApi
from shadow import config, db, jobs, queue_state

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")


@pytest.fixture
def window(qtbot, tmp_path, monkeypatch):
    monkeypatch.setenv("SHADOW_NO_CLOSE_PROMPT", "1")
    monkeypatch.setenv("SHADOW_NO_MEASURE", "1")
    with db.session() as connection:
        connection.execute("DELETE FROM jobs")
    (config.DATA / "queue_state.json").unlink(missing_ok=True)
    main = MainWindow(LocalApi(), QSettings(str(tmp_path / "s.ini"), QSettings.IniFormat), refresh_ms=0)
    qtbot.addWidget(main)
    main.show()
    main.hub.timer.stop()
    main.api.pool.waitForDone(10000)
    yield main
    main.hub.timer.stop()
    main.api.pool.waitForDone(10000)


@pytest.fixture(scope="module")
def films(tmp_path_factory):
    root = tmp_path_factory.mktemp("films")
    (root / "season1").mkdir()
    made = []
    for number, place in enumerate((root / "a.mp4", root / "b.mkv", root / "season1" / "c.mp4")):
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i", f"color=s=64x36:d={number + 1}",
                        "-f", "lavfi", "-i", f"anullsrc=d={number + 1}", "-shortest", str(place)], check=True)
        made.append(place)
    (root / "notes.txt").write_text("not a film")
    return root


def rows():
    return [j for j in jobs.list_jobs(limit=100) if j["type"] == "movie"]


def add(qtbot, hub, paths, expected):
    hub.add_paths(paths)
    qtbot.waitUntil(lambda: "Added" in hub.message and not hub.app.api.pending, timeout=20000)
    assert len(rows()) == expected
    hub.apply_jobs(rows())


def test_folders_are_searched_and_duplicates_skipped(qtbot, window, films):
    hub = window.hub
    add(qtbot, hub, [films], 3)
    assert {film_name(j) for j in rows()} == {"a.mp4", "b.mkv", "c.mp4"}
    nested = next(j for j in rows() if film_name(j) == "c.mp4")
    assert nested["params"]["subfolder"] == f"{films.name}/season1"
    info = queue_state.load()["info"][nested["params"]["input"]]
    assert info["duration"] > 2 and info["width"] == 64 and not info["cached"]
    hub.message = ""
    add(qtbot, hub, [films / "a.mp4", films / "b.mkv"], 3)
    assert "2 duplicates skipped" in hub.message
    assert hub.tab_buttons[1].text() == "QUEUE (3)"


def test_a_list_file_and_a_drop_both_add_films(qtbot, window, films, tmp_path):
    hub = window.hub
    listing = tmp_path / "list.txt"
    listing.write_text(f"{films / 'a.mp4'}\n\n{films / 'missing.mp4'}\n")
    hub.import_list(listing)
    qtbot.waitUntil(lambda: "Added 1" in hub.message, timeout=20000)
    data = QMimeData()
    data.setUrls([QUrl.fromLocalFile(str(films / "b.mkv"))])
    hub.message = ""
    hub.dropEvent(QDropEvent(QPointF(5, 5), Qt.CopyAction, data, Qt.LeftButton, Qt.NoModifier))
    qtbot.waitUntil(lambda: "Added 1" in hub.message, timeout=20000)
    assert len(rows()) == 2


def make(name, status):
    job = jobs.create("movie", {"input": f"inputs/{name}", "source_name": name})
    if status != "queued":
        with db.session() as connection:
            connection.execute("UPDATE jobs SET status=? WHERE id=?", (status, job["id"]))
    return job["id"]


def test_filters_search_bulk_actions_and_saved_state(qtbot, window):
    hub = window.hub
    done, failed = make("ep01.mp4", "completed"), make("ep02.mp4", "failed")
    first, second, third = (make(f"ep0{n}.mp4", "queued") for n in (3, 4, 5))
    hub.apply_jobs(rows())
    tab = hub.queue_tab
    assert tab.table.rowCount() == 5 and tab.banner.text().startswith("1 / 5 done")
    tab.filters.button(4).click()
    assert [j["id"] for j in tab.visible_jobs()] == [failed]
    tab.filters.button(0).click()
    tab.search.setText("ep04")
    assert tab.table.rowCount() == 1
    tab.select_all.click()
    assert tab.checked == {second}
    tab.search.setText("")
    tab.checked = {third}
    tab.move(None)
    assert jobs.claim_next() == third
    tab.move(1)
    assert jobs.claim_next() == first
    tab.retry_failed()
    qtbot.waitUntil(lambda: jobs.get(failed)["status"] == "queued", timeout=5000)
    tab.apply(rows())
    tab.clear_done()
    assert done in queue_state.load()["hidden"] and done not in {j["id"] for j in tab.jobs}
    assert jobs.get(done)["status"] == "completed"  # off the list, not thrown away
    tab.checked = {second}
    tab.remove_selected()
    qtbot.waitUntil(lambda: jobs.get(second)["status"] == "cancelled", timeout=5000)
    assert json.loads((config.DATA / "queue_state.json").read_text())["hidden"] == sorted([done, second])


def test_pause_holds_the_queue_until_start(qtbot, window):
    hub = window.hub
    waiting = make("ep09.mp4", "queued")
    hub.apply_jobs(rows())
    hub.pause_queue()
    runner = JobRunner(command=["true"])
    runner.tick()
    assert runner.job_id is None and queue_state.load()["held"]
    hub.start()
    runner.tick()
    assert runner.job_id == waiting
    runner.child.wait()


def test_outputs_lists_finished_films_and_redubs_without_gemini(qtbot, window):
    hub = window.hub
    job = make("ep01.mp4", "completed")
    folder = config.OUTPUTS / f"ep01-{job}"
    folder.mkdir(parents=True)
    (folder / "movie_khmer.mp4").write_bytes(b"0" * 2_000_000)
    (folder / "movie_khmer (2).mp4").write_bytes(b"0" * 2_000_000)
    (folder / "movie_khmer.srt").write_text("1")
    work = config.JOBS / job
    work.mkdir(parents=True)
    (work / "segments.json").write_text(json.dumps([{"speaker": "S1", "km": "x", "audio": {"seconds": 1}}]))
    hub.apply_jobs(rows())
    assert hub.tab_buttons[2].text() == "OUTPUTS (1)"
    assert hub.outputs_tab.films[0]["video"].name == "movie_khmer (2).mp4"
    hub.redub(jobs.get(job))
    qtbot.waitUntil(lambda: jobs.get(job)["status"] == "queued", timeout=5000)
    line = json.loads((work / "segments.json").read_text())[0]
    assert "audio" not in line and line["fit_tried"] and line["km"] == "x"


@pytest.mark.parametrize("language", ["en", "km"])
@pytest.mark.parametrize("mode", ["dark", "light"])
def test_every_tab_fits_1280x720_in_both_themes_and_languages(qtbot, window, language, mode):
    if window.language != language:
        old = window.hub
        window.toggle_language()
        qtbot.waitUntil(lambda: window.hub is not old, timeout=5000)
    window.hub.set_config(theme=mode)
    window.apply_theme(mode)
    qtbot.wait(50)
    hub = window.hub
    hub.timer.stop()
    window.api.pool.waitForDone(10000)
    window.resize(1280, 720)
    make("a-very-long-episode-name-that-goes-on-and-on-01.mp4", "queued")
    hub.apply_jobs(rows())
    for index in (0, 1, 2):
        hub.show_tab(index)
        qtbot.wait(60)
        assert (window.width(), window.height()) == (1280, 720)
        for button in window.findChildren(QAbstractButton):
            if not button.isVisible() or not button.text() or button.objectName().startswith("row_"):
                continue
            wanted = button.sizeHint().width() - (8 if isinstance(button, QToolButton) else 0)
            assert button.width() >= min(wanted, button.minimumSizeHint().width()), (button.objectName(), button.text())
            parent = button.parentWidget()
            assert button.geometry().right() <= parent.width(), (button.objectName(), button.text())
    assert theme.is_light() == (mode == "light")
    if language == "km":
        assert "font-size: 14px" in hub.styleSheet()
        window.toggle_language()
        qtbot.wait(50)
