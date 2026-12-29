"""Folder groups, the mirrored output folder and the one reference file a series keeps."""
import json
import shutil

import pytest
from PySide6.QtWidgets import QAbstractItemView

from shadow import config, deliver, jobs, queue_state, reference, series, voice_memory
from tests.test_queue_ui import add, films, rows, window  # noqa: F401 (fixtures)

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")


def test_two_folders_become_two_groups_in_episode_order(qtbot, window, tmp_path, films):
    a, b = tmp_path / "Folder A", tmp_path / "Folder B"
    for folder, names in ((a, ("ep10", "ep2", "ep1")), (b, ("ep01",))):
        folder.mkdir()
        for number, name in enumerate(names):
            shutil.copyfile(films / "a.mp4", folder / f"{name}.mp4")
            with (folder / f"{name}.mp4").open("ab") as handle:
                handle.write(bytes(number + len(folder.name)))  # different files, not duplicates
    hub = window.hub
    add(qtbot, hub, [a, b], 4)
    tab = hub.queue_tab
    assert [queue_state.group_of(j) and j["params"]["series"] for j in tab.jobs[:1]] == ["Folder A"]
    assert [name.rsplit("/", 1)[-1] for name, _ in tab.groups()] == ["Folder A", "Folder B"]
    assert [j["params"]["source_name"] for j in tab.groups()[0][1]] == ["ep1.mp4", "ep2.mp4", "ep10.mp4"]
    assert len(tab.film_rows()) == 4 and tab.table.rowCount() == 6
    tab.collapse(str(a.resolve()))
    assert len(tab.film_rows()) == 1
    hub.start_group(str(b.resolve()))
    assert queue_state.next_job() == next(j["id"] for j in rows() if j["params"]["series"] == "Folder B")
    views = hub.folder_dialog().findChildren(QAbstractItemView)
    assert any(v.selectionMode() == QAbstractItemView.ExtendedSelection for v in views)


def test_the_output_folder_is_mirrored_with_only_the_video(tmp_path):
    job = "abc123abc123"
    made = config.OUTPUTS / f"ep01-{job}"
    made.mkdir(parents=True, exist_ok=True)
    for name in ("movie_khmer.mp4", "movie_khmer.srt", "khmer_dialogue.wav", "quality_report.json"):
        (made / name).write_text(name)
    params = {"input": "inputs/ep01 (2).mp4", "source_name": "ep01.mp4", "subfolder": "Folder A"}
    deliver.deliver(job, params, tmp_path / "Out")
    assert [p.relative_to(tmp_path).as_posix() for p in sorted(tmp_path.rglob("*")) if p.is_file()] \
        == ["Out/Folder A/ep01_khmer.mp4"]
    deliver.deliver(job, params, tmp_path / "Out", sidecars=True)
    assert (tmp_path / "Out/Folder A/ep01_khmer (2).srt").is_file()
    assert deliver.relative_folder({"subfolder": "../../etc"}).as_posix() == "etc"


def test_a_reference_file_carries_a_series_to_later_episodes(tmp_path):
    name = "Drama"
    series.save_cast(name, {"C01": {"seed": 7, "description": "a mother", "embedding": [1.0, 0.0]}})
    voice_memory.update(name, "C01", display_name="Mum", primary_voice_id="female_mature", fx="phone")
    folder = series.folder(name)
    (folder / "voices").mkdir(exist_ok=True)
    (folder / "voices" / "C01.wav").write_bytes(b"RIFF-voice")
    (folder / "glossary.json").write_text(json.dumps({"names": {"刘": "លីវ"}}))
    saved = reference.export(name, tmp_path / f"{name}{reference.SUFFIX}", {"inference_timesteps": 24, "input": "x"})
    shutil.rmtree(folder)
    assert not reference.active(name)
    reference.load(saved, "Drama season 2")
    later = series.folder("Drama season 2")
    assert series.cast("Drama season 2")["C01"]["seed"] == 7
    assert voice_memory.load("Drama season 2")["C01"]["primary_voice_id"] == "female_mature"
    assert (later / "voices" / "C01.wav").read_bytes() == b"RIFF-voice"
    assert series.notes({"series": "Drama season 2"})[0] == {"刘": "លីវ"}
    assert reference.settings("Drama season 2") == {"inference_timesteps": 24}
    bad = tmp_path / "bad.shadowref.json"
    bad.write_text(json.dumps({"format": "shadowref", "voices": {"../../x.wav": "AAAA"}}))
    with pytest.raises(ValueError):
        reference.load(bad, "Drama")


def test_episodes_of_one_series_run_in_one_worker(monkeypatch):
    from shadow.components.base import Component

    for job in jobs.list_jobs(limit=1000):
        if job["status"] == "queued":
            jobs.cancel(job["id"])
    queue_state.save(held=False, only_groups=[])
    first, second = (jobs.create("movie", {"input": "x", "series": "S"}, priority=1)["id"] for _ in range(2))
    other = jobs.create("movie", {"input": "x", "series": "T"}, priority=2)["id"]
    ran = []

    def fake(job_id):
        ran.append(job_id)
        jobs.cancel(job_id)

    monkeypatch.setattr(jobs, "run_job", fake)
    monkeypatch.setattr(jobs, "_prepare_ahead", lambda *args: None)
    try:
        jobs.run_batch(first)
    finally:
        Component.keep_warm = False
    assert ran == [first, second]
    jobs.cancel(other)


def test_wrapped_drawer_text_is_given_its_full_height(qtbot, window):
    hub = window.hub
    window.resize(1280, 720)
    hub.inspect("translator")
    qtbot.waitUntil(lambda: hub.inspector.width() == 280, timeout=3000)
    hub.render_translator()
    qtbot.wait(50)
    for label in (hub.batch_status, hub.quota_view):
        assert label.height() >= label.heightForWidth(label.width()), label.objectName()
