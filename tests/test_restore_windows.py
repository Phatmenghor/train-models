import argparse
import hashlib
import json
import sqlite3
import subprocess
import sys
from contextlib import closing
from zipfile import ZipFile

import pytest

from scripts import restore_windows as restore


@pytest.fixture
def transfer(tmp_path):
    database = tmp_path / restore.DATABASE
    with closing(sqlite3.connect(database)) as conn:
        conn.execute("CREATE TABLE jobs (status TEXT)")
        conn.executemany(
            "INSERT INTO jobs VALUES (?)",
            [(status,) for status, count in restore.EXPECTED_JOBS.items() for _ in range(count)],
        )
        conn.commit()
    archive = tmp_path / restore.STATE
    with ZipFile(archive, "w") as zip_file:
        zip_file.write(database, restore.DATABASE)
        zip_file.writestr("data/cache/recovery-db.sqlite3", b"isolated experiment")
        zip_file.writestr("data/outputs/example/report.json", "{}")
        for count in (18, 65):
            zip_file.writestr(f"reports/recovery/editorial-{count}.json", json.dumps([{}] * count))
    (tmp_path / "SHA256SUMS").write_text(f"{restore.file_sha(archive)} *{archive.name}\n")
    return tmp_path


def test_checked_snapshot_bypasses_docker_and_skips_experiment(transfer, monkeypatch, capsys, tmp_path):
    def unexpected_docker(*args, **kwargs):
        pytest.fail("Archive verification must not run Docker")

    monkeypatch.setattr(subprocess, "check_output", unexpected_docker)
    monkeypatch.setattr(subprocess, "run", unexpected_docker)
    restore.restore(argparse.Namespace(transfer=transfer, check=True))
    assert "83 editorial drafts" in capsys.readouterr().out
    stage = tmp_path / "stage"
    stage.mkdir()
    restore.unpack(transfer / restore.STATE, stage)
    assert restore.validate_snapshot(stage) == restore.EXPECTED_JOBS
    assert not (stage / "data/cache/recovery-db.sqlite3").exists()
    assert (stage / "data/outputs/example/report.json").is_file()


def test_changed_archive_is_rejected(transfer):
    with (transfer / restore.STATE).open("ab") as archive:
        archive.write(b"extra bytes")
    with pytest.raises(ValueError, match="checksum mismatch"):
        restore.checked_archives(transfer)


def test_zip_escape_is_rejected(tmp_path):
    archive = tmp_path / restore.STATE
    stage = tmp_path / "stage"
    stage.mkdir()
    with ZipFile(archive, "w") as zip_file:
        zip_file.writestr("data/../../escaped", b"test")
    with pytest.raises(ValueError, match="Unsafe archive path"):
        restore.unpack(archive, stage)
    assert not (tmp_path / "escaped").exists()


def test_dataset_version_requires_all_handover_manifest_files(tmp_path, monkeypatch):
    stage = tmp_path / "stage"
    version_dir = stage / "data/datasets/example/v1"
    version_dir.mkdir(parents=True)
    counts = {"train": 1, "validation": 1, "test": 1}
    version = {"name": "example", "version": "v1", "splits": counts}
    (tmp_path / "project_status.json").write_text(json.dumps({"datasets": [version]}))
    monkeypatch.setattr(restore, "ROOT", tmp_path)
    files = {}
    for split in ("train.jsonl", "validation.jsonl", "test.jsonl"):
        path = version_dir / split
        path.write_text("{}\n")
        files[split] = restore.file_sha(path)
    manifest = {"dataset": "example", "version": "v1", "counts": counts, "files": files}
    (version_dir / "manifest.json").write_text(json.dumps(manifest))
    assert restore.validate_datasets(stage) == 1
    (version_dir / "train.jsonl").write_text("")
    with pytest.raises(ValueError, match="Missing or changed dataset file"):
        restore.validate_datasets(stage)


def test_docker_status_supports_array_and_line_delimited_json():
    assert not restore.running_containers("")
    assert not restore.running_containers('[{"State": "exited"}, {"State": "created"}]')
    assert restore.running_containers('{"State": "exited"}\n{"State": "paused"}')
    assert restore.running_containers('[{"State": "running"}]')


def test_install_stream_rejects_corruption_and_preserves_existing_db(tmp_path):
    payload = b"verified snapshot"
    digest = hashlib.sha256(payload).hexdigest()
    installer = restore.INSTALL_DATABASE.replace("Path('/data/db')", f"Path({str(tmp_path)!r})")
    command = [sys.executable, "-c", installer, digest]
    database = tmp_path / restore.DATABASE

    corrupt = subprocess.run(command, input=b"invalid", capture_output=True)
    assert corrupt.returncode == 1
    assert not list(tmp_path.iterdir())
    subprocess.run(command, input=payload, check=True)
    assert database.read_bytes() == payload
    retry = subprocess.run(command, input=payload, capture_output=True)
    assert retry.returncode == 1
    assert database.read_bytes() == payload


def test_publish_file_keeps_existing_output(tmp_path):
    source = tmp_path / "incoming"
    source.write_bytes(b"updated")
    output = tmp_path / "original"
    output.write_bytes(b"original")
    assert not restore.publish_file(source, output)
    assert output.read_bytes() == b"original"
    copy = tmp_path / "edits" / "copy"
    assert restore.publish_file(source, copy)
    assert copy.read_bytes() == b"updated"
