"""Restore the original Windows handover into an idle Compose project."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sqlite3
import stat
import subprocess
import sys
import tempfile
import unicodedata
from contextlib import closing
from pathlib import Path, PurePosixPath
from zipfile import BadZipFile, ZipFile

ROOT = Path(__file__).resolve().parents[1]
STATE = "Shadow-state.zip"
DATASETS = "Shadow-datasets.zip"
DATABASE = "shadow.sqlite3"
EXPECTED_JOBS = {"completed": 39, "cancelled": 4, "failed": 2}

# Publish a fully copied DB atomically as the container's regular user. A hard
# link fails if startup or another restore has already created the live DB.
CHECK_DATABASE = """
from pathlib import Path
import sys

if any(Path('/data/db').iterdir()):
    sys.exit('Existing files in /data/db. Use an empty named volume.')
"""

INSTALL_DATABASE = """
import hashlib, os, shutil, sys, tempfile
from pathlib import Path

directory = Path('/data/db')
if any(directory.iterdir()):
    sys.exit('Existing files in /data/db. The restore requires an empty named volume.')
with tempfile.NamedTemporaryFile(mode='w+b', dir=directory) as temporary:
    shutil.copyfileobj(sys.stdin.buffer, temporary)
    temporary.flush()
    temporary.seek(0)
    if hashlib.file_digest(temporary, 'sha256').hexdigest() != sys.argv[1]:
        sys.exit('The database stream did not match the validated snapshot.')
    os.fsync(temporary.fileno())
    os.link(temporary.name, directory / 'shadow.sqlite3')
"""


def file_sha(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def checked_archives(transfer: Path) -> list[Path]:
    sums = transfer / "SHA256SUMS"
    required = [sums, transfer / STATE]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        if not (transfer / DATASETS).is_file():
            missing.append(str(transfer / DATASETS))
        raise ValueError("Missing migration files: " + ", ".join(missing))
    digests = {}
    for line in sums.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        match = re.fullmatch(r"([0-9a-fA-F]{64})\s+\*?(.+)", line)
        if not match:
            raise ValueError("Invalid SHA256SUMS entry")
        digest, name = match.groups()
        name = name.removeprefix("./").removeprefix(".\\")
        if name in digests:
            raise ValueError(f"Duplicate SHA256SUMS entry: {name}")
        digests[name] = digest.lower()
    archives = [transfer / STATE]
    if (transfer / DATASETS).is_file():
        archives.append(transfer / DATASETS)
    copies = archives + [
        transfer / name for name in (DATABASE, "inventory.json") if (transfer / name).is_file()
    ]
    for path in copies:
        expected = digests.get(path.name)
        if expected is None and path not in archives:
            # Standalone duplicates are optional and never used as restore inputs.
            continue
        if file_sha(path) != expected:
            raise ValueError(f"Missing checksum or checksum mismatch: {path.name}")
    return archives


def unpack(archive: Path, stage: Path) -> None:
    with ZipFile(archive) as bundle:
        required_bytes = sum(member.file_size for member in bundle.infolist())
        if required_bytes > shutil.disk_usage(stage).free:
            raise ValueError(f"Insufficient free disk space to stage {archive.name}")
        seen = set()
        for member in bundle.infolist():
            name = PurePosixPath(member.filename.replace("\\", "/"))
            if name.is_absolute() or ".." in name.parts or not name.parts or any(":" in part for part in name.parts):
                raise ValueError(f"Unsafe archive path: {member.filename}")
            if member.is_dir() or member.filename.endswith("\\"):
                continue
            if archive.name == DATASETS:
                wanted = name.parts[:2] == ("data", "datasets")
            else:
                wanted = (
                    name == PurePosixPath(DATABASE)
                    or name.parts[:2] == ("reports", "recovery")
                    or (name.parts[0] == "data" and "db" not in name.parts and "cache" not in name.parts)
                )
            is_database = re.search(r"\.(sqlite\w*|db)(-|$)", name.name, re.I)
            if not wanted or (is_database and name != PurePosixPath(DATABASE)):
                continue
            if stat.S_ISLNK(member.external_attr >> 16):
                raise ValueError(f"Symbolic link in archive: {member.filename}")
            canonical_name = unicodedata.normalize("NFC", name.as_posix()).casefold()
            if canonical_name in seen:
                raise ValueError(f"Duplicate archive path: {member.filename}")
            seen.add(canonical_name)
            destination = stage.joinpath(*name.parts)
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.is_file():
                with bundle.open(member) as source:
                    if hashlib.file_digest(source, "sha256").hexdigest() != file_sha(destination):
                        raise ValueError(f"Migration archives disagree on {name}")
                continue
            with bundle.open(member) as source, destination.open("xb") as target:
                shutil.copyfileobj(source, target)


def validate_snapshot(stage: Path) -> dict[str, int]:
    database = stage / DATABASE
    if not database.is_file():
        raise ValueError(f"{STATE} is missing its root {DATABASE}")
    with closing(sqlite3.connect(f"{database.as_uri()}?mode=ro&immutable=1", uri=True)) as con:
        if con.execute("PRAGMA integrity_check").fetchall() != [("ok",)]:
            raise ValueError("SQLite integrity check failed")
        jobs = dict(con.execute("SELECT status, count(*) FROM jobs GROUP BY status"))
    if jobs != EXPECTED_JOBS:
        raise ValueError(f"Unexpected job counts: {jobs}. Expected {EXPECTED_JOBS} and no active jobs.")
    drafts = sorted((stage / "reports" / "recovery").glob("editorial-*.json"))
    contents = [json.loads(path.read_text(encoding="utf-8-sig")) for path in drafts]
    if any(not isinstance(rows, list) for rows in contents) or sorted(map(len, contents)) != [18, 65]:
        raise ValueError(f"{STATE} must contain the two editorial JSON files with 18 and 65 drafts")
    return jobs


def validate_datasets(stage: Path) -> int:
    versions = json.loads((ROOT / "project_status.json").read_text(encoding="utf-8"))["datasets"]
    for version in versions:
        folder = stage / "data" / "datasets" / version["name"] / version["version"]
        manifest_path = folder / "manifest.json"
        if not manifest_path.is_file():
            raise ValueError(f"{DATASETS} is missing {version['name']}/{version['version']}/manifest.json")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        files = manifest.get("files") if isinstance(manifest, dict) else None
        splits = {"train.jsonl", "validation.jsonl", "test.jsonl"}
        if (
            not isinstance(files, dict)
            or not splits.issubset(files)
            or manifest.get("dataset") != version["name"]
            or manifest.get("version") != version["version"]
            or manifest.get("counts") != version["splits"]
        ):
            raise ValueError(f"Invalid dataset manifest: {manifest_path.relative_to(stage)}")
        boundary = folder.resolve()
        for relative, digest in files.items():
            path = folder / relative
            if not path.resolve().is_relative_to(boundary) or not path.is_file() or file_sha(path) != digest:
                raise ValueError(f"Missing or changed dataset file: {version['name']}/{version['version']}/{relative}")
    return len(versions)


def publish_file(source: Path, destination: Path) -> bool:
    if destination.exists() or destination.is_symlink():
        return False
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent) as temporary:
        with source.open("rb") as incoming:
            shutil.copyfileobj(incoming, temporary)
        temporary.flush()
        os.fsync(temporary.fileno())
        try:
            os.link(temporary.name, destination)
        except FileExistsError:
            return False
    return True


def destination_for(path: Path, data: Path, tracked: set[str]) -> Path | None:
    if path.parts[0] == "data":
        destination = data.joinpath(*path.parts[1:])
        boundary = data
    else:
        if path.as_posix().casefold() in tracked:
            return None
        destination = ROOT / path
        boundary = ROOT
    if not destination.parent.resolve().is_relative_to(boundary):
        raise ValueError(f"Destination escapes its configured directory: {destination}")
    return destination


def running_containers(output: str) -> bool:
    output = output.strip()
    if not output:
        return False
    items = json.loads(output) if output.startswith("[") else [
        json.loads(line) for line in output.splitlines() if line.strip()
    ]
    return any(item["State"] not in {"created", "exited", "dead"} for item in items)


def restore(args: argparse.Namespace) -> None:
    archives = checked_archives(args.transfer)
    compose = [
        "docker", "compose", "-f", str(ROOT / "compose.yaml"),
        "--profile", "*",
    ]

    def capture(*command: str) -> str:
        return subprocess.check_output([*compose, *command], cwd=ROOT, text=True)

    with tempfile.TemporaryDirectory(prefix="shadow-restore-") as temp:
        stage = Path(temp).resolve()
        for archive in archives:
            unpack(archive, stage)
        jobs = validate_snapshot(stage)
        print(f"Validated original database {jobs} and 83 editorial drafts.", flush=True)
        if len(archives) == 1:
            print(f"{DATASETS} absent. Dataset archive skipped.", flush=True)
        else:
            print(f"Validated {validate_datasets(stage)} Windows dataset versions.", flush=True)
        if args.check:
            return
        project = json.loads(capture("config", "--format", "json"))
        if project["name"] != args.project_name:
            raise ValueError(
                f"The checkout is configured for {project['name']}. "
                f"Set COMPOSE_PROJECT_NAME and SHADOW_DATA_DIR in .env for {args.project_name}."
            )
        compose.extend(("--project-name", args.project_name))
        mounts = {volume["target"]: volume for volume in project["services"]["api"]["volumes"]}
        volume = project["volumes"]["db"]
        if (
            mounts["/data"]["type"] != "bind"
            or mounts["/data/db"]["type"] != "volume"
            or mounts["/data/db"]["source"] != "db"
            or volume.get("external")
            or volume["name"] != f"{args.project_name}_db"
        ):
            raise ValueError("The API must mount this project's managed db volume at /data/db")
        data = Path(mounts["/data"]["source"]).resolve()
        tracked = {
            name.casefold()
            for name in subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT, text=True).split("\0")
        }
        pending = []
        preserved = 0
        for source in sorted(stage.rglob("*")):
            relative = source.relative_to(stage)
            if source.is_file() and relative != Path(DATABASE):
                destination = destination_for(relative, data, tracked)
                if destination is None:
                    preserved += 1
                else:
                    pending.append((source, destination))
        if running_containers(capture("ps", "--all", "--format", "json")):
            raise ValueError(f"Stop all services in {args.project_name} before restoring")
        (data / "db").mkdir(parents=True, exist_ok=True)
        # The helper uses the API's mounts without starting services. Publish the
        # DB last so a failed file copy can be retried with the same bundle.
        helper = ["run", "--rm", "--no-deps", "-T", "api", "python", "-c"]
        subprocess.run([*compose, *helper, CHECK_DATABASE], cwd=ROOT, check=True)
        restored = 0
        for source, destination in pending:
            if publish_file(source, destination):
                restored += 1
            else:
                preserved += 1
        database = stage / DATABASE
        with database.open("rb") as incoming:
            subprocess.run(
                [*compose, *helper, INSTALL_DATABASE, file_sha(database)], cwd=ROOT, stdin=incoming, check=True
            )
        print(f"Restored {volume['name']}, added {restored} host files, preserved {preserved} existing files.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transfer", type=Path, default=Path.home() / "Shadow-Migration-20261226")
    parser.add_argument("--project-name", default="shadow-ai-studio")
    parser.add_argument("--check", action="store_true", help="validate the archives without touching Docker or published files")
    args = parser.parse_args()
    try:
        restore(args)
    except (OSError, ValueError, RuntimeError, BadZipFile, sqlite3.Error, subprocess.CalledProcessError) as error:
        print(f"Restore failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
