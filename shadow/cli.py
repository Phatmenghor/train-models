"""Command line: python -m shadow.cli <command>."""
from __future__ import annotations

import argparse
import json
import shutil
import sqlite3
import sys
import time
import zipfile
from pathlib import Path

from shadow import config, db, hardware, jobs, registry

BACKUP_FOLDERS = ("datasets", "checkpoints", "reports")


def _print(value) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2, default=str))


def backup(target: Path) -> None:
    """Database snapshot plus datasets, checkpoints and reports. Models can be re-downloaded."""
    target.parent.mkdir(parents=True, exist_ok=True)
    target = config.unique_path(target)
    snapshot = target.with_suffix(".sqlite3")
    with db.session() as connection, sqlite3.connect(snapshot) as copy:
        connection.backup(copy)
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as bundle:
        bundle.write(snapshot, "db/shadow.sqlite3")
        for folder in BACKUP_FOLDERS:
            for path in (config.DATA / folder).rglob("*"):
                if path.is_file():
                    bundle.write(path, path.relative_to(config.DATA).as_posix())
    snapshot.unlink()
    print(target)


def restore(source: Path) -> None:
    """Restore missing files; existing files are never overwritten (the database is set aside)."""
    staging = config.DATA / "tmp" / "restore"
    shutil.rmtree(staging, ignore_errors=True)
    registry.safe_extract(source, staging)
    database = staging / "db" / "shadow.sqlite3"
    if database.exists():
        if config.DB_PATH.exists():
            shutil.copy2(config.DB_PATH, config.unique_path(config.DB_PATH.with_name("before-restore.sqlite3")))
        with sqlite3.connect(database) as saved, db.session() as live:
            saved.backup(live)
    restored = 0
    for folder in BACKUP_FOLDERS:
        for path in (staging / folder).rglob("*"):
            destination = config.DATA / path.relative_to(staging)
            if path.is_file() and not destination.exists():
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, destination)
                restored += 1
    shutil.rmtree(staging, ignore_errors=True)
    print(f"Restored database and {restored} files")


def run_now(job_type: str, params: dict) -> int:
    """Hand the job to a running worker and wait, or run it in this process if there is none."""
    job = jobs.create(job_type, params, priority=1)
    terminal = (jobs.COMPLETED, jobs.FAILED, jobs.CANCELLED, jobs.PAUSED)
    while (result := jobs.get(job["id"]))["status"] not in terminal:
        with jobs.worker_slot() as acquired:
            if acquired:
                jobs.recover_interrupted()
                result = jobs.get(job["id"])
                if result["status"] == jobs.QUEUED:
                    result = jobs.run_job(job["id"])
                if result["status"] in terminal:
                    break
        time.sleep(1)
    _print({key: result[key] for key in ("id", "status", "error", "result")})
    return 0 if result["status"] == jobs.COMPLETED else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="shadow")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("hardware")
    models = commands.add_parser("models")
    models.add_argument("action", choices=["list", "download", "verify", "delete", "rollback", "package", "import"])
    models.add_argument("target", nargs="*")
    run = commands.add_parser("run", help="run a job here, e.g. run movie '{\"input\": \"inputs/a.mp4\"}'")
    run.add_argument("type")
    run.add_argument("params", nargs="?", default="{}", help="JSON object, or @file.json")
    for name in ("backup", "restore"):
        commands.add_parser(name).add_argument("path", type=Path)
    args = parser.parse_args(argv)
    config.ensure_dirs()

    if args.command == "hardware":
        info = hardware.detect()
        _print({"hardware": info, "recommended": hardware.recommend(info)})
    elif args.command == "models":
        if args.action == "list":
            for entry in registry.overview():
                print(f"{entry['id']:28} {entry.get('component', ''):10} "
                      f"{'installed' if entry['installed'] else '-':10} {entry.get('license', '')}")
        elif not args.target:
            parser.error(f"models {args.action} needs a target")
        for target in args.target if args.action != "list" else []:
            if args.action == "download":
                _print(registry.download(target)["size_bytes"])
            elif args.action == "verify":
                _print(registry.verify(target))
            elif args.action == "delete":
                registry.delete(target)
            elif args.action == "rollback":
                _print(registry.rollback(target)["revision"])
            elif args.action == "package":
                from shadow.export import package

                print(package(target))
            else:
                _print(registry.import_archive(Path(target))["id"])
    elif args.command == "run":
        text = Path(args.params[1:]).read_text(encoding="utf-8-sig") if args.params.startswith("@") else args.params
        return run_now(args.type, json.loads(text))
    elif args.command == "backup":
        backup(args.path)
    else:
        restore(args.path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
