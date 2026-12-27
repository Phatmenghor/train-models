"""Run the API and worker natively on Apple Silicon, where inference can use the GPU and every core.

Only one side ever has the job database open. Switching stops one side, copies the database across and starts
the other: SQLite shared live between macOS and a container can be corrupted. Films, models and outputs are
in the data folder, which both sides already use.
"""
from __future__ import annotations

import json
import os
import platform
import shutil
import signal
import sqlite3
import subprocess
import sys
import time
from contextlib import closing
from pathlib import Path

from desktop import docker_ctrl

SERVICES = {"api": "shadow.api:app", "worker": "shadow.jobs"}


def preferred() -> bool:
    """SHADOW_EXECUTION=docker keeps Docker; otherwise Apple Silicon with the inference packages runs native."""
    if docker_ctrl.project_setting("SHADOW_EXECUTION", "auto") == "docker":
        return False
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        return False
    probe = "import uvicorn, fastapi, sherpa_onnx, faster_whisper, torch"
    return docker_ctrl._run_quick([sys.executable, "-c", probe], timeout=90.0)[0] == 0


def _database() -> Path:
    return docker_ctrl.local_data_root() / "db"


def _state() -> dict:
    try:
        return json.loads((_database() / "native.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _is_ours(pid: int, module: str) -> bool:
    """A stored process id may have been reused, so check what it runs before trusting or stopping it."""
    code, out, _ = docker_ctrl._run_quick(["ps", "-p", str(pid), "-o", "command="], timeout=10.0)
    return code == 0 and module in out


def running() -> bool:
    state = _state()
    return all(state.get(name) and _is_ours(state[name], module) for name, module in SERVICES.items())


def _compose(*arguments: str) -> tuple[int, str]:
    code, out, err = docker_ctrl._run_quick(
        ["docker", "compose", "-f", str(docker_ctrl.COMPOSE_FILE), "--profile", "cpu", *arguments], timeout=180.0)
    return code, (err or out).strip()


def _docker_has_work() -> bool:
    ok, data, _ = docker_ctrl._api_get("/jobs?limit=50", timeout=10.0)
    rows = data if isinstance(data, list) else (data or {}).get("jobs", [])
    return ok and any(job["status"] in ("preparing", "running", "pausing", "cancelling") for job in rows)


def _import_database() -> None:
    """Take Docker's job database, keeping a copy of any older native one."""
    code, out = _compose("ps", "-a", "--quiet", "api")
    if code or not out:
        return  # Docker is not installed, or has never run this project
    code, out = _compose("stop", "api", "worker")
    if code:
        raise RuntimeError(f"Could not stop the Docker services: {out}")
    folder = _database()
    folder.mkdir(parents=True, exist_ok=True)
    incoming = folder / "incoming"
    shutil.rmtree(incoming, ignore_errors=True)
    incoming.mkdir()
    code, out = _compose("cp", "api:/data/db/.", str(incoming))
    if code or not (incoming / "shadow.sqlite3").is_file():
        raise RuntimeError(f"Could not copy the job database from Docker: {out}")
    for name in ("shadow.sqlite3", "shadow.sqlite3-wal", "shadow.sqlite3-shm"):
        if (folder / name).exists():
            (folder / name).replace(folder / f"{name}.before-native")
        if (incoming / name).exists():
            (incoming / name).replace(folder / name)
    shutil.rmtree(incoming)


def start() -> tuple[bool, str]:
    """Start the native API and worker. (False, reason) leaves Docker in charge."""
    if running():
        return True, "Native worker is already running"
    if _docker_has_work():
        return False, "A job is running in Docker; it keeps the queue until it finishes"
    stop_processes()
    owner = _database() / "owner"
    if not owner.is_file() or owner.read_text() != "native":
        _import_database()
    _database().mkdir(parents=True, exist_ok=True)
    owner.write_text("native")
    root = docker_ctrl.PROJECT_ROOT
    env = {**os.environ, "SHADOW_DATA": str(docker_ctrl.local_data_root()), "PYTHONPATH": str(root),
           "SHADOW_PROFILE": docker_ctrl.project_setting("SHADOW_PROFILE", "lite"),
           "SHADOW_API_TOKEN": docker_ctrl.project_setting("SHADOW_API_TOKEN")}
    port = docker_ctrl.project_setting("SHADOW_PORT", "8600")
    logs = docker_ctrl.local_data_root() / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    commands = {"api": ["-m", "uvicorn", SERVICES["api"], "--host", "127.0.0.1", "--port", port],
                "worker": ["-m", SERVICES["worker"]]}
    state = {}
    for name, arguments in commands.items():
        with (logs / f"native-{name}.log").open("ab") as log:
            state[name] = subprocess.Popen([sys.executable, *arguments], cwd=root, env=env, stdout=log,
                                           stderr=subprocess.STDOUT, start_new_session=True).pid
    (_database() / "native.json").write_text(json.dumps(state), encoding="utf-8")
    for _ in range(60):
        time.sleep(1)
        ok, data, _error = docker_ctrl._api_get("/health", timeout=3.0)
        if ok and data.get("worker_alive") and running():
            return True, "Native Apple Silicon worker started"
    stop_processes()
    return False, f"The native worker did not start; see {logs}"


def stop_processes() -> None:
    state = _state()
    alive = [state[name] for name, module in SERVICES.items() if state.get(name) and _is_ours(state[name], module)]
    for pid in alive:
        os.kill(pid, signal.SIGTERM)
    for _ in range(20):
        if not any(_is_ours(pid, "shadow") for pid in alive):
            break
        time.sleep(0.5)
    for pid in alive:  # a worker inside a long model call does not answer; its job is recovered on the next start
        if _is_ours(pid, "shadow"):
            os.kill(pid, signal.SIGKILL)
    (_database() / "native.json").unlink(missing_ok=True)


def hand_back_to_docker() -> None:
    """Stop the native side and give Docker the database it wrote."""
    owner = _database() / "owner"
    if not owner.is_file() or owner.read_text() != "native":
        return
    stop_processes()
    database = _database() / "shadow.sqlite3"
    if database.is_file():
        with closing(sqlite3.connect(database)) as connection:
            connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        code, out = _compose(
            "run", "--rm", "--no-deps", "-v", f"{_database()}:/incoming:ro", "api", "sh", "-c",
            "cp /incoming/shadow.sqlite3 /data/db/shadow.sqlite3 && rm -f /data/db/shadow.sqlite3-wal /data/db/shadow.sqlite3-shm")
        if code:
            raise RuntimeError(f"Could not give the job database back to Docker: {out}")
    owner.write_text("docker")
