"""Persistent job queue with enforced state transitions, pause/cancel and crash recovery.

Handlers are registered with `@handler("job_type")` and receive (JobContext, params).
They call `ctx.check()` between units of work so pause and cancel take effect.
"""
from __future__ import annotations

import importlib
import json
import logging
import os
import signal
import sys
import sqlite3
import subprocess
import threading
import time
import traceback
import uuid
from contextlib import closing, contextmanager
from typing import Any, Callable

import psutil

from shadow import config, db

log = logging.getLogger("shadow.jobs")

PENDING, QUEUED, PREPARING, RUNNING = "pending", "queued", "preparing", "running"
PAUSING, PAUSED, RESUMING = "pausing", "paused", "resuming"
CANCELLING, CANCELLED, FAILED, COMPLETED = "cancelling", "cancelled", "failed", "completed"

TRANSITIONS: dict[str, set[str]] = {
    PENDING: {QUEUED, CANCELLED},
    QUEUED: {PREPARING, PAUSED, CANCELLED},
    PREPARING: {RUNNING, PAUSING, CANCELLING, FAILED, QUEUED},
    RUNNING: {PAUSING, CANCELLING, FAILED, COMPLETED, QUEUED},
    PAUSING: {PAUSED, CANCELLING, FAILED, COMPLETED},
    PAUSED: {QUEUED, CANCELLED},
    RESUMING: {QUEUED, CANCELLED},
    CANCELLING: {CANCELLED, FAILED, COMPLETED},
    CANCELLED: {QUEUED},
    FAILED: {QUEUED},
    COMPLETED: {QUEUED},
}

# Modules that register handlers. Imported by the worker, so a broken optional module
# is logged and skipped instead of stopping every other job type.
# Parameters that request a one-time action and must not be replayed by retry or crash recovery.
ONE_SHOT = ("from_stage", "segment_ids")
MAX_ATTEMPTS = 3

HANDLER_MODULES = (
    "shadow.registry",
    "shadow.pipeline",
    "shadow.lab",
    "shadow.export",
    "shadow.benchmark",
    "shadow.datasets.jobs",
    "shadow.training.jobs",
    "shadow.optimize.jobs",
    "shadow.evaluation.jobs",
)

_HANDLERS: dict[str, Callable[["JobContext", dict], Any]] = {}

db.ensure_schema(
    """
    CREATE TABLE IF NOT EXISTS jobs (
        id TEXT PRIMARY KEY, type TEXT NOT NULL, status TEXT NOT NULL,
        priority INTEGER NOT NULL DEFAULT 5, params TEXT NOT NULL,
        progress REAL NOT NULL DEFAULT 0, stage TEXT NOT NULL DEFAULT '',
        message TEXT NOT NULL DEFAULT '', error TEXT, result TEXT,
        attempts INTEGER NOT NULL DEFAULT 0,
        created_at REAL NOT NULL, started_at REAL, finished_at REAL, heartbeat REAL
    );
    CREATE TABLE IF NOT EXISTS job_logs (
        id INTEGER PRIMARY KEY AUTOINCREMENT, job_id TEXT NOT NULL,
        ts REAL NOT NULL, level TEXT NOT NULL, message TEXT NOT NULL
    );
    CREATE INDEX IF NOT EXISTS job_logs_job ON job_logs(job_id, id);
    """
)


class JobCancelled(Exception):
    pass


class JobPaused(Exception):
    pass


class JobBlocked(RuntimeError):
    """The job cannot go on until the user does something. It waits, paused, with this reason shown."""


def handler(job_type: str):
    def register(function):
        _HANDLERS[job_type] = function
        return function

    return register


def load_handlers() -> dict[str, Callable]:
    for module in HANDLER_MODULES:
        try:
            importlib.import_module(module)
        except Exception:
            log.exception("Could not load job handlers from %s", module)
    return _HANDLERS


def _row(row) -> dict:
    job = dict(row)
    job["params"] = json.loads(job["params"])
    job["result"] = json.loads(job["result"]) if job["result"] else None
    return job


def create(job_type: str, params: dict, priority: int = 5) -> dict:
    job_id = uuid.uuid4().hex[:12]
    with db.session() as connection:
        connection.execute(
            "INSERT INTO jobs(id,type,status,priority,params,created_at) VALUES(?,?,?,?,?,?)",
            (job_id, job_type, QUEUED, priority, json.dumps(params), time.time()),
        )
    return get(job_id)


def get(job_id: str) -> dict:
    with db.session() as connection:
        row = connection.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
    if row is None:
        raise KeyError(f"No job {job_id}")
    return _row(row)


def list_jobs(status: str | None = None, job_type: str | None = None, search: str | None = None,
              limit: int = 50, offset: int = 0) -> list[dict]:
    clauses, values = [], []
    if status:
        clauses.append("status=?")
        values.append(status)
    if job_type:
        clauses.append("type=?")
        values.append(job_type)
    if search:
        clauses.append("(id LIKE ? OR type LIKE ? OR params LIKE ?)")
        values += [f"%{search}%"] * 3
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    with db.session() as connection:
        rows = connection.execute(
            f"SELECT * FROM jobs {where} ORDER BY created_at DESC LIMIT ? OFFSET ?", (*values, limit, offset)
        ).fetchall()
    return [_row(row) for row in rows]


def transition(job_id: str, target: str, **fields) -> dict:
    """Atomically move a job to `target`, rejecting transitions the state machine forbids."""
    with db.session() as connection:
        connection.execute("BEGIN IMMEDIATE")
        row = connection.execute("SELECT status FROM jobs WHERE id=?", (job_id,)).fetchone()
        if row is None:
            raise KeyError(f"No job {job_id}")
        if target not in TRANSITIONS[row["status"]]:
            raise ValueError(f"Job {job_id} cannot go from {row['status']} to {target}")
        fields["status"] = target
        if target == CANCELLED:
            fields.setdefault("message", "Cancelled")  # not the last "Running <stage>"
        assignments = ",".join(f"{name}=?" for name in fields)
        connection.execute(f"UPDATE jobs SET {assignments} WHERE id=?", (*fields.values(), job_id))
    return get(job_id)


def cancel(job_id: str) -> dict:
    status = get(job_id)["status"]
    if status in (PREPARING, RUNNING, PAUSING):
        return transition(job_id, CANCELLING)
    return transition(job_id, CANCELLED, finished_at=time.time())


def pause(job_id: str) -> dict:
    status = get(job_id)["status"]
    return transition(job_id, PAUSED if status == QUEUED else PAUSING)


def resume(job_id: str) -> dict:
    # Attempts count crashes of one run; a pause the user asked for must not use them up.
    return transition(job_id, QUEUED, error=None, message="", attempts=0)


def retry(job_id: str, params: dict | None = None) -> dict:
    """Queue a finished job again. Handlers resume from their own checkpoints."""
    job = get(job_id)
    if job["status"] not in (FAILED, CANCELLED, COMPLETED):
        raise ValueError(f"Job {job_id} is {job['status']}; only finished jobs can be retried")
    merged = {**{k: v for k, v in job["params"].items() if k not in ONE_SHOT}, **(params or {})}
    return transition(job_id, QUEUED, params=json.dumps(merged), error=None, attempts=0, finished_at=None, progress=0, stage="", message="Queued for retry")


def set_order(job_ids: list[str]) -> None:
    """Start waiting jobs in this order, ahead of anything queued later."""
    with db.session() as connection:
        for place, job_id in enumerate(job_ids):
            connection.execute("UPDATE jobs SET priority=? WHERE id=? AND status IN (?,?)",
                               (place - len(job_ids), job_id, QUEUED, PAUSED))


def add_log(job_id: str, message: str, level: str = "info") -> None:
    with db.session() as connection:
        connection.execute("INSERT INTO job_logs(job_id,ts,level,message) VALUES(?,?,?,?)",
                           (job_id, time.time(), level, redact(message)))


def redact(text: str) -> str:
    for name, value in os.environ.items():
        if value and len(value) > 6 and any(key in name.upper() for key in ("TOKEN", "SECRET", "PASSWORD", "KEY")):
            text = text.replace(value, "***")
    return text


def logs(job_id: str, level: str | None = None, search: str | None = None, limit: int = 500) -> list[dict]:
    clauses, values = ["job_id=?"], [job_id]
    if level:
        clauses.append("level=?")
        values.append(level)
    if search:
        clauses.append("message LIKE ?")
        values.append(f"%{search}%")
    with db.session() as connection:
        rows = connection.execute(
            f"SELECT ts,level,message FROM job_logs WHERE {' AND '.join(clauses)} ORDER BY id DESC LIMIT ?",
            (*values, limit),
        ).fetchall()
    return [dict(row) for row in reversed(rows)]


def set_params(job_id: str, values: dict) -> None:
    params = {**get(job_id)["params"], **values}
    with db.session() as connection:
        connection.execute("UPDATE jobs SET params=? WHERE id=?", (json.dumps(params), job_id))


def forget_params(job_id: str, names) -> None:
    params = {k: v for k, v in get(job_id)["params"].items() if k not in names}
    with db.session() as connection:
        connection.execute("UPDATE jobs SET params=? WHERE id=?", (json.dumps(params), job_id))


class JobContext:
    def __init__(self, job_id: str):
        self.job_id = job_id
        self.directory = config.JOBS / job_id
        self.directory.mkdir(parents=True, exist_ok=True)
        self.started = time.time()

    def progress(self, fraction: float, stage: str, message: str = "") -> None:
        with db.session() as connection:
            connection.execute("UPDATE jobs SET progress=?,stage=?,message=?,heartbeat=? WHERE id=?",
                               (max(0.0, min(1.0, fraction)), stage, message, time.time(), self.job_id))

    def log(self, message: str, level: str = "info") -> None:
        log.log(logging.getLevelName(level.upper()), "[%s] %s", self.job_id, redact(message))
        add_log(self.job_id, message, level)

    def check(self) -> None:
        status = get(self.job_id)["status"]
        if status == CANCELLING:
            raise JobCancelled
        if status == PAUSING:
            raise JobPaused


def run_job(job_id: str) -> dict:
    """Execute one queued job in this process and record the outcome."""
    handlers = load_handlers()
    job = get(job_id)
    transition(job_id, PREPARING, attempts=job["attempts"] + 1, started_at=time.time(), heartbeat=time.time())
    context = JobContext(job_id)
    try:
        if job["type"] not in handlers:
            raise ValueError(f"No handler for job type {job['type']!r}")
        context.check()  # paused or cancelled while preparing
        transition(job_id, RUNNING)
        result = handlers[job["type"]](context, job["params"])
        return transition(job_id, COMPLETED, progress=1.0, finished_at=time.time(), message="Completed",
                          result=json.dumps(result, ensure_ascii=False, default=str))
    except JobCancelled:
        context.log("Cancelled by request")
        return transition(job_id, CANCELLED, finished_at=time.time())
    except JobPaused:
        context.log("Paused by request")
        return transition(job_id, PAUSED)
    except JobBlocked as error:
        reason = redact(str(error))
        context.log(reason, "error")
        if get(job_id)["status"] == CANCELLING:  # cancelled while the request was failing
            return transition(job_id, CANCELLED, finished_at=time.time())
        if get(job_id)["status"] == RUNNING:
            transition(job_id, PAUSING)
        return transition(job_id, PAUSED, error=reason, message=reason)
    except Exception as error:
        context.log(traceback.format_exc(), "error")
        return transition(job_id, FAILED, error=redact(f"{type(error).__name__}: {error}"), finished_at=time.time())


def recover_interrupted() -> int:
    """Recover interrupted work and honor pause or cancel requests made before shutdown."""
    targets = {PREPARING: QUEUED, RUNNING: QUEUED, RESUMING: QUEUED, PAUSING: PAUSED, CANCELLING: CANCELLED}
    with db.session() as connection:
        connection.execute("BEGIN IMMEDIATE")
        placeholders = ", ".join("?" for _ in targets)
        rows = connection.execute(f"SELECT id, status, attempts FROM jobs WHERE status IN ({placeholders})",
                                  tuple(targets)).fetchall()
        now = time.time()
        for job in rows:
            status = job["status"]
            target = targets[status]
            error = None
            if status in (PREPARING, RUNNING) and job["attempts"] >= MAX_ATTEMPTS:
                target = FAILED
                error = f"The worker stopped {job['attempts']} times while running this job"
            connection.execute("UPDATE jobs SET status=?, error=?, finished_at=? WHERE id=?",
                               (target, error, now if target in (CANCELLED, FAILED) else None, job["id"]))
            if target == CANCELLED:
                connection.execute("UPDATE jobs SET message=? WHERE id=?", ("Cancelled", job["id"]))
            connection.execute("INSERT INTO job_logs(job_id, ts, level, message) VALUES (?, ?, ?, ?)",
                               (job["id"], now, "warning", f"Recovered after restart from {status}"))
    return len(rows)


def claim_next() -> str | None:
    with db.session() as connection:
        row = connection.execute(
            "SELECT id FROM jobs WHERE status=? ORDER BY priority, created_at LIMIT 1", (QUEUED,)
        ).fetchone()
    return row["id"] if row else None


def worker_alive(max_age: float = 30) -> bool:
    try:
        return time.time() - float((config.DB_PATH.parent / "worker.heartbeat").read_text()) < max_age
    except (OSError, ValueError):
        return False


@contextmanager
def worker_slot():
    """Hold the queue's consumer lock without locking writes to the jobs database."""
    lock = config.DB_PATH.with_suffix(".worker.sqlite3")
    lock.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(lock, timeout=0)) as connection:
        try:
            connection.execute("BEGIN EXCLUSIVE")
        except sqlite3.OperationalError as error:
            if error.sqlite_errorcode != sqlite3.SQLITE_BUSY:
                raise
            yield False
        else:
            yield True


def _monitor_worker():
    import multiprocessing
    from shadow import hardware
    parent = multiprocessing.parent_process()
    heartbeat = config.DB_PATH.parent / "worker.heartbeat"
    temporary = heartbeat.with_suffix(f".{os.getpid()}.tmp")
    info = hardware.detect()
    while parent.is_alive():
        try:
            temporary.write_text(str(time.time()))
            temporary.replace(heartbeat)
            hardware.publish(info)
        except Exception:
            log.exception("Could not publish worker heartbeat or hardware usage")
        parent.join(timeout=5)


def work(poll_seconds: float = 1.0, once: bool = False) -> None:
    """Single sequential worker: models are never loaded side by side on small machines."""
    config.ensure_dirs()
    with worker_slot() as acquired:
        if not acquired:
            raise SystemExit("Another worker already owns this job queue.")
        try:
            _consume(poll_seconds, once)
        finally:
            if not once:
                (config.DB_PATH.parent / "worker.heartbeat").unlink(missing_ok=True)


def run_one(job_id: str) -> None:
    """One job in its own process, so every model's memory is released when the process exits."""
    config.ensure_dirs()
    with worker_slot() as acquired:
        if not acquired:
            raise SystemExit("Another worker already owns this job queue.")
        import multiprocessing
        parent = os.getppid()

        def follow_parent() -> None:  # the app was closed or crashed: do not keep working unseen
            while os.getppid() == parent:
                time.sleep(2)
            os._exit(1)

        threading.Thread(target=follow_parent, daemon=True).start()
        monitor = multiprocessing.get_context("spawn").Process(target=_monitor_worker, daemon=True)
        monitor.start()
        try:
            load_handlers()
            if os.environ.get("SHADOW_BATCH"):
                run_batch(job_id)
            else:
                run_job(job_id)
        finally:
            monitor.terminate()
            monitor.join()


BATCH_LIMIT = 10  # then a fresh process, so nothing builds up


def _series_of(job_id: str) -> str:
    return get(job_id)["params"].get("series") or ""


def _prepare_ahead(current: str, done: threading.Event, started: list) -> None:
    """Once the current film is only voicing, separate and transcribe the next one beside it."""
    from shadow import queue_state

    while not done.wait(3):
        try:
            if get(current)["stage"] != "synthesize":
                continue
            following = queue_state.next_job()
            if following and _series_of(following) == _series_of(current):
                started.append(subprocess.Popen([sys.executable, "-m", "shadow.jobs", "--prepare", following],
                                                cwd=config.ROOT))
            return
        except Exception:  # preparing early is a saving, never a reason to fail
            log.exception("Preparing the next film")
            return


def run_batch(job_id: str) -> None:
    """Run a film and the waiting films of the same series after it, keeping the speech models loaded."""
    from shadow import queue_state
    from shadow.components.base import Component

    roomy = psutil.virtual_memory().total >= 15 * 2**30
    Component.keep_warm = roomy and bool(_series_of(job_id))
    for _ in range(BATCH_LIMIT):
        done, started = threading.Event(), []
        watcher = None
        if Component.keep_warm:
            watcher = threading.Thread(target=_prepare_ahead, args=(job_id, done, started), daemon=True)
            watcher.start()
        series_name = _series_of(job_id)
        try:
            run_job(job_id)
        finally:
            done.set()
            if watcher:
                watcher.join()
            for child in started:  # finished before the next film starts, so nothing runs twice
                child.wait()
        following = queue_state.next_job()
        if not Component.keep_warm or not following or _series_of(following) != series_name:
            return
        job_id = following


def _consume(poll_seconds: float, once: bool) -> None:
    # Long native diarization calls retain the GIL, starving any heartbeat thread.
    # One child monitors this worker's process lifetime independently of inference.
    import multiprocessing
    monitor = None
    try:
        if not once:
            monitor = multiprocessing.get_context("spawn").Process(target=_monitor_worker, daemon=True)
            monitor.start()
        recover_interrupted()
        load_handlers()
        while True:
            job_id = claim_next()
            if job_id:
                try:
                    run_job(job_id)
                except (ValueError, KeyError) as error:  # job changed before it could start
                    log.warning("Skipped job %s: %s", job_id, error)
            elif once:
                return
            else:
                time.sleep(poll_seconds)
    finally:
        if monitor is not None and monitor.pid is not None:
            monitor.terminate()
            monitor.join()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    from shadow import jobs

    def stop(_signum, _frame):
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, stop)
    if sys.argv[1:2] == ["--job"]:
        jobs.run_one(sys.argv[2])
    elif sys.argv[1:2] == ["--prepare"]:
        from shadow import pipeline

        jobs.load_handlers()
        pipeline.prepare(sys.argv[2])
    else:
        jobs.work()
