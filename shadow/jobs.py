"""Persistent job queue with enforced state transitions, pause/cancel and crash recovery.

Handlers are registered with `@handler("job_type")` and receive (JobContext, params).
They call `ctx.check()` between units of work so pause and cancel take effect.
"""
from __future__ import annotations

import importlib
import json
import logging
import os
import time
import traceback
import uuid
from typing import Any, Callable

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
    PAUSING: {PAUSED, CANCELLING, FAILED, COMPLETED, QUEUED},
    PAUSED: {RESUMING, CANCELLED},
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
    transition(job_id, RESUMING)
    return transition(job_id, QUEUED, error=None)


def retry(job_id: str, params: dict | None = None) -> dict:
    """Queue a finished job again. Handlers resume from their own checkpoints."""
    job = get(job_id)
    if job["status"] not in (FAILED, CANCELLED, COMPLETED):
        raise ValueError(f"Job {job_id} is {job['status']}; only finished jobs can be retried")
    merged = {**{k: v for k, v in job["params"].items() if k not in ONE_SHOT}, **(params or {})}
    return transition(job_id, QUEUED, params=json.dumps(merged), error=None, finished_at=None, progress=0, stage="", message="Queued for retry")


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
    except Exception as error:
        context.log(traceback.format_exc(), "error")
        return transition(job_id, FAILED, error=redact(f"{type(error).__name__}: {error}"), finished_at=time.time())


def recover_interrupted() -> int:
    """After a restart, requeue jobs that were running when the worker died."""
    recovered = 0
    for status, target in ((PREPARING, QUEUED), (RUNNING, QUEUED), (PAUSING, QUEUED), (CANCELLING, CANCELLED)):
        for job in list_jobs(status=status, limit=1000):
            if target == QUEUED and job["attempts"] >= MAX_ATTEMPTS:
                # A job that keeps killing the worker (usually out of memory) must not block the queue.
                transition(job["id"], FAILED, finished_at=time.time(),
                           error=f"The worker stopped {job['attempts']} times while running this job")
            else:
                transition(job["id"], target)
            add_log(job["id"], f"Recovered after restart from {status}", "warning")
            recovered += 1
    return recovered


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
    recover_interrupted()
    load_handlers()
    # Long native diarization calls retain the GIL, starving any heartbeat thread.
    # One child monitors this worker's process lifetime independently of inference.
    import multiprocessing
    if not once:
        monitor = multiprocessing.get_context("spawn").Process(target=_monitor_worker, daemon=True)
        monitor.start()
    while True:
        job_id = claim_next()
        if job_id:
            try:
                run_job(job_id)
            except (ValueError, KeyError) as error:  # another process claimed or removed it first
                log.warning("Skipped job %s: %s", job_id, error)
        elif once:
            return
        else:
            time.sleep(poll_seconds)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    from shadow import jobs

    jobs.work()
