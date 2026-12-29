"""Runs queued jobs, one child process per job, so a finished film frees all model memory."""
from __future__ import annotations

import logging
import os
import subprocess
import sys
import time

from PySide6.QtCore import QObject, QTimer, Signal

from shadow import config, hardware, jobs, queue_state

log = logging.getLogger("shadow.runner")


class JobRunner(QObject):
    started = Signal(str)
    finished = Signal(str)

    def __init__(self, parent: QObject | None = None, poll_ms: int = 1000, command: list[str] | None = None):
        super().__init__(parent)
        self.command = command or [sys.executable, "-m", "shadow.jobs", "--job"]
        self.child: subprocess.Popen | None = None
        self.job_id: str | None = None
        self._published = 0.0
        self.timer = QTimer(self)
        self.timer.setInterval(poll_ms)
        self.timer.timeout.connect(self.tick)

    def start(self) -> None:
        config.ensure_dirs()
        self._recover()
        self.tick()
        self.timer.start()

    @property
    def busy(self) -> bool:
        return self.child is not None and self.child.poll() is None

    def _recover(self) -> None:
        with jobs.worker_slot() as free:  # never touch jobs while another process is working on them
            if free:
                jobs.recover_interrupted()

    def tick(self) -> None:
        try:
            if self.child is not None:
                if self.child.poll() is None:
                    return
                done, self.child = self.job_id, None
                self.job_id = None
                self._recover()
                self.finished.emit(done)
            self._heartbeat()
            if not queue_state.load()["held"] and (job_id := jobs.claim_next()):
                self._launch(job_id)
        except Exception:  # a locked database or full disk must not stop the timer
            log.exception("Job runner")

    def _heartbeat(self) -> None:
        path = config.DB_PATH.parent / "worker.heartbeat"
        path.write_text(str(time.time()))
        if time.monotonic() - self._published > 5:
            self._published = time.monotonic()
            hardware.publish(hardware.detect())

    def _launch(self, job_id: str) -> None:
        config.LOGS.mkdir(parents=True, exist_ok=True)
        env = {**os.environ, "SHADOW_DATA": str(config.DATA), "PYTHONPATH": str(config.ROOT)}
        with (config.LOGS / "runner.log").open("ab") as output:
            self.child = subprocess.Popen([*self.command, job_id], cwd=config.ROOT, env=env, stdout=output,
                                          stderr=subprocess.STDOUT)
        self.job_id = job_id
        self.started.emit(job_id)

    def shutdown(self) -> None:
        self.timer.stop()
        if self.busy:  # the job resumes from its last finished stage next time
            self.child.terminate()
            try:
                self.child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.child.kill()
                self.child.wait()
