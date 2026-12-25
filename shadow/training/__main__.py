"""`python -m shadow.training <config.yaml>`: train without the job queue (notebooks, rented GPUs).

Running the same command again resumes. Ctrl+C or SIGTERM saves a checkpoint and exits.
"""
from __future__ import annotations

import argparse
import json
import signal
from pathlib import Path

from shadow import config
from shadow.training import trainer
from shadow.training.config import load_config
from shadow.training.jobs import execute


class Interrupted(Exception):
    pass


class LocalContext:
    """The parts of jobs.JobContext that training uses, printing to the console."""

    def __init__(self):
        self.stop = False

    def check(self) -> None:
        if self.stop:
            raise Interrupted

    def progress(self, fraction: float, stage: str, message: str = "") -> None:
        print(f"[{fraction:6.1%}] {stage}: {message}", flush=True)

    def log(self, message: str, level: str = "info") -> None:
        print(f"{level.upper()}: {message}", flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m shadow.training", description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--max-runtime-minutes", type=float)
    arguments = parser.parse_args(argv)
    cfg = load_config(arguments.config)
    if arguments.max_runtime_minutes:
        cfg.max_runtime_minutes = arguments.max_runtime_minutes
    config.ensure_dirs()
    context = LocalContext()

    def stop(*_):
        context.stop = True

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    try:
        report = execute(cfg, context, trainer.run_directory(cfg))
    except Interrupted:
        print("Interrupted: checkpoint saved. Run the same command to resume.")
        return 130
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
