"""Finish the film shortening even if the session that started it closes. Safe to start at any time.

Waits while a shortening script is already running; if that one ended without reaching its final line,
runs it again (finished lines are read from the current quality report and are not redone).

usage: keep_shortening.py <log of the first run> <job id> [<job id> ...]
"""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "data" / "macos-preview" / "logs" / "shorten"


def main(first_log, jobs):
    WORK.mkdir(parents=True, exist_ok=True)
    while subprocess.run(["pgrep", "-f", "^[^ ]*[Pp]ython[^ ]* ([^ ]*/)?scripts/agent/ai_shorten"],
                         capture_output=True).returncode == 0:
        time.sleep(30)
    log = Path(first_log)
    text = log.read_text() if log.is_file() else ""
    (WORK / "first_run.log").write_text(text)
    if "\nFINAL " in text:
        return print("The first run finished; nothing to redo.", flush=True)
    subprocess.run([sys.executable, str(ROOT / "scripts/agent/ai_shorten_app_job.py"), str(WORK), *jobs],
                   cwd=ROOT, check=False)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
