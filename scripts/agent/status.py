"""Resume helper: what is running, what was tested, and whether that result still applies.

    python3 scripts/agent/status.py          read-only snapshot (a few seconds; starts and stops nothing)
    python3 scripts/agent/status.py test     run the tests and record the result for the current sources
    python3 scripts/agent/status.py test --force   run them even if the recorded result still applies
"""
import hashlib
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RECORD = ROOT / "data" / "macos-preview" / "reports" / "agent_tests.json"
API = "http://127.0.0.1:8600"
SOURCES = ("shadow", "desktop", "tests", "config", "scripts", "docker", "compose.yaml", "pyproject.toml")


def run(*command):
    try:
        return subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=30).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return ""


def fingerprint():
    """Hash of everything the tests read, committed or not."""
    digest = hashlib.sha256()
    for name in run("git", "ls-files", "-co", "--exclude-standard", "--", *SOURCES).splitlines():
        path = ROOT / name
        if path.is_file():
            digest.update(name.encode() + b"\0" + path.read_bytes())
    return digest.hexdigest()[:16]


def get(path):
    try:
        with urllib.request.urlopen(API + path, timeout=3) as response:
            return json.load(response)
    except (OSError, ValueError):
        return None


def recorded():
    try:
        return json.loads(RECORD.read_text())
    except (OSError, ValueError):
        return None


def status():
    print("git:", run("git", "log", "--oneline", "-1"))
    changed = run("git", "status", "--short")
    print("uncommitted:", changed.replace("\n", " | ") if changed else "none")
    health = get("/health")
    print("api:", f"healthy, worker_alive={health.get('worker_alive')}" if health else "not reachable")
    jobs = get("/jobs?limit=50") or []
    active = [f"{j['id']} {j['type']} {j['status']} {int(100 * (j.get('progress') or 0))}%"
              for j in jobs if j["status"] not in ("completed", "failed", "cancelled")]
    print("unfinished jobs:", "; ".join(active) or "none")
    print("containers:", run("docker", "ps", "--filter", "name=shadow-ai-studio", "--format",
                             "{{.Names}}={{.Status}}").replace("\n", "; ") or "none running")
    print("images:", run("docker", "images", "shadow-ai-studio", "--format", "{{.Tag}}").replace("\n", ", ") or "none")
    print("desktop app pid:", run("pgrep", "-f", "desktop.launcher").replace("\n", ",") or "not running")
    print("helper scripts running:", run("pgrep", "-fl", "^[^ ]*[Pp]ython[^ ]* ([^ ]*/)?scripts/agent/(ai_|run_|keep_)").replace("\n", "; ")[:200] or "none")
    last = recorded()
    if not last:
        print("tests: no recorded result")
    else:
        current = "still applies" if last["fingerprint"] == fingerprint() else "STALE (sources changed)"
        print(f"tests: {last['summary']} at {last['when']}; {current}")


def test(force):
    last, now = recorded(), fingerprint()
    if not force and last and last["passed"] and last["fingerprint"] == now:
        print(f"Sources unchanged since: {last['summary']} at {last['when']}. Use --force to run again.")
        return 0
    python = ROOT / ".venv" / "bin" / "python"
    result = subprocess.run([str(python), "-m", "pytest", "-q", "tests"], cwd=ROOT, capture_output=True, text=True,
                            env={**__import__("os").environ, "PYTHONPATH": str(ROOT)})
    lines = result.stdout.strip().splitlines()
    summary = lines[-1] if lines else "no output"
    RECORD.parent.mkdir(parents=True, exist_ok=True)
    RECORD.write_text(json.dumps({"passed": result.returncode == 0, "summary": summary, "fingerprint": now,
                                  "when": time.strftime("%Y-%m-%d %H:%M")}))
    print(summary if result.returncode == 0 else result.stdout[-3000:])
    return result.returncode


if __name__ == "__main__":
    if sys.argv[1:2] == ["test"]:
        raise SystemExit(test("--force" in sys.argv))
    status()
