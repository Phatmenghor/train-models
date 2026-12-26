"""Atomic evidence report writers for verified pytest, component benchmarks, and training smoke runs."""
from __future__ import annotations

import datetime as dt
import json
import os
import platform
import tempfile
from pathlib import Path
from typing import Any


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as tmp:
        json.dump(payload, tmp, ensure_ascii=False, indent=2)
        tmp.write("\n")
        tmp.flush()
        os.fsync(tmp.fileno())
        tmp_path = Path(tmp.name)
    tmp_path.replace(path)


def record_pytest(
    data_root: Path,
    *,
    passed: int,
    failed: int,
    errors: int = 0,
    exit_code: int = 0,
    duration_seconds: float | None = None,
    runner: str = "native",
    offline: bool = False,
) -> Path:
    target = Path(data_root) / "reports" / "pytest.json"
    ok = exit_code == 0 and passed > 0 and failed == 0 and errors == 0
    payload: dict[str, Any] = {
        "schema_version": 1,
        "date": dt.date.today().isoformat(),
        "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
        "exit_code": int(exit_code),
        "passed": int(passed),
        "failed": int(failed),
        "errors": int(errors),
        "ok": ok,
        "runner": runner,
        "offline": bool(offline),
        "platform": f"{platform.system()} {platform.machine()}",
    }
    if duration_seconds is not None:
        payload["duration_seconds"] = round(float(duration_seconds), 2)
    atomic_write_json(target, payload)
    return target


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
