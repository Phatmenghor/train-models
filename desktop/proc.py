"""Centralized hidden subprocess execution helpers for Shadow AI Studio.

Ensures child processes spawned from the desktop GUI on Windows never flash
transient console windows (using ``CREATE_NO_WINDOW`` and ``STARTF_USESHOWWINDOW``
with ``SW_HIDE``), while always enforcing ``shell=False`` and ``stdin=DEVNULL``.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any


def hidden_subprocess_kwargs(platform_name: str | None = None) -> dict[str, Any]:
    """Return platform-appropriate subprocess kwargs that suppress console windows."""
    plat = platform_name or sys.platform
    if plat != "win32":
        return {}

    kwargs: dict[str, Any] = {
        "creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000),
    }
    startupinfo_cls = getattr(subprocess, "STARTUPINFO", None)
    if startupinfo_cls is not None:
        si = startupinfo_cls()
        si.dwFlags |= getattr(subprocess, "STARTF_USESHOWWINDOW", 0x00000001)
        si.wShowWindow = getattr(subprocess, "SW_HIDE", 0)
        kwargs["startupinfo"] = si
    return kwargs


def run_hidden(
    argv: list[str],
    *,
    cwd: Path | str | None = None,
    timeout: float | None = 30.0,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run a command with ``shell=False``, ``stdin=DEVNULL``, and hidden console window."""
    kwargs: dict[str, Any] = {
        "shell": False,
        "stdin": subprocess.DEVNULL,
        "capture_output": True,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
        "timeout": timeout,
    }
    if cwd is not None:
        kwargs["cwd"] = str(cwd)
    if env is not None:
        kwargs["env"] = env
    kwargs.update(hidden_subprocess_kwargs())
    return subprocess.run(argv, **kwargs)


def popen_hidden(
    argv: list[str],
    *,
    cwd: Path | str | None = None,
    env: dict[str, str] | None = None,
    stdout: Any = subprocess.PIPE,
    stderr: Any = subprocess.STDOUT,
) -> subprocess.Popen[str]:
    """Spawn a streaming process with ``shell=False``, ``stdin=DEVNULL``, and hidden console window."""
    kwargs: dict[str, Any] = {
        "shell": False,
        "stdin": subprocess.DEVNULL,
        "stdout": stdout,
        "stderr": stderr,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
        "bufsize": 1,
    }
    if cwd is not None:
        kwargs["cwd"] = str(cwd)
    if env is not None:
        kwargs["env"] = env
    kwargs.update(hidden_subprocess_kwargs())
    return subprocess.Popen(argv, **kwargs)
