"""Host-side Docker, environment setup, and test runner controller for Shadow AI Studio.

Pure Python standard library only (no ``shadow/`` imports, no Qt dependency) so it can be
invoked cleanly from both headless unit tests and Qt ``QThreadPool`` workers.

Security model:
- Allowlisted commands, actions, profiles, services, and test groups ONLY.
- Never uses ``shell=True``; all subprocess calls pass explicit argument lists.
- Scoped to the project's Compose files and configured Compose project label.
- Secret values are redacted from streamed and returned command output.
"""
from __future__ import annotations

import ctypes
import json
import os
import platform
import re
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable

from desktop import apple_hardware
from desktop.proc import popen_hidden, run_hidden

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROJECT_NAME = "shadow-ai-studio"
COMPOSE_FILE = PROJECT_ROOT / "compose.yaml"

ALLOWED_ACTIONS = frozenset({"up", "down", "restart", "build", "ps", "logs", "gpu_check"})
ALLOWED_PROFILES = frozenset({"cpu", "gpu", "test"})
ALLOWED_SERVICES = frozenset({None, "api", "worker", "worker-gpu", "test"})

TEST_GROUPS: dict[str, str] = {
    "all": "tests",
    "core": "tests/test_core.py",
    "datasets": "tests/test_datasets.py",
    "evaluation": "tests/test_evaluation.py",
    "training": "tests/test_training.py",
    "desktop": "tests/test_desktop.py",
    "media": "tests/test_media_manager.py",
}
ALLOWED_TEST_GROUPS = frozenset(TEST_GROUPS.keys())

_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
_CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_STATIC_CACHE_TTL_S = 600.0
_STATIC_CACHE: dict[str, tuple[float, Any]] = {}
_START_LOCK = threading.Lock()


def _cache_get(key: str) -> tuple[bool, Any]:
    entry = _STATIC_CACHE.get(key)
    if entry is None:
        return False, None
    ts, val = entry
    if (time.monotonic() - ts) > _STATIC_CACHE_TTL_S:
        _STATIC_CACHE.pop(key, None)
        return False, None
    return True, val


def _cache_set(key: str, val: Any) -> None:
    _STATIC_CACHE[key] = (time.monotonic(), val)


def clear_static_cache() -> None:
    """Clear cached static Docker/GPU discovery entries."""
    _STATIC_CACHE.clear()

_SECRET_PATTERNS = (
    re.compile(r"(?i)((?:SHADOW_API_TOKEN|HF_TOKEN|API_TOKEN|AUTH_TOKEN|ACCESS_TOKEN|SECRET|PASSWORD)\s*[=:]\s*)([^\s'\"`]+)"),
    re.compile(r"(?i)(x-shadow-token\s*:\s*)([^\s'\"`]+)"),
    re.compile(r"(?i)(Bearer\s+)([A-Za-z0-9._\-]{8,})"),
    re.compile(r"\bhf_[A-Za-z0-9]{10,}\b"),
)

_PYTEST_COUNT_RE = {
    "passed": re.compile(r"\b(\d+)\s+passed\b"),
    "failed": re.compile(r"\b(\d+)\s+failed\b"),
    "skipped": re.compile(r"\b(\d+)\s+skipped\b"),
}


def redact_secrets(text: str) -> str:
    """Redact known token/secret patterns and configured env tokens from text."""
    if not text:
        return text
    redacted = text
    for env_key in ("SHADOW_API_TOKEN", "HF_TOKEN"):
        val = os.environ.get(env_key, "")
        if val and len(val) >= 4:
            redacted = redacted.replace(val, "***REDACTED***")
    for pattern in _SECRET_PATTERNS:
        if pattern.groups >= 2:
            redacted = pattern.sub(r"\1***REDACTED***", redacted)
        else:
            redacted = pattern.sub("***REDACTED***", redacted)
    return redacted


def _run_quick(argv: list[str], *, cwd: Path = PROJECT_ROOT, timeout: float = 30.0) -> tuple[int, str, str]:
    """Run a short, non-streaming allowlisted command without shell=True."""
    try:
        proc = run_hidden(argv, cwd=cwd, timeout=timeout)
        return proc.returncode, redact_secrets(proc.stdout or ""), redact_secrets(proc.stderr or "")
    except FileNotFoundError:
        return 127, "", f"Command not found: {argv[0]}"
    except subprocess.TimeoutExpired:
        return 124, "", f"Command timed out after {timeout:.0f}s"
    except OSError as exc:
        return 1, "", redact_secrets(str(exc))


def _run_streaming(
    argv: list[str],
    *,
    cwd: Path = PROJECT_ROOT,
    on_line: Callable[[str], None] | None = None,
) -> dict:
    """Run an allowlisted command, streaming redacted stdout/stderr lines to on_line."""
    started = time.monotonic()
    lines: list[str] = []
    try:
        proc = popen_hidden(argv, cwd=cwd)
        if proc.stdout is not None:
            for raw_line in proc.stdout:
                line = redact_secrets(raw_line.rstrip("\r\n"))
                lines.append(line)
                if on_line is not None:
                    on_line(line)
            proc.stdout.close()
        returncode = proc.wait()
    except FileNotFoundError:
        msg = f"Command not found: {argv[0]}"
        lines.append(msg)
        if on_line is not None:
            on_line(msg)
        returncode = 127
    except OSError as exc:
        msg = redact_secrets(str(exc))
        lines.append(msg)
        if on_line is not None:
            on_line(msg)
        returncode = 1

    elapsed = round(time.monotonic() - started, 3)
    return {
        "ok": returncode == 0,
        "returncode": returncode,
        "output": "\n".join(lines),
        "elapsed_s": elapsed,
    }


def _parse_containers_json(raw: str) -> list[dict]:
    """Parse NDJSON or JSON array output from ``docker ps --format json``."""
    containers: list[dict] = []
    text = (raw or "").strip()
    if not text:
        return containers

    records: list[dict] = []
    if text.startswith("["):
        try:
            loaded = json.loads(text)
            if isinstance(loaded, list):
                records = [r for r in loaded if isinstance(r, dict)]
        except json.JSONDecodeError:
            records = []
    else:
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
                if isinstance(item, dict):
                    records.append(item)
            except json.JSONDecodeError:
                continue

    for item in records:
        labels = dict(pair.split("=", 1) for pair in str(item.get("Labels", "")).split(",") if "=" in pair)
        containers.append({
            "name": item.get("Names") or item.get("Name") or item.get("name") or "",
            "image": item.get("Image") or item.get("image") or "",
            "status": item.get("Status") or item.get("status") or "",
            "state": (item.get("State") or item.get("state") or "").lower(),
            "ports": item.get("Ports") or item.get("ports") or "",
            "service": labels.get("com.docker.compose.service", ""),
        })
    return containers


def _detect_gpu() -> dict:
    """Identify the host GPU using the platform's available driver tools."""
    if platform.system() == "Darwin":
        return apple_hardware.gpu_identity()
    rc, out, err = _run_quick([
        "nvidia-smi",
        "--query-gpu=name,driver_version,memory.total,memory.used,utilization.gpu,temperature.gpu",
        "--format=csv,noheader,nounits",
    ], timeout=10.0)
    if rc != 0 or not out.strip():
        return {
            "available": False,
            "name": None,
            "driver": None,
            "vram_total_mb": None,
            "vram_used_mb": None,
            "utilization_pct": None,
            "temp_c": None,
            "gpus": [],
            "error": err.strip() or None,
        }

    gpus: list[dict] = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 6:
            continue

        def _to_float(val: str) -> float | None:
            try:
                return float(val)
            except ValueError:
                return None

        gpus.append({
            "name": parts[0],
            "driver": parts[1],
            "vram_total_mb": _to_float(parts[2]),
            "vram_used_mb": _to_float(parts[3]),
            "utilization_pct": _to_float(parts[4]),
            "temp_c": _to_float(parts[5]),
        })

    if not gpus:
        return {
            "available": False,
            "name": None,
            "driver": None,
            "vram_total_mb": None,
            "vram_used_mb": None,
            "utilization_pct": None,
            "temp_c": None,
            "gpus": [],
            "error": "Unable to parse nvidia-smi output",
        }

    primary = gpus[0]
    return {
        "available": True,
        "name": primary["name"],
        "driver": primary["driver"],
        "vram_total_mb": primary["vram_total_mb"],
        "vram_used_mb": primary["vram_used_mb"],
        "utilization_pct": primary["utilization_pct"],
        "temp_c": primary["temp_c"],
        "gpus": gpus,
        "error": None,
    }


def _detect_ram_gb() -> float | None:
    """Detect total physical RAM in GB using pure stdlib."""
    system = platform.system()
    try:
        if system == "Windows":
            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return round(stat.ullTotalPhys / (1024 ** 3), 2)
        elif system == "Linux":
            meminfo = Path("/proc/meminfo")
            if meminfo.exists():
                for line in meminfo.read_text(encoding="utf-8", errors="replace").splitlines():
                    if line.startswith("MemTotal:"):
                        kb = int(line.split()[1])
                        return round(kb / (1024 ** 2), 2)
        elif system == "Darwin":
            rc, out, _ = _run_quick(["sysctl", "-n", "hw.memsize"], timeout=5.0)
            if rc == 0 and out.strip().isdigit():
                return round(int(out.strip()) / (1024 ** 3), 2)
    except Exception:
        return None
    return None


def _read_dotenv(path: Path) -> dict[str, str]:
    """Parse simple KEY=VALUE lines from a .env file."""
    env: dict[str, str] = {}
    if not path.is_file():
        return env
    try:
        for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key:
                env[key] = value
    except OSError:
        return env
    return env


def project_setting(key: str, default: str = "") -> str:
    return os.environ.get(key) or _read_dotenv(PROJECT_ROOT / ".env").get(key) or default


def project_name() -> str:
    return project_setting("COMPOSE_PROJECT_NAME", PROJECT_NAME)


def configured_api_url() -> str:
    return project_setting("SHADOW_API_URL", f"http://127.0.0.1:{project_setting('SHADOW_PORT', '8600')}")


def local_data_root() -> Path:
    directory = os.environ.get("SHADOW_DATA") or project_setting("SHADOW_DATA_DIR", "data")
    return (PROJECT_ROOT / directory).resolve()


def _api_get(path: str, timeout: float = 5.0) -> tuple[bool, dict | list | None, str | None]:
    """Perform a local HTTP GET to the Shadow AI Studio API without proxies."""
    base_url = configured_api_url()
    token = project_setting("SHADOW_API_TOKEN")

    url = base_url.rstrip("/") + path
    headers: dict[str, str] = {}
    if token:
        headers["x-shadow-token"] = token
    req = urllib.request.Request(url, headers=headers, method="GET")
    try:
        with _OPENER.open(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8", errors="replace") or "null")
            return True, payload, None
    except urllib.error.HTTPError as exc:
        return False, None, f"HTTP {exc.code}: {exc.reason}"
    except Exception as exc:
        return False, None, str(exc)


def docker_status(lightweight: bool = False) -> dict:
    """Inspect Docker CLI, Compose, daemon state, project containers, and NVIDIA GPU.

    When ``lightweight=True`` and static discovery (Docker/Compose versions and GPU info)
    is already cached within the 600-second TTL, skips ``docker --version``,
    ``docker compose version``, ``docker info``, and ``nvidia-smi``, running only a
    single hidden ``docker ps`` call.

    Never raises when Docker or NVIDIA drivers are missing.
    """
    ps_argv = [
        "docker",
        "ps",
        "-a",
        "--filter",
        f"label=com.docker.compose.project={project_name()}",
        "--format",
        "json",
    ]

    if lightweight:
        has_ver, cached_ver = _cache_get("docker_version")
        has_comp, cached_comp = _cache_get("compose_version")
        has_gpu, cached_gpu = _cache_get("gpu")
        if has_ver and has_comp and has_gpu:
            rc_ps, out_ps, err_ps = _run_quick(ps_argv, timeout=15.0)
            if rc_ps == 0:
                containers = _parse_containers_json(out_ps)
                error = None if cached_comp else "Docker Compose plugin not available."
                return {
                    "installed": True,
                    "running": True,
                    "docker_version": cached_ver,
                    "compose_version": cached_comp,
                    "containers": containers,
                    "gpu": cached_gpu,
                    "error": error,
                    "instructions": "" if not error else "Ensure Docker Compose v2 is installed and accessible.",
                }
            if rc_ps == 127:
                return {
                    "installed": False,
                    "running": False,
                    "docker_version": "",
                    "compose_version": "",
                    "containers": [],
                    "gpu": cached_gpu,
                    "error": err_ps.strip() or "Docker CLI is not installed or not on PATH.",
                    "instructions": (
                        "Install Docker Desktop (https://www.docker.com/products/docker-desktop/) "
                        "and restart Shadow AI Studio."
                    ),
                }
            return {
                "installed": True,
                "running": False,
                "docker_version": cached_ver,
                "compose_version": cached_comp,
                "containers": [],
                "gpu": cached_gpu,
                "error": err_ps.strip() or "Docker daemon is not running.",
                "instructions": (
                    "Start Docker Desktop (or the Docker daemon) and wait for the engine to initialize."
                ),
            }

    gpu = _detect_gpu()
    _cache_set("gpu", gpu)

    rc_ver, out_ver, err_ver = _run_quick(["docker", "--version"], timeout=10.0)
    if rc_ver != 0:
        _STATIC_CACHE.pop("docker_version", None)
        _STATIC_CACHE.pop("compose_version", None)
        return {
            "installed": False,
            "running": False,
            "docker_version": "",
            "compose_version": "",
            "containers": [],
            "gpu": gpu,
            "error": err_ver.strip() or "Docker CLI is not installed or not on PATH.",
            "instructions": (
                "Install Docker Desktop (https://www.docker.com/products/docker-desktop/) "
                "and restart Shadow AI Studio."
            ),
        }

    docker_version = out_ver.strip()
    _cache_set("docker_version", docker_version)

    rc_comp, out_comp, err_comp = _run_quick(["docker", "compose", "version"], timeout=10.0)
    compose_version = out_comp.strip() if rc_comp == 0 else ""
    _cache_set("compose_version", compose_version)

    rc_info, _, err_info = _run_quick(["docker", "info"], timeout=15.0)
    if rc_info != 0:
        return {
            "installed": True,
            "running": False,
            "docker_version": docker_version,
            "compose_version": compose_version,
            "containers": [],
            "gpu": gpu,
            "error": err_info.strip() or "Docker daemon is not running.",
            "instructions": (
                "Start Docker Desktop (or the Docker daemon) and wait for the engine to initialize."
            ),
        }

    rc_ps, out_ps, err_ps = _run_quick(ps_argv, timeout=15.0)
    containers = _parse_containers_json(out_ps) if rc_ps == 0 else []

    error = None
    if rc_comp != 0:
        error = err_comp.strip() or "Docker Compose plugin not available."
    elif rc_ps != 0:
        error = err_ps.strip() or "Failed to list project containers."

    return {
        "installed": True,
        "running": True,
        "docker_version": docker_version,
        "compose_version": compose_version,
        "containers": containers,
        "gpu": gpu,
        "error": error,
        "instructions": "" if not error else "Ensure Docker Compose v2 is installed and accessible.",
    }


def start_docker_desktop() -> dict:
    """Attempt to launch Docker Desktop on Windows or macOS."""
    system = platform.system()
    if system == "Windows":
        candidates = [
            Path(r"C:\Program Files\Docker\Docker\Docker Desktop.exe"),
        ]
        prog_files = os.environ.get("ProgramFiles")
        if prog_files:
            p = Path(prog_files) / "Docker" / "Docker" / "Docker Desktop.exe"
            if p not in candidates:
                candidates.append(p)
        local_app = os.environ.get("LOCALAPPDATA")
        if local_app:
            candidates.append(Path(local_app) / "Docker" / "Docker Desktop.exe")

        for exe in candidates:
            if exe.is_file():
                try:
                    kwargs: dict = {"shell": False}
                    if _CREATE_NO_WINDOW:
                        kwargs["creationflags"] = _CREATE_NO_WINDOW
                    subprocess.Popen([str(exe)], **kwargs)
                    return {
                        "ok": True,
                        "message": f"Launched Docker Desktop ({exe}). Wait a few seconds for the engine to become ready.",
                        "path": str(exe),
                    }
                except OSError as exc:
                    return {
                        "ok": False,
                        "message": f"Failed to launch Docker Desktop at {exe}: {exc}",
                        "path": str(exe),
                    }
        return {
            "ok": False,
            "message": (
                "Docker Desktop.exe was not found in 'C:\\Program Files\\Docker\\Docker\\'. "
                "Please install Docker Desktop or start it manually from the Start Menu."
            ),
            "path": None,
        }

    if system == "Darwin":
        try:
            proc = run_hidden(["/usr/bin/open", "-gj", "-a", "Docker"], timeout=15.0)
            if proc.returncode == 0:
                return {
                    "ok": True,
                    "message": "Launched Docker Desktop in the background.",
                    "path": "/Applications/Docker.app",
                }
            return {
                "ok": False,
                "message": (
                    f"Could not open Docker Desktop: {(proc.stderr or '').strip() or 'Application not found'}. "
                    "Install Docker Desktop for Mac and retry."
                ),
                "path": None,
            }
        except (FileNotFoundError, OSError, subprocess.TimeoutExpired) as exc:
            return {
                "ok": False,
                "message": f"Failed to launch Docker Desktop: {exc}",
                "path": None,
            }

    return {
        "ok": False,
        "message": (
            f"Automatic Docker Desktop launch is not supported on {system}. "
            "Start the Docker daemon manually (e.g., 'sudo systemctl start docker')."
        ),
        "path": None,
    }


def _validate_compose_args(action: str, profile: str, service: str | None) -> None:
    if action not in ALLOWED_ACTIONS:
        raise ValueError(f"Action {action!r} is not allowlisted. Allowed: {sorted(ALLOWED_ACTIONS)}")
    if profile not in ALLOWED_PROFILES:
        raise ValueError(f"Profile {profile!r} is not allowlisted. Allowed: {sorted(ALLOWED_PROFILES)}")
    if service not in ALLOWED_SERVICES:
        allowed_str = sorted(s for s in ALLOWED_SERVICES if s is not None)
        raise ValueError(f"Service {service!r} is not allowlisted. Allowed: None or {allowed_str}")


def compose_action(
    action: str,
    profile: str = "cpu",
    service: str | None = None,
    on_line: Callable[[str], None] | None = None,
) -> dict:
    """Execute an allowlisted action against this project's Compose services."""
    _validate_compose_args(action, profile, service)

    if platform.system() == "Darwin":
        if action == "gpu_check":
            gpu = apple_hardware.gpu_identity()
            detail = f"{gpu['name']} ({gpu.get('cores') or 'unknown'} GPU cores). " if gpu else ""
            detail += "Docker inference uses CPU. Apple GPU access requires a native runtime."
            if on_line is not None:
                on_line(detail)
            return {"ok": True, "returncode": 0, "output": detail}
        if profile == "gpu" or service == "worker-gpu":
            return {"ok": False, "returncode": 1, "output": "This Mac uses the Docker CPU profile."}

    if platform.system() == "Darwin" and action in ("up", "restart") and profile == "cpu":
        from desktop import native_ctrl  # choosing Docker takes the job database back from the native worker

        try:
            native_ctrl.hand_back_to_docker()
        except RuntimeError as error:
            return {"ok": False, "returncode": 1, "output": str(error)}

    base = ["docker", "compose", "-f", str(COMPOSE_FILE)]
    if project_setting("SHADOW_OFFLINE") == "1":
        base += ["-f", str(PROJECT_ROOT / "compose.offline.yaml")]
    base += ["--profile", profile]

    if action in ("up", "restart"):
        worker = "worker-gpu" if profile == "gpu" else "worker"
        targets = [service] if service else (["test"] if profile == "test" else ["api", worker])
        command = ["up", "-d"] if action == "up" else ["restart", "--no-deps"]
        with _START_LOCK:
            for target in targets:
                if target not in ("worker", "worker-gpu"):
                    continue
                other = "worker" if target == "worker-gpu" else "worker-gpu"
                rc, out, err = _run_quick([
                    "docker", "ps", "--quiet", "--filter", f"label=com.docker.compose.project={project_name()}",
                    "--filter", f"label=com.docker.compose.service={other}",
                ])
                message = err if rc else (f"Stop {other} before starting {target}." if out.strip() else "")
                if rc or message:
                    message = message or "Could not check for an existing queue worker."
                    if on_line is not None:
                        on_line(message)
                    return {"ok": False, "returncode": rc or 1, "output": message}
            return _run_streaming(base + command + targets, cwd=PROJECT_ROOT, on_line=on_line)
    elif action == "down":
        argv = base + ["down"]
    elif action == "build":
        argv = base + ["build"] + ([service] if service else [])
    elif action == "ps":
        argv = base + ["ps", "-a"] + ([service] if service else [])
    elif action == "logs":
        argv = base + ["logs", "--tail", "200"] + ([service] if service else [])
    elif action == "gpu_check":
        argv = [
            "docker",
            "compose",
            "-f",
            str(COMPOSE_FILE),
            "--profile",
            "gpu",
            "run",
            "--rm",
            "worker-gpu",
            "python",
            "-c",
            (
                "import torch; "
                "avail = torch.cuda.is_available(); "
                "print('cuda_available:', avail, 'device_count:', torch.cuda.device_count(), "
                "'device:', torch.cuda.get_device_name(0) if avail else 'none')"
            ),
        ]
    else:  # pragma: no cover - guarded by _validate_compose_args
        raise ValueError(f"Unsupported action: {action!r}")

    return _run_streaming(argv, cwd=PROJECT_ROOT, on_line=on_line)


def run_setup_steps(
    profile: str = "cpu",
    on_step: Callable[[dict], None] | None = None,
) -> list[dict]:
    """Run the 10-step Shadow AI Studio environment check & startup sequence.

    Does NOT rebuild Docker images that already exist. Invokes ``on_step(step_dict)``
    live after each step completes.
    """
    if profile not in ("cpu", "gpu"):
        raise ValueError(f"Setup profile must be 'cpu' or 'gpu', got {profile!r}")

    results: list[dict] = []
    state: dict = {
        "docker_installed": False,
        "docker_running": False,
        "containers": [],
        "images_ready": False,
        "api_healthy": False,
        "offline": False,
    }

    def _record(index: int, name: str, fn: Callable[[], tuple[str, str]]) -> dict:
        started = time.monotonic()
        try:
            status, detail = fn()
        except Exception as exc:
            status, detail = "failed", redact_secrets(str(exc))
        step = {
            "index": index,
            "name": name,
            "status": status,
            "detail": detail,
            "elapsed_s": round(time.monotonic() - started, 3),
        }
        results.append(step)
        if on_step is not None:
            on_step(step)
        return step

    # Step 1: Detect OS, CPU & RAM
    def _step1() -> tuple[str, str]:
        os_name = f"{platform.system()} {platform.release()} ({platform.machine()})"
        cpus = os.cpu_count() or 0
        ram_gb = _detect_ram_gb()
        ram_str = f"{ram_gb:.1f} GB RAM" if ram_gb is not None else "RAM unknown"
        status = "ok" if (cpus >= 2 and (ram_gb is None or ram_gb >= 6.0)) else "warning"
        return status, f"{os_name} | {cpus} CPU threads | {ram_str}"

    # Step 2: Detect GPU & NVIDIA Driver
    def _step2() -> tuple[str, str]:
        gpu = _detect_gpu()
        if gpu.get("vendor") == "apple":
            return "ok", f"{gpu['name']} ({gpu.get('cores') or 'unknown'} GPU cores, unified memory)"
        if gpu.get("available"):
            vram = f"{gpu['vram_total_mb'] / 1024:.1f} GB VRAM" if gpu["vram_total_mb"] else "VRAM unknown"
            return "ok", f"{gpu['name']} (Driver {gpu['driver']}, {vram})"
        if profile == "gpu":
            return "warning", "No NVIDIA GPU detected via nvidia-smi; GPU profile requires NVIDIA Container Toolkit."
        return "ok", "No NVIDIA GPU detected (CPU profile selected)."

    # Step 3: Check Storage Space
    def _step3() -> tuple[str, str]:
        data_path = local_data_root()
        target = data_path if data_path.exists() else PROJECT_ROOT
        usage = shutil.disk_usage(target)
        free_gb = usage.free / (1024 ** 3)
        total_gb = usage.total / (1024 ** 3)
        if free_gb < 1.0:
            return "failed", f"Critically low disk space: {free_gb:.2f} GB free of {total_gb:.1f} GB at {target}"
        if free_gb < 10.0:
            return "warning", f"Low disk space: {free_gb:.1f} GB free of {total_gb:.1f} GB at {target} (10+ GB recommended)"
        return "ok", f"{free_gb:.1f} GB free of {total_gb:.1f} GB at {target}"

    # Step 4: Check Docker & Compose
    def _step4() -> tuple[str, str]:
        rc_d, out_d, err_d = _run_quick(["docker", "--version"], timeout=10.0)
        if rc_d != 0:
            return "failed", err_d.strip() or "Docker CLI not found."
        rc_c, out_c, err_c = _run_quick(["docker", "compose", "version"], timeout=10.0)
        if rc_c != 0:
            return "failed", f"{out_d.strip()} | Compose unavailable: {err_c.strip()}"
        state["docker_installed"] = True
        return "ok", f"{out_d.strip()} | {out_c.strip()}"

    # Step 5: Check Docker Engine Running
    def _step5() -> tuple[str, str]:
        if not state["docker_installed"]:
            return "skipped", "Skipped because Docker CLI is not installed."
        rc, _, err = _run_quick(["docker", "info"], timeout=15.0)
        if rc != 0:
            return "failed", err.strip() or "Docker daemon is not running. Start Docker Desktop."
        state["docker_running"] = True
        return "ok", "Docker Engine is running and responsive."

    # Step 6: Validate Project Config & Data Dirs
    def _step6() -> tuple[str, str]:
        missing: list[str] = []
        if not COMPOSE_FILE.is_file():
            missing.append("compose.yaml")
        if not (PROJECT_ROOT / "config" / "models.yaml").is_file():
            missing.append("config/models.yaml")
        if missing:
            return "failed", f"Missing required project files: {', '.join(missing)}"

        data_path = local_data_root()
        try:
            data_path.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            return "failed", f"Cannot create data directory {data_path}: {exc}"

        env_note = ".env present" if (PROJECT_ROOT / ".env").is_file() else "using default env (.env not created)"
        return "ok", f"compose.yaml & models.yaml valid | {env_note} | data dir: {data_path}"

    # Step 7: Check Required Docker Images
    def _step7() -> tuple[str, str]:
        if not state["docker_running"]:
            return "skipped", "Skipped because Docker Engine is not running."
        required = ["shadow-ai-studio:runtime", "shadow-ai-studio:gpu" if profile == "gpu" else "shadow-ai-studio:training"]
        rc, out, err = _run_quick(["docker", "images", "--format", "{{.Repository}}:{{.Tag}}"], timeout=15.0)
        if rc != 0:
            return "warning", f"Could not inspect local images: {err.strip()}"
        present = {line.strip() for line in out.splitlines() if line.strip()}
        missing = [img for img in required if img not in present]
        if missing:
            return "warning", f"Missing images: {', '.join(missing)} (run Build before starting services)."
        state["images_ready"] = True
        return "ok", f"Required images already present: {', '.join(required)} (no rebuild needed)."

    # Step 8: Ensure Services Running (api + worker)
    def _step8() -> tuple[str, str]:
        if not state["docker_running"]:
            return "skipped", "Skipped because Docker Engine is not running."
        worker_service = "worker-gpu" if profile == "gpu" else "worker"
        rc_ps, out_ps, _ = _run_quick([
            "docker", "ps", "-a",
            "--filter", f"label=com.docker.compose.project={project_name()}",
            "--format", "json",
        ], timeout=15.0)
        containers = _parse_containers_json(out_ps) if rc_ps == 0 else []
        state["containers"] = containers

        running = [c for c in containers if c["state"] == "running"]
        if {"api", worker_service} <= {c["service"] for c in running}:
            running_names = [c["name"] for c in running]
            return "ok", f"Services already running: {', '.join(running_names)}"

        if not state["images_ready"]:
            return "skipped", "Skipped auto-start because required Docker images are not built yet."

        res = compose_action("up", profile=profile)
        if res["ok"]:
            return "ok", f"Started api + {worker_service} ({profile} profile)."
        return "failed", f"Failed to start services (rc={res['returncode']}): {res['output'][:300]}"

    # Step 9: Verify API Health & Worker Heartbeat
    def _step9() -> tuple[str, str]:
        ok, data, err = _api_get("/health", timeout=5.0)
        if not ok or not isinstance(data, dict):
            return "warning", f"API not reachable at /health ({err or 'no response'})."
        state["api_healthy"] = data.get("status") == "ok"
        state["offline"] = bool(data.get("offline", False))
        worker_alive = bool(data.get("worker_alive", False))
        if state["api_healthy"] and worker_alive:
            return "ok", "API healthy and worker heartbeat active."
        if state["api_healthy"]:
            return "warning", "API is healthy, but worker heartbeat is not active yet."
        return "failed", f"Unexpected /health response: {data}"

    # Step 10: Check Installed Models & Offline Readiness
    def _step10() -> tuple[str, str]:
        ok, data, err = _api_get("/models", timeout=5.0)
        offline_str = "offline mode ON" if state["offline"] else "online mode"
        if ok and isinstance(data, (list, dict)):
            models = data if isinstance(data, list) else data.get("models", [])
            if isinstance(models, list):
                installed = [
                    m for m in models
                    if isinstance(m, dict) and (m.get("installed") or m.get("status") in ("installed", "ready", "verified"))
                ]
                total = len(models)
                if installed:
                    return "ok", f"{len(installed)}/{total} catalog models installed | {offline_str}."
                return "warning", f"0/{total} catalog models installed yet | {offline_str}."
        models_dir = local_data_root() / "models"
        local_count = len(list(models_dir.iterdir())) if models_dir.is_dir() else 0
        if local_count > 0:
            return "ok", f"API unavailable ({err}); found {local_count} local model entries in {models_dir}."
        return "warning", f"Could not query /models ({err}); no local models found in {models_dir}."

    steps = [
        (1, "Detect OS, CPU & RAM", _step1),
        (2, "Detect GPU & NVIDIA Driver", _step2),
        (3, "Check Storage Space", _step3),
        (4, "Check Docker & Compose", _step4),
        (5, "Check Docker Engine Running", _step5),
        (6, "Validate Project Config & Data Dirs", _step6),
        (7, "Check Required Docker Images", _step7),
        (8, "Ensure Services Running (api + worker)", _step8),
        (9, "Verify API Health & Worker Heartbeat", _step9),
        (10, "Check Installed Models & Offline Readiness", _step10),
    ]
    for idx, name, fn in steps:
        _record(idx, name, fn)

    return results


def parse_pytest_summary(output: str) -> tuple[int, int, int]:
    """Extract (passed, failed, skipped) counts from pytest output."""
    passed = failed = skipped = 0
    for line in reversed((output or "").splitlines()):
        p_match = _PYTEST_COUNT_RE["passed"].search(line)
        f_match = _PYTEST_COUNT_RE["failed"].search(line)
        s_match = _PYTEST_COUNT_RE["skipped"].search(line)
        if p_match or f_match or s_match:
            passed = int(p_match.group(1)) if p_match else 0
            failed = int(f_match.group(1)) if f_match else 0
            skipped = int(s_match.group(1)) if s_match else 0
            break
    return passed, failed, skipped


def run_test_suite(
    group: str = "all",
    on_line: Callable[[str], None] | None = None,
) -> dict:
    """Run an allowlisted pytest suite inside the ``test`` Docker Compose service."""
    if group not in ALLOWED_TEST_GROUPS:
        raise ValueError(f"Test group {group!r} is not allowlisted. Allowed: {sorted(ALLOWED_TEST_GROUPS)}")

    target = TEST_GROUPS[group]
    argv = [
        "docker",
        "compose",
        "-f",
        str(COMPOSE_FILE),
        "--profile",
        "test",
        "run",
        "--rm",
        "test",
        "python",
        "-m",
        "pytest",
        target,
        "-q",
    ]
    res = _run_streaming(argv, cwd=PROJECT_ROOT, on_line=on_line)
    passed, failed, skipped = parse_pytest_summary(res["output"])
    return {
        "ok": res["ok"] and failed == 0,
        "group": group,
        "passed": passed,
        "failed": failed,
        "skipped": skipped,
        "elapsed_s": res["elapsed_s"],
        "output": res["output"],
    }


def safe_project_cleanup() -> dict:
    """Prune ONLY dangling images labeled with this project.

    Never performs a global prune and never touches volumes, models, datasets,
    or other Docker projects.
    """
    argv = [
        "docker",
        "image",
        "prune",
        "-f",
        "--filter",
        "dangling=true",
        "--filter",
        f"label=com.docker.compose.project={project_name()}",
    ]
    return _run_streaming(argv, cwd=PROJECT_ROOT)
