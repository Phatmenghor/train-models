"""Hardware detection and resource-based recommendations. Reports only what it can observe."""
from __future__ import annotations

import os
import platform
import shutil
import subprocess
from pathlib import Path

import psutil

from shadow import config


def _container_memory_limit() -> int | None:
    for path in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            value = Path(path).read_text().strip()
        except OSError:
            continue
        if value.isdigit() and int(value) < 1 << 60:
            return int(value)
    return None


def _nvidia_gpus() -> list[dict]:
    if not shutil.which("nvidia-smi"):
        return []
    try:
        output = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, check=True).stdout
    except (subprocess.SubprocessError, OSError):
        return []
    gpus = []
    for line in output.splitlines():
        name, total, used, load = [part.strip() for part in line.split(",")]
        gpus.append({"vendor": "nvidia", "name": name, "vram_total_mb": int(total), "vram_used_mb": int(used),
                     "utilization": int(load)})
    return gpus


def detect() -> dict:
    memory = psutil.virtual_memory()
    limit = _container_memory_limit()
    config.ensure_dirs()
    disk = shutil.disk_usage(config.DATA)
    gpus = _nvidia_gpus()
    return {
        "os": f"{platform.system()} {platform.release()}",
        "arch": platform.machine(),
        "in_container": Path("/.dockerenv").exists(),
        "cpu_cores": psutil.cpu_count(logical=False),
        "cpu_threads": os.cpu_count(),
        "ram_total_gb": round(min(memory.total, limit or memory.total) / 2**30, 1),
        "ram_available_gb": round(min(memory.available, limit or memory.available) / 2**30, 1),
        "disk_free_gb": round(disk.free / 2**30, 1),
        "gpus": gpus,
        "cuda": bool(gpus),
        "rocm": Path("/dev/kfd").exists(),
        "apple_silicon": platform.system() == "Darwin" and platform.machine() == "arm64",
    }


def usage() -> dict:
    memory = psutil.virtual_memory()
    disk = shutil.disk_usage(config.DATA if config.DATA.exists() else ".")
    return {"cpu_percent": psutil.cpu_percent(interval=None), "ram_percent": memory.percent,
            "ram_used_gb": round((memory.total - memory.available) / 2**30, 2),
            "disk_used_percent": round(100 * disk.used / disk.total, 1), "gpus": _nvidia_gpus()}


def recommend(info: dict | None = None) -> dict:
    info = info or detect()
    ram = info["ram_total_gb"]
    profile = "professional" if ram >= 30 else "standard" if ram >= 14 else "lite" if ram >= 6 else "ultralite"
    device = "cuda" if info["cuda"] else "cpu"
    return {"profile": profile, "device": device, "compute_type": "float16" if device == "cuda" else "int8",
            "threads": max(1, min(info["cpu_cores"] or 2, 8)),
            "batch_size": 8 if device == "cuda" else 1}
