"""Hardware detection and resource-based recommendations. Reports only what it can observe."""
from __future__ import annotations

import ctypes as c
from functools import lru_cache
import json
import os
import platform
import shutil
import subprocess
import time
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


@lru_cache(maxsize=1)
def _driver():
    try:
        lib = c.CDLL("nvml.dll" if os.name == "nt" else "libnvidia-ml.so.1")
        if lib.nvmlInit_v2() == 0:
            return lib
    except (AttributeError, OSError):
        pass
    return None


def _nvidia_gpus() -> list[dict]:
    lib = _driver()
    if not lib:
        return _fallback_gpus(int(time.monotonic() // 60))
    try:
        count = c.c_uint()
        if lib.nvmlDeviceGetCount_v2(c.byref(count)):
            return []
        devices = []
        for index in range(count.value):
            handle = c.c_void_p()
            name, temp = c.create_string_buffer(128), c.c_uint()
            memory, usage = (c.c_ulonglong * 3)(), (c.c_uint * 2)()
            if (lib.nvmlDeviceGetHandleByIndex_v2(index, c.byref(handle)) or
                    lib.nvmlDeviceGetName(handle, name, len(name)) or
                    lib.nvmlDeviceGetMemoryInfo(handle, c.byref(memory))):
                continue
            device = dict(vendor="nvidia", name=name.value.decode(errors="replace"),
                          vram_total_mb=memory[0] // 2**20, vram_used_mb=memory[2] // 2**20)
            if not lib.nvmlDeviceGetUtilizationRates(handle, c.byref(usage)):
                device["utilization"] = usage[0]
            if not lib.nvmlDeviceGetTemperature(handle, 0, c.byref(temp)):
                device["temp_c"] = temp.value
            devices.append(device)
        return devices
    except (AttributeError, OSError):
        return _fallback_gpus(int(time.monotonic() // 60))


@lru_cache(maxsize=1)
def _fallback_gpus(minute: int) -> list[dict]:
    if not shutil.which("nvidia-smi"):
        return []
    try:
        output = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=4, check=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout
    except (subprocess.SubprocessError, OSError):
        return []
    gpus = []
    for line in output.splitlines():
        fields = [part.strip() for part in line.rsplit(",", 3)]
        if len(fields) != 4 or not all(v.isdecimal() for v in fields[1:]):
            continue
        name, total, used, load = fields
        gpus.append({"vendor": "nvidia", "name": name, "vram_total_mb": int(total), "vram_used_mb": int(used),
                     "utilization": int(load)})
    return gpus


def _apple_gpus() -> list[dict]:
    if platform.system() != "Darwin" or platform.machine() != "arm64" or Path("/.dockerenv").exists():
        return []
    try:
        from desktop.apple_hardware import gpu_identity, gpu_sample

        identity = gpu_identity()
        if not identity.get("available"):
            return []
        sample = gpu_sample()
        gpu = {
            "vendor": "apple",
            "name": identity["name"],
            "cores": identity.get("cores"),
            "unified_memory": True,
        }
        if sample.get("utilization_pct") is not None:
            gpu["utilization"] = sample["utilization_pct"]
        if sample.get("shared_memory_mb") is not None:
            gpu["shared_memory_mb"] = round(sample["shared_memory_mb"], 1)
        return [gpu]
    except Exception:
        return []


def _mps_available() -> bool:
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        return False
    try:
        import torch

        return bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
    except Exception:
        return False


def _metal_llama_available() -> bool:
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        return False
    import importlib.util

    return importlib.util.find_spec("llama_cpp") is not None


def detect() -> dict:
    memory = psutil.virtual_memory()
    limit = _container_memory_limit()
    config.ensure_dirs()
    disk = shutil.disk_usage(config.DATA)
    gpus = _nvidia_gpus()
    apple_gpus = _apple_gpus() if not gpus else []
    apple_silicon = platform.system() == "Darwin" and platform.machine() == "arm64"
    return {
        "os": f"{platform.system()} {platform.release()}",
        "arch": platform.machine(),
        "in_container": Path("/.dockerenv").exists(),
        "cpu_cores": psutil.cpu_count(logical=False),
        "cpu_threads": os.cpu_count(),
        "ram_total_gb": round(min(memory.total, limit or memory.total) / 2**30, 1),
        "ram_available_gb": round(min(memory.available, limit or memory.available) / 2**30, 1),
        "disk_free_gb": round(disk.free / 2**30, 1),
        "gpus": gpus or apple_gpus,
        "cuda": bool(gpus),
        "mps": _mps_available() if apple_silicon else False,
        "metal_llama": _metal_llama_available() if apple_silicon else False,
        "rocm": Path("/dev/kfd").exists(),
        "apple_silicon": apple_silicon,
    }


def _dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    total = 0
    stack = [path]
    while stack:
        current = stack.pop()
        try:
            with os.scandir(current) as entries:
                for entry in entries:
                    try:
                        if entry.is_symlink():
                            continue
                        if entry.is_dir(follow_symlinks=False):
                            stack.append(Path(entry.path))
                        elif entry.is_file(follow_symlinks=False):
                            total += entry.stat(follow_symlinks=False).st_size
                    except OSError:
                        continue
        except OSError:
            continue
    return total


def storage_usage() -> dict[str, int]:
    """Lightweight byte breakdown of Shadow's local data directories."""
    cache_bytes = _dir_size_bytes(config.DATA / "cache") + _dir_size_bytes(config.DATA / "tmp")
    return {
        "models": _dir_size_bytes(config.MODELS),
        "datasets": _dir_size_bytes(config.DATASETS),
        "checkpoints": _dir_size_bytes(config.CHECKPOINTS),
        "outputs": _dir_size_bytes(config.OUTPUTS),
        "cache": cache_bytes,
    }


@lru_cache(maxsize=1)
def recent_storage(minute: int):
    return storage_usage()


def usage() -> dict:
    memory = psutil.virtual_memory()
    disk = shutil.disk_usage(config.DATA if config.DATA.exists() else ".")
    return {"cpu_percent": psutil.cpu_percent(interval=None), "ram_percent": memory.percent,
            "ram_used_gb": round((memory.total - memory.available) / 2**30, 2),
            "disk_used_percent": round(100 * disk.used / disk.total, 1),
            "gpus": _nvidia_gpus() or _apple_gpus(),
            "storage": recent_storage(int(time.monotonic() // 60))}


def _report_file() -> Path:
    return config.DB_PATH.parent / "worker_hardware.json"


def publish(info: dict) -> None:
    """Called by the worker: it runs the models, so its memory limit and GPU are the ones that count."""
    target = _report_file()
    partial = target.with_suffix(".tmp")
    partial.write_text(json.dumps({"time": time.time(), "hardware": info, "usage": usage()}), encoding="utf-8")
    partial.replace(target)


def from_worker(key: str, max_age: float = 30) -> dict | None:
    try:
        report = json.loads(_report_file().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return report[key] if time.time() - report["time"] < max_age else None


def recommend(info: dict | None = None) -> dict:
    info = info or detect()
    ram = info["ram_total_gb"]
    profile = "professional" if ram >= 30 else "standard" if ram >= 14 else "lite" if ram >= 6 else "ultralite"
    device = "cuda" if info["cuda"] else "cpu"
    return {"profile": profile, "device": device, "compute_type": "int8_float16" if device == "cuda" else "int8",
            "threads": max(1, min(info["cpu_cores"] or 2, 8)),
            "batch_size": 8 if device == "cuda" else 1}
