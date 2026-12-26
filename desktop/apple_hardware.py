"""Sample Apple Silicon host memory and GPU counters without child processes."""
from __future__ import annotations

import ctypes as c
import platform
import plistlib
import sys
from functools import lru_cache


def is_apple_silicon() -> bool:
    return sys.platform == "darwin" and platform.machine() == "arm64"


@lru_cache(maxsize=1)
def _frameworks():
    try:
        io = c.CDLL("/System/Library/Frameworks/IOKit.framework/IOKit")
        cf = c.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
        for lib, name, result_type, args in (
            (io, "IOServiceMatching", c.c_void_p, (c.c_char_p,)),
            (io, "IOServiceGetMatchingService", c.c_uint, (c.c_uint, c.c_void_p)),
            (io, "IORegistryEntryCreateCFProperty", c.c_void_p, (c.c_uint, c.c_void_p, c.c_void_p, c.c_uint)),
            (io, "IOObjectRelease", c.c_int, (c.c_uint,)),
            (cf, "CFStringCreateWithCString", c.c_void_p, (c.c_void_p, c.c_char_p, c.c_uint)),
            (cf, "CFPropertyListCreateData", c.c_void_p, (c.c_void_p, c.c_void_p, c.c_long, c.c_ulong, c.c_void_p)),
            (cf, "CFDataGetBytePtr", c.c_void_p, (c.c_void_p,)),
            (cf, "CFDataGetLength", c.c_long, (c.c_void_p,)),
            (cf, "CFRelease", None, (c.c_void_p,)),
        ):
            function = getattr(lib, name)
            function.restype = result_type
            function.argtypes = args
    except (OSError, AttributeError):
        return None
    return io, cf


def _read_gpu_properties(*names: str) -> dict:
    frameworks = _frameworks()
    if not frameworks:
        return {}
    io, cf = frameworks
    matching = io.IOServiceMatching(b"IOAccelerator")
    if not matching:
        return {}
    service = io.IOServiceGetMatchingService(0, matching)  # consumes the matching dictionary
    if not service:
        return {}
    properties = {}
    try:
        for name in names:
            key = cf.CFStringCreateWithCString(None, name.encode(), 0x08000100)  # UTF-8
            if not key:
                continue
            try:
                value = io.IORegistryEntryCreateCFProperty(service, key, None, 0)
            finally:
                cf.CFRelease(key)
            if not value:
                continue
            try:
                data = cf.CFPropertyListCreateData(None, value, 200, 0, None)  # binary plist
                if data:
                    try:
                        contents = c.string_at(cf.CFDataGetBytePtr(data), cf.CFDataGetLength(data))
                        properties[name] = plistlib.loads(contents)
                    except (ValueError, plistlib.InvalidFileException):
                        pass
                    finally:
                        cf.CFRelease(data)
            finally:
                cf.CFRelease(value)
    finally:
        io.IOObjectRelease(service)
    return properties


def gpu_identity() -> dict:
    if not is_apple_silicon():
        return {}
    properties = _read_gpu_properties("model", "gpu-core-count")
    name = properties.get("model")
    if isinstance(name, bytes):
        name = name.decode("utf-8", errors="replace").rstrip("\0")
    if not name:
        return {}
    return {
        "available": True,
        "name": str(name),
        "vendor": "apple",
        "cores": properties.get("gpu-core-count"),
        "unified_memory": True,
    }


def gpu_sample() -> dict:
    stats = _read_gpu_properties("PerformanceStatistics").get("PerformanceStatistics") or {}
    percent = stats.get("Device Utilization %")
    shared_bytes = stats.get("In use system memory")
    return {
        "utilization_pct": percent if isinstance(percent, (int, float)) and 0 <= percent <= 100 else None,
        "shared_memory_mb": shared_bytes / 2**20 if isinstance(shared_bytes, int) and shared_bytes >= 0 else None,
    }


def host_usage() -> dict:
    try:
        import psutil
    except ImportError:
        return {}
    memory = psutil.virtual_memory()
    # Darwin's psutil `used` is active+wired. Subtract available from total
    # to include compressed memory and keep usage and percent consistent.
    return {
        "cpu_percent": psutil.cpu_percent(interval=0.1),
        "cpu_cores": psutil.cpu_count(logical=False),
        "used_gib": (memory.total - memory.available) / 2**30,
        "total_gib": memory.total / 2**30,
    }
