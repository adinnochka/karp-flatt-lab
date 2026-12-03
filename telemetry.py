import ctypes
import hashlib
import json
import os
import socket
import time
from pathlib import Path

try:
    import resource
except ImportError:
    resource = None

STUDENT_ID = "230107064"


def get_machine_seed_hex() -> str:
    """SHA-256 привязка к hostname, username и студенческому ID."""
    try:
        user = os.getlogin()
    except OSError:
        user = os.environ.get("USER") or os.environ.get("USERNAME") or "student"
    node = os.uname().nodename if hasattr(os, "uname") else socket.gethostname()
    raw = f"{node}:{user}:{STUDENT_ID}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def get_worker_seed(worker_id: int) -> int:
    base_hex = get_machine_seed_hex()
    digest = hashlib.sha256(f"{base_hex}:{worker_id}".encode("utf-8")).hexdigest()
    return int(digest[:16], 16)


def _get_windows_rusage() -> dict:
    kernel32 = ctypes.windll.kernel32
    psapi = ctypes.windll.psapi
    handle = kernel32.GetCurrentProcess()

    creation = ctypes.c_uint64()
    exit_t = ctypes.c_uint64()
    kernel_t = ctypes.c_uint64()
    user_t = ctypes.c_uint64()
    kernel32.GetProcessTimes(
        handle,
        ctypes.byref(creation),
        ctypes.byref(exit_t),
        ctypes.byref(kernel_t),
        ctypes.byref(user_t),
    )

    class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("cb", ctypes.c_ulong),
            ("PageFaultCount", ctypes.c_ulong),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    pmc = PROCESS_MEMORY_COUNTERS()
    pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
    psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb)

    return {
        "ru_utime": round(user_t.value / 1e7, 6),
        "ru_stime": round(kernel_t.value / 1e7, 6),
        "ru_maxrss": pmc.PeakWorkingSetSize // 1024,
        "ru_nvcsw": 0,
        "ru_nivcsw": 0,
    }


def get_rusage_self() -> dict:
    if resource is None:
        return _get_windows_rusage()
    ru = resource.getrusage(resource.RUSAGE_SELF)
    return {
        "ru_utime": round(ru.ru_utime, 6),
        "ru_stime": round(ru.ru_stime, 6),
        "ru_maxrss": ru.ru_maxrss,
        "ru_nvcsw": ru.ru_nvcsw,
        "ru_nivcsw": ru.ru_nivcsw,
    }


def compute_karp_flatt_metrics(p: int, t1_s: float, tp_s: float) -> dict:
    """Расчёт S(p) = T1 / Tp, E(p) = S(p) / p и e(p) = (p*Tp - T1) / (T1*(p - 1))."""
    speedup = (t1_s / tp_s) if (t1_s > 0 and tp_s > 0) else 0.0
    efficiency = (speedup / p) if p > 0 else 0.0
    if p > 1 and t1_s > 0:
        e_kf = (p * tp_s - t1_s) / (t1_s * (p - 1))
    else:
        e_kf = 0.0
    return {
        "S_p": round(speedup, 6),
        "E_p": round(efficiency, 6),
        "e_p": round(e_kf, 6),
    }


def append_jsonl(filepath: str, record: dict) -> None:
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
        f.flush()
        os.fsync(f.fileno())