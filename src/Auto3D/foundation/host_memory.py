"""Stdlib-only host and cgroup memory detection (no psutil dependency)."""

from __future__ import annotations

import ctypes
import os
import re
import subprocess
import sys
from pathlib import Path

_GIB = 1024**3
_CGROUP_UNLIMITED_BYTES = 1 << 60  # cgroup v1 unlimited sentinel (~LLONG_MAX)
_VM_STAT_PAGE_RE = re.compile(r"page size of (\d+) bytes")


def _linux_available_memory_bytes(meminfo: Path = Path("/proc/meminfo")) -> int | None:
    """Parse available RAM from ``/proc/meminfo`` (prefer ``MemAvailable``)."""
    try:
        text = meminfo.read_text()
    except OSError:
        return None
    fields: dict[str, int] = {}
    for line in text.splitlines():
        if ":" not in line:
            continue
        key, rest = line.split(":", 1)
        parts = rest.strip().split()
        if not parts:
            continue
        try:
            fields[key.strip()] = int(parts[0]) * 1024
        except ValueError:
            continue
    if "MemAvailable" in fields:
        return fields["MemAvailable"]
    if "MemFree" in fields:
        return (
            fields["MemFree"]
            + fields.get("Buffers", 0)
            + fields.get("Cached", 0)
            + fields.get("SReclaimable", 0)
        )
    return None


def _darwin_available_memory_bytes() -> int | None:
    """Estimate available RAM on macOS via ``vm_stat``, falling back to ``sysctl``."""
    try:
        out = subprocess.run(
            ["vm_stat"],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        ).stdout
        page_match = _VM_STAT_PAGE_RE.search(out)
        page_size = int(page_match.group(1)) if page_match else 4096
        avail_pages = 0
        wanted = ("Pages free", "Pages inactive", "Pages speculative", "Pages purgeable")
        for line in out.splitlines():
            for label in wanted:
                if line.startswith(label + ":"):
                    num_str = line.split(":", 1)[1].strip().rstrip(".")
                    avail_pages += int(num_str)
        if avail_pages > 0:
            return avail_pages * page_size
    except (OSError, subprocess.SubprocessError, ValueError):
        pass

    try:
        out = subprocess.run(
            ["sysctl", "-n", "hw.memsize"],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        ).stdout
        return int(out.strip())
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def _windows_available_memory_bytes() -> int | None:
    """Query available physical RAM on Windows via ``GlobalMemoryStatusEx``."""
    windll = getattr(ctypes, "windll", None)
    if windll is None:
        return None

    class _MemoryStatusEx(ctypes.Structure):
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

    status = _MemoryStatusEx()
    status.dwLength = ctypes.sizeof(_MemoryStatusEx)
    try:
        if windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return int(status.ullAvailPhys)
    except (AttributeError, OSError):
        return None
    return None


def _sysconf_available_memory_bytes() -> int | None:
    """POSIX ``os.sysconf`` fallback for available or total physical memory."""
    if not hasattr(os, "sysconf"):
        return None
    try:
        page_size = os.sysconf("SC_PAGE_SIZE")
        for key in ("SC_AVPHYS_PAGES", "SC_PHYS_PAGES"):
            try:
                pages = os.sysconf(key)
                if page_size > 0 and pages > 0:
                    return int(page_size * pages)
            except (OSError, ValueError):
                continue
    except (OSError, ValueError):
        return None
    return None


def host_available_memory_bytes() -> int:
    """Return host available physical memory in bytes (minimum 1 GiB fallback)."""
    detected: int | None = None
    if sys.platform.startswith("linux"):
        detected = _linux_available_memory_bytes()
    elif sys.platform == "darwin":
        detected = _darwin_available_memory_bytes()
    elif sys.platform == "win32":
        detected = _windows_available_memory_bytes()

    if detected is None:
        detected = _sysconf_available_memory_bytes()
    return detected if detected is not None and detected > 0 else _GIB


def _read_cgroup_int(path: Path) -> int | None:
    try:
        text = path.read_text().strip()
    except OSError:
        return None
    if text == "max":
        return None
    try:
        value = int(text)
    except ValueError:
        return None
    return value if value >= 0 else None


def _read_cgroup_limit_bytes(path: Path) -> int | None:
    value = _read_cgroup_int(path)
    if value is None or value >= _CGROUP_UNLIMITED_BYTES:
        return None
    return value


def _dir_headroom_bytes(
    cgroup_dir: Path,
    limit_file: str,
    usage_files: tuple[str, ...],
) -> int | None:
    limit = _read_cgroup_limit_bytes(cgroup_dir / limit_file)
    if limit is None:
        return None
    for usage_file in usage_files:
        current = _read_cgroup_int(cgroup_dir / usage_file)
        if current is not None:
            return max(0, limit - current)
    return limit


def _walk_cgroup_headroom_bytes(
    leaf_dir: Path,
    root_dir: Path,
    limit_file: str,
    usage_files: tuple[str, ...],
) -> int | None:
    headrooms: list[int] = []
    cur = leaf_dir
    while True:
        headroom = _dir_headroom_bytes(cur, limit_file, usage_files)
        if headroom is not None:
            headrooms.append(headroom)
        if cur == root_dir or cur.parent == cur:
            break
        cur = cur.parent
    return min(headrooms) if headrooms else None


def _parse_proc_cgroup(proc_path: Path) -> tuple[str | None, str | None]:
    try:
        content = proc_path.read_text()
    except OSError:
        return None, None

    v2_path: str | None = None
    v1_path: str | None = None
    for line in content.splitlines():
        parts = line.strip().split(":", 2)
        if len(parts) != 3:
            continue
        hid, controllers, cg_path = parts
        if any(seg == ".." for seg in cg_path.split("/")):
            continue
        if hid == "0" and controllers == "":
            v2_path = cg_path
        elif "memory" in controllers.split(","):
            v1_path = cg_path
    return v2_path, v1_path


def cgroup_memory_headroom_bytes(
    cgroup_proc: Path = Path("/proc/self/cgroup"),
    cgroup_root: Path = Path("/sys/fs/cgroup"),
) -> int | None:
    """Return effective cgroup v2/v1 memory headroom in bytes, or ``None`` if unconfined."""
    v2_path, v1_path = _parse_proc_cgroup(cgroup_proc)
    if v2_path is not None:
        rel = v2_path.lstrip("/")
        leaf = cgroup_root / rel if rel else cgroup_root
        headroom = _walk_cgroup_headroom_bytes(leaf, cgroup_root, "memory.max", ("memory.current",))
        if headroom is not None:
            return headroom

    if v1_path is not None:
        rel = v1_path.lstrip("/")
        v1_root = cgroup_root / "memory"
        leaf = v1_root / rel if rel else v1_root
        headroom = _walk_cgroup_headroom_bytes(
            leaf,
            v1_root,
            "memory.limit_in_bytes",
            ("memory.usage_in_bytes", "memory.current"),
        )
        if headroom is not None:
            return headroom

    top_v2 = _dir_headroom_bytes(cgroup_root, "memory.max", ("memory.current",))
    if top_v2 is not None:
        return top_v2

    return _dir_headroom_bytes(
        cgroup_root / "memory",
        "memory.limit_in_bytes",
        ("memory.usage_in_bytes", "memory.current"),
    )


def available_memory_gb(
    *,
    cgroup_proc: Path = Path("/proc/self/cgroup"),
    cgroup_root: Path = Path("/sys/fs/cgroup"),
) -> tuple[int, str]:
    """Return ``(memory_gb, source)`` as ``min(host, cgroup)`` floored at 1 GB."""
    host_bytes = host_available_memory_bytes()
    cgroup_bytes = cgroup_memory_headroom_bytes(
        cgroup_proc=cgroup_proc,
        cgroup_root=cgroup_root,
    )
    if cgroup_bytes is not None and cgroup_bytes < host_bytes:
        raw_gb = cgroup_bytes // _GIB
        floored = " (floored to 1 GB)" if raw_gb < 1 else ""
        return (
            max(1, raw_gb),
            f"cgroup limit ({raw_gb} GB < host {host_bytes // _GIB} GB){floored}",
        )

    raw_gb = host_bytes // _GIB
    floored = " (floored to 1 GB)" if raw_gb < 1 else ""
    return max(1, raw_gb), f"host available memory ({raw_gb} GB){floored}"
