"""What this process may use of the computer, and whether it may start others (private).

The CPUs and memory a cluster job, a container or a system service was given are often fewer
than the computer holds; reading them here keeps a default number of worker processes within them.
"""

from __future__ import annotations

import ast
import ctypes
import multiprocessing
import os
import pickle
import sys
import threading
from collections.abc import Iterator
from pathlib import Path

_CGROUPS = Path("/sys/fs/cgroup")
_OWN_CGROUPS = Path("/proc/self/cgroup")
# Taken as free where the system does not say.
UNKNOWN_MEMORY = 4 * 1024**3


def available_cpus() -> int:
    """The CPUs this process may run on: its affinity (a cluster job's allocation, ``taskset``,
    a container's CPU set) where the system reports it, else every CPU of the machine; no more
    than a CPU quota allows (a container's or a service's, on Linux)."""
    if hasattr(os, "sched_getaffinity"):  # Linux
        cpus = len(os.sched_getaffinity(0)) or 1
    else:
        cpus = os.cpu_count() or 1
    for quota in _quotas():
        cpus = min(cpus, max(1, int(quota)))
    return cpus


def available_memory() -> int:
    """The bytes this process and its workers can still take without swapping, roughly: what
    the system calls available, no more than a memory limit leaves (Linux); on macOS, which
    does not say simply, half of the computer's memory."""
    if sys.platform == "win32":
        return _windows_memory()
    free = [limit - used for limit, used in _memory_limits()]
    meminfo = _numbers(Path("/proc/meminfo"))
    if "MemAvailable:" in meminfo:
        free.append(meminfo["MemAvailable:"] * 1024)
    if free:
        return max(0, min(free))
    try:
        return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") // 2
    except (AttributeError, OSError, ValueError):  # fallback: a system that does not say
        return UNKNOWN_MEMORY


def workers_start_safely(*sent: object) -> bool:
    """Whether worker processes can start here, and rebuild ``sent``, without the caller having
    arranged for it: not from a worker, not from a script's line outside its ``if __name__ ==
    "__main__":`` guard (each worker runs that line again), not from another thread than the main
    one (once the script's last line has run, Python starts no more work for it), and not with a
    class or function defined in a notebook cell or script, which a worker cannot import."""
    if multiprocessing.parent_process() is not None:
        return False
    if threading.current_thread() is not threading.main_thread():
        return False
    try:
        if b"__main__" in pickle.dumps(sent):
            return False
        main = sys.modules["__main__"]
        script = getattr(main, "__file__", None)
        started = getattr(getattr(main, "__spec__", None), "name", "")
        if script is None or started.split(".")[-1] == "__main__":
            return True  # a notebook, or python -m package: workers do not run it again
        return _under_the_guard(Path(script), vars(main))
    # fallback: what cannot be pickled or read runs in this process
    except (pickle.PicklingError, AttributeError, TypeError, OSError, SyntaxError, ValueError):
        return False


def _under_the_guard(script: Path, names: dict) -> bool:
    """Whether the main thread is now running a line of ``script`` under its guard."""
    frame = sys._current_frames().get(threading.main_thread().ident)
    while frame is not None and not (
        frame.f_globals is names and frame.f_code.co_name == "<module>"
    ):
        frame = frame.f_back
    if frame is None:
        return False
    return any(
        node.body[0].lineno <= frame.f_lineno <= node.body[-1].end_lineno
        for node in ast.parse(script.read_bytes()).body
        if isinstance(node, ast.If) and _is_guard(node.test)
    )


def _is_guard(test: ast.expr) -> bool:
    """Whether ``test`` is ``__name__ == "__main__"``, either way round."""
    if not (isinstance(test, ast.Compare) and len(test.ops) == 1):
        return False
    sides = {ast.unparse(test.left), ast.unparse(test.comparators[0])}
    return isinstance(test.ops[0], ast.Eq) and sides == {"__name__", "'__main__'"}


def _own_groups(controller: str) -> Iterator[Path]:
    """The control-group folders this process is in, its own first, then those above it, for
    ``controller`` ("cpu" or "memory"); none outside Linux."""
    try:
        lines = _OWN_CGROUPS.read_text(encoding="utf-8").splitlines()
    except OSError:  # fallback: no control groups on this system
        return
    for line in lines:
        _, controllers, inside = line.split(":", 2)
        if controllers and controller not in controllers.split(","):
            continue
        root = _CGROUPS / controller if controllers else _CGROUPS
        folder = root / inside.strip("/")
        # A container often sees its own group as the root: the folder named may not exist.
        yield from (f for f in (folder, *folder.parents) if f.is_relative_to(root))


def _quotas() -> Iterator[float]:
    """The CPUs each control group above this process allows (version 2, then version 1)."""
    for folder in _own_groups("cpu"):
        for quota, period in (
            _words(folder / "cpu.max"),
            _words(folder / "cpu.cfs_quota_us") + _words(folder / "cpu.cfs_period_us"),
        ):
            if quota.isdigit() and period.isdigit() and int(period):
                yield int(quota) / int(period)


def _memory_limits() -> Iterator[tuple[int, int]]:
    """Each memory limit above this process, and what is used of it; files kept in memory only
    to be read again sooner are not counted as used."""
    for folder in _own_groups("memory"):
        for limit, used, cache in (
            ("memory.max", "memory.current", "inactive_file"),
            ("memory.limit_in_bytes", "memory.usage_in_bytes", "total_inactive_file"),
        ):
            most, now = _words(folder / limit)[0], _words(folder / used)[0]
            if most.isdigit() and now.isdigit():
                kept = _numbers(folder / "memory.stat").get(cache, 0)
                yield int(most), int(now) - kept


def _words(path: Path) -> list[str]:
    """The words of a one-line system file; one or two empty ones when it is not there."""
    try:
        return path.read_text(encoding="utf-8").split() or [""]
    except OSError:  # fallback: this system has no such file
        return ["", ""] if path.name == "cpu.max" else [""]


def _numbers(path: Path) -> dict[str, int]:
    """A system file of ``name number`` lines; empty when it is not there."""
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:  # fallback: this system has no such file
        return {}
    pairs = [line.split()[:2] for line in lines]
    return {p[0]: int(p[1]) for p in pairs if len(p) == 2 and p[1].isdigit()}


def _windows_memory() -> int:
    """Windows' own figure for the memory still available."""

    class Status(ctypes.Structure):
        _fields_ = [
            ("length", ctypes.c_ulong),
            ("load", ctypes.c_ulong),
            *(
                (name, ctypes.c_ulonglong)
                for name in ("total", "available", "a", "b", "c", "d", "e")
            ),
        ]

    status = Status(length=ctypes.sizeof(Status))
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return UNKNOWN_MEMORY
    return int(status.available)
