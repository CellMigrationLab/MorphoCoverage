"""Run independent units of work in worker processes (private).

A unit is anything whose result does not depend on another unit: one analysis
group, one strategy within a group, one replayed acquisition. Every random
choice is either seeded from the unit's identity or drawn by the caller before
the work is handed out, so a unit's result never depends on which process
computed it or in which order; results are returned in input order.
``n_jobs=1`` runs in this process, which is the reference.

What "identical for every ``n_jobs``" means: the same computations on the same
data in the same order. The one difference left is the BLAS thread count.
Workers run BLAS with one thread; this process may run it with several, and a
multithreaded BLAS splits long sums differently, which can change the last
digit of a floating-point result (about 1e-16 relative). With BLAS limited to
one thread in this process too (``OMP_NUM_THREADS=1`` and
``OPENBLAS_NUM_THREADS=1`` before numpy is imported, as the test suite does),
results are bit for bit identical for every ``n_jobs``.

Workers start from a clean process ("forkserver", or "spawn" where that is
unavailable), never as a copy of the caller, so strategies, estimators and
criteria must be picklable from an importable module. A class defined only in
a notebook object or a script's ``__main__`` cannot be rebuilt in a worker; run
it with ``n_jobs=1``, or move it to a module. A script that uses ``n_jobs``
must guard its entry point with ``if __name__ == "__main__":``.

Each worker limits its linear-algebra library to one thread. The matrices of
one unit are small, and a multithreaded BLAS in every worker oversubscribes
the CPUs: on idr0028 the frequency control took 6.8 minutes with BLAS threads
in four workers and 1.8 minutes with one thread each, with identical tables.
A thread count the caller has set in the environment is kept. The worker
server reads these settings once, when the first pool of this process starts
it: they are in this process's environment only while it starts, under a lock,
so other threads and the programs they launch do not find them while the
workers run (#662). Later changes to the environment do not reach the server,
and a server that other code started first keeps that code's settings. Where
there is no server ("spawn", Windows), each worker reads the environment as it
starts, so the settings stay until the last open pool closes.
"""

from __future__ import annotations

import multiprocessing
import multiprocessing.forkserver
import os
import pickle
import sys
import threading
import warnings
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import Executor, Future, ProcessPoolExecutor, ThreadPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import partial
from typing import Any

from ._checks import is_integer
from ._machine import available_cpus

# Units handed to a worker at once, as a share of the units per worker: small
# enough to balance units of unequal cost, large enough that sending the data
# does not dominate many cheap units.
UNITS_PER_WORKER = 4
# Thread-count variables read by the common BLAS/OpenMP builds when they load. Never
# NUMBA_NUM_THREADS: numba reads it at every compilation and raises in this process when it
# changes after its threads started; UMAP, the one step that uses numba, runs on one thread.
_THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)
# This process's environment holds the workers' settings for one holder at a time: the names
# it set, and how many open pools need them.
_ENVIRONMENT = threading.Lock()
_SET: list[str] = []
_HOLDERS = 0
_ALONE = (
    "a worker process stopped, probably because the computer ran out of memory; the rest runs in "
    "one process, which is slower and gives the same results. n_jobs=1 starts that way."
)
# Windows cannot wait for more worker processes than this at once.
_WINDOWS_WORKERS = 61
_BROKEN = (
    "a worker process stopped before returning a result. Either the computer ran out of "
    "memory (each worker holds its own copy of the data: use fewer, or n_jobs=1), or the "
    "worker could not start: a strategy, estimator or criterion whose class is defined in a "
    "notebook cell or a script's __main__, which a worker cannot import, or a script without "
    "an 'if __name__ == \"__main__\":' guard. Then move the class to a module, add the guard, "
    "or use n_jobs=1."
)


def check_n_jobs(n_jobs: int) -> int:
    """The number of worker processes: a positive integer, or -1 for every CPU this process
    may run on (``available_cpus``); at most 61 on Windows, which allows no more.

    Python and numpy integers are accepted alike; booleans are not.
    """
    if not is_integer(n_jobs) or (n_jobs < 1 and n_jobs != -1):
        raise ValueError("n_jobs must be a positive integer, or -1 for every CPU")
    workers = available_cpus() if n_jobs == -1 else int(n_jobs)
    return min(workers, _WINDOWS_WORKERS) if sys.platform == "win32" else workers


@dataclass
class ChosenWorkers:
    """The processes chosen for one run by the package itself; 1 once a worker stopped."""

    n_jobs: int


_CHOSEN: ContextVar[ChosenWorkers | None] = ContextVar("chosen_workers", default=None)


def chosen_workers() -> ChosenWorkers | None:
    """The processes chosen for the run under way (``choose_workers``), or None."""
    return _CHOSEN.get()


@contextmanager
def choose_workers(n_jobs: int) -> Iterator[ChosenWorkers]:
    """A run whose ``n_jobs`` processes nobody asked for: when one of them stops, what was asked
    of it runs in this process instead, with a warning, and so does the rest of the run."""
    token = _CHOSEN.set(ChosenWorkers(n_jobs))
    try:
        yield _CHOSEN.get()
    finally:
        _CHOSEN.reset(token)


@contextmanager
def worker_pool(n_jobs: int) -> Iterator[Executor | None]:
    """A pool of ``n_jobs`` single-threaded worker processes, or None for ``n_jobs=1``.

    One pool can serve several ``map_units`` calls, so workers start once.
    """
    workers = check_n_jobs(n_jobs)
    if workers <= 1:
        yield None
        return
    with _pool_of(workers) as pool:
        yield pool


@contextmanager
def _pool_of(workers: int) -> Iterator[Executor]:
    """A pool of ``workers`` single-threaded worker processes, one or more."""
    context = _context()
    if context.get_start_method() == "forkserver":
        with _one_thread_each():
            multiprocessing.forkserver.ensure_running()
        with ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
            yield pool
        return
    with (
        _one_thread_each(),
        ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool,
    ):
        yield pool


@contextmanager
def _one_thread_each() -> Iterator[None]:
    """This process's environment with one thread for each library the caller set no count
    for, restored when the last holder leaves. This process has already loaded its libraries
    and keeps its own thread count."""
    global _HOLDERS
    with _ENVIRONMENT:
        if _HOLDERS == 0:
            _SET[:] = [name for name in _THREAD_VARIABLES if name not in os.environ]
            os.environ.update(dict.fromkeys(_SET, "1"))
        _HOLDERS += 1
    try:
        yield
    finally:
        with _ENVIRONMENT:
            _HOLDERS -= 1
            if _HOLDERS == 0:
                for name in _SET:
                    os.environ.pop(name, None)


def start_method() -> str:
    """How workers start here: from a server that has imported this package ("forkserver"), or
    each anew ("spawn", Windows)."""
    methods = multiprocessing.get_all_start_methods()
    return "forkserver" if "forkserver" in methods else "spawn"


def _context() -> multiprocessing.context.BaseContext:
    """Workers forked from a clean server that has imported this package once, else spawned.

    The server starts, with the one-thread variables set, the first time a
    pool needs it and then serves every later pool of this process, so workers
    neither inherit this process's threads nor import numpy and pandas anew.
    This package is added to the server's preload list, keeping any modules
    other code has put there.
    """
    if start_method() == "spawn":
        return multiprocessing.get_context("spawn")
    context = multiprocessing.get_context("forkserver")
    server = getattr(multiprocessing.forkserver, "_forkserver", None)
    preload = list(getattr(server, "_preload_modules", None) or [])
    if "morphocoverage" not in preload:
        context.set_forkserver_preload([*preload, "morphocoverage"])
    return context


def map_units(
    function: Callable[..., Any],
    jobs: Sequence[tuple],
    n_jobs: int,
    pool: Executor | None = None,
    done: Callable[[int], None] | None = None,
) -> list[Any]:
    """``[function(*job) for job in jobs]``, in worker processes when ``n_jobs > 1``.

    ``pool`` (from ``worker_pool``) reuses running workers; otherwise a pool
    is opened for this call when there is more than one job. ``done`` is told how many
    results are in, after each one (``_progress.steps``).
    """
    jobs = list(jobs)
    chosen = chosen_workers()
    workers = min(check_n_jobs(n_jobs), len(jobs))
    if workers > 1 and chosen is not None:
        workers = min(workers, chosen.n_jobs)  # 1 once one has stopped
    if workers <= 1:
        return _counted((function(*job) for job in jobs), done)
    chunksize = max(1, len(jobs) // (workers * UNITS_PER_WORKER))
    tasks = [(function, job) for job in jobs]
    try:
        if pool is not None:
            return _counted(pool.map(_call, tasks, chunksize=chunksize), done)
        with worker_pool(workers) as own:
            return _counted(own.map(_call, tasks, chunksize=chunksize), done)
    except BrokenProcessPool as error:  # fallback: warned, then run in this process
        if chosen is None:
            raise RuntimeError(_BROKEN) from error
        warnings.warn(_ALONE, RuntimeWarning, stacklevel=2)
        chosen.n_jobs = 1
    return _counted((function(*job) for job in jobs), done)


def _counted(results: Iterable[Any], done: Callable[[int], None] | None) -> list[Any]:
    """The ``results`` as a list, ``done`` told their number after each one."""
    found = []
    for result in results:
        found.append(result)
        if done is not None:
            done(len(found))
    return found


@contextmanager
def work_beside(n_jobs: int) -> Iterator[Callable[..., Callable[[], Any]]]:
    """A function ``start(function, *args)`` that runs one piece of work in a worker process
    while the caller goes on, and returns how to wait for its result, which raises what the
    work raised and gives the warnings the work gave. This process works too, so it is one of
    the ``n_jobs``, and while it only waits for a result one more worker has its place; with
    ``n_jobs=1`` the work is done in it, at once."""
    workers = check_n_jobs(n_jobs) - 1
    if workers < 1:
        yield at_once
        return
    with _pool_of(workers + 1) as pool, ThreadPoolExecutor(workers + 1) as handing_out:
        yield partial(_start, _Beside(pool, handing_out, workers))


class _Beside:
    """Work handed to ``pool`` in the order started, by the threads of ``handing_out``: at most
    ``places`` pieces run at once, one more while the caller only waits (``resting``). The pool
    starts a process when a piece needs one, so the last one never starts for nothing."""

    def __init__(self, pool: Executor, handing_out: Executor, places: int) -> None:
        self._pool = pool
        self._handing_out = handing_out
        self._places = places
        self._running = 0
        self._changed = threading.Condition()

    def submit(self, copied: bytes) -> Future:
        """The work ``copied`` in line for a place."""
        return self._handing_out.submit(self._run, copied)

    def _run(self, copied: bytes) -> tuple[Any, list[Warning | str]]:
        with self._changed:
            self._changed.wait_for(lambda: self._running < self._places)
            self._running += 1
        try:
            return self._pool.submit(_call_copied, copied).result()
        finally:
            with self._changed:
                self._running -= 1
                self._changed.notify_all()

    @contextmanager
    def resting(self) -> Iterator[None]:
        """One place more meanwhile. Work that took it is finished, not stopped, afterwards."""
        self._add_places(1)
        try:
            yield
        finally:
            self._add_places(-1)

    def _add_places(self, number: int) -> None:
        with self._changed:
            self._places += number
            self._changed.notify_all()


# The worker processes held by work under way beside the caller's own steps.
_BUSY: ContextVar[int] = ContextVar("busy_workers", default=0)


def free_workers(n_jobs: int) -> int:
    """Of ``n_jobs`` processes, those not held by ``one_beside``; at least this one."""
    return max(1, n_jobs - _BUSY.get()) if n_jobs > 0 else n_jobs


@contextmanager
def one_beside(n_jobs: int) -> Iterator[Callable[..., Callable[[], Any]]]:
    """``work_beside`` for one long piece of work, in one of the ``n_jobs`` processes: the
    caller's own steps have the others meanwhile (``free_workers``)."""
    held = check_n_jobs(n_jobs) > 1
    token = _BUSY.set(_BUSY.get() + held)
    try:
        with work_beside(2 if held else 1) as start:
            yield start
    finally:
        _BUSY.reset(token)


def at_once(function: Callable[..., Any], *args: Any) -> Callable[[], Any]:
    """``function(*args)`` done now, in this process, as ``work_beside`` starts it without
    workers."""
    done = function(*args)
    return lambda: done


def _start(beside: _Beside, function: Callable[..., Any], *args: Any) -> Callable[[], Any]:
    """``function(*args)`` started in a worker (``work_beside``)."""
    # Copied now, not by the pool's own thread later: the caller may go on using them.
    copied = pickle.dumps((function, args))
    return partial(_waited, beside, beside.submit(copied), function, args)


def _call_copied(copied: bytes) -> tuple[Any, list[Warning | str]]:
    """The work's result and the warnings it gave, for the caller's own filters."""
    function, args = pickle.loads(copied)
    with warnings.catch_warnings(record=True) as given:
        warnings.simplefilter("always")
        result = function(*args)
    return result, [w.message for w in given]


def _waited(beside: _Beside, future: Future, function: Callable[..., Any], args: tuple) -> Any:
    if not future.done():
        with beside.resting():
            wait([future])
    try:
        result, given = future.result()
    except BrokenProcessPool:  # fallback: done here instead, and said (_alone)
        return _alone(function, args)
    for message in given:
        warnings.warn(message, stacklevel=2)
    return result


def _alone(function: Callable[..., Any], args: tuple) -> Any:
    """``function(*args)`` in this process after a worker stopped, as ``map_units`` does: only
    in a run whose processes the package chose, with one warning a run."""
    chosen = chosen_workers()
    if chosen is None:
        raise RuntimeError(_BROKEN)
    if chosen.n_jobs > 1:
        warnings.warn(_ALONE, RuntimeWarning, stacklevel=2)
        chosen.n_jobs = 1
    return function(*args)


def _call(task: tuple[Callable[..., Any], tuple]) -> Any:
    function, job = task
    return function(*job)
