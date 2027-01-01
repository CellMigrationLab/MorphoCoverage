"""Worker processes change where work runs, never what it returns.

Every entry point with ``n_jobs`` must give the same results, in the same
order, as the serial reference, apart from time measurements. Strategies are
run apart across processes and put back in the order of one joint replay.
"""

import multiprocessing
import os
import subprocess
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from importlib.machinery import ModuleSpec
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from contract_registry import (
    POPULATION,
    STRATEGIES_UNDER_CONTRACT,
    STRATEGY_IDS,
    replay,
    without_timing,
)
from scenarios import FEATURE_COLS, ORDER_COL, SCENARIOS

from morphocoverage import (
    FixedFOVStrategy,
    ScalarPrecisionStrategy,
    _machine,
    _parallel,
    run_strategies,
)
from morphocoverage._machine import workers_start_safely
from morphocoverage._parallel import (
    check_n_jobs,
    choose_workers,
    free_workers,
    map_units,
    one_beside,
    work_beside,
    worker_pool,
)
from morphocoverage.benchmark import AcquisitionOrder
from morphocoverage.outcomes import RelativeMeanError
from morphocoverage.retrospective import OutcomeCriterion, replay_acquisitions
from morphocoverage.sequential import _strategy_units
from morphocoverage.workflows import Setup, _setup_parts, report
from morphocoverage.workflows._setup_parts import (
    own_workers,
    planning_jobs,
    report_jobs,
    workers_for,
)


def _square(x, y):
    return x * x + y


def test_map_units_keeps_input_order_and_checks_n_jobs():
    jobs = [(i, 1) for i in range(23)]
    expected = [i * i + 1 for i in range(23)]
    assert map_units(_square, jobs, 1) == expected
    assert map_units(_square, jobs, 3) == expected
    assert map_units(_square, [], 3) == []
    assert check_n_jobs(-1) >= 1
    for bad in (0, -2, 1.5, True):
        with pytest.raises(ValueError, match="n_jobs"):
            check_n_jobs(bad)


def test_every_cpu_means_those_this_process_may_run_on(monkeypatch):
    """A cluster job given 2 of 64 CPUs runs 2 workers, not 64 (#662)."""
    monkeypatch.setattr(os, "cpu_count", lambda: 64)
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {3, 5}, raising=False)
    assert check_n_jobs(-1) == 2
    monkeypatch.delattr(os, "sched_getaffinity")  # macOS, Windows
    assert check_n_jobs(-1) == 64


def _thread_settings(_):
    time.sleep(0.05)
    return {name: os.environ.get(name) for name in _parallel._THREAD_VARIABLES}


@pytest.mark.skipif(
    "forkserver" not in multiprocessing.get_all_start_methods(), reason="needs a worker server"
)
def test_the_callers_environment_is_its_own_while_the_workers_run(monkeypatch):
    """The workers' one-thread settings were left in the caller's environment while the pool
    was open, where other threads and the programs they launch read them (#662)."""
    for name in _parallel._THREAD_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    before = dict(os.environ)
    # A fresh server: one an earlier test started keeps the settings it was started with.
    multiprocessing.forkserver._forkserver._stop()
    with worker_pool(2) as pool:
        waiting = [pool.submit(_thread_settings, i) for i in range(4)]
        assert dict(os.environ) == before
        for done in waiting:
            assert set(done.result().values()) == {"1"}
    assert dict(os.environ) == before


def test_settings_held_twice_are_restored_by_the_last_holder(monkeypatch):
    """Where every worker reads the environment (no server), a pool that closes first leaves
    the settings the other still needs, and a count the caller set is never changed."""
    for name in _parallel._THREAD_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OMP_NUM_THREADS", "3")
    before = dict(os.environ)
    first, second = _parallel._one_thread_each(), _parallel._one_thread_each()
    first.__enter__()
    second.__enter__()
    first.__exit__(None, None, None)
    assert os.environ["OPENBLAS_NUM_THREADS"] == "1"
    assert os.environ["OMP_NUM_THREADS"] == "3"
    second.__exit__(None, None, None)
    assert dict(os.environ) == before


def test_every_strategy_gives_identical_results_in_worker_processes():
    scenario = SCENARIOS["condition_repeat_groups"]()
    strategies = list(STRATEGIES_UNDER_CONTRACT)

    def run(n_jobs):
        results = run_strategies(
            scenario.objects,
            fovs=scenario.fovs,
            strategies=strategies,
            feature_cols=list(FEATURE_COLS),
            objective=POPULATION,
            n_jobs=n_jobs,
        )
        return [result.without_timing() for result in results]

    serial = run(1)
    assert len(serial) == 4 * len(strategies)
    assert run(3) == serial


def test_strategies_go_apart_only_when_runs_cannot_occupy_every_worker():
    strategies = [FixedFOVStrategy(3), FixedFOVStrategy(6)]
    assert _strategy_units(strategies, 1, 1) == [strategies]
    assert _strategy_units(strategies, 4, 4) == [strategies]
    assert _strategy_units(strategies, 4, 3) == [[s] for s in strategies]


# condition_repeat_groups has 4 analysis groups: 2 workers replay whole groups,
# 6 workers replay every strategy apart.
@pytest.mark.parametrize("n_jobs", [2, 6], ids=["strategies_together", "strategies_apart"])
@pytest.mark.parametrize("incremental", [False, True])
def test_prefix_replay_is_identical_in_worker_processes(incremental, n_jobs):
    scenario = SCENARIOS["condition_repeat_groups"]()
    strategies = STRATEGIES_UNDER_CONTRACT[::3]
    serial = without_timing(replay(scenario, strategies, incremental=incremental, min_fovs=2))
    parallel = without_timing(
        replay(scenario, strategies, incremental=incremental, min_fovs=2, n_jobs=n_jobs)
    )
    assert parallel == serial
    # Strategy order within each step is that of the serial joint replay.
    names = [STRATEGY_IDS[i] for i in range(0, len(STRATEGY_IDS), 3)]
    assert [item.result.strategy for item in serial[: len(names)]] == names


# 4 groups x 2 splits x 1 order = 8 runs: 3 workers replay whole groups, 6
# workers single runs, 9 workers every strategy of every run apart.
@pytest.mark.parametrize("n_jobs", [3, 6, 9], ids=["groups", "runs", "strategies_apart"])
def test_acquisition_replay_tables_are_identical_in_worker_processes(n_jobs):
    scenario = SCENARIOS["condition_repeat_groups"]()
    criterion = OutcomeCriterion(RelativeMeanError("feature_a"), 0.05, "lower_is_better")
    settings = {
        "feature_cols": list(FEATURE_COLS),
        "strategies": [
            FixedFOVStrategy(3),
            ScalarPrecisionStrategy("feature_a", 0.05, "fov", "point"),
            FixedFOVStrategy(6),
        ],
        "criteria": [criterion],
        "objective": POPULATION,
        "reservoir_fraction": 0.3,
        "acquisition_order_col": ORDER_COL,
        "n_splits": 2,
        "min_fovs": 2,
        "incremental": True,
        "orders": [AcquisitionOrder.recorded()],
    }
    one = replay_acquisitions(scenario.objects, scenario.fovs, **settings)
    two = replay_acquisitions(scenario.objects, scenario.fovs, **settings, n_jobs=n_jobs)
    for name in ("decisions", "outcomes", "streams", "paths"):
        pd.testing.assert_frame_equal(getattr(one, name), getattr(two, name))


# --- The processes of a report, when none are asked for --------------------------

SETUP = Setup(readout="area", control={"condition": "ctrl"})
GIB = 1024**3


class _LocalRule:
    """Stands for a rule defined in a notebook cell."""


@pytest.fixture
def machine(monkeypatch):
    """A computer with the CPUs and free memory asked for, where workers can start."""

    def given(cpus=8, memory=64 * GIB, method="forkserver", safe=True):
        for name, value in (
            ("available_cpus", cpus),
            ("available_memory", memory),
            ("start_method", method),
        ):
            monkeypatch.setattr(_setup_parts, name, lambda value=value: value)
        monkeypatch.setattr(_setup_parts, "workers_start_safely", lambda *_: safe)

    return given


def _table(rows, columns=1, fields=0):
    return pd.DataFrame(np.zeros((rows, columns))), pd.DataFrame(np.zeros((fields, 1)))


def test_a_report_uses_every_cpu_but_one_and_planning_one(machine):
    assert SETUP.n_jobs == 0 and planning_jobs(SETUP) == 1
    for cpus, expected in ((8, 7), (2, 1), (1, 1)):
        machine(cpus)
        assert workers_for(SETUP, *_table(50_000)) == expected
    given = replace(SETUP, n_jobs=3)  # as given, whatever the table and the computer
    machine(1, memory=0, safe=False)
    assert workers_for(given, *_table(1)) == report_jobs(given) == planning_jobs(given) == 3
    assert workers_for(SETUP, *_table(50_000)) == 1


def test_the_processes_fit_in_the_memory_and_a_small_table_gets_one(machine):
    table = _table(90_000, 300)  # 206 MiB: a worker is given four times that, and its own 200
    for memory, expected in ((64 * GIB, 31), (8 * GIB, 8), (GIB, 1), (0, 1)):
        machine(32, memory)
        assert workers_for(SETUP, *table) == expected
    machine(32, 8 * GIB)
    assert workers_for(SETUP, *table, table[0]) == 4  # another feature table is copied too
    for method, small in (("forkserver", 10_000), ("spawn", 30_000)):
        machine(8, method=method)
        sizes = ((small - 1, 0), (small, 0), (99, small // 100 - 1), (0, small // 100))
        tables = [_table(rows, fields=fields) for rows, fields in sizes]  # a field counts as 100
        assert [workers_for(SETUP, *table) for table in tables] == [1, 7, 1, 7]


def test_text_columns_count_with_their_letters(machine):
    objects, fovs = _table(90_000, 10)
    named = objects.assign(image=pd.Series(["plate_1/" + "x" * 992] * 90_000, dtype=object))
    machine(32, 8 * GIB)
    assert workers_for(SETUP, objects, fovs) > 15
    assert workers_for(SETUP, named, fovs) == 13  # 90 MiB of names, four times: 8 GiB / 590 MiB


def test_the_processes_are_chosen_once_for_a_run_and_never_outside_one(machine):
    machine(8)
    assert report_jobs(SETUP) == 1
    with own_workers(SETUP, *_table(50_000)) as outer:
        machine(2)
        with own_workers(SETUP, *_table(50_000)) as inner:
            assert inner is outer and report_jobs(SETUP) == outer.n_jobs == 7
    assert report_jobs(SETUP) == 1


def test_a_wrong_table_is_refused_in_the_reports_own_words(machine):
    # Choosing the processes reads the tables first: it leaves what is wrong to the report.
    machine(8)
    given = replace(SETUP, n_jobs=1)
    objects = pd.DataFrame({"condition": ["ctrl"], "image_file": ["a"], "area": [1.0]})
    fovs = objects[["condition", "image_file"]]
    for wrong in (
        {"fovs": [1, 2]},
        {"objects": None, "fovs": None},
        {"objects": None},
        {"objects": [1, 2]},
        {"feature_tables": ["not by name"]},
        {"feature_tables": {"DINO": None}},
        {"feature_tables": {"DINO": (None, "explainable")}},
    ):
        said = []
        for setup in (SETUP, given):
            call = {"objects": objects, "fovs": fovs, "setup": setup, **wrong}
            with pytest.raises((ValueError, TypeError, AttributeError)) as refused:
                report(**call)
            said.append(str(refused.value))
        assert said[0] == said[1]


def _dies_in_a_worker(value):
    if multiprocessing.parent_process() is not None:
        os._exit(1)
    return -value


def test_a_worker_that_dies_leaves_the_run_to_one_process():
    jobs = [(1,), (2,), (3,)]
    with pytest.raises(RuntimeError, match="out of memory.*notebook"):
        map_units(_dies_in_a_worker, jobs, 2)  # asked for: said, never replaced
    with choose_workers(2) as chosen:
        with pytest.warns(RuntimeWarning, match="memory.*one process"):
            assert map_units(_dies_in_a_worker, jobs, chosen.n_jobs) == [-1, -2, -3]
        assert chosen.n_jobs == 1
        with worker_pool(2) as pool:  # a step whose pool was open already: not said again
            assert map_units(_dies_in_a_worker, jobs, 2, pool) == [-1, -2, -3]


def _first_of(values):
    warnings.warn("said by the work", UserWarning, stacklevel=1)
    return values[0], multiprocessing.parent_process() is not None


@pytest.mark.parametrize("n_jobs", [1, 2])
def test_work_beside_the_caller_gives_its_result_warnings_and_errors(n_jobs):
    values = [1, 2]
    with work_beside(n_jobs) as start:
        with warnings.catch_warnings(record=True) as given:
            warnings.simplefilter("always")
            wait = start(_first_of, values)
            values[0] = 99  # the caller goes on: the work has its own copy
            assert wait() == (1, n_jobs > 1)
        assert [str(w.message) for w in given] == ["said by the work"]
        with pytest.raises(IndexError), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            start(_first_of, [])()


def _marked(folder, i):
    """Marks its start in ``folder``, then works until ``go`` is there."""
    (folder / f"started_{i}").touch()
    until = time.monotonic() + 60
    while not (folder / "go").exists() and time.monotonic() < until:
        time.sleep(0.01)
    return i, os.getpid()


def _started(folder, number):
    """How many pieces started, once ``number`` have and any other had time to."""
    until = time.monotonic() + 60
    while len(list(folder.glob("started_*"))) < number and time.monotonic() < until:
        time.sleep(0.01)
    time.sleep(0.3)
    return len(list(folder.glob("started_*")))


def test_work_beside_counts_this_process_among_those_asked_for(tmp_path):
    """This process works too: with one worker more, a number the user set was exceeded. While
    it only waits, one more worker has its place, and the results are those asked for."""
    with work_beside(3) as start, ThreadPoolExecutor(1) as watching:
        waits = [start(_marked, tmp_path, i) for i in range(8)]
        assert _started(tmp_path, 2) == 2
        beside = watching.submit(_started, tmp_path, 3)
        beside.add_done_callback(lambda _: (tmp_path / "go").touch())
        found = [wait() for wait in waits]
    assert beside.result() == 3
    assert [i for i, _ in found] == list(range(8))
    workers = {process for _, process in found}
    assert os.getpid() not in workers and len(workers) <= 3


def test_work_beside_is_done_here_when_its_worker_dies():
    with work_beside(2) as start, pytest.raises(RuntimeError, match="out of memory"):
        start(_dies_in_a_worker, 1)()  # processes asked for: said, never replaced
    with choose_workers(2) as chosen, work_beside(2) as start:
        with pytest.warns(RuntimeWarning, match="memory.*one process"):
            assert start(_dies_in_a_worker, 1)() == -1
        assert chosen.n_jobs == 1
        assert start(_dies_in_a_worker, 2)() == -2  # the pool is broken: not said again


def test_one_step_beside_the_others_takes_one_of_their_processes():
    assert free_workers(3) == 3
    with one_beside(3) as start:
        assert free_workers(3) == 2 and start(_square, 2, 1)() == _square(2, 1)
    with one_beside(1):  # nothing beside: done here
        assert free_workers(1) == 1
    assert free_workers(3) == 3


def test_windows_gets_no_more_processes_than_it_can_wait_for(monkeypatch):
    monkeypatch.setattr(_parallel, "available_cpus", lambda: 128)
    assert check_n_jobs(-1) == 128
    monkeypatch.setattr(_parallel.sys, "platform", "win32")
    assert check_n_jobs(-1) == check_n_jobs(80) == 61 and check_n_jobs(4) == 4


def test_workers_start_only_where_they_can(monkeypatch):
    main = sys.modules["__main__"]
    monkeypatch.setattr(main, "__spec__", None, raising=False)
    monkeypatch.delattr(main, "__file__", raising=False)  # a notebook, or the prompt
    assert workers_start_safely("area")
    monkeypatch.setattr(_LocalRule, "__module__", "__main__")
    monkeypatch.setattr(main, "_LocalRule", _LocalRule, raising=False)
    assert not workers_start_safely(_LocalRule())
    monkeypatch.setattr(main, "__file__", "morphocoverage.exe/__main__.py", raising=False)
    assert not workers_start_safely("area")  # not a file to read
    monkeypatch.setattr(main, "__spec__", ModuleSpec("__main__", None), raising=False)
    assert workers_start_safely("area")
    assert map_units(workers_start_safely, [("area",)] * 2, 2) == [False, False]  # in a worker


CALL = "print(workers_start_safely('area'), map_units(abs, [(-1,), (-2,)], 1))"


@pytest.mark.parametrize(
    ("lines", "safe"),
    [
        (['if __name__ == "__main__":', f"    {CALL}"], True),
        (["if '__main__' == __name__:", "    def main():", f"        {CALL}", "    main()"], True),
        ([CALL], False),
        (["# no __main__ guard here", CALL], False),
        (['if __name__ == "__main__":', "    pass", CALL], False),
        (['if __name__ != "__main__":', "    pass", "else:", f"    {CALL}"], False),
        ([f"def main():\n    {CALL}", 'if __name__ == "__main__":', "    main()"], True),
        (
            [
                f"def go():\n    {CALL}",
                'if __name__ == "__main__":',
                "    import threading",
                "    threading.Thread(target=go).start()",
            ],
            False,
        ),
    ],
    ids=["guarded", "reversed", "none", "comment", "outside", "other test", "function", "thread"],
)
def test_a_script_gets_workers_only_from_under_its_guard(tmp_path, lines, safe):
    script = tmp_path / "script.py"
    imports = [
        "from morphocoverage._machine import workers_start_safely",
        "from morphocoverage._parallel import map_units",
    ]
    script.write_text("\n".join([*imports, *lines]))
    source = str(Path(_parallel.__file__).parents[1])
    done = subprocess.run(
        [sys.executable, script],
        env={**os.environ, "PYTHONPATH": source},
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert done.stdout.strip() == f"{safe} [1, 2]", done.stderr


@pytest.mark.parametrize("version", [1, 2])
def test_a_quota_and_a_memory_limit_are_respected(monkeypatch, tmp_path, version):
    own, groups = tmp_path / "cgroup", tmp_path / "groups"
    monkeypatch.setattr(_machine, "_CGROUPS", groups)
    monkeypatch.setattr(_machine, "_OWN_CGROUPS", own)
    monkeypatch.setattr(_machine.os, "sched_getaffinity", lambda _: set(range(8)), raising=False)
    assert _machine.available_cpus() == 8  # no control groups
    files = {
        1: {
            "cpu/a/cpu.cfs_quota_us": "250000",
            "cpu/a/cpu.cfs_period_us": "100000",
            "cpu/a/b/cpu.cfs_quota_us": "-1",
            "memory/a/memory.limit_in_bytes": "3000",
            "memory/a/memory.usage_in_bytes": "2000",
            "memory/a/memory.stat": "total_inactive_file 500",
        },
        2: {
            "a/cpu.max": "250000 100000",
            "a/b/cpu.max": "max 100000",
            "a/memory.max": "3000",
            "a/memory.current": "2000",
            "a/memory.stat": "anon 900\ninactive_file 500",
            "a/b/memory.max": "max",
            "a/b/memory.current": "10",
        },
    }[version]
    for name, text in files.items():
        path = groups / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    own.write_text("4:cpu,cpuacct:/a/b\n3:memory:/a/b\n" if version == 1 else "0::/a/b\n")
    assert _machine.available_cpus() == 2
    if sys.platform == "linux":
        assert _machine.available_memory() == 1500
