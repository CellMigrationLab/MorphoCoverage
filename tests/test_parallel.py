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
from dataclasses import replace
from importlib.machinery import ModuleSpec
from pathlib import Path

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

from morphocoverage import FixedFOVStrategy, ScalarPrecisionStrategy, _parallel, run_strategies
from morphocoverage._parallel import (
    check_n_jobs,
    map_units,
    worker_pool,
    workers_start_safely,
)
from morphocoverage.benchmark import AcquisitionOrder
from morphocoverage.outcomes import RelativeMeanError
from morphocoverage.retrospective import OutcomeCriterion, replay_acquisitions
from morphocoverage.sequential import _strategy_units
from morphocoverage.workflows import Setup, _setup_parts
from morphocoverage.workflows._setup_parts import planning_jobs, report_jobs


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


class _LocalRule:
    """Stands for a rule defined in a notebook cell."""


def test_a_report_uses_every_cpu_but_one_and_planning_one(monkeypatch):
    setup = Setup(readout="area", control={"condition": "ctrl"})
    assert setup.n_jobs == 0
    for cpus, expected in ((8, 7), (2, 1), (1, 1)):
        monkeypatch.setattr(_setup_parts, "available_cpus", lambda cpus=cpus: cpus)
        assert (report_jobs(setup), planning_jobs(setup)) == (expected, 1)
    given = replace(setup, n_jobs=3)
    assert (report_jobs(given), planning_jobs(given)) == (3, 3)


def test_workers_start_only_where_they_can(monkeypatch, tmp_path):
    main = sys.modules["__main__"]
    monkeypatch.setattr(main, "__spec__", None, raising=False)
    monkeypatch.delattr(main, "__file__", raising=False)  # a notebook, or the prompt
    assert workers_start_safely("area")
    monkeypatch.setattr(_LocalRule, "__module__", "__main__")
    monkeypatch.setattr(main, "_LocalRule", _LocalRule, raising=False)
    assert not workers_start_safely(_LocalRule())
    script = tmp_path / "script.py"
    monkeypatch.setattr(main, "__file__", str(script), raising=False)
    assert not workers_start_safely("area")  # not there to read
    script.write_text("report(objects, fovs, setup)")
    assert not workers_start_safely("area")
    script.write_text('if __name__ == "__main__":\n    report(objects, fovs, setup)')
    assert workers_start_safely("area")
    monkeypatch.setattr(main, "__file__", "morphocoverage.exe/__main__.py")  # not a file
    assert not workers_start_safely("area")
    monkeypatch.setattr(main, "__spec__", ModuleSpec("__main__", None), raising=False)
    assert workers_start_safely("area")
    assert map_units(workers_start_safely, [("area",)] * 2, 2) == [False, False]  # in a worker


@pytest.mark.parametrize("guarded", [True, False], ids=["guarded", "unguarded"])
def test_a_script_gets_its_processes_only_with_the_guard(tmp_path, guarded):
    lines = [
        "from morphocoverage._parallel import map_units",
        "from morphocoverage.workflows import Setup, _setup_parts",
        "_setup_parts.available_cpus = lambda: 3",
        "GUARD",
        "    jobs = _setup_parts.report_jobs(Setup(readout='area', control={'condition': 'c'}))",
        "    print(jobs, map_units(abs, [(-1,), (-2,)], jobs))",
    ]
    text = "\n".join(lines).replace("GUARD", 'if __name__ == "__main__":' if guarded else "if 1:")
    script = tmp_path / "script.py"
    script.write_text(text)
    source = str(Path(_parallel.__file__).parents[1])
    done = subprocess.run(
        [sys.executable, script],
        env={**os.environ, "PYTHONPATH": source},
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert done.stdout.strip() == f"{2 if guarded else 1} [1, 2]", done.stderr
