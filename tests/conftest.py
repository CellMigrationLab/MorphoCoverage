"""Test-session setup: one linear-algebra thread per test process.

The suite runs one test process per CPU (pytest-xdist, see pyproject.toml).
Test matrices are small, and a multithreaded BLAS in every process
oversubscribes the CPUs: on 4 CPUs the suite took 179 s with BLAS threads and
114 s with one thread each (288 s serially). This file is loaded before the
test processes start and before numpy is imported, so they inherit the
setting. A thread count set in the environment is kept.

One thread here also makes the serial reference of ``tests/test_parallel.py``
bit for bit comparable with the single-threaded workers; with a multithreaded
BLAS the two can differ in the last digit (see ``morphocoverage._parallel``).

It also registers the helper modules whose module fixtures the test modules of
several package modules share (``pytest_plugins``), gives each run the empty folder of the
reports its test files share (``_helpers_reports``), and gives a report no worker processes of
its own by default (``Setup.n_jobs`` 0): the suite already runs one process per CPU.
"""

import os
import shutil
import tempfile

import pytest

for _name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ.setdefault(_name, "1")

pytest_plugins = ["_helpers_retrospective", "_helpers_replays", "_helpers_sampling_unit"]


@pytest.fixture(scope="session", autouse=True)
def _one_process_per_report():
    """A report's default processes, chosen as on a computer with one CPU."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("morphocoverage.workflows._setup_parts.available_cpus", lambda: 1)
        yield


_REPORTS = "MORPHOCOVERAGE_TEST_REPORTS"  # _helpers_reports.FOLDER


def pytest_configure(config):
    if not hasattr(config, "workerinput"):  # the main process: its workers inherit the folder
        os.environ[_REPORTS] = tempfile.mkdtemp(prefix="morphocoverage-reports-")


def pytest_unconfigure(config):
    if not hasattr(config, "workerinput"):
        shutil.rmtree(os.environ[_REPORTS], ignore_errors=True)
