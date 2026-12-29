"""One report per set of inputs in a test run, whichever test files and processes read it.

``shared_report`` is ``report`` for tests that check what a report says: the first test to ask
builds it, the others read it from the run's own folder (``conftest.py`` makes it empty before
the tests and removes it after, so nothing outlives a run). Every caller gets its own copy, so
no test can change what another reads. A test of ``report`` itself (the same result twice, a
warning, a patched function, ``n_jobs``) calls ``report``.
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import pickle
import tempfile
import time
import warnings
from pathlib import Path
from typing import Any

from morphocoverage.sampling_unit.repeats_verdict import across_frame
from morphocoverage.workflows import report

# The run's folder, set by conftest.py and inherited by its worker processes.
FOLDER = "MORPHOCOVERAGE_TEST_REPORTS"
# How long to wait for the process already building the same report, before building it here.
WAIT_S = 300.0


def shared_report(objects: Any, fovs: Any, setup: Any, **options: Any) -> Any:
    """``report(objects, fovs, setup, **options)``, its warnings kept quiet, built once per run."""
    inputs = pickle.dumps((objects, fovs, setup, sorted(options.items())))
    kept = Path(os.environ[FOLDER]) / f"{hashlib.sha256(inputs).hexdigest()}.pickle"
    building = kept.with_suffix(".building")
    if not kept.exists():
        try:
            building.mkdir()
        except FileExistsError:  # another process is building it
            limit = time.monotonic() + WAIT_S
            while building.exists() and time.monotonic() < limit:
                time.sleep(0.05)
        try:
            if not kept.exists():
                _build(kept, objects, fovs, setup, options)
        finally:
            with contextlib.suppress(FileNotFoundError):  # its builder removed it
                building.rmdir()
    return pickle.loads(kept.read_bytes())


def _build(kept: Path, objects: Any, fovs: Any, setup: Any, options: dict[str, Any]) -> None:
    """The report built and written whole, then named: nobody reads half a report."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = report(objects, fovs, setup, **options)
    handle, part = tempfile.mkstemp(dir=kept.parent)
    with os.fdopen(handle, "wb") as file:
        pickle.dump(result, file)
    os.replace(part, kept)


def across_of(result: Any) -> Any:
    """The table across repeats of a report, as its page reads it."""
    contrast, setup = result.results.get("contrast"), result.setup
    return across_frame(result.discovery, contrast, setup.readout, setup.unit_word)
