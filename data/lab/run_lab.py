"""Run MorphoCoverage on the lab datasets the way a user would, and store what it says.

For each dataset (all by default, or the ids given), with the declaration taken from its
card (readout, features, control, observation unit):

- ``scan.txt``: ``scan_design``, the design scan run before any analysis;
- ``data_check.txt``: ``check_tables``;
- ``report_short.txt`` / ``report_full.txt``: ``report(..., integrity=True)``, the default
  rules, the default definition of new on the declared features;
- ``run.txt``: the package version, the settings and the run time.

Results go to ``data/lab/results/<id>/`` and are read against the card's hypotheses in
``data/lab/FINDINGS.md``. Usage, from the repository root::

    PYTHONPATH=src python data/lab/run_lab.py [id ...]
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import time
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import catalog  # the catalog lives next to this script

import morphocoverage
from morphocoverage import check_tables
from morphocoverage.workflows import Setup, default_novelty, report, scan_design


def _version() -> str:
    """The package version and the commit the run was made from."""
    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        cwd=HERE,
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    return f"{getattr(morphocoverage, '__version__', 'unversioned')} at commit {commit or '?'}"


def setup_for(data: catalog.LabDataset) -> Setup:
    """The declaration a user would write from the card."""
    features = tuple(data.feature_cols)
    return Setup(
        readout=data.card["readout"],
        features=features,
        control=data.control,
        novelty=default_novelty(features),
        observation_unit=data.observation_unit,
        random_state=0,
        n_jobs=4,
    )


def scan(data: catalog.LabDataset, out: Path) -> None:
    """``scan.txt``: the design scan with the card's declarations (features, control, unit)."""
    result = scan_design(
        *data.tables,
        feature_cols=data.feature_cols,
        control=data.control,
        observation_unit=data.observation_unit,
    )
    (out / "scan.txt").write_text(result.summary() + "\n")


def run(dataset_id: str) -> None:
    """Every file of one dataset, written beside its results folder and moved there together
    once all are done: a run that fails leaves the earlier results as they were (#575)."""
    catalog.RESULTS.mkdir(parents=True, exist_ok=True)
    target = catalog.RESULTS / dataset_id
    with tempfile.TemporaryDirectory(prefix=f".{dataset_id}-", dir=catalog.RESULTS) as folder:
        new, old = Path(folder) / "new", Path(folder) / "old"
        new.mkdir()
        seconds = _write(dataset_id, new)
        if target.exists():
            shutil.move(target, old)
        shutil.move(new, target)
    print(f"{dataset_id}: {seconds:.0f} s", flush=True)


def _write(dataset_id: str, out: Path) -> float:
    """The files of one dataset in ``out``; the seconds the check and the report took."""
    data = catalog.load(dataset_id)
    scan(data, out)
    start = time.perf_counter()
    check = check_tables(
        *data.tables,
        feature_cols=data.feature_cols,
        observation_unit=data.observation_unit,
        control=data.control,
    )
    (out / "data_check.txt").write_text(check.summary() + "\n")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        setup = setup_for(data)
        result = report(*data.tables, setup, integrity=True)
    (out / "report_short.txt").write_text(result.summary() + "\n")
    (out / "report_full.txt").write_text(result.summary(detail="full") + "\n")
    seconds = time.perf_counter() - start
    lines = [
        f"dataset: {dataset_id}",
        f"morphocoverage: {_version()}",
        f"readout: {setup.readout}; features: {len(setup.features)}; control: {data.control}",
        "novelty: default_novelty(features); rules: the defaults; random_state 0",
        f"run time: {seconds:.0f} s",
        "warnings:",
        *([f"  {w.category.__name__}: {w.message}" for w in caught] or ["  none"]),
    ]
    (out / "run.txt").write_text("\n".join(lines) + "\n")
    return seconds


def main(argv: list[str]) -> None:
    for dataset_id in argv or catalog.ids():
        run(dataset_id)


if __name__ == "__main__":
    main(sys.argv[1:])
