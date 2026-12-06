"""ADR 0014 S5/S6/G10: the example notebook writes the files of the same calls made from Python.

The notebook (``notebooks/MorphoCoverage_Workflows_Example``) is a tutorial of the workflows on
two tables: REPORT with its web page, OPTIMISE with ``document`` and the benchmark, LIVE, and
the result tables saved as CSV. It is executed by the shared runner (``tools/gates/notebooks.py``)
with the register's ``[[notebooks.run]]`` replacements, which only make it fast: the four wells
of ``tests/notebook_tables``, fewer field counts and resamples, no wait between simulated
fields. The Python route makes the notebook's calls with the values its boxes then hold, on the
same tables. Every file both write is compared by the Spec's shared rules
(``tools/gates/equivalence.py``: tables bit for bit, other files byte for byte after the run
roots and the ISO-like time stamps are replaced); ``SOURCE_DATE_EPOCH`` fixes the time
Matplotlib stamps in each PDF and figure. LIVE writes no file of its own: the notebook's run
shows it runs.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

import pandas as pd
import pytest
from equivalence import Volatile, assert_routes_identical, read_output

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = "notebooks/MorphoCoverage_Workflows_Example/MorphoCoverage_Workflows_Example.ipynb"
TABLES = ROOT / "tests" / "notebook_tables"
OUTPUT = "morphocoverage_output"  # the notebook's output folder, in the folder it runs in
# The notebook's boxes after the register's replacements (its own defaults otherwise).
READOUT, PREFIXES, NEGATIVE, POSITIVE = "YAPTAZ_Ratio", "Nuclei_, Cytoplasm_", "MOCK", "YAP"
GROUPS = ("condition", "biological_repeat", "technical_repeat")
FOV_COUNTS, RESERVOIR, N_BOOT = "2, 4", 0.35, 20


def _register_run() -> dict:
    register = tomllib.loads((ROOT / "tools" / "gates_register.toml").read_text(encoding="utf-8"))
    return next(item for item in register["notebooks"]["run"] if item["path"] == NOTEBOOK)


def _notebook(folder: Path) -> Path:
    """Execute the notebook in ``folder`` with the register's settings; return its outputs."""
    pytest.importorskip("nbclient")
    pytest.importorskip("ipywidgets")
    from notebooks import run_notebook

    run = _register_run()
    folder.mkdir()
    run_notebook(
        ROOT / NOTEBOOK,
        root=ROOT,
        cwd=folder,
        replace=run["replace"],
        env=run.get("env", {}),
        timeout=run.get("timeout", 900),
    )
    return folder / OUTPUT


def _python(root: Path) -> Path:
    """The notebook's calls, made from Python with the same tables and values; return the
    outputs, in a folder named as the notebook's."""
    from morphocoverage.workflows import (
        Setup,
        benchmark,
        default_novelty,
        document,
        html_report,
        optimise,
        report,
    )
    from morphocoverage.workflows import notebook_steps as steps

    as_text = {"biological_repeat": str, "repeat": str}
    objects = pd.read_csv(TABLES / "objects.csv.gz", dtype=as_text)
    fovs = pd.read_csv(TABLES / "fovs.csv.gz", dtype=as_text)
    features = steps.features_by_prefix(objects, PREFIXES)
    novelty = default_novelty(features)
    setup = Setup(
        readout=READOUT,
        features=features,
        control={"condition": NEGATIVE},
        positive=steps.positive_control(fovs, POSITIVE, negative=NEGATIVE, novelty=novelty),
        novelty=novelty,
        tolerances=(0.05, 0.025),
        acquisition_order_col=steps.recorded_order(fovs),
        stage_cols=steps.recorded_stage(fovs),
        fov_col=None,
        group_cols=GROUPS,
        observation_unit="nucleus",
        n_jobs=-1,
    )
    folder = root / OUTPUT
    folder.mkdir(parents=True)
    result = report(objects, fovs, setup)
    html_report(result, objects, fovs, folder / "report")
    plan = optimise(
        objects,
        fovs,
        setup,
        fov_counts=steps.whole_numbers(FOV_COUNTS),
        reservoir_fraction=RESERVOIR,
    )
    (folder / "report.txt").write_text(document(result, plan).summary())
    bench = benchmark(objects, fovs, setup, reservoir_fraction=RESERVOIR, n_boot=N_BOOT)
    steps.save_results(folder, result, plan, bench)
    return folder


@pytest.mark.slow
def test_the_notebook_writes_the_python_route_s_files(tmp_path, monkeypatch) -> None:
    # Matplotlib stamps each PDF (and the page's embedded figures) with its creation time
    # unless SOURCE_DATE_EPOCH fixes it; the register gives the notebook's kernel the same.
    monkeypatch.setenv("SOURCE_DATE_EPOCH", _register_run()["env"]["SOURCE_DATE_EPOCH"])
    notebook = _notebook(tmp_path / "notebook")
    python = _python(tmp_path / "python")
    volatile = Volatile().with_roots(tmp_path / "notebook", tmp_path / "python", tmp_path)
    outputs = {"python": read_output(python, volatile), "notebook": read_output(notebook, volatile)}
    assert "report/report.html" in outputs["notebook"]
    assert_routes_identical(outputs)
