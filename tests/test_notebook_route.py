"""ADR 0014 S5/S6/G10: the example notebook writes the files of the same calls made from Python.

The notebook (``notebooks/MorphoCoverage_Workflows_Example``) is a tutorial of the workflows on
two tables: REPORT with its web page, OPTIMISE with ``document`` and the benchmark, LIVE, and
the result tables saved as CSV. It is executed by the shared runner (``tools/gates/notebooks.py``)
with the register's ``[[notebooks.run]]`` replacements, which only make it fast: the four wells
of ``tests/notebook_tables``, fewer field counts and resamples, no wait between simulated
fields. The Python route makes the notebook's calls with the values its boxes then hold, on the
same tables. The comparison covers all non-hidden files under the saved output folder
(``morphocoverage_output``), compared by the Spec's shared rules
(``tools/gates/equivalence.py``: tables bit for bit, other files byte for byte after the run
roots and the ISO-like time stamps are replaced); ``SOURCE_DATE_EPOCH`` fixes the time
Matplotlib stamps in each PDF and figure. The test asserts the number of files it compared.

Scope (owner decision 19 of 7 December 2026, recorded in ``tools/gates_register.toml``): the
guided session is a supported route, tested here through the notebook's own cells against
the Python API (``guide``); the Example loader (``load("idr0028_screenB")``) and the LIVE
branches are demonstrations, not compared. LIVE writes its scratch files outside the saved
output folder (a temporary folder) and only displays its decisions.
"""

from __future__ import annotations

import datetime
import gzip
import pickle
import tomllib
import zipfile
from pathlib import Path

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
# The files each comparison holds, as observed (all non-hidden files under the folder).
SAVED_FILES, GUIDED_FILES = 49, 18


def _register_run() -> dict:
    register = tomllib.loads((ROOT / "tools" / "gates_register.toml").read_text(encoding="utf-8"))
    return next(item for item in register["notebooks"]["run"] if item["path"] == NOTEBOOK)


def _notebook(folder: Path, inject: list[dict] | None = None) -> Path:
    """Execute the notebook in ``folder`` with the register's settings (and ``inject``, the
    test's own cells); return its outputs."""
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
        inject=inject or (),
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

    paths = (TABLES / "objects.csv.gz", TABLES / "fovs.csv.gz")
    objects, fovs = steps.read_csv_tables(*paths)  # the notebook's CSV branch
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
    objects, fovs = steps.read_csv_tables(*paths, setup)  # again, with the declared groups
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
    assert len(outputs["notebook"]) == SAVED_FILES  # the count observed, every file compared
    assert_routes_identical(outputs)


# --- the notebook's own CSV files, read by the one reader (#680 review round 2, item 1) --------

# A group named "NA" (as R writes it), a field named "001" and a declared group column of the
# person's own (``well``), one of its wells named "NA".
NA_OBJECTS = (
    "condition,biological_repeat,well,position_id,YAPTAZ_Ratio\n"
    "NA,1,NA,001,0.5\nNA,1,NA,001,0.6\nMOCK,1,A1,002,0.7\n"
)
NA_FOVS = "condition,biological_repeat,well,position_id\nNA,1,NA,001\nMOCK,1,A1,002\n"


@pytest.mark.slow
def test_the_notebook_reads_an_na_group_and_a_field_001_as_names(tmp_path) -> None:
    """The notebook's CSV branch reads the user's tables by the one reader of every entry route:
    ``NA`` is a group (in a default group column and in a declared one), ``001`` a field.
    Regression: the cell "Load the data" read them with ``pd.read_csv``, so ``NA`` was a
    missing value and ``position_id`` 001 the number 1."""
    nbformat = pytest.importorskip("nbformat")
    pytest.importorskip("nbclient")
    pytest.importorskip("ipywidgets")
    from notebooks import prepare, run_notebook

    (tmp_path / "objects.csv.gz").write_bytes(gzip.compress(NA_OBJECTS.encode()))
    (tmp_path / "fovs.csv").write_text(NA_FOVS, encoding="utf-8")
    replace = {
        'description="Data:"': 'value="My own CSV files", description="Data:"',
        'value="path/to/features.csv"': f'value="{tmp_path / "objects.csv.gz"}"',
        'value="path/to/fovs.csv"': f'value="{tmp_path / "fovs.csv"}"',
        '"condition, biological_repeat"': '"condition, biological_repeat, well"',
        'value="YAP", description="Positive': 'value="", description="Positive',
    }
    keep = "import pickle; pickle.dump((objects, fovs, setup.group_cols), open('read.pkl', 'wb'))"
    notebook = prepare(
        nbformat.read(ROOT / NOTEBOOK, as_version=4),
        replace,
        [{"after": "Look at the acquisition, as MorphoCoverage sees it", "source": keep}],
    )
    last = next(i for i, c in enumerate(notebook.cells) if "injected" in c.metadata.get("tags", []))
    notebook.cells = notebook.cells[: last + 1]  # up to the tables as the analyses see them
    nbformat.write(notebook, tmp_path / "loading.ipynb")
    (tmp_path / "work").mkdir()
    run_notebook(tmp_path / "loading.ipynb", root=ROOT, cwd=tmp_path / "work", timeout=300)
    with open(tmp_path / "work" / "read.pkl", "rb") as handle:
        objects, fovs, groups = pickle.load(handle)
    assert groups == ("condition", "biological_repeat", "well")
    for table in (objects, fovs):
        assert list(table["condition"]) == [*(["NA"] * (len(table) - 1)), "MOCK"]
        assert table["well"].iloc[0] == "NA" and table["position_id"].iloc[0] == "001"
        assert table[["condition", "well", "position_id"]].notna().all().all()


# --- the guided session (owner decision 19 of 7 December 2026: a supported route) ------------

# What the person types in the guided session, in order: the dataset loaded, one row is a
# nucleus, one control for all, MOCK, no positive control, the average, the features
# YAPTAZ_Ratio and Nuclei_Intensity_MeanIntensity_YAPTAZ, the first the readout, the second
# tested as a fold change, run now.
GUIDED_ANSWERS = ("y", "2", "y", "1", "2", "1", "3,12", "1", "y", "1")
GUIDED = "guided"  # the notebook's folder for the session, under its output folder
GUIDED_CELL = "Choose whether to run the guided session (then run the next cell)"
# The same clock on both routes: the answers record when they were saved, and the page carries
# the answers file.
FROZEN_CLOCK = """
import datetime as _datetime
from morphocoverage.workflows import guided as _guided

class _Frozen(_datetime.datetime):
    @classmethod
    def now(cls, tz=None):
        return _datetime.datetime(2026, 12, 7, 12, 0, tzinfo=tz)

_guided.datetime = _Frozen
"""


def _typed(answers: tuple[str, ...]):
    """The keyboard: each prompt gets the next answer; one prompt too many fails."""
    left = list(answers)

    def ask(prompt: str) -> str:
        assert left, f"the guided session asked more than was scripted: {prompt!r}"
        return left.pop(0)

    ask.left = left
    return ask


def _unzipped(folder: Path) -> None:
    """Check the session's archive holds exactly the folder's other files, byte for byte,
    then remove it: a zip stamps each member with its file's time, which no route fixes."""
    archive = folder / f"{folder.name}.zip"
    files = {
        f"{folder.name}/{p.relative_to(folder).as_posix()}": p.read_bytes()
        for p in folder.rglob("*")
        if p.is_file() and p != archive
    }
    with zipfile.ZipFile(archive) as opened:
        assert {n: opened.read(n) for n in opened.namelist()} == files
    archive.unlink()


@pytest.mark.slow
def test_the_notebook_s_guided_session_writes_the_python_api_s_files(tmp_path, monkeypatch) -> None:
    """The guided cell of the notebook, run as written (the box ticked and the answers typed by
    the test), against ``guide`` called from Python with the same tables and answers."""
    monkeypatch.setenv("SOURCE_DATE_EPOCH", _register_run()["env"]["SOURCE_DATE_EPOCH"])
    typed = (
        "guided_box.value = True  # the person ticks the box\n"
        "import functools as _functools\n"
        f"_answers = list({GUIDED_ANSWERS!r})\n"
        "guide = _functools.partial(guide, ask=lambda prompt: _answers.pop(0))\n" + FROZEN_CLOCK
    )
    notebook = _notebook(tmp_path / "notebook", [{"after": GUIDED_CELL, "source": typed}])
    from morphocoverage.workflows import guide
    from morphocoverage.workflows import guided as guided_module
    from morphocoverage.workflows import notebook_steps as steps

    class Frozen(datetime.datetime):  # the clock FROZEN_CLOCK gives the notebook
        @classmethod
        def now(cls, tz=None):
            return datetime.datetime(2026, 12, 7, 12, 0, tzinfo=tz)

    monkeypatch.setattr(guided_module, "datetime", Frozen)
    objects, fovs = steps.read_csv_tables(TABLES / "objects.csv.gz", TABLES / "fovs.csv.gz")
    python = tmp_path / "python" / OUTPUT / GUIDED
    ask = _typed(GUIDED_ANSWERS)
    result = guide(objects, fovs, folder=python, n_jobs=-1, ask=ask)
    assert not ask.left and result.report is not None
    folders = {"python": python, "notebook": notebook / GUIDED}
    for folder in folders.values():
        _unzipped(folder)
    volatile = Volatile().with_roots(tmp_path / "notebook", tmp_path / "python", tmp_path)
    outputs = {route: read_output(folder, volatile) for route, folder in folders.items()}
    assert "report.html" in outputs["notebook"]
    assert len(outputs["notebook"]) == GUIDED_FILES  # the count observed, every file compared
    assert_routes_identical(outputs)
