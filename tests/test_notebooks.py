"""The example notebooks stay in step with the package.

Executing a notebook needs Jupyter and ipywidgets, which are not dependencies: the shared
runner executes it in CI (``tools/gates/notebooks.py``), and ``test_notebook_route.py``
compares its files with the Python route. These checks only make sure every code cell still
compiles, every name it imports from MorphoCoverage exists, and no outputs are committed.
"""

from __future__ import annotations

import ast
import importlib
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from morphocoverage.workflows.notebook_steps import positive_control

NOTEBOOKS = sorted((Path(__file__).resolve().parents[1] / "notebooks").glob("*/*.ipynb"))


def _code_cells(path: Path) -> list[str]:
    notebook = json.loads(path.read_text())
    return ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]


def _python(source: str) -> str:
    # Shell escapes and magics (``!git ...``, ``%pip ...``) are IPython syntax, not Python.
    return "\n".join(
        line[: len(line) - len(line.lstrip())] + "pass"
        if line.lstrip().startswith(("!", "%"))
        else line
        for line in source.splitlines()
    )


def test_there_is_an_example_notebook():
    assert NOTEBOOKS


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.stem)
def test_every_code_cell_compiles_and_has_a_title(path):
    for source in _code_cells(path):
        compile(_python(source), str(path), "exec")
        assert source.lstrip().startswith(("# @title", "#@title")), source[:60]


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.stem)
def test_every_imported_morphocoverage_name_exists(path):
    for source in _code_cells(path):
        for node in ast.walk(ast.parse(_python(source))):
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith(
                "morphocoverage"
            ):
                module = importlib.import_module(node.module)
                for alias in node.names:
                    # A name of the module, or a submodule imported by name (``notebook_steps``).
                    assert hasattr(module, alias.name) or importlib.util.find_spec(
                        f"{node.module}.{alias.name}"
                    ), f"{node.module}.{alias.name}"


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.stem)
def test_no_outputs_are_committed(path):
    notebook = json.loads(path.read_text())
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            assert not cell.get("outputs") and cell.get("execution_count") is None


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.stem)
def test_notebooks_run_in_both_colab_and_jupyterlab(path):
    # LabConstrictor's portability guide: no Colab forms (they do nothing in JupyterLab),
    # and Colab-only code and paths only behind the ``'google.colab' in sys.modules`` guard.
    for source in _code_cells(path):
        assert "@param" not in source, "use ipywidgets, not Colab forms"
        guarded = "'google.colab' in sys.modules" in source
        for line in source.splitlines():
            stripped = line.lstrip()
            if "/content" in line or "from google.colab" in line or stripped.startswith(("!", "%")):
                assert guarded, line


def test_the_workflows_example_pairs_the_positive_control_by_repeat_group_640():
    # The folder label (biological_repeat) is never a pairing (#617): the example taught it.
    # Its declaration builds the positive control with notebook_steps.positive_control.
    path = next(p for p in NOTEBOOKS if p.stem == "MorphoCoverage_Workflows_Example")
    declaration = next(s for s in _code_cells(path) if "Setup(" in s and "positive=" in s)
    assert "positive=notebook_steps.positive_control(fovs," in declaration
    fovs = pd.DataFrame({"condition": ["MOCK", "YAP"], "repeat_group": ["1", "1"]})
    control = positive_control(fovs, "YAP", negative="MOCK", novelty=object())
    assert control.pair_cols == ("repeat_group",)
    # Without the column the declaration stops, never falling back to the folder label.
    with pytest.raises(ValueError, match="repeat_group"):
        positive_control(
            fovs.drop(columns="repeat_group"), "YAP", negative="MOCK", novelty=object()
        )


def _cell(title: str) -> str:
    path = next(p for p in NOTEBOOKS if p.stem == "MorphoCoverage_Workflows_Example")
    return next(s for s in _code_cells(path) if s.splitlines()[0].endswith(title))


INSTALL = "Initialize Environment & Install Dependencies"
EXAMPLE = "Find the example data, or download them once (2 MB)"
COMMIT = "c" * 40
URL = "https://github.com/CellMigrationLab/MorphoCoverage"
PINNED = f"morphocoverage @ git+{URL}.git@{COMMIT}"
PIP = "python -m pip install -q --disable-pip-version-check"


def _pinned_commit() -> str:
    return re.search(r'^PINNED_COMMIT = "([0-9a-f]{40})"$', _cell(INSTALL), re.MULTILINE).group(1)


def _run_setup(monkeypatch, folder: Path, *, installed=(), colab=False, fails="") -> list[str]:
    """The notebook's own setup, up to its imports, run from ``folder`` on a computer that has
    the packages ``installed``; the commands it runs are recorded, never run."""
    tree = ast.parse(_cell(INSTALL).replace(_pinned_commit(), COMMIT))
    tree.body = tree.body[: next(n for n, x in enumerate(tree.body) if "tempfile" in ast.dump(x))]
    present, log = set(installed), []

    def run(command, check):
        assert check  # a failed command is never passed over
        line = " ".join(command).replace(sys.executable, "python")
        log.append(line)
        if fails and fails in line:
            raise subprocess.CalledProcessError(1, command)
        present.update({"morphocoverage", "ipywidgets"} if " install " in line else ())

    folder.mkdir(parents=True, exist_ok=True)
    monkeypatch.chdir(folder)
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: name in present or None)
    if colab:
        output = SimpleNamespace(enable_custom_widget_manager=lambda: log.append("widgets"))
        monkeypatch.setitem(sys.modules, "google.colab", SimpleNamespace(output=output))
    scope: dict = {}
    exec(compile(tree, "install cell", "exec"), scope)  # noqa: S102 - the notebook's own
    exec(compile(_cell(EXAMPLE), "example cell", "exec"), scope)  # noqa: S102
    return log


def _example_commands(folder: Path) -> list[str]:
    root = folder / "MorphoCoverage_example_data"
    tables = (
        "data/crick_idr/idr0028_screenB_nuclei.csv.gz data/crick_idr/idr0028_screenB_fovs.csv.gz"
    )
    return [
        f"git init -q {root}",
        f"git -C {root} fetch -q --depth 1 --filter=blob:none {URL} {COMMIT}",
        f"git -C {root} checkout -q {COMMIT} -- data/crick_idr/datasets.py {tables}",
    ]


def test_a_fresh_environment_gets_the_pinned_commit_its_widgets_and_the_example(
    tmp_path, monkeypatch
):
    """Regression: outside Colab the first cell installed nothing, and the next one stopped with
    "No module named 'pandas'"; the example tables were in a copy of the repository only."""
    log = _run_setup(monkeypatch, tmp_path)
    assert log == [f"{PIP} {PINNED} ipywidgets>=8", *_example_commands(tmp_path)]


def test_an_installed_morphocoverage_is_never_replaced(tmp_path, monkeypatch):
    only_widgets = _run_setup(monkeypatch, tmp_path / "a", installed=["morphocoverage"])
    assert only_widgets[0] == f"{PIP} ipywidgets>=8"
    both = _run_setup(monkeypatch, tmp_path / "b", installed=["morphocoverage", "ipywidgets"])
    assert both == _example_commands(tmp_path / "b")


def test_in_a_copy_of_the_repository_the_copy_and_its_example_are_used(tmp_path, monkeypatch):
    data = tmp_path / "data" / "crick_idr"
    data.mkdir(parents=True)
    (data / "datasets.py").touch()
    log = _run_setup(monkeypatch, tmp_path / "notebooks" / "example")
    assert log == [f"{PIP} -e {tmp_path} ipywidgets>=8"]
    assert sys.path[0] == str(data)


def test_colab_installs_one_full_commit_and_nothing_unpinned(tmp_path, monkeypatch):
    """Colab installed whatever the default branch held, so a saved notebook could run another
    version than the one it was written for (#641)."""
    assert not [x for x in _cell(INSTALL).splitlines() if x.lstrip().startswith(("!", "%"))]
    log = _run_setup(monkeypatch, tmp_path, installed=["morphocoverage", "ipywidgets"], colab=True)
    assert log == [
        f"{PIP} --force-reinstall --no-deps {PINNED}",
        f"{PIP} {PINNED}",
        "widgets",
        *_example_commands(tmp_path),
    ]


@pytest.mark.parametrize("colab", [False, True])
def test_a_failed_installation_stops_the_cell_and_says_what_it_needs(tmp_path, monkeypatch, colab):
    """Never another version in its place."""
    with pytest.raises(RuntimeError, match="needs Python 3.11 or newer, Git and internet access"):
        _run_setup(monkeypatch, tmp_path, colab=colab, fails="pip")


def test_without_the_example_the_notebook_goes_on_and_says_so(tmp_path, monkeypatch, capsys):
    log = _run_setup(monkeypatch, tmp_path, fails="fetch")
    assert len(log) == 3  # nothing is checked out after a failed download
    assert "use your own CSV files" in capsys.readouterr().out


def test_a_download_that_was_cut_short_is_made_again(tmp_path, monkeypatch):
    """The folder and its first file were there, so running the cell again did nothing."""
    data = tmp_path / "MorphoCoverage_example_data" / "data" / "crick_idr"
    data.mkdir(parents=True)
    (data / "datasets.py").touch()
    log = _run_setup(monkeypatch, tmp_path, installed=["morphocoverage", "ipywidgets"])
    assert log == _example_commands(tmp_path)
