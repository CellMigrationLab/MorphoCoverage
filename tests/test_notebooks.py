"""The example notebooks stay in step with the package.

Executing a notebook needs Jupyter and ipywidgets, which are not dependencies: the shared
runner executes it in CI (``tools/gates/notebooks.py``), and ``test_notebook_route.py``
compares its files with the Python route. These checks only make sure every code cell still
compiles, every name it imports from MorphoCoverage exists, and no outputs are committed.
"""

from __future__ import annotations

import ast
import importlib
import importlib.metadata
import importlib.util
import json
import re
from pathlib import Path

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


def _install_cell() -> str:
    path = next(p for p in NOTEBOOKS if p.stem == "MorphoCoverage_Workflows_Example")
    return next(s for s in _code_cells(path) if "PINNED_COMMIT =" in s)


def _installed_commit(monkeypatch, direct_url: str | None):
    """The notebook's own ``installed_commit`` on a ``direct_url.json`` of this text."""
    tree = ast.parse(_install_cell())
    names = ("REPOSITORY", "PINNED_COMMIT")
    kept = [
        node
        for node in tree.body
        if isinstance(node, ast.Import)
        or (isinstance(node, ast.FunctionDef) and node.name == "installed_commit")
        or (isinstance(node, ast.Assign) and node.targets[0].id in names)
    ]
    scope: dict = {}
    exec(compile(ast.Module(kept, []), "cell", "exec"), scope)  # noqa: S102 - the notebook's own function

    class Installed:
        def read_text(self, name):
            assert name == "direct_url.json"
            return direct_url

    monkeypatch.setattr(importlib.metadata, "distribution", lambda name: Installed())
    return scope["installed_commit"](), scope


def test_colab_installs_one_full_commit_and_nothing_unpinned():
    """Colab installed whatever the default branch held, so a saved notebook could run another
    version than the one it was written for (#641)."""
    cell = _install_cell()
    assert re.search(r'^PINNED_COMMIT = "[0-9a-f]{40}"$', cell, re.MULTILINE)
    assert not [line for line in cell.splitlines() if line.lstrip().startswith(("!", "%"))]
    installs = [line for line in cell.splitlines() if "git+" in line]
    assert installs and all("git+{REPOSITORY}@{PINNED_COMMIT}" in line for line in installs)


def test_only_an_install_of_this_repository_at_a_commit_counts_as_pinned(monkeypatch):
    def record(url="https://github.com/CellMigrationLab/MorphoCoverage", vcs="git"):
        return json.dumps({"url": url, "vcs_info": {"vcs": vcs, "commit_id": "abc"}})

    assert _installed_commit(monkeypatch, record())[0] == "abc"
    assert _installed_commit(monkeypatch, record() + " ")[0] == "abc"
    for other in (
        None,  # from a package index: no direct_url.json
        "not json",
        "[]",
        json.dumps({"url": "file:///content/MorphoCoverage", "dir_info": {}}),
        record(url="https://github.com/someone/MorphoCoverage"),
        record(vcs="hg"),
    ):
        assert _installed_commit(monkeypatch, other)[0] is None
