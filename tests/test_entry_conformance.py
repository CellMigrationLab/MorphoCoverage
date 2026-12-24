"""MorphoCoverage's entry against morphobricks-preprocessing (Spec ADR 0007 E8; owner decision D5).

MorphoCoverage depends on preprocessing and imports its entry machinery instead of copying it
(owner decision D5 of 21 December 2026, which reversed "MorphoCoverage pins no MorphoBricks
library" of 19 November 2026):

- the dependency is declared, pinned to a release's commit, and the package imports preprocessing's
  public names only (those of its ``__all__``), never a private module or name;
- importing ``morphocoverage`` or ``morphocoverage.workflows`` loads no MorphoBricks library: the
  entry machinery is loaded on first use of the entry (``run_folder``, the command line);
- the record written passes preprocessing's checker.
"""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import tomllib
from pathlib import Path

import morphobricks_preprocessing as preprocessing
from _helpers_entry import SETTINGS, certain_identity, feature_output

from morphocoverage.workflows import entry

ROOT = Path(__file__).resolve().parents[1]
MORPHOBRICKS = ("morphobricks_preprocessing", "morphobricks_normalization", "morphofeature")
# The commit of the tag v0.12.0a1, in the spelling every brick uses: pip refuses two side by side.
PIN = (
    "morphobricks-preprocessing @ git+https://github.com/CellMigrationLab/"
    "morphobricks-preprocessing@2cb6a2882233c9c7fd9bb98526a13b767a19130e"
)


def _imports(path: Path) -> list[tuple[str, str | None]]:
    """Every ``(module, name)`` a source file imports at any depth (``name`` None for
    ``import module``)."""
    found = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            found += [(alias.name, None) for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            found += [(node.module, alias.name) for alias in node.names]
    return found


def test_preprocessing_is_a_pinned_dependency() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert PIN in project["dependencies"]
    assert preprocessing.__version__ == "0.12.0a1"


def test_the_package_imports_only_public_names_of_preprocessing() -> None:
    sources = sorted((ROOT / "src" / "morphocoverage").rglob("*.py"))
    found = [
        (path.relative_to(ROOT), module, name)
        for path in sources
        for module, name in _imports(path)
        if module.split(".")[0] in MORPHOBRICKS
    ]
    assert found  # the entry imports preprocessing (D5)
    refused = [
        f"{path}: {module}.{name}"
        for path, module, name in found
        if module != "morphobricks_preprocessing" or name not in preprocessing.__all__
    ]
    assert not refused


def test_importing_the_package_loads_no_morphobricks_library() -> None:
    script = (
        "import json, sys\n"
        "import morphocoverage, morphocoverage.workflows\n"
        f"loaded = [m for m in sys.modules if m.split('.')[0] in {MORPHOBRICKS!r}]\n"
        "print(json.dumps(sorted(loaded)))\n"
    )
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    done = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, env=env, check=True
    )
    assert json.loads(done.stdout.strip().splitlines()[-1]) == []


def test_the_record_passes_preprocessings_checker(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(entry, "brick_identity", certain_identity)
    result = entry.run_folder(feature_output(tmp_path), settings=SETTINGS)
    found = preprocessing.check_entry_record(result.output / preprocessing.ENTRY_FILENAME)
    assert found["identity"] == result.record["identity"]
    assert found["resolver"] == {} and "threads" in found["brick"]
