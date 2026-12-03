"""MorphoCoverage's entry against the rest of MorphoBricks (Spec ADR 0007 E8, question 11).

- It computes from the feature tables alone: the package imports no normalization,
  preprocessing or MorphoFeature module (an import scan of its source and of a run in a fresh
  process), and its declared dependencies are those of the owner decision of 19 November 2026.
- The ``ENTRY_*`` texts it raises equal preprocessing's constructors for the same arguments,
  and the record it writes passes preprocessing's checker: both **in the test environment
  only**, skipped when the installed preprocessing has no entry pieces (before v0.10.0).
"""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
from _helpers_entry import SETTINGS, certain_identity, feature_output

from morphocoverage.workflows import _entry_errors as ours
from morphocoverage.workflows import entry

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN = ("morphobricks_preprocessing", "morphobricks_normalization", "morphofeature")
# The dependencies at main 209b9be (ADR 0007 "MorphoCoverage": no new MorphoBricks dependency).
DEPENDENCIES = [
    "matplotlib>=3.7",
    "numpy>=1.24",
    "pandas>=2.0",
    "scikit-learn>=1.3",
    "scipy>=1.11",
    "umap-learn>=0.6",
]


def _imports(path: Path) -> set[str]:
    """Every module name a source file imports, at any depth."""
    found = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            found |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            found.add(node.module)
    return found


def test_the_package_imports_no_morphobricks_library() -> None:
    sources = sorted((ROOT / "src" / "morphocoverage").rglob("*.py"))
    named = {
        f"{path.relative_to(ROOT)}: {name}"
        for path in sources
        for name in _imports(path)
        if name.split(".")[0] in FORBIDDEN
    }
    assert not named


def test_the_declared_dependencies_are_unchanged() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert project["dependencies"] == DEPENDENCIES


def test_a_check_in_a_fresh_process_loads_no_morphobricks_library(tmp_path) -> None:
    source = feature_output(tmp_path)
    script = (
        "import json, sys\n"
        "from morphocoverage.workflows import entry\n"
        f"r = entry.run_folder({str(source)!r}, settings={SETTINGS!r}, check=True)\n"
        f"print(json.dumps(sorted(m for m in sys.modules if m.split('.')[0] in {FORBIDDEN!r})))\n"
    )
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    done = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, env=env, check=True
    )
    assert json.loads(done.stdout.strip().splitlines()[-1]) == []


def _theirs():
    return pytest.importorskip(
        "morphobricks_preprocessing.entry_errors",
        reason="preprocessing's ENTRY_* constructors (v0.10.0 wave) are not installed",
    )


def _cases(module) -> list:
    """The same arguments to every constructor of ``module``."""
    missing = [
        module.MissingSetting("common.aim", ("population", "both"), "What to compare."),
        module.MissingSetting("common.features", (), "The features."),
    ]
    invalid = [
        module.InvalidSetting("common.aim", "'most' is not one of population", "Give one."),
        module.InvalidSetting("settings", "unknown key", "Correct the settings file."),
    ]
    return [
        module.entry_setting_missing("morphocoverage", missing),
        module.entry_setting_invalid(invalid),
        module.entry_setting_invalid([module.recorded_fact("common.x", "coverage.json")]),
        module.entry_output_place("/a/out", "the feature output", "/a"),
        module.entry_output_place("/a/out", "another entry output", "/a"),
        module.entry_output_exists("/a/out", "morphocoverage", ["settings.common.aim"]),
        module.entry_output_incomplete("/a/out", "morphocoverage", "it holds no record"),
        module.entry_identity_uncertain("/a/out", "r", module.UNCERTAIN_CODE, "morphocoverage"),
        module.entry_identity_uncertain("/a/out", "r", module.UNCERTAIN_RECORD),
        module.entry_identity_uncertain("/a/out", "r", module.UNCERTAIN_MOVED),
    ]


def test_the_entry_texts_equal_preprocessings_constructors() -> None:
    theirs = _theirs()
    assert ours.ENTRY_CODES == theirs.ENTRY_CODES
    for mine, reference in zip(_cases(ours), _cases(theirs), strict=True):
        assert mine.as_json() == reference.as_json()
        assert str(mine) == str(reference)


def test_the_record_passes_preprocessings_checker(tmp_path, monkeypatch) -> None:
    checker = pytest.importorskip(
        "morphobricks_preprocessing.entry_record",
        reason="preprocessing's record checker (v0.10.0 wave) is not installed",
    )
    monkeypatch.setattr(entry, "brick_identity", certain_identity)
    result = entry.run_folder(feature_output(tmp_path), settings=SETTINGS)
    found = checker.check_entry_record(result.output / checker.ENTRY_FILENAME)
    assert found["identity"] == result.record["identity"]
    assert checker.identity_digest(found) == result.record["identity"]
