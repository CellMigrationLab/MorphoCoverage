"""A synthetic feature output for the entry's tests (Spec ADR 0007 E8), built without MorphoFeature.

``feature_output(root)`` lays out what MorphoFeature's run folder holds for MorphoCoverage, one
folder per object set, ``coverage/Cells/`` with ``coverage.json`` (schema 3, with its experiment
block), ``objects``, ``fovs`` and ``tables/shape``: the golden export of the Spec fixture ``v03``
(``tests/morphofeature_exports``), with the feature ``x`` of ``_helpers_morphofeature_exports``
added to its shape table (each repeat's batch plus the treatment effect), so the report has a
feature that varies. ``table_format="parquet"`` writes the tables as MorphoFeature does with that
format. ``run_manifest.json`` at its root records the SHA-256 of every file of the export, as
MorphoFeature's does (its ``files``); ``write_manifest`` writes it again after a test changes
the export, so that only the change the test makes is refused. Nothing of MorphoFeature is
imported.

``certain_identity`` stands in for the installed code's identity: the tests run the package
from its source tree, whose identity is uncertain by design (never reused).
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import pandas as pd
from _helpers_morphofeature_exports import EXPORTS, added_feature

from morphocoverage.workflows import _entry_identity
from morphocoverage.workflows._guided_tables import TEXT_IDENTITY

SET = "Cells"
SETTINGS = {"common": {"aim": "population", "features": ["x"], "readout": "x"}}


def feature_output(root: Path, name: str = "v03", table_format: str = "csv") -> Path:
    """A feature output under ``root`` (see the module); returns its folder."""
    folder = root / f"{name}__morphofeature"
    export = folder / "coverage" / SET
    export.parent.mkdir(parents=True)
    shutil.copytree(EXPORTS / name, export, ignore=shutil.ignore_patterns("provenance.json"))
    record = json.loads((export / "coverage.json").read_text(encoding="utf-8"))
    shape = pd.read_csv(export / "tables" / "shape.csv")
    shape["x"] = added_feature(name, shape)
    shape.to_csv(export / "tables" / "shape.csv", index=False)
    record["tables"]["shape"]["units"]["x"] = "1"
    if table_format == "parquet":
        for path in sorted(export.rglob("*.csv")):
            text = dict.fromkeys(TEXT_IDENTITY, str)
            pd.read_csv(path, dtype=text).to_parquet(path.with_suffix(".parquet"))
            path.unlink()
        record["table_format"] = "parquet"
        record["tables"]["shape"]["file"] = "tables/shape.parquet"
    write_record(export, record)
    write_manifest(folder)
    return folder


def write_manifest(folder: Path) -> None:
    """``run_manifest.json`` with the SHA-256 of every file under ``coverage/``, keyed and
    shaped as MorphoFeature's ``files`` (``kind``, ``sha256``)."""
    files = {
        path.relative_to(folder).as_posix(): {
            "kind": "coverage_record" if path.name == "coverage.json" else "coverage_features",
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
        for path in sorted((folder / "coverage").rglob("*"))
        if path.is_file()
    }
    manifest = {"schema_version": 5, "files": files}
    (folder / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def coverage_record(folder: Path) -> dict:
    """The export's ``coverage.json``, parsed."""
    return json.loads((folder / "coverage" / SET / "coverage.json").read_text(encoding="utf-8"))


def write_record(export: Path, record: dict) -> None:
    """Write ``coverage.json`` back."""
    (export / "coverage.json").write_text(json.dumps(record, indent=2), encoding="utf-8")


def certain_identity(distribution: str, brick_id: str) -> dict[str, object]:
    """The code identity, made certain (see the module)."""
    found = _entry_identity.brick_identity(distribution, brick_id)
    found["code"] = {
        "record_sha256": "0" * 64,
        "vcs_commit": None,
        "verified": True,
        "reason": None,
    }
    found["libraries"] = {
        k: {key: value for key, value in v.items() if key != "uncertain"}
        for k, v in found["libraries"].items()
    }
    found["uncertain"] = None
    return found
