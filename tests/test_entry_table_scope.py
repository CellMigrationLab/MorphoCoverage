"""What the entry on a feature table tells the scan, selects in a real FOV table, and records
as identity (Spec ADR 0007 T5, T6, T9, T10; ChatGPT review bn FILE).

- The scan is told the declared control and the feature columns kept (``entry.py``'s
  ``Declared``), so it never suggests another control or reads undeclared columns.
- ``table.select`` on a FOV table that carries the selected column (one row per field and
  channel) keeps that channel's fields, an acquired field without observations of it included;
  a field never acquired in that channel is not invented.
- ``table.fovs`` is a values-affecting setting: its text is part of the identity beside the
  digest of the file it names (decided conservative: the same bytes named by another path are
  another identity, never reused silently).
"""

from __future__ import annotations

import json
import shutil

import pandas as pd
import pytest
from _helpers_entry import certain_identity
from _helpers_table import CHANNELS, TABLE_SETTINGS, fiber_table, fiber_tables

from morphocoverage.workflows import entry
from morphocoverage.workflows._entry_errors import EntryError
from morphocoverage.workflows._entry_settings import declaration
from morphocoverage.workflows.table_input import check_table, load_table

COMMON = TABLE_SETTINGS["common"]


@pytest.fixture(autouse=True)
def _certain(monkeypatch):
    """The installed code's identity, certain (the suite runs from the source tree)."""
    monkeypatch.setattr(entry, "brick_identity", certain_identity)


def _prepared(table, settings):
    source = entry.open_input(table)
    return entry.prepare(source, entry.resolve_settings(source, settings))


# --- T10: the scan is told the analysis' control and features ---------------------------------


def test_the_scan_gets_an_explicit_non_default_control_and_the_kept_features(tmp_path) -> None:
    """drug_a as the control: a control the names do not suggest; the scan uses it and reads
    the declared features only (coherency_mean, empty, dropped; labels_file never read)."""
    table = fiber_table(tmp_path)
    settings = {**TABLE_SETTINGS, "common": {**COMMON, "control": {"condition": "drug_a"}}}
    prepared = _prepared(table, settings)
    assert prepared.scan.settings["control"] == {"condition": "drug_a"}
    assert prepared.setup.control == {"condition": "drug_a"}
    kept = [f for f in COMMON["features"] if f != "coherency_mean"]
    assert list(prepared.scan.settings["feature_cols"]) == kept
    summary = prepared.scan.summary()
    assert "named like a control" not in summary and "not declared" not in summary.split("\n")[2]


def test_without_a_declared_control_none_is_used_though_a_condition_is_named_control(
    tmp_path,
) -> None:
    """No common.control: the scan may only suggest one; the setup has none (the report then
    says the comparison is not applicable, test_entry_table)."""
    features, fovs = fiber_tables()
    for frame in (features, fovs):  # no condition_id: the condition names are all there is
        frame.drop(columns="condition_id", inplace=True)
    features.to_csv(tmp_path / "features.csv", index=False)
    fovs.to_csv(tmp_path / "fovs.csv", index=False)
    common = {k: v for k, v in COMMON.items() if k != "control"}
    prepared = _prepared(tmp_path / "features.csv", {**TABLE_SETTINGS, "common": common})
    assert prepared.setup.control is None
    assert prepared.scan.settings["control"] is None


# --- T6: selection with a real FOV table carrying the selected column -------------------------


def _per_channel_fovs(tmp_path) -> str:
    """``fovs.csv`` with one row per field and channel: one drugA field of repeat 1 was
    acquired in nuclei only (no collagen row); every other field in both channels. Returns
    that field's image."""
    fovs = pd.read_csv(tmp_path / "fovs.csv")
    image = fovs["image_file"].iloc[4]  # drugA, repeat 1, first field
    rows = pd.concat([fovs.assign(channel=c) for c in CHANNELS], ignore_index=True)
    only_nuclei = (rows["image_file"] == image) & (rows["channel"] == "collagen")
    rows.loc[~only_nuclei].to_csv(tmp_path / "fovs.csv", index=False)
    return image


def test_select_keeps_the_selected_channels_fields_from_a_real_fov_table(tmp_path) -> None:
    table = fiber_table(tmp_path)
    image = _per_channel_fovs(tmp_path)
    # collagen observations of a field the FOV table does not list in collagen: refused,
    # never a field invented for them
    assert not check_table(table, TABLE_SETTINGS).ok
    features = pd.read_csv(table)
    orphan = (features["image_file"] == image) & (features["channel"] == "collagen")
    features.loc[~orphan].to_csv(table, index=False)
    loaded = load_table(table, TABLE_SETTINGS)
    assert loaded.check.ok and "channel" not in loaded.fovs.columns
    assert len(loaded.fovs) == 23  # 24 fields, one never acquired in collagen: not invented
    counted = set(loaded.objects["image_file"])
    empty = set(loaded.fovs["image_file"]) - counted
    assert len(empty) == 1  # drugA's empty field of repeat 1: acquired, counted empty
    assert image not in set(loaded.fovs["image_file"])


def test_the_other_channel_keeps_every_field_its_fov_table_lists(tmp_path) -> None:
    table = fiber_table(tmp_path)
    _per_channel_fovs(tmp_path)
    settings = {
        **TABLE_SETTINGS,
        "table": {**TABLE_SETTINGS["table"], "select": {"channel": "nuclei"}},
    }
    loaded = load_table(table, settings)
    assert len(loaded.fovs) == 24 and loaded.check.ok


# --- T9: table.fovs, a values-affecting setting ------------------------------------------------


def test_table_fovs_is_values_affecting_and_its_text_part_of_the_identity(tmp_path) -> None:
    assert declaration()["table.fovs"].affects_values
    table = fiber_table(tmp_path / "a")
    first = entry.run_folder(table, settings=TABLE_SETTINGS, check=False)
    (tmp_path / "a" / "acquired").mkdir()
    shutil.copy(tmp_path / "a" / "fovs.csv", tmp_path / "a" / "acquired" / "fovs.csv")
    other = {**TABLE_SETTINGS, "table": {**TABLE_SETTINGS["table"], "fovs": "acquired/fovs.csv"}}
    with pytest.raises(EntryError) as refused:  # same bytes, another path: not reused silently
        entry.run_folder(table, first.output, settings=other)
    assert refused.value.code == "ENTRY_OUTPUT_EXISTS"
    assert "settings.table.fovs" in json.dumps(refused.value.subjects)
