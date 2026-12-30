"""An image model's table on the page: one row for each channel where the columns name them, one
answer for the whole where they do not (``_whole_table.table_parts``)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from morphocoverage.workflows import Setup, html_report, report
from morphocoverage.workflows._whole_table import table_parts


def _columns(*names: str, n: int = 6) -> list[str]:
    return [f"{name}_{i:03d}" for name in names for i in range(n)]


SPLIT = {
    "one_channel": (_columns("DNA__Cells__m"), []),
    "two_channels": (_columns("DNA__Cells__m", "ER__Cells__m"), ["DNA", "ER"]),
    "five_channels": (
        _columns(*(f"c{i}__Cells__m" for i in range(5))),
        [f"c{i}" for i in range(5)],
    ),
    "joint_model": (_columns("DNA__ER__AGP__Cells__m"), []),
    "rgb": (_columns("RGB__Cells__m"), []),
    "whole_image_unnamed": ([f"f{i}" for i in range(9)], []),
    "numbers_only": (_columns("embedding"), []),
    "two_objects": (_columns("DNA__Cells__m", "DNA__Nuclei__m"), ["Cells", "Nuclei"]),
    "channel_and_object": (
        _columns("DNA__Cells__m", "ER__Nuclei__m"),
        ["DNA, Cells", "ER, Nuclei"],
    ),
    "named_measures": (["DNA__Cells__mean", "ER__Cells__mean"], []),
    "a_name_without_number": ([*_columns("DNA__Cells__m", "ER__Cells__m"), "score"], []),
    "joint_beside_single": (_columns("DNA__ER__Cells__m", "DNA__Cells__m"), []),
}


@pytest.mark.parametrize("kind", SPLIT)
def test_the_parts_of_a_table_are_read_in_its_column_names(kind):
    columns, expected = SPLIT[kind]
    parts = table_parts(columns)
    assert list(parts) == expected
    assert not parts or sorted(c for held in parts.values() for c in held) == sorted(columns)


def _tables(columns: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """3 repeats of a control and a condition that moves the first 6 columns only."""
    rng = np.random.default_rng(3)
    rows = [
        {
            "condition": c,
            "biological_repeat": f"r{r}",
            "repeat_group": f"r{r}",
            "position_id": f"{c}{r}_{f}",
        }
        for r in range(3)
        for c in ("ctrl", "drug")
        for f in range(3)
        for _ in range(6)
    ]
    objects = pd.DataFrame(rows)
    values = rng.normal(size=(len(objects), len(columns) + 3))
    values[(objects["condition"] == "drug").to_numpy(), :6] += 1.5
    named = pd.DataFrame(values, columns=[*columns, "area", "perimeter", "solidity"])
    fovs = objects.drop_duplicates().reset_index(drop=True)
    return pd.concat([objects, named], axis=1), fovs


@pytest.mark.parametrize("kind", ["two_channels", "joint_model", "whole_image_unnamed"])
def test_the_page_shows_each_channel_only_where_the_model_has_them(kind, tmp_path):
    columns, expected = SPLIT[kind]
    objects, fovs = _tables(columns)
    setup = Setup(
        readout="area",
        features=["area", "perimeter", "solidity"],
        control={"condition": "ctrl"},
        observation_unit="cell",
        feature_tables={"model": columns},
    )
    page = html_report(report(objects, fovs, setup), objects, fovs, tmp_path).read_text(
        encoding="utf-8"
    )
    assert "Each embedding against the control" in page
    assert [f"model: {part}" in page for part in ("DNA", "ER")] == [bool(expected)] * 2
    assert ("in which channels the difference is seen" in page) == bool(expected)
    tests = pd.read_csv(tmp_path / "figures" / "tests_whole_table.csv").set_index("table")
    assert list(tests.index) == ["model", *(f"model: {part}" for part in expected)]
    assert tests["p_repeats"]["model"] <= 0.05
    if expected:  # the channel that was moved, and not the other
        assert tests["p_repeats"]["model: DNA"] <= 0.05
        assert tests["effect"]["model: DNA"] > 3 * tests["effect"]["model: ER"]
