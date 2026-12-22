"""Tests of ``_identity``: identity keys and display labels of groups and fields."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest
from _helpers_tables import _mixed

from morphocoverage import validate_input_tables
from morphocoverage._identity import (
    ambiguous_values,
    canonical_codes,
    check_labels,
    check_one_type,
    display,
    identity_key,
    typed_frame,
    typed_labels,
    unit_labels,
)
from morphocoverage._seeds import group_key
from morphocoverage.sampling_unit._units import resolve_unit


def test_identity_keys_tell_equal_text_apart_and_ignore_numpy_wrappers():
    assert identity_key(1) != identity_key("1") != identity_key(1.0)
    assert identity_key(np.int64(1)) == identity_key(1)
    with pytest.raises(ValueError, match="never missing"):
        identity_key(float("nan"))
    with pytest.raises(TypeError, match="hashable"):
        identity_key([1])


def test_display_labels_add_the_type_only_where_text_collides():
    shown = display([identity_key(1), identity_key("1"), identity_key("a")])
    assert shown[identity_key(1)] == "1 (int)" and shown[identity_key("1")] == "1 (str)"
    assert shown[identity_key("a")] == "a"


def test_blocks_need_not_be_orderable_and_are_numbered_by_identity():
    frame = _mixed([0, 1, 2, 3])["block"]
    codes, keys = canonical_codes(frame)
    shuffled, same_keys = canonical_codes(frame.iloc[[3, 1, 0, 2]].reset_index(drop=True))
    assert keys == same_keys and len(set(codes)) == 4
    assert list(shuffled) == [codes[3], codes[1], codes[0], codes[2]]


def test_a_technical_unit_is_not_claimed_because_two_repeats_print_alike():
    # Repeat 1 and repeat "1" are two sides, each with one well: no side holds two wells.
    fovs = pd.DataFrame(
        {
            "position_id": ["a", "b"],
            "condition": ["c", "c"],
            "biological_repeat": [1, "1"],
            "well": ["w1", "w2"],
        }
    )
    objects = fovs.assign(v=[1.0, 2.0])
    data = validate_input_tables(
        objects=objects,
        fovs=fovs,
        feature_cols=["v"],
        group_cols=["condition", "biological_repeat", "well"],
    )
    described = [
        {"repeat": 1, "condition": "c"},
        {"repeat": "1", "condition": "c"},
    ]
    unit, why = resolve_unit(data, described, "condition", "biological_repeat", None)
    assert unit is None and "one value per condition and repeat" in why


def test_a_composite_fov_key_is_written_out_whole_in_messages():
    from morphocoverage._identity import key_labels

    fovs = pd.DataFrame({"condition": ["a", "a"], "biological_repeat": ["R1", "R2"], "id": [1, 1]})
    assert key_labels(fovs, ["condition", "biological_repeat", "id"]) == [
        "condition=a, biological_repeat=R1, id=1",
        "condition=a, biological_repeat=R2, id=1",
    ]


def test_typed_labels_equal_the_text_unless_two_values_print_alike():
    """Separation keys labels by text; 1 and "1" must stay two labels there (#420)."""
    plain = pd.Series(["ctrl", "drug", "ctrl"])
    assert typed_labels(plain).tolist() == plain.astype(str).tolist()
    numbers = pd.Series([1, 2, 10])
    assert typed_labels(numbers).tolist() == numbers.astype(str).tolist()
    mixed = pd.Series([1, "1", "a", np.nan], dtype=object)
    assert typed_labels(mixed).tolist() == ["1 (int)", "1 (str)", "a", "nan"]


def test_values_equality_would_merge_are_grouped_and_text_alike_are_not():
    assert ambiguous_values([True, 1, 1.0, 2]) == [(True, 1, 1.0)]
    assert ambiguous_values([0.0, -0.0, np.nan, np.nan]) == [(0.0, -0.0)]
    assert ambiguous_values([1, "1", np.int64(2), 2]) == []


def test_separation_tells_conditions_that_print_alike_apart():
    """A repeat holding conditions 1 and "1" holds two conditions, not one (#420)."""
    from morphocoverage.separation import _blocks

    meta = pd.DataFrame(
        {
            "condition": pd.Series([1, 1, "1", "1"], dtype=object),
            "biological_repeat": "R1",
            "technical_repeat": ["w1", "w2", "w1", "w2"],
        }
    )
    blocks = _blocks(meta, np.arange(4))
    assert len(set(blocks)) == 4 and all(b.startswith("well") for b in blocks)


def test_typed_frames_match_rows_by_typed_value():
    """Field 1 and field "1" never match by text where two tables are compared (#420)."""
    one = pd.DataFrame({"condition": ["a", "a"], "position_id": pd.Series([1, "1"], dtype=object)})
    keys = typed_frame(one, ["condition", "position_id"])
    assert keys["position_id"].nunique() == 2 and keys["condition"].nunique() == 1
    with pytest.raises(ValueError, match="never missing"):
        typed_frame(one.assign(condition=[np.nan, "a"]), ["condition"])


@pytest.mark.parametrize("dtype", ["float64", "Float64", "float32"])
def test_float_identifiers_are_refused_only_when_both_zeros_appear(dtype: str) -> None:
    """Float identifiers take a vectorised path: only 0.0 and -0.0 collide (#420)."""
    objects = pd.DataFrame({"fov_id": pd.Series([0.0, 1.5, 2.0], dtype=dtype)})
    fovs = pd.DataFrame({"fov_id": pd.Series([2.0, 1.5, 0.0], dtype=dtype)})
    check_one_type([("objects", objects), ("fovs", fovs)], ["fov_id"])
    fovs.loc[2, "fov_id"] = -0.0
    with pytest.raises(ValueError, match=r"\(0.0 \(float\), -0.0 \(float\)\)"):
        check_one_type([("objects", objects), ("fovs", fovs)], ["fov_id"])


def test_units_that_read_alike_keep_their_own_label():
    # Joined text made one unit of two: "A / B" of "C" and "A" of "B / C" (#216).
    table = pd.DataFrame({"plate": ["A / B", "A", "X"], "batch": ["C", "B / C", "Y"]})
    labels = unit_labels(table, ["plate", "batch"], " / ")
    assert labels.nunique() == 3 and labels[2] == "X / Y"
    wells = pd.DataFrame({"well": pd.Series([1, "1", 2], dtype=object)})
    assert unit_labels(wells, ["well"], "|").nunique() == 3
    # Ordinary labels are written as before, so no seeded draw of theirs moves.
    plain = pd.DataFrame({"well": ["A1", "B1"], "day": [1, 2]})
    assert unit_labels(plain, ["well", "day"], "|").tolist() == ["A1|1", "B1|2"]
    # A column of dates as pandas writes it, without midnight; missing as "nan".
    days = pd.DataFrame({"well": ["A1", None], "day": pd.to_datetime(["2024-01-05", None])})
    assert unit_labels(days, ["well", "day"], " / ").tolist() == ["A1 / 2024-01-05", "nan / nan"]


def test_a_negative_zero_label_is_the_label_zero():
    # np.round(-0.3) is -0.0: one block with 0.0, not two kinds of label.
    fovs = pd.DataFrame({"tile": [0.0, -0.0, 1.0]})
    check_labels("fovs", fovs, "tile")
    with pytest.raises(ValueError, match="True"):
        check_labels("fovs", pd.DataFrame({"tile": pd.Series([True, 1], dtype=object)}), "tile")


def test_a_date_and_its_text_are_two_groups():
    # One lookup key for both made two repeats read the same fields (#164).
    day = date(2024, 1, 5)
    assert group_key({"repeat": day}) != group_key({"repeat": "2024-01-05"})
    assert group_key({"repeat": day}) == group_key({"repeat": date(2024, 1, 5)})
