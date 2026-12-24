"""Tests of ``metadata``: the MorphoBricks columns, their near-miss spellings and the groups."""

import datetime

import pandas as pd
import pytest
from _helpers_tables import (
    _BASE,
    _agree,
    _cells,
    _error_titles,
    _fields,
    _planes,
    _plate_tables,
    _six_cell_tables,
    _warning_titles,
)

from morphocoverage import (
    FixedFOVStrategy,
    ObjectiveConfig,
    OnlineSession,
    validate_input_tables,
)
from morphocoverage.metadata import canonical_spelling, column_names, empty_values


def test_a1_object_columns_without_text_are_never_blank():
    for values in (
        pd.Series([1, 2], dtype=object),
        pd.Series([datetime.date(2024, 1, 5)] * 2),
        pd.Series([True, False], dtype=object),
    ):
        assert empty_values(values).tolist() == [False, False]
    assert empty_values(pd.Series(["x", " ", None, 3], dtype=object)).tolist() == [
        False,
        True,
        True,
        False,
    ]
    dates = [datetime.date(2024, 1, 5)] * 2 + [datetime.date(2024, 2, 1)] * 2
    objects = _cells(biological_repeat=dates, position_id=["p1", "p2", "p1", "p2"])
    accepted, _ = _agree(objects, objects[["condition", "biological_repeat", "position_id"]])
    assert accepted


def test_a2_a_blank_category_is_a_missing_group_value():
    objects = _cells(condition=pd.Categorical(["drug", "drug", " ", " "]))
    assert empty_values(objects["condition"]).tolist() == [False, False, True, True]
    accepted, check = _agree(objects, _fields(objects))
    assert not accepted
    assert any("'condition' is empty in some rows" in t for t in _error_titles(check))


def test_a3_a_bare_string_or_a_non_collection_is_refused_by_both():
    objects = _cells()
    with pytest.raises(TypeError, match="not a string"):
        column_names("condition", "group_cols")
    for arguments in ({"group_cols": "condition"}, {"feature_cols": "area"}, {"group_cols": 3}):
        accepted, check = _agree(objects, _fields(objects), **arguments)
        assert not accepted and check.errors


@pytest.mark.parametrize(
    ("column", "meant"),
    [
        ("Conditions", "condition"),
        ("repeats", "biological_repeat"),
        ("PositionID", "position_id"),
        ("positionId", "position_id"),
        ("technicalRepeat", "technical_repeat"),
        ("TechnicalRepeats", "technical_repeat"),
        ("ImageFile", "image_file"),
        ("FOVID", "fov_id"),
        ("Repeat", "biological_repeat"),
        ("technical repeat", "technical_repeat"),
    ],
)
def test_a21_plurals_and_camel_case_are_near_misses(column, meant):
    assert canonical_spelling(column) == meant
    objects = _BASE.assign(**{column: "x"})
    fovs = _fields(_BASE).assign(**{column: "x"})
    accepted, check = _agree(objects, fovs)
    assert not accepted and any(column in t for t in _error_titles(check))


def test_a21_exact_names_and_unrelated_columns_are_not_near_misses():
    for column in (
        "condition",
        "biological_repeat",
        "image_file",
        "well",
        "area",
        "position",
        "reps",
    ):
        assert canonical_spelling(column) is None


def test_a1_upper_case_plane_coordinates_are_near_misses():
    # 'Channel' is a near miss of 'c' since audit 4 (P5-2: other names of the coordinates).
    assert [canonical_spelling(n) for n in ("Z", "T ", " c", "Z0", "z1", "zs", "Channel")] == [
        "z",
        "t",
        "c",
        "z0",
        None,
        None,
        "c",
    ]
    cells = _planes().drop(columns="position_id").rename(columns={"z": "Z"})
    fovs = cells[["condition", "biological_repeat", "image_file", "Z"]].drop_duplicates()
    accepted, check = _agree(cells, fovs)
    # 'Z' was ignored, so six plane files counted as six fields; now it is refused.
    assert not accepted and "within-field coordinate 'z'" in _error_titles(check)[0]


def test_a2_dots_and_pandas_copies_are_near_misses():
    assert canonical_spelling("technical.repeat") == "technical_repeat"
    assert (
        canonical_spelling("Repeat.1") == "biological_repeat"
        and canonical_spelling("repeat.1") == "biological_repeat"
    )
    cells, fovs = _six_cell_tables()
    cells["technical.repeat"] = ["w1", "w1", "w2", "w3", "w3", "w4"]
    fovs["technical.repeat"] = ["w1", "w2", "w3", "w4"]
    accepted, check = _agree(cells, fovs)
    assert not accepted and "'technical_repeat'" in _error_titles(check)[0]
    # Named explicitly, it is used as it is.
    accepted, _ = _agree(
        cells, fovs, group_cols=["condition", "biological_repeat", "technical.repeat"]
    )
    assert accepted


def test_p5_7_undeclared_group_columns_are_warned_about():
    cells, fovs = _plate_tables()
    assert canonical_spelling("Metadata_condition") == "condition"
    assert canonical_spelling("Metadata_Repeat") == "biological_repeat"
    renamed = {"biological_repeat": "replicate"}
    accepted, check = _agree(cells.rename(columns=renamed), fovs.rename(columns=renamed))
    assert accepted
    assert any("'replicate' looks like a group column" in t for t in _warning_titles(check))
    # Declared, or a column that only restates a group (a plate per repeat), says nothing.
    accepted, check = _agree(
        cells.rename(columns=renamed),
        fovs.rename(columns=renamed),
        group_cols=["condition", "replicate", "technical_repeat"],
    )
    assert not any("looks like a group" in t for t in _warning_titles(check))
    plate = fovs.assign(
        plate=fovs["biological_repeat"].map({"2026_01_01": "P1", "2026_01_02": "P2"})
    )
    assert not any("looks like a group" in t for t in _warning_titles(_agree(cells, plate)[1]))
    # A file name, one per field, is not a group.
    masks = fovs.assign(mask_name="m_" + fovs["image_file"])
    assert not any("looks like a group" in t for t in _warning_titles(_agree(cells, masks)[1]))


def test_edit_distance_is_cached_without_changing_it():
    # The distance is memoised (a parameter search checks the same names on every trial): the
    # values stay those of the plain function, the cache is bounded and holds strings only.
    from morphocoverage._spelling import edits, typing_error_of

    plain = edits.__wrapped__
    cases = [
        ("conditon", "condition"),
        ("condition", "condition"),
        ("biological_repat", "x"),
        ("ab", "ba"),
        ("", "abc"),
        ("techincal_repeat", "technical_repeat"),
    ]
    assert [edits(a, b) for a, b in cases] == [plain(a, b) for a, b in cases]
    assert [edits(a, b) for a, b in cases] == [1, 0, 16, 1, 3, 1]
    before = edits.cache_info().hits
    edits("conditon", "condition")
    assert edits.cache_info().hits == before + 1
    assert edits.cache_info().maxsize is not None
    assert typing_error_of("conditon", {"condition": "condition"}) == "condition"
    assert typing_error_of("condition", {"condition": "condition"}) is None


def test_an_embeddings_names_are_compared_with_the_shared_columns_once():
    # 2,560 column names were compared again at each of a report's forty checks: the cache
    # held fewer pairs than one check makes (#601).
    from morphocoverage._spelling import edits

    names = [f"network_unit_{i:04d}" for i in range(2560)]
    assert [canonical_spelling(n) for n in names] == [None] * len(names)
    compared = edits.cache_info().misses
    assert [canonical_spelling(n) for n in names] == [None] * len(names)
    assert edits.cache_info().misses == compared


def test_remembered_spellings_are_the_computed_ones_and_follow_a_renamed_table():
    # An answer is kept by the name's text, never by the table: a column renamed in place is
    # judged by its new name.
    from morphocoverage.metadata import check_canonical_spellings

    names = ["Z", "z", "Conditions", "condition", "conditon", "Metadata_Z", "Repeat.1", "area", ""]
    for _ in range(2):  # computed, then remembered
        assert [canonical_spelling(n) for n in names] == [
            canonical_spelling.__wrapped__(n) for n in names
        ]
    assert [canonical_spelling(n) for n in (1, None, ["Z"], ("Z",))] == [None] * 4
    table = pd.DataFrame({"area": [1.0]})
    check_canonical_spellings(table, None, ())
    table.columns = ["Conditions"]
    with pytest.raises(ValueError, match="non-canonical spelling of MorphoBricks column"):
        check_canonical_spellings(table, None, ())


def test_names_far_apart_in_length_are_the_same_answer_as_when_compared():
    from morphocoverage._spelling import edits, typing_error_of

    target = "biologicalrepeat"
    for name in (target[:-1], target[:-2], target + "s", target + "id", "x" * 16, "x"):
        allowed = 2 if abs(len(name) - len(target)) <= 1 else 1
        expected = target if 0 < edits(name, target) <= allowed else None
        assert typing_error_of(name, {target: target}) == expected


def test_the_stain_columns_of_fiberfeatures_are_settings_not_groups():
    cells, fovs = _plate_tables()
    fields = cells["image_file"].astype(str)
    white = fields.map({f: f"{120 + i // 2},130,140" for i, f in enumerate(sorted(set(fields)))})
    one = cells.assign(rgb_preset="he_eosin", rgb_white=white)  # a white estimated per image
    accepted, check = _agree(one, fovs)
    assert accepted and not any("rgb_" in t for t in _warning_titles(check))
    assert any("stain setting 'he_eosin'" in line for line in check.understood)
    # Two settings in one table, on the same fields or one per condition: refused (owner,
    # 24 December 2026), unless they are groups, which are never pooled.
    both = pd.concat([one, one.assign(rgb_preset="he_custom", area=one["area"] * 1.7)])
    split = one.assign(rgb_preset=one["condition"].map(lambda c: f"preset_{c}"))
    for mixed in (both, split):
        accepted, check = _agree(mixed, fovs)
        assert not accepted
        assert [p.code for p in check.problems if p.level == "error"] == ["stain_settings_mixed"]
        with pytest.raises(ValueError, match="2 stain settings, which are not analysed together"):
            validate_input_tables(mixed, fovs=fovs, feature_cols=["area"], observation_unit="cell")
    kept = both[both["rgb_preset"] == "he_custom"]  # as the message says
    assert _agree(kept, fovs)[0]
    assert _agree(one.assign(rgb_preset=one["rgb_preset"].where(one.index > 5, " ")), fovs)[0]
    groups = ["condition", "biological_repeat", "rgb_preset"]
    named = fovs.assign(rgb_preset=fovs["condition"].map(lambda c: f"preset_{c}"))
    accepted, check = _agree(split, named, group_cols=groups)
    assert accepted and not any("stain settings" in t for t in _warning_titles(check))


def test_the_live_session_refuses_a_second_stain_setting():
    """The field is refused, and the session goes on as it was."""
    cells, fovs = _plate_tables()
    session = OnlineSession(
        strategies=[FixedFOVStrategy(3)],
        feature_cols=["area"],
        objective=ObjectiveConfig("population"),
        observation_unit="cell",
    )
    first, second, *_ = (row for _, row in fovs.iterrows())
    rows = [cells[cells["image_file"] == row["image_file"]] for row in (first, second)]
    session.add_fov(rows[0].assign(rgb_preset="he_eosin"), dict(first))
    with pytest.raises(ValueError, match="2 stain settings"):
        session.add_fov(rows[1].assign(rgb_preset="he_custom"), dict(second))
    session.add_fov(rows[1].assign(rgb_preset="he_eosin"), dict(second))


def _white_table(whites):
    """The plate tables as he_eosin rows; ``whites`` gives each field's white from its number."""
    cells, fovs = _plate_tables()
    fields = cells["image_file"].astype(str)
    number = fields.map({f: i for i, f in enumerate(sorted(set(fields)))})
    return cells.assign(rgb_preset="he_eosin", rgb_white=number.map(whites)), fovs


def _white_warnings(cells, fovs, **arguments):
    accepted, check = _agree(cells, fovs, **arguments)
    assert accepted
    named = [line for line in check.understood if "rgb_white" in line]
    return [t for t in _warning_titles(check) if "white" in t], named


def test_one_image_with_two_whites_is_warned_about():
    cells, fovs = _white_table(lambda i: "240,240,240")
    again = cells.assign(rgb_white="200,205,210", area=cells["area"] * 1.3)
    said, named = _white_warnings(pd.concat([cells, again]), fovs)
    assert len(said) == 1 and "converted with more than one white" in said[0]
    assert "'200,205,210' and '240,240,240'" in named[0]


@pytest.mark.parametrize("absent", [None, float("nan"), ""])
def test_a_white_in_some_rows_only_is_warned_about(absent):
    said, _ = _white_warnings(*_white_table(lambda i: "240,240,240" if i % 2 else absent))
    assert len(said) == 1 and "without one" in said[0]
    # Without a white anywhere (its column empty), nothing is said.
    assert _white_warnings(*_white_table(lambda i: absent)) == ([], [])


def test_one_white_per_condition_is_named_not_warned_about():
    cells, fovs = _white_table(lambda i: "240,240,240")
    per = {c: f"24{i},240,240" for i, c in enumerate(sorted(set(cells["condition"])))}
    said, named = _white_warnings(cells.assign(rgb_white=cells["condition"].map(per)), fovs)
    assert said == [] and all(white in named[0] for white in per.values())


def test_two_stated_whites_within_one_group_are_named():
    said, named = _white_warnings(*_white_table(lambda i: ("240,240,240", "200,205,210")[i % 2]))
    assert said == [] and "'200,205,210' and '240,240,240'" in named[0]


def test_whites_estimated_per_image_or_time_point_are_not_warned_about():
    cells, fovs = _white_table(lambda i: f"{200 + i},210,220")
    assert _white_warnings(cells, fovs)[0] == []
    later = cells.assign(t=1, rgb_white="190,200,210", area=cells["area"] * 1.1)
    both = pd.concat([cells.assign(t=0), later])
    assert _white_warnings(both, fovs, observation_unit="frame")[0] == []
