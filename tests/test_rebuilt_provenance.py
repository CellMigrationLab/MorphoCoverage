"""A FOV table rebuilt from the observations keeps its provenance in the returned objects, not
only in the rendered text (Spec ADR 0007 T5; ChatGPT review bq B2, L44; the #680 review's low
items): the overview's acquired-empty count is ``pd.NA`` with ``acquisition_scope`` saying what
its fields are, the sufficiency's fields without observations are ``pd.NA``, the
embedding-only report (the public ``report`` API) keeps the flag, and ``report_full`` never
calls the rebuilt fields "acquired".

Regression: before, ``Report.results["overview"].counts["empty_fields"]``, its layout's
``empty_fields`` and the sufficiency's ``fovs_without_observations`` held 0 on a rebuilt FOV
table, and an embedding-only report dropped the flag.
"""

from __future__ import annotations

import io
import json
import warnings

import pandas as pd
import pytest
from _helpers_sufficiency import PERMUTED, POPULATION, _novel_acquisition
from _helpers_table import FEATURES, TABLE_SETTINGS, fiber_table

from morphocoverage import validate_input_tables
from morphocoverage.retrospective.overview import (
    ACQUIRED_FIELDS,
    OBSERVED_FIELDS,
    dataset_overview,
)
from morphocoverage.strategies.support_novelty import SupportNoveltyEstimator
from morphocoverage.sufficiency import sufficiency_report
from morphocoverage.sufficiency_null import (
    COUNT_INVALID,
    EMPTY_UNKNOWN,
    FIELDS_JUDGED_CODES,
    SCOPE_INVALID,
    SCOPE_MISSING,
    FieldsJudgedRefused,
    fields_judged,
    known_count,
    uninformative_sentence,
)
from morphocoverage.workflows import document, report
from morphocoverage.workflows._html_data import json_island
from morphocoverage.workflows._report_steps import REBUILT_LIMIT
from morphocoverage.workflows.notebook_steps import acquisition_overview
from morphocoverage.workflows.setup import Setup
from morphocoverage.workflows.table_input import load_table

NOVELTY = SupportNoveltyEstimator(1.0, 1, None, 3, 3)


def _tables(tmp_path, rebuilt: bool):
    settings = {**TABLE_SETTINGS, "table": dict(TABLE_SETTINGS["table"])}
    if rebuilt:
        del settings["table"]["fovs"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        loaded = load_table(fiber_table(tmp_path), settings)
    assert loaded.fovs_from_observations is rebuilt
    return loaded


def _report(loaded, **fields):
    setup = Setup(observation_unit="cell", control={"condition": "ctrl"}, **fields)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return report(
            loaded.objects,
            loaded.fovs,
            setup,
            fovs_from_observations=loaded.fovs_from_observations,
        )


@pytest.fixture(scope="module")
def reports(tmp_path_factory):
    found = {}
    for rebuilt in (True, False):
        loaded = _tables(tmp_path_factory.mktemp(f"r{rebuilt}"), rebuilt)
        found[rebuilt] = _report(
            loaded, readout="nematic_order", features=tuple(FEATURES), novelty=NOVELTY
        )
    return found


def test_the_overview_returns_an_unknown_acquired_empty_count(reports) -> None:
    overview = reports[True].results["overview"]
    assert overview.counts["empty_fields"] is pd.NA
    assert overview.layout["empty_fields"].dtype == "Int64"
    assert overview.layout["empty_fields"].isna().all() and len(overview.layout)
    assert overview.settings["fovs_from_observations"] is True
    assert overview.settings["acquisition_scope"] == OBSERVED_FIELDS


def test_a_given_fov_table_counts_its_acquired_empty_fields(reports) -> None:
    overview = reports[False].results["overview"]
    assert overview.counts["empty_fields"] == 1  # the acquisition's empty field
    assert int(overview.layout["empty_fields"].sum()) == 1
    assert overview.settings["fovs_from_observations"] is False
    assert overview.settings["acquisition_scope"] == ACQUIRED_FIELDS


def test_the_sufficiency_fields_without_observations_are_unknown(reports) -> None:
    rebuilt = reports[True].results["sufficiency"].next_fov
    given = reports[False].results["sufficiency"].next_fov
    assert len(rebuilt) and rebuilt["fovs_without_observations"].isna().all()
    assert given["fovs_without_observations"].notna().all()
    assert int(given["fovs_without_observations"].sum()) == 1


def test_report_full_never_calls_the_rebuilt_fields_acquired(reports) -> None:
    rebuilt = " ".join(reports[True].summary(detail="full").split())
    given = " ".join(reports[False].summary(detail="full").split())
    fields = reports[True].results["overview"].counts["fields"]
    assert f"in {fields} fields with cells, empty fields unknown" in rebuilt
    assert "acquired field" not in reports[True].results["overview"].summary(detail="full")
    assert "acquired fields" in given or "acquired field" in given
    assert "0 without" not in rebuilt and "none empty" not in rebuilt


def _embedding_report(tmp_path, rebuilt: bool):
    loaded = _tables(tmp_path, rebuilt=rebuilt)
    objects = loaded.objects
    key = ["condition", "biological_repeat", "technical_repeat", "image_file", "label_id", "c"]
    table = objects[key].assign(dino_0=objects["nematic_order"], dino_1=objects["entropy_mean"])
    setup = Setup(observation_unit="cell", control={"condition": "ctrl"})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return report(
            objects[[c for c in objects.columns if c not in FEATURES]],
            loaded.fovs,
            setup,
            feature_tables={"dino": table},
            fovs_from_observations=rebuilt,
        )


def test_an_embedding_only_report_keeps_the_rebuilt_provenance(tmp_path) -> None:
    """The public ``report`` API on an embedding-only setup (review bq B2: it returned before
    the flag reached the overview and the document)."""
    found = _embedding_report(tmp_path, rebuilt=True)
    overview = found.results["overview"]
    assert overview.counts["empty_fields"] is pd.NA
    assert overview.settings["acquisition_scope"] == OBSERVED_FIELDS
    assert REBUILT_LIMIT in found.document.notes
    assert found.settings["fovs_from_observations"] is True


@pytest.mark.parametrize("rebuilt", [True, False])
def test_report_settings_always_say_whether_the_fov_table_was_rebuilt(
    reports, tmp_path, rebuilt
) -> None:
    """``Report.settings["fovs_from_observations"]`` is ``True`` or ``False``, as the
    overview's (#680 review round 2, item 7: it was absent with a FOV table given)."""
    assert reports[rebuilt].settings["fovs_from_observations"] is rebuilt
    assert _embedding_report(tmp_path, rebuilt).settings["fovs_from_observations"] is rebuilt


@pytest.mark.parametrize("rebuilt", [True, False])
def test_an_embedding_only_report_is_summarised_and_documented(tmp_path, rebuilt) -> None:
    """An embedding-only report replays nothing, so its summary and ``document`` say no replay
    settings. Regression (#680 review round 2): its settings held only the rebuilt flag, and
    ``summary``, ``document`` and the HTML footer raised ``KeyError: 'recorded_order'``."""
    found = _embedding_report(tmp_path, rebuilt)
    assert "random_state" not in found.summary(detail="full")
    assert "random_state" not in document(found).summary(detail="full")


def test_the_notebook_acquisition_overview_says_unknown_on_a_rebuilt_table(tmp_path) -> None:
    """The notebook's exported acquisition table (``acquisition_overview``)."""
    from morphocoverage.schema import validate_input_tables

    loaded = _tables(tmp_path, rebuilt=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        validated = validate_input_tables(
            loaded.objects, feature_cols=list(FEATURES), observation_unit="cell"
        )
    assert validated.fovs_from_observations
    table = acquisition_overview(validated)
    assert table["empty_fields"].isna().all()
    assert table["fovs_from_observations"].all()
    assert table["acquisition_scope"].eq(OBSERVED_FIELDS).all()


def test_the_notebook_acquisition_overview_says_its_scope_on_a_given_table(tmp_path) -> None:
    """With a FOV table the fields are every acquired field, and the counts stay known."""
    from morphocoverage.schema import validate_input_tables

    loaded = _tables(tmp_path, rebuilt=False)
    validated = validate_input_tables(
        loaded.objects, fovs=loaded.fovs, feature_cols=list(FEATURES), observation_unit="cell"
    )
    table = acquisition_overview(validated)
    assert not table["fovs_from_observations"].any()
    assert table["acquisition_scope"].eq(ACQUIRED_FIELDS).all()
    assert table["empty_fields"].notna().all()


# --- #688: the counts' provenance in the tables, and their serialisation ----------------------


@pytest.mark.parametrize("rebuilt", [True, False])
def test_the_tables_holding_the_counts_carry_their_provenance(reports, rebuilt) -> None:
    """The overview's layout and the next-field table say, on every row, whether the FOV table
    was rebuilt and what its fields are, as the overview's settings say it."""
    scope = OBSERVED_FIELDS if rebuilt else ACQUIRED_FIELDS
    found = reports[rebuilt].results
    for table in (found["overview"].layout, found["sufficiency"].next_fov):
        assert len(table)
        assert table["fovs_from_observations"].tolist() == [rebuilt] * len(table)
        assert table["acquisition_scope"].tolist() == [scope] * len(table)


@pytest.mark.parametrize("rebuilt", [True, False])
def test_the_unknown_counts_are_blank_in_csv_beside_their_scope(reports, rebuilt) -> None:
    """A table's CSV: an unknown count is a blank cell, read back as missing, never 0; its
    ``acquisition_scope`` cell says why. A given FOV table's counts are whole numbers."""
    found = reports[rebuilt].results
    tables = {
        "empty_fields": found["overview"].layout,
        "fovs_without_observations": found["sufficiency"].next_fov,
    }
    for column, table in tables.items():
        text = table.to_csv(index=False)
        assert "<NA>" not in text
        again = pd.read_csv(io.StringIO(text))
        assert bool(again[column].isna().all()) is rebuilt
        assert bool(again[column].notna().all()) is not rebuilt
        assert set(again["acquisition_scope"]) == {OBSERVED_FIELDS if rebuilt else ACQUIRED_FIELDS}
        assert set(again["fovs_from_observations"]) == {rebuilt}


def test_the_pages_json_writes_an_unknown_count_as_null() -> None:
    """The page's data (``json_island``): ``pd.NA`` is ``null``, never the text ``<NA>``."""
    assert json.loads(json_island({"empty": [pd.NA, 2]})) == {"empty": [None, 2]}


def _silent(scope: str, empty) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "fovs_imaged": [12],
            "fovs_without_observations": pd.array([empty], dtype="Int64"),
            "acquisition_scope": [scope],
            "null_rate": [0.4],
        }
    )


def test_the_fields_judged_are_said_from_the_scope_never_from_an_unknown_count() -> None:
    """``uninformative_sentence`` (#688): fields with observations only, the count imaged is
    the count judged; acquired fields, the known empty ones are taken off; an unknown count
    on acquired fields is refused, never read as 0."""
    observed = uninformative_sentence(_silent(OBSERVED_FIELDS, pd.NA), 1)
    acquired = uninformative_sentence(_silent(ACQUIRED_FIELDS, 2), 1)
    assert observed is not None and "with 12 fields" in observed
    assert acquired is not None and "with 10 fields" in acquired
    with pytest.raises(FieldsJudgedRefused) as unknown:
        uninformative_sentence(_silent(ACQUIRED_FIELDS, pd.NA), 1)
    assert unknown.value.code == EMPTY_UNKNOWN
    assert known_count(pd.NA) is None and known_count(None) is None and known_count(0) == 0


def test_fields_judged_refuses_with_a_code_never_a_bare_error() -> None:
    """A hand-built row (#719): no ``acquisition_scope``, or acquired fields with the empty
    count absent or unknown, is refused with a named code, not ``KeyError``/``TypeError``."""
    row = _silent(ACQUIRED_FIELDS, 2).iloc[0]
    assert fields_judged(row) == 10
    cases = {
        SCOPE_MISSING: row.drop("acquisition_scope"),
        EMPTY_UNKNOWN: _silent(ACQUIRED_FIELDS, pd.NA).iloc[0],
    }
    cases[f"{EMPTY_UNKNOWN} absent"] = row.drop("fovs_without_observations")
    for code, bad in cases.items():
        with pytest.raises(FieldsJudgedRefused) as refused:
            fields_judged(bad)
        assert refused.value.code == code.split()[0] and refused.value.code in FIELDS_JUDGED_CODES
        assert not isinstance(refused.value, (KeyError, TypeError))


@pytest.mark.parametrize(
    ("changes", "code", "said"),
    [
        ({"acquisition_scope": None}, SCOPE_MISSING, "no acquisition_scope"),
        ({"acquisition_scope": pd.NA}, SCOPE_MISSING, "no acquisition_scope"),
        ({"acquisition_scope": "acquired"}, SCOPE_INVALID, "'acquired', neither"),
        ({"fovs_from_observations": True}, SCOPE_INVALID, "contradicts"),
        ({"fovs_without_observations": 13}, COUNT_INVALID, "13 fields without observations"),
        ({"fovs_without_observations": 2.9}, COUNT_INVALID, "not a whole number"),
        ({"fovs_without_observations": -1}, COUNT_INVALID, "not a whole number"),
        ({"fovs_without_observations": "2"}, COUNT_INVALID, "not a whole number"),
        ({"fovs_imaged": pd.NA}, COUNT_INVALID, "no fovs_imaged"),
        ({"fovs_imaged": True}, COUNT_INVALID, "not a whole number"),
    ],
    ids=[
        "scope None",
        "scope NA",
        "scope unknown",
        "scope contradicts flag",
        "empty above imaged",
        "fractional",
        "negative",
        "text",
        "imaged unknown",
        "imaged bool",
    ],
)
def test_fields_judged_refuses_an_invalid_scope_or_count(changes, code, said) -> None:
    """Guards against a hand-built row whose scope is neither of the two, or whose counts are
    not whole numbers of fields, read as acquired fields with its counts truncated (``'typo'``
    with 2 empty of 12 gave 10; 2.9 empty gave 10; 13 empty gave -1; a missing scope or count
    raised a bare ``TypeError``)."""
    row = _silent(ACQUIRED_FIELDS, 2).iloc[0].copy()
    row["fovs_from_observations"] = False
    for column, value in changes.items():
        row[column] = value
    with pytest.raises(FieldsJudgedRefused) as refused:
        fields_judged(row)
    assert refused.value.code == code and code in FIELDS_JUDGED_CODES
    assert said in str(refused.value)


def test_fields_judged_reads_an_integral_count_from_a_csv() -> None:
    """A count read back from a CSV as a float (2.0) is the same whole number."""
    row = _silent(ACQUIRED_FIELDS, 2).iloc[0].copy()
    row["fovs_without_observations"], row["fovs_imaged"] = 2.0, 12.0
    assert fields_judged(row) == 10
    observed = _silent(OBSERVED_FIELDS, pd.NA).iloc[0].copy()
    observed["fovs_from_observations"] = True
    assert fields_judged(observed) == 12


def test_the_library_overview_of_a_rebuilt_table_says_unknown(tmp_path) -> None:
    """``dataset_overview`` without a FOV table rebuilds one: its empty fields are unknown
    and its provenance is said, as the report's."""
    loaded = _tables(tmp_path, rebuilt=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        found = dataset_overview(loaded.objects, None, feature_cols=list(FEATURES))
    assert found.counts["empty_fields"] is pd.NA
    assert found.settings["acquisition_scope"] == OBSERVED_FIELDS
    assert found.layout["acquisition_scope"].eq(OBSERVED_FIELDS).all()


def _two_labelled(column: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Two fields of 2 observations each, labelled ``A`` and ``B`` in ``column``."""
    objects = pd.DataFrame({"image_file": ["f1", "f1", "f2", "f2"], "x": [1.0, 2.0, 3.0, 4.0]})
    return objects, pd.DataFrame({"image_file": ["f1", "f2"], column: ["A", "B"]})


@pytest.mark.parametrize(
    "column", ["objects", "empty_fields", "fovs_from_observations", "acquisition_scope"]
)
def test_a_group_named_as_an_overview_column_is_refused_never_overwritten(column) -> None:
    """Guards against the count or provenance columns overwriting a declared group of the
    same name: two groups ``A`` and ``B`` read as one group labelled with a count, a flag or a
    scope. Refused, with the name and the remedy."""
    objects, fovs = _two_labelled(column)
    validated = validate_input_tables(objects, fovs=fovs, feature_cols=["x"], group_cols=[column])
    with pytest.raises(ValueError, match=rf"\['{column}'\] has the name of a column"):
        acquisition_overview(validated)
    with pytest.raises(ValueError, match="rename it in the tables and in condition_col$"):
        dataset_overview(objects, fovs, feature_cols=["x"], condition_col=column)


@pytest.mark.parametrize("column", ["fovs_from_observations", "acquisition_scope"])
def test_a_group_named_as_a_next_field_column_is_refused_never_overwritten(column) -> None:
    """Guards against ``next_fov``'s provenance overwriting a declared group of that name
    (both groups then labelled ``acquired fields``)."""
    objects, fovs = _novel_acquisition()
    fovs[column] = ["A" if i % 2 else "B" for i in range(len(fovs))]
    with pytest.raises(ValueError, match=rf"\['{column}'\] has the name of a column the next"):
        sufficiency_report(
            objects,
            fovs,
            feature_cols=["a", "b"],
            strategies=[],
            objective=POPULATION,
            orders=PERMUTED,
            novelty=SupportNoveltyEstimator(0.5, 1, None, 2, 3),
            group_cols=[column],
        )


def test_groups_named_otherwise_keep_their_labels_beside_the_provenance() -> None:
    """The check refuses only those names: another group keeps both labels and its scope."""
    objects, fovs = _two_labelled("site")
    validated = validate_input_tables(objects, fovs=fovs, feature_cols=["x"], group_cols=["site"])
    table = acquisition_overview(validated)
    assert list(table.index) == ["A", "B"] and list(table["objects"]) == [2, 2]
    assert set(table["acquisition_scope"]) == {ACQUIRED_FIELDS}


@pytest.mark.parametrize("column", ["fields", "objects_per_field"])
def test_the_notebook_overview_refuses_a_group_named_as_its_counts(column) -> None:
    """Guards against the notebook's own count columns overwriting a group of that name."""
    objects, fovs = _two_labelled(column)
    validated = validate_input_tables(objects, fovs=fovs, feature_cols=["x"], group_cols=[column])
    with pytest.raises(ValueError, match=rf"\['{column}'\].*acquisition overview.*group_cols$"):
        acquisition_overview(validated)


@pytest.mark.parametrize(
    ("argument", "column"),
    [("condition_col", "fields"), ("repeat_col", "objects"), ("technical_col", "fields")],
)
def test_the_overview_layout_refuses_a_key_named_as_its_columns(argument, column) -> None:
    """Guards against a condition, repeat or technical column named as a column of the layout
    (``fields``, ``objects``): refused, naming the argument that declared it. (A column named
    ``technical_repeats`` is already refused by the validator as a near-miss spelling.)"""
    objects, fovs = _two_labelled(column)
    with pytest.raises(ValueError, match=rf"overview's layout.*in {argument}$"):
        dataset_overview(objects, fovs, feature_cols=["x"], **{argument: column})


def test_unused_categories_are_no_acquired_group() -> None:
    """A categorical group column with a category no field holds gives no row of 0 fields
    (``observed=True``; pandas 2.x grouped unused categories by default)."""
    objects, fovs = _two_labelled("condition")
    fovs["condition"] = pd.Categorical(fovs["condition"], categories=["A", "B", "C"])
    validated = validate_input_tables(
        objects, fovs=fovs, feature_cols=["x"], group_cols=["condition"]
    )
    assert list(acquisition_overview(validated).index) == ["A", "B"]
    layout = dataset_overview(objects, fovs, feature_cols=["x"]).layout
    assert list(layout["condition"].astype(str)) == ["A", "B"]
