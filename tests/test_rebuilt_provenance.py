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

import warnings

import pandas as pd
import pytest
from _helpers_table import FEATURES, TABLE_SETTINGS, fiber_table

from morphocoverage.retrospective.overview import ACQUIRED_FIELDS, OBSERVED_FIELDS
from morphocoverage.strategies.support_novelty import SupportNoveltyEstimator
from morphocoverage.workflows import document, report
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
