"""The example notebook's steps (``workflows.notebook_steps``) and figures (``notebook_figures``).

The notebook's run and its comparison with the Python route are ``test_notebook_route.py``;
these check each step on small tables, quickly.
"""

from __future__ import annotations

import pandas as pd
import pytest
from matplotlib.figure import Figure

from morphocoverage import validate_input_tables
from morphocoverage.retrospective import dataset_overview
from morphocoverage.workflows import notebook_figures
from morphocoverage.workflows.notebook_steps import (
    acquisition_overview,
    comma_separated,
    features_by_prefix,
    first_group,
    positive_control,
    recorded_order,
    recorded_stage,
    whole_numbers,
)


def _tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    # Two groups of two fields; P2 of group A has no object and stays a field.
    fovs = pd.DataFrame(
        {
            "condition": ["A", "A", "B", "B"],
            "biological_repeat": ["1", "1", "1", "1"],
            "position_id": ["P1", "P2", "P1", "P3"],
            "acquisition_order": [2, 1, 1, 2],
        }
    )
    objects = pd.DataFrame(
        {
            "condition": ["A", "A", "B", "B", "B"],
            "biological_repeat": ["1"] * 5,
            "position_id": ["P1", "P1", "P1", "P3", "P3"],
            "x_area": [1.0, 2.0, 3.0, 4.0, 5.0],
        }
    )
    return objects, fovs


def test_the_boxes_text_is_read_in_order() -> None:
    assert comma_separated(" a, ,b ,c,") == ("a", "b", "c")
    assert whole_numbers("2, 4, 8") == [2, 4, 8]
    with pytest.raises(ValueError):
        whole_numbers("2, four")


def test_features_are_chosen_by_prefix_in_table_order_never_all_numeric() -> None:
    objects = pd.DataFrame(columns=["Nuclei_b", "label_id", "Cytoplasm_a", "Nuclei_a", "x"])
    assert features_by_prefix(objects, "Nuclei_, Cytoplasm_") == (
        "Nuclei_b",
        "Cytoplasm_a",
        "Nuclei_a",
    )
    assert features_by_prefix(objects, "") == ()


def test_order_and_stage_only_when_recorded() -> None:
    fovs = pd.DataFrame(columns=["acquisition_order", "stage_x_um", "stage_y_um"])
    assert recorded_order(fovs) == "acquisition_order"
    assert recorded_stage(fovs) == ("stage_x_um", "stage_y_um")
    assert recorded_order(fovs.drop(columns="acquisition_order")) is None
    assert recorded_stage(fovs.drop(columns="stage_y_um")) is None


def test_a_positive_control_needs_a_negative_control_and_novelty(capsys) -> None:
    fovs = pd.DataFrame({"repeat_group": ["1"]})
    assert positive_control(fovs, "", negative="MOCK", novelty=object()) is None
    assert capsys.readouterr().out == ""
    assert positive_control(fovs, "YAP", negative="", novelty=object()) is None
    assert positive_control(fovs, "YAP", negative="MOCK", novelty=None) is None
    assert "left out" in capsys.readouterr().out
    control = positive_control(fovs, "YAP", negative="MOCK", novelty=object())
    assert control.selector == {"condition": "YAP"}
    assert (control.fovs_seen, control.planted_objects) == (10, 5)


def test_the_overview_counts_fields_without_objects() -> None:
    objects, fovs = _tables()
    validated = validate_input_tables(
        objects, fovs=fovs, feature_cols=["x_area"], group_cols=["condition", "biological_repeat"]
    )
    overview = acquisition_overview(validated)
    assert overview["fields"].tolist() == [2, 2]
    assert overview["empty_fields"].tolist() == [1, 0]
    assert overview["objects"].tolist() == [2, 3]


def test_the_overview_counts_as_the_report_counts() -> None:
    """One count of objects per field (``field_counts``): the notebook's table and the
    report's overview agree group by group, and the counts are whole numbers."""
    objects, fovs = _tables()
    keys = ["condition", "biological_repeat"]
    validated = validate_input_tables(objects, fovs=fovs, feature_cols=["x_area"], group_cols=keys)
    notebook = acquisition_overview(validated).reset_index()
    report = dataset_overview(objects, fovs, feature_cols=["x_area"], group_cols=keys).layout
    columns = [*keys, "fields", "empty_fields", "objects"]
    pd.testing.assert_frame_equal(notebook[columns], report[columns], check_dtype=False)
    assert pd.api.types.is_integer_dtype(notebook["objects"])


def test_no_field_is_dropped_for_a_missing_group_label() -> None:
    """A missing group label never reaches the count: it is refused, with its column named,
    rather than its fields left out of the table."""
    objects, fovs = _tables()
    fovs.loc[1, "condition"] = None
    with pytest.raises(ValueError, match="condition"):
        validate_input_tables(objects, fovs=fovs, feature_cols=["x_area"], group_cols=["condition"])


def test_the_replay_is_the_first_group_in_acquisition_order() -> None:
    objects, fovs = _tables()
    validated = validate_input_tables(
        objects, fovs=fovs, feature_cols=["x_area"], group_cols=["condition", "biological_repeat"]
    )
    replay = first_group(validated, "acquisition_order")
    assert replay.fields["position_id"].tolist() == ["P2", "P1"]
    assert replay.label == {"condition": "A", "biological_repeat": "1"}
    assert "acquisition_order" in replay.metadata_cols
    assert replay.objects_of(replay.fields.iloc[0]).empty
    assert replay.objects_of(replay.fields.iloc[1])["x_area"].tolist() == [1.0, 2.0]


def test_the_figures_are_built_without_pyplot() -> None:
    variability = type(
        "Variability",
        (),
        {
            "groups": pd.DataFrame({"condition": ["A", "B"], "design_effect": [1.5, None]}),
            "group_cols": ("condition",),
        },
    )()
    figure = notebook_figures.design_effect_figure(variability, title="t")
    assert isinstance(figure, Figure)
