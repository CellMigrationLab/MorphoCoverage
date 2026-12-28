"""“Do the conditions differ?” read condition by condition: one verdict and its evidence
(``reading_text``)."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from morphocoverage.retrospective.report_status import conditions_status
from morphocoverage.sampling_unit.contrast import condition_contrast
from morphocoverage.sampling_unit.reading_text import (
    CONFIRMED,
    MIXED,
    NOT_SIGNIFICANT,
    NOT_TESTED,
    ONE_REPEAT,
    condition_readings,
    readings_headline,
)

LAB = Path(__file__).resolve().parents[1] / "data" / "lab"
sys.path.insert(0, str(LAB))
import catalog


def _contrast(repeats, cells=None, targets=None):
    return SimpleNamespace(
        table=pd.DataFrame(),
        settings={"repeat_col": "biological_repeat", "observation_unit": "cell"},
        repeats=pd.DataFrame(repeats),
        cells=pd.DataFrame(cells or []),
        targets=pd.DataFrame(targets or []),
    )


def _row(condition, lower, higher, p_raw, p_norm, n=3):
    return {
        "condition": condition,
        "control_condition": "CTRL",
        "repeats": n,
        "lower": lower,
        "higher": higher,
        "d_mean": -1.0 if lower else 1.0,
        "q_paired_t": p_raw,
        "q_paired_t_normalised": p_norm,
    }


def test_each_verdict_follows_the_direction_and_the_paired_test():
    contrast = _contrast(
        [
            _row("A", 3, 0, 0.03, 0.01),
            _row("B", 0, 3, 0.4, 0.3),
            _row("C", 1, 2, 0.9, 0.9),
            _row("D", 2, 0, np.nan, np.nan, n=2),
        ]
    )
    readings = condition_readings(contrast).set_index("condition")
    assert readings.loc["A", "verdict"] == CONFIRMED
    # Audit 8 (owner, 2026-10-06): the trend verdict from 6 repeats only.
    assert readings.loc["B", "verdict"] == NOT_SIGNIFICANT
    assert readings.loc["B", "direction"] == "higher"
    assert readings.loc["C", "verdict"] == MIXED
    # Two repeats: the same direction, but the paired test cannot run.
    assert readings.loc["D", "verdict"] == NOT_TESTED
    assert "the paired test needs 3 biological repeats" in readings.loc["D", "reading"]
    assert "paired t-test on the 3 repeat means p 0.010" in readings.loc["A", "reading"]


def test_the_normalised_paired_test_is_read_and_a_disagreeing_raw_one_named():
    readings = condition_readings(_contrast([_row("A", 3, 0, 0.2, 0.01)]))
    [text] = readings["reading"]
    assert readings["verdict"].iloc[0] == CONFIRMED
    assert "paired t-test on the 3 repeat means p 0.010; on raw values p 0.20" in text


def test_three_equal_repeat_changes_are_not_read_as_too_few_repeats():
    """#90: with 3 repeats whose changes are all equal (0 for a label absent from both sides)
    the paired test has no spread; the reading said it needs 3 repeats."""
    readings = condition_readings(_contrast([_row("A", 0, 0, np.nan, np.nan)]))
    [text] = readings["reading"]
    assert "needs 3" not in text
    assert "no paired test: the change is the same in every biological repeat" in text


def test_one_repeat_is_its_own_verdict():
    readings = condition_readings(_contrast([_row("A", 1, 0, np.nan, np.nan, n=1)]))
    assert readings["verdict"].iloc[0] == ONE_REPEAT
    assert "lower than the control in its one biological repeat" in readings["reading"].iloc[0]


@pytest.fixture(scope="module")
def glioma():
    data = catalog.load("cct7_cct8_glioma_cdm_tracks")
    return condition_contrast(
        *data.tables, feature="Mean Speed", control=data.control, observation_unit="track"
    )


def test_the_glioma_reading_names_why_the_raw_test_differs(glioma):
    """CCT7 and CCT8 were imaged in separate repeats: the raw pooled test is significant for
    CCT7 only because it pools the CCT8 repeats' control; balanced and normalised, it is not."""
    readings = condition_readings(glioma).set_index("condition")
    assert readings.loc["siCCT7#3", "verdict"] == MIXED
    text = readings.loc["siCCT7#3", "reading"]
    assert "the raw pooled test is not read here: it pools the control of repeats" in text
    assert "(balanced, normalised; with no real effect it gives p ≤ 0.05 in at least" in text
    assert readings.loc["siCCT8#5", "verdict"] == NOT_SIGNIFICANT
    assert (
        "siCCT8#8 (CCT8) agrees in 3 of 3 biological repeats" in readings.loc["siCCT8#5", "reading"]
    )
    _, headline = conditions_status(glioma, None)
    # Nothing confirmed for the readout: said first, as the caution.
    assert headline.startswith(
        "Mean Speed, 4 conditions against the control, each in 3 biological repeats (6 in "
        "all): not significant across repeats: siCCT8#5 and siCCT8#8 "
        "(lower); no consistent direction: siCCT7#3 and "
        "siCCT7#6"
    )
    short = " ".join(glioma.summary().split())
    assert short.startswith(
        "Design: 2 sub-experiments, each with its own siCTRL in its own 3 biological repeats "
        "(siCCT7#3 and siCCT7#6; siCCT8#5 and siCCT8#8). Reading, condition by condition"
    )
    # The control shift between the CCT7 and CCT8 repeats is named where it matters.
    assert "The control means differ up to 1.8x between biological repeats" in short


def test_a_pilot_headline_counts_the_cell_level_test():
    data = catalog.load("cct8_cdm_morphology")
    objects, fovs = data.tables
    one = condition_contrast(
        objects[objects["biological_repeat"] == "1"],
        fovs[fovs["biological_repeat"] == "1"],
        feature="Area",
        control=data.control,
        observation_unit="cell",
    )
    headline = readings_headline(one)
    assert headline.startswith(
        "Area, 2 conditions in one biological repeat (n = 1, so no conclusion across repeats):"
    )
    # One repeat (owner decision 91): the screen's p is said to check the distribution.
    assert (
        "; cell-level screen, a check of the data's distribution, not of reproducibility: 0 of 2 "
        "at p ≤ 0.05 (what its p is for: at typical variation between biological repeats, which "
        "one repeat cannot show," in headline
    )


def test_the_short_note_names_the_q_the_readings_use():
    """#313: the note said 'reproducible across repeats' uses the normalised q even where a
    repeat mean is not positive and the reading uses the raw one."""
    from morphocoverage._wording import NOT_CORRECTED
    from morphocoverage.sampling_unit.repeats_text import repeat_cautions

    def note(*rows):
        frame = pd.DataFrame(rows).assign(status="ok", p_paired_t=0.1, p_sign_flip=np.nan)
        [text] = repeat_cautions(_contrast(frame), full=False)
        # Plan v2 (owner, 2026-10-06): the note ends saying the q is within each family.
        joined = " ".join(text.split())
        assert joined.endswith(f" {NOT_CORRECTED}")
        return joined.removesuffix(f" {NOT_CORRECTED}")

    assert note(_row("A", 3, 0, 0.1, 0.1)).endswith("uses the normalised values.")
    assert note(_row("A", 3, 0, 0.1, np.nan)).endswith(
        "uses the raw values: a value of the feature is not positive, so there is no ratio to the "
        "control."
    )
    assert note(_row("A", 3, 0, 0.1, 0.1), _row("B", 3, 0, 0.1, np.nan)).endswith(
        "uses the normalised q, the raw q for B where a repeat mean is not positive."
    )
    readings = condition_readings(_contrast([_row("B", 3, 0, 0.01, np.nan)]))
    assert "(raw values)" in readings["reading"].iloc[0]


def test_conditions_compared_in_different_numbers_of_repeats_give_the_range():
    """#275: A compared in 4 repeats and B in 2 are not "across 4 biological repeats"."""
    from morphocoverage.retrospective.report_status_conditions import across_headline

    contrast = _contrast([_row("A", 0, 4, 0.01, 0.01, n=4), _row("B", 0, 2, None, None, n=2)])
    contrast.settings["feature"] = "area"
    assert readings_headline(contrast).startswith("area, 2 conditions across 2 to 4 biological")
    head = across_headline(contrast.repeats.assign(p_paired_t=np.nan), "biological_repeat")
    assert head.startswith("2 conditions across 2 to 4 biological repeats:")
    same = _contrast([_row("A", 0, 3, 0.01, 0.01), _row("B", 3, 0, 0.01, 0.01)])
    same.settings["feature"] = "area"
    assert readings_headline(same).startswith("area, 2 conditions across 3 biological repeats")


def test_seed11_the_trend_line_needs_six_repeats():
    from types import SimpleNamespace

    from morphocoverage.sampling_unit.reading_text import (
        CONSISTENT,
        NOT_SIGNIFICANT,
        condition_readings,
    )
    from morphocoverage.sampling_unit.whole_table import WholeTable
    from morphocoverage.workflows._whole_table import whole_headline

    def reading(n):
        row = {
            "condition": "A",
            "control_condition": "CTRL",
            "repeats": n,
            "lower": 0,
            "higher": n,
            "d_mean": 1.0,
            "q_paired_t": 0.4,
            "q_paired_t_normalised": 0.3,
        }
        contrast = SimpleNamespace(
            table=pd.DataFrame(),
            settings={"repeat_col": "biological_repeat", "observation_unit": "cell"},
            repeats=pd.DataFrame([row]),
            cells=pd.DataFrame(),
            targets=pd.DataFrame(),
        )
        return condition_readings(contrast).iloc[0]

    assert reading(5)["verdict"] == NOT_SIGNIFICANT
    assert "higher in 5 of 5 biological repeats" in reading(5)["reading"]
    assert reading(6)["verdict"] == CONSISTENT

    def whole(n):
        tests = pd.DataFrame(
            [{"table": "DINO", "condition": "a", "status": "tested", "repeats": n}]
        ).assign(same_way=n, q_repeats=0.4)
        return whole_headline(WholeTable(tests))[1]

    assert whole(5) == "no whole-table shift reproducible across repeats"
    assert whole(6).endswith("a shifted the same way in every repeat")


def _shared(control_fields: int, seed: int = 0):
    """ctrl in ``control_fields`` fields of 4 cells, a and b in 3 fields of 20, 4 repeats;
    a and b both 3 SDs higher on f0."""
    rng = np.random.default_rng(seed)
    rows = []
    for r in range(4):
        for condition, fields, cells in (("ctrl", control_fields, 4), ("a", 3, 20), ("b", 3, 20)):
            for f in range(fields):
                shift = 0.0 if condition == "ctrl" else 3.0
                for _ in range(cells):
                    rows.append(
                        {
                            "condition": condition,
                            "biological_repeat": f"R{r}",
                            "repeat_group": f"R{r}",
                            "image_file": f"{condition}{r}_{f}.tif",
                            "f0": 10 + shift + rng.normal(),
                            "f1": 10 + rng.normal(),
                        }
                    )
    objects = pd.DataFrame(rows)
    fovs = objects[["condition", "biological_repeat", "image_file"]].drop_duplicates()
    return objects, fovs.reset_index(drop=True)


def test_a9_conditions_significant_together_against_a_small_control_are_named_once():
    from morphocoverage.retrospective.report_answers import conditions_sections
    from morphocoverage.sampling_unit.contrast import condition_contrast
    from morphocoverage.sampling_unit.discovery import feature_discovery
    from morphocoverage.sampling_unit.reading_text import shared_control_line

    def line(fields):
        objects, fovs = _shared(fields)
        kwargs = {"control": {"condition": "ctrl"}, "n_permutations": 99, "fov_col": "image_file"}
        contrast = condition_contrast(objects, fovs, feature="f0", n_draws=5, **kwargs)
        found = feature_discovery(objects, fovs, features=["f0", "f1"], **kwargs)
        full, short = conditions_sections(contrast, None, found)
        if fields == 1:  # said once in each form, as a caution
            assert "⚠️ Shared small control" in "\n".join(full) and short.count("Shared") == 1
        return shared_control_line(contrast, found), shared_control_line(contrast)

    small, alone = line(1)
    assert small.startswith("Shared small control: on f0, a and b against ctrl, 1 field in a")
    assert alone.startswith("Shared small control: a and b against ctrl, 1 field in a repeat.")
    assert line(3) == (None, None)
