"""The declared unpaired design in the settings, the check, the report and its page
(MorphoBricks-Spec ADR 0017): declared and never inferred, its test first in “Do the conditions
differ?”, every answer that reads the control of the same repeat not assessed, and the paired run
as before."""

from __future__ import annotations

import html
import re
import warnings

import numpy as np
import pandas as pd
import pytest
from morphobricks_preprocessing import EntryError

from morphocoverage import _unpaired_declared as words
from morphocoverage import check_tables
from morphocoverage._style import Status
from morphocoverage.data_check import check_designed_tables
from morphocoverage.sampling_unit import unpaired_contrast
from morphocoverage.workflows import Setup, optimise, report
from morphocoverage.workflows import _entry_settings as settings
from morphocoverage.workflows._html_sections import _control_lines
from morphocoverage.workflows.figures import plots
from morphocoverage.workflows.html_report import html_report
from morphocoverage.workflows.setup import PositiveControl, default_novelty

KEYS = ["condition", "biological_repeat", "repeat_group", "position_id"]
CONTROL = {"condition": "healthy"}
PATIENTS = {"healthy": (4, 0.0), "tumour": (4, 0.6), "rare": (2, 0.6)}
CODE = words.NEEDS_PAIRED_DESIGN


def _tables(conditions=PATIENTS, shared=False, seed=0, fields=3):
    """A tissue microarray: patients of one condition each, ``fields`` cores of 8 cells, the area
    changed (``conditions``: the patients and the log change), the length not; ``shared``, the
    first tumour patient also gives healthy cores."""
    rng = np.random.default_rng(seed)
    rows, cores = [], []
    for condition, (patients, effect) in conditions.items():
        for i in range(patients):
            patient = f"{condition}_{i}"
            if shared and patient == "tumour_0":
                patient = "healthy_0"
            level = effect + rng.normal(0, 0.05)
            for core in range(fields):
                key = (condition, patient, patient, f"{condition}_{i}_{core}")
                cores.append(key)
                areas = 100 * np.exp(level + rng.normal(0, 0.15, 8))
                rows += [(*key, a, b) for a, b in zip(areas, rng.normal(5, 0.5, 8), strict=True)]
    return (
        pd.DataFrame(rows, columns=[*KEYS, "area", "length"]),
        pd.DataFrame(cores, columns=KEYS),
    )


def _paired_tables():
    """Three biological repeats that each hold both conditions."""
    tables = _tables({"healthy": (3, 0.0), "tumour": (3, 0.5)})
    for table in tables:
        table["repeat_group"] = table["repeat_group"].str[-1]
        table["biological_repeat"] = table["repeat_group"]
    return tables


def _setup(**fields):
    given = {"features": ("area", "length"), "control": CONTROL, "observation_unit": "cell"}
    return Setup("area", **{**given, **fields})


def _report(tables, **fields):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return report(*tables, _setup(**fields))


def _text(text: str) -> str:
    return " ".join(text.split())


@pytest.fixture(scope="module")
def tables():
    return _tables()


@pytest.fixture(scope="module")
def unpaired(tables):
    return _report(tables, design="unpaired")


# --- UD1, UD2: declared, one of two values, never inferred ---


def test_the_design_is_one_of_two_values_and_paired_unless_declared():
    assert Setup("area").design == "paired"
    with pytest.raises(ValueError, match='"paired" or "unpaired"'):
        Setup("area", design="independent")
    with pytest.raises(EntryError) as refused:
        settings.given_checked({"entry": {"design": "auto"}})
    assert refused.value.code == "ENTRY_SETTING_INVALID"
    assert "paired | unpaired" in str(refused.value)


def test_the_settings_record_names_the_design_given_or_the_specs_default():
    common = {"object_set": "cells", "aim": "population", "features": ["area"]}
    common |= {"readout": "area", "observation_unit": "cell"}
    for extra, expected in (({}, ("paired", "spec_default")), (
        {"design": "unpaired"}, ("unpaired", "given"))):  # fmt: skip
        given = {f"entry.{k}": v for k, v in {**common, **extra}.items()}
        record = settings.resolve(given, [], lambda _: None).record()["entry.design"]
        assert (record["value"], record["source"]) == expected and record["affects_values"]


def test_data_that_pair_nothing_never_choose_the_unpaired_test(tables):
    """The paired run screens and warns as before, and the check names the setting to declare."""
    paired = _report(tables)
    assert "unpaired" not in paired.results and "design" not in paired.settings
    assert paired.settings["repeats_unpaired"] == "W_REFERENCE_UNPAIRED"
    assert "Welch" not in paired.summary(detail="full")
    common = {"feature_cols": ["area"], "control": CONTROL, "observation_unit": "cell"}
    (warning,) = check_tables(*tables, **common).warnings
    assert "W_REFERENCE_UNPAIRED" in warning.title
    assert warning.fix.endswith(words.DECLARE_UNPAIRED)


def test_the_design_refuses_a_control_or_tables_it_cannot_compare():
    with pytest.raises(ValueError, match="one control condition"):
        _setup(design="unpaired", control={"condition": "healthy", "plate": "1"})
    assert _setup(design="unpaired", control=None).design == "unpaired"


# --- UD5, UD8: “Do the features differ between conditions?”, its records and the evidence ---


def test_question_9_opens_with_the_declared_test_and_its_n(tables, unpaired):
    expected = unpaired_contrast(
        *tables, features=["area", "length"], control=CONTROL, observation_unit="cell"
    )
    pd.testing.assert_frame_equal(unpaired.results["unpaired"].tests, expected.tests)
    short = _text(unpaired.summary())
    said = "npaired design, declared: Welch's t on the means of n = 4 and 4 biological repeats"
    assert said in short and said in _text(unpaired.document.sections["conditions"])
    assert unpaired.document.statuses["conditions"] is Status.OK
    assert "tumour: 1 of 2 features is reproducible: area. 4 and 4 donors." in short
    assert "rare: Not known: 2 and 4 donors" in short  # both counts named
    assert (unpaired.settings.get("design"), unpaired.setup.design) == ("unpaired", "unpaired")


def test_the_evidence_is_reproducible_when_the_screen_and_the_unpaired_test_agree(unpaired):
    tests = unpaired.discovery.tests.set_index(["feature", "condition"])
    level, note = tests["evidence_level"], tests["evidence_note"]
    assert level["area", "tumour"] == "reproducible" and note["area", "tumour"] == ""
    assert level["area", "rare"] == "exploratory"
    assert note["area", "rare"] == "unpaired test not assessed: few_repeats_per_arm"


def test_a_candidate_the_unpaired_test_does_not_confirm_stays_exploratory():
    """Patients far apart: every cell counted, the screen finds a difference; the patients do
    not show one, and the report gives no green answer."""
    objects, fovs = _tables({"healthy": (3, 0.0), "tumour": (3, 0.0)})
    shift = {"healthy_0": 0.5, "healthy_1": 0.8, "tumour_0": 1.6, "tumour_1": 0.9}
    objects["area"] *= np.exp(objects["repeat_group"].map(shift).fillna(0))
    result = _report((objects, fovs), design="unpaired", features=("area", "length"))
    row = result.discovery.tests.set_index("feature").loc["area"]
    assert row["passes"] and row["evidence_level"] == "exploratory"
    assert row["evidence_note"] == "unpaired test not significant"
    assert result.document.statuses["conditions"] is Status.CAUTION
    assert "not shown to be absent" in _text(result.summary())


def test_the_page_gives_the_test_its_files_and_no_pair_of_different_repeats(
    tables, unpaired, tmp_path
):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        page = html_report(unpaired, *tables, tmp_path).read_text(encoding="utf-8")
    page = _text(html.unescape(re.sub(r"<[^>]+>", " ", page)))
    assert "Unpaired design: Welch's t-test on the biological-repeat means" in page  # the legend
    assert "could not be paired" not in page
    assert "no feature can be called reproducible" not in page
    files = {p.name for p in (tmp_path / "figures").iterdir()}
    assert {"tests_unpaired.csv", "repeat_means.csv"} <= files and "area_pairs.csv" not in files
    saved = pd.read_csv(tmp_path / "figures" / "tests_unpaired.csv")
    assert saved["p"].to_numpy() == pytest.approx(
        unpaired.results["unpaired"].tests["p"].to_numpy(float), rel=1e-5, nan_ok=True
    )
    assert len(pd.read_csv(tmp_path / "figures" / "repeat_means.csv")) == 2 * len(
        tables[1]["repeat_group"].unique()
    )


# --- UD6: what is refused, in the report and the check ---


def test_a_repeat_in_both_arms_is_named_and_the_screen_still_runs():
    shared = _tables(shared=True)
    result = _report(shared, design="unpaired")
    tests = result.results["unpaired"].tests.set_index("condition")
    assert set(tests.loc["tumour", "code"]) == {"unpaired_repeat_in_both_arms"}
    assert "(healthy_0)" in _text(result.summary())
    assert result.document.statuses["conditions"] is Status.NOT_ASSESSED
    said = "Not known: a donor is in both tumour and its control"
    assert said in _text(result.document.headlines["conditions"])
    assert result.discovery.tests["p_cells"].notna().all()
    assert result.discovery.tests["p_paired"].isna().all()  # never the paired test instead
    assert result.settings["design_evidence"] == ""
    common = {"feature_cols": ["area"], "control": CONTROL, "observation_unit": "cell"}
    found = check_designed_tables(*shared, "unpaired", **common).warnings
    assert len(found) == 1
    warning = found[0]
    assert "unpaired_repeat_in_both_arms" in warning.title and "healthy_0" in warning.where


def test_without_repeat_group_the_test_is_refused_and_the_screen_runs(tables):
    bare = tuple(table.drop(columns="repeat_group") for table in tables)
    result = _report(bare, design="unpaired")
    assert len(result.results["unpaired"].tests) == 0
    assert result.settings["repeats_unpaired"] == "unpaired_without_repeat_group"
    assert result.document.statuses["conditions"] is Status.NOT_ASSESSED
    assert "(unpaired_without_repeat_group)" in _text(result.summary())
    assert result.discovery.tests["p_cells"].notna().all()
    common = {"feature_cols": ["area"], "control": CONTROL, "observation_unit": "cell"}
    found = check_designed_tables(*bare, "unpaired", **common).warnings
    assert len(found) == 1
    warning = found[0]
    assert "unpaired_without_repeat_group" in warning.title


# --- UD7, UD9: what is not assessed, and the expected warning ---


def test_what_reads_the_control_of_the_same_repeat_is_not_assessed(tables):
    result = _report(
        tables,
        design="unpaired",
        normalize="control_mean",
        positive=PositiveControl({"condition": "tumour"}, fovs_seen=5),
        novelty=default_novelty(("area", "length")),
    )
    sections = {key: _text(text) for key, text in result.document.sections.items()}
    for key in ("unit", "profile", "controls", "inspect", "populations"):
        assert f"ot assessed under the unpaired design ({CODE})" in sections[key], key
    assert "ormalising to the control" in sections["unit"]
    assert "influence" not in result.results["inspection"].settings["checked"]
    with pytest.raises(ValueError, match=f"{CODE}.*normalize|normalize.*{CODE}"):
        optimise(
            *tables,
            _setup(design="unpaired", normalize="control_mean"),
            fov_counts=[1],
            reservoir_fraction=0.5,
        )


def test_the_unpaired_warning_is_the_declared_designs_evidence_not_a_caution(tables, unpaired):
    assert unpaired.settings["design_evidence"] == "W_REFERENCE_UNPAIRED"
    common = {"feature_cols": ["area"], "control": CONTROL, "observation_unit": "cell"}
    check = check_designed_tables(*tables, "unpaired", **common)
    assert not check.warnings
    assert any("W_REFERENCE_UNPAIRED" in line for line in check.understood)
    assert "W_REFERENCE_UNPAIRED" not in unpaired.summary(detail="full")


def test_a_paired_experiment_declared_unpaired_is_never_tested_as_paired():
    """Every repeat holds both conditions: the rows are refused, no paired p appears."""
    objects, fovs = _paired_tables()
    result = _report((objects, fovs), design="unpaired")
    assert set(result.results["unpaired"].tests["code"]) == {"unpaired_repeat_in_both_arms"}
    assert result.discovery.tests["p_paired"].isna().all()
    assert _report((objects, fovs)).discovery.tests["p_paired"].notna().all()


def test_no_figure_compares_two_conditions_within_a_repeat_under_the_unpaired_design():
    """The paired comparisons under a figure (d within each repeat, a paired p) are left out even
    when repeats hold both conditions, which the declaration says is not so."""
    shared = _paired_tables()
    for design, pairs in (("paired", 1), ("unpaired", 0)):
        setup = _setup(design=design, features=("area",))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            figures = plots(*shared, setup)
        assert [len(figure.pairwise) for figure in figures["area"]] == [pairs], design


def test_influence_is_not_assessed_even_when_every_group_could_be_weighed():
    """With 5 fields a group a field's influence can be weighed, and is in a paired run; under
    the unpaired design it is not."""
    tables = _tables({"healthy": (3, 0.0), "tumour": (3, 0.5)}, fields=5)
    weighed = _report(tables).results["inspection"].settings
    assert "influence" in weighed["checked"] and words.INFLUENCE_KEY not in weighed
    result = _report(tables, design="unpaired")
    settings = result.results["inspection"].settings
    assert "influence" not in settings["checked"]
    assert settings[words.INFLUENCE_KEY] == words.INFLUENCE_UNDER_UNPAIRED
    assert "Influence not assessed under the unpaired design" in _text(
        result.document.sections["inspect"]
    )


def test_an_undeclared_unpaired_page_keeps_its_words(tables):
    """The page of a paired run whose data pair nothing is the one it was."""
    (line,) = _control_lines(_setup(), "", "W_REFERENCE_UNPAIRED")
    assert line.endswith("could not be paired with it (W_REFERENCE_UNPAIRED).")
