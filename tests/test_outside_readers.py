"""Sentences an outside reader of the reports found untrue or easy to misread (December 2026)."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from types import SimpleNamespace

import pandas as pd
import pytest
from _helpers_rare_fingerprint import _screen, _setup

from morphocoverage._integrity_text import integrity_summary
from morphocoverage._style import Status
from morphocoverage.retrospective import MicroscopistReport, report_status, report_status_conditions
from morphocoverage.retrospective.report_resolved import _notes
from morphocoverage.workflows._acquisition_block import with_acquisition
from morphocoverage.workflows._html_cards import chip_words, significant_summary
from morphocoverage.workflows._html_plan import _live_mean
from morphocoverage.workflows._html_plotly_script import PLOTLY_SCRIPT
from morphocoverage.workflows._html_render import chip
from morphocoverage.workflows._population_spaces import found_words
from morphocoverage.workflows._verdict_notes import with_verdict_notes
from morphocoverage.workflows._whole_table import with_whole_table


def test_the_exact_interval_names_its_assumption_and_does_not_claim_it():
    """One cell per field does not make the fields independent: neighbours can be alike."""
    contrast = SimpleNamespace(
        table=pd.DataFrame({"interval": ["noncentral t"]}),
        settings={"unit": None, "observation_unit": "cell"},
    )
    said = " ".join(" ".join(_notes(contrast)).split())
    assert "it takes the fields as sampled independently of each other" in said
    assert "so the observations are independent" not in said


def test_a_live_rule_optimise_cannot_check_is_not_said_to_be_checked():
    _, fovs = _screen()
    result = SimpleNamespace(setup=_setup(fingerprint=(), rare=None, rare_label=None))
    _, checked = _live_mean(result, "area", fovs)
    _, unchecked = _live_mean(result, "area", fovs, False)
    assert "says how reliable each rule was" in checked
    assert "says how reliable each rule was" not in unchecked
    assert "too few fields for optimise to check them" in unchecked


@dataclass(frozen=True)
class _Document:
    overview: str = ""
    short: dict = field(default_factory=dict)
    statuses: dict = field(default_factory=dict)
    headlines: dict = field(default_factory=dict)


def test_the_fields_to_check_count_those_the_acquisition_names():
    """The page lists them in the same table; only its answer left them out."""
    before = "4 fields to reopen in 3 wells (influence in 4); integrity names 2 fields"
    document = _Document(headlines={"inspect": before}, statuses={"inspect": Status.CAUTION})
    anomalies = SimpleNamespace(
        found=3, judged=174, line=lambda: "3 fields", table=lambda indent: "a table"
    )
    after = with_acquisition(document, anomalies, [])
    assert after.headlines["inspect"] == f"{before}; acquisition names 3 fields"
    assert after.statuses["inspect"] is Status.CAUTION
    none = SimpleNamespace(found=0, judged=174, line=lambda: "none")
    assert with_acquisition(document, none, []).headlines["inspect"] == before
    # A field to check is never under "Nothing flagged" (owner, 26 December 2026).
    clean = _Document(headlines={"inspect": "no field stands out"}, statuses={"inspect": Status.OK})
    assert with_acquisition(clean, anomalies, []).statuses["inspect"] is Status.CAUTION
    assert with_acquisition(clean, none, []).statuses["inspect"] is Status.OK
    quiet = "no field stands out; influence not judged; acquisition names 3 fields"
    assert "Fields to inspect" in chip(Status.CAUTION, "inspect", quiet)


def test_copies_that_could_not_be_compared_are_not_said_to_be_absent():
    """It said "no copied rows; copied rows not checkable here"."""
    integrity = SimpleNamespace(
        findings=pd.DataFrame(),
        status=Status.OK,
        checks=pd.DataFrame(
            {
                "check": ["shared observations", "copied field"],
                "status": ["checked", "not applicable"],
                "reason": [None, "too few features"],
                "compared": [12, 0],
            }
        ),
        settings={},
    )
    status, said = report_status.integrity_status(integrity)
    assert status is Status.NOT_ASSESSED
    assert said.startswith("integrity: nothing found, but copies can only be partly checked here")
    first = integrity_summary(integrity).splitlines()[0]
    assert "copies can only be partly checked here" in first and "no copied" not in first


def _tally(label, waiting):
    counts = {"groups": 2, "met": 0, "undefined": 0, "waiting": waiting}
    return {"label": label, "data_rule": True, "warned": 0, "flagged": 0, "lost": 0} | counts


def test_a_rule_that_could_not_be_judged_is_not_only_said_not_met():
    """One field a well: more cells of that field would not help, more fields would."""
    rules = [_tally("rule per cell", 0), _tally("rule per field", 2)]
    status, said = report_status._data_rules_status(rules, rules, "well", False, "")
    assert status is Status.CAUTION
    assert said == (
        "no rule met in any of the 2 wells; rule per field, could not be judged: too few fields "
        "for this rule in 2 wells"
    )
    judged = [_tally("rule per cell", 0)]
    _, said = report_status._data_rules_status(judged, judged, "well", False, "")
    assert said == "no rule met in any of the 2 wells"


def test_the_test_that_did_not_run_is_named(monkeypatch):
    """After "the cell-level screen", a bare "no test" read as if nothing had been tested."""
    module = report_status_conditions
    monkeypatch.setattr(module, "readings_headline", lambda contrast: "")
    monkeypatch.setattr(module, "condition_readings", lambda c: pd.DataFrame({"verdict": []}))
    monkeypatch.setattr(module, "across_tested", lambda contrast: False)
    monkeypatch.setattr(module, "opposite_signs", lambda *arguments: False)
    for unit, reason, said in (
        ("technical_repeat", "only one technical repeat", "whole wells: no test (one well on a"),
        (None, "fewer than 2 fields", "whole fields: no test (too few fields on a"),
    ):
        table = pd.DataFrame({"status": [reason], "d_fields": [0.5], "p_value": [None]})
        settings = {"repeat_col": "biological_repeat", "unit": unit}
        contrast = SimpleNamespace(table=table, repeats=None, settings=settings)
        status, parts, _, _ = module._contrast_parts(contrast, None)
        assert status is Status.NOT_ASSESSED
        assert parts[-1] == f"comparing {said} side)"


def test_a_long_group_name_takes_two_lines_in_the_legend():
    words = found_words({"found_in": ["image_model"]})
    assert "; no rule" in words
    assert "'; no rule', ';<br>no rule'" in PLOTLY_SCRIPT


# --- the owner's answers of 26 December 2026 ------------------------------------------------------


def _tables_on(fields: int = 1):
    """Two conditions against one control in one repeat, on ``fields`` fields a side for b."""
    rows = {"condition": ["a", "b"], "control_condition": "ctrl", "status": "ok"}
    table = pd.DataFrame({**rows, "fields": [1, fields], "control_fields": 1})
    return SimpleNamespace(
        table=table,
        repeats=None,
        cells=None,
        settings={"repeat_col": "biological_repeat", "condition_col": "condition"},
    )


def _tests(confirmed: dict[str, bool], passes: bool = True) -> SimpleNamespace:
    tests = pd.DataFrame(
        [
            {
                "feature": "area",
                "condition": condition,
                "control_condition": "ctrl",
                "confirmed": shown,
                "passes": passes,
                "p_paired": 0.01,
                "repeats": 3,
            }
            for condition, shown in confirmed.items()
        ]
    )
    return SimpleNamespace(tests=tests, settings={})


def _copies(*pairs: tuple[str, str]) -> SimpleNamespace:
    """Findings between fields named ``condition/field``."""
    names = {name for pair in pairs for name in pair}
    return SimpleNamespace(
        findings=pd.DataFrame(pairs, columns=["field", "other_field"]),
        settings={
            "field_columns": ["condition", "position_id"],
            "field_keys": {name: tuple(name.split("/")) for name in names},
        },
    )


def _answer(results: dict, status: Status = Status.OK) -> str:
    document = MicroscopistReport({}, pd.DataFrame(), inputs={})
    document = _with(document, "1 of 5 features", status)
    after = with_verdict_notes(document, results)
    assert after.statuses == document.statuses  # words only
    return after.headlines["conditions"]


def _with(document: MicroscopistReport, headline: str, status: Status) -> MicroscopistReport:
    return replace(
        document,
        sections={"conditions": "  the answer"},
        headlines={"conditions": headline},
        statuses={"conditions": status},
    )


FIRST = "look first at the 2 fields that may be copies"


@pytest.mark.parametrize(
    ("pair", "said"),
    [
        (("a/1", "a/2"), True),
        (("ctrl/1", "ctrl/2"), True),  # the control's fields decide the difference as well
        (("b/1", "b/2"), False),  # nothing is called different for b
        (("a/1", "a/1"), False),  # its own rows twice: no copy of another field
    ],
)
def test_a_difference_that_may_rest_on_copied_fields_says_so(pair, said):
    results = {"discovery": _tests({"a": True, "b": False}), "integrity": _copies(pair)}
    assert _answer(results) == ("1 of 5 features" + (f"; {FIRST}" if said else ""))
    # No difference is claimed: nothing to say beside it.
    assert _answer(results, Status.CAUTION) == "1 of 5 features"


def test_the_copies_are_named_beside_the_condition_called_different():
    tests = _tests({"a": True, "b": False}).tests.assign(
        d=1.0, status="ok", lower=0, higher=3, q_paired=0.01, q_cells=0.01, change=1.5,
        d_repeat_mean=1.0, paired_values="",
    )  # fmt: skip
    discovery = SimpleNamespace(tests=tests, settings={})
    result = SimpleNamespace(discovery=discovery, results={"integrity": _copies(("a/1", "a/2"))})
    page = significant_summary(result, lambda text: text)
    assert f"<strong>a</strong>: 1 feature; {FIRST}" in page
    assert page.count(FIRST) == 1


def test_the_line_beside_a_condition_whose_whole_table_shifted_says_the_same():
    tests = _tests({"a": False, "b": False}).tests.assign(
        d=1.0, status="ok", lower=0, higher=2, q_paired=0.2, q_cells=0.01, change=1.5,
        d_repeat_mean=1.0, paired_values="",
    )  # fmt: skip
    shifted = pd.DataFrame({"condition": ["b"]})
    whole = SimpleNamespace(significant=lambda: shifted)
    discovery = SimpleNamespace(tests=tests, settings={})
    result = SimpleNamespace(discovery=discovery, results={"whole_table": whole})
    page = significant_summary(result, lambda text: text)
    assert "<strong>a</strong>: not shown yet with 3 repeats. Largest change: area" in page
    assert "<strong>b</strong>: no single feature yet with 3 repeats. Largest change: area" in page


def test_two_fields_are_named_at_a_glance(monkeypatch):
    monkeypatch.setattr("morphocoverage.workflows._verdict_notes.one_repeat", lambda contrast: True)
    results = {"contrast": _tables_on(), "discovery": _tests({"a": False, "b": False})}
    two = "this may be a difference between two fields"
    assert _answer(results, Status.NOT_ASSESSED) == f"1 of 5 features; {two}"
    results["contrast"] = _tables_on(fields=4)
    assert _answer(results, Status.NOT_ASSESSED) == f"1 of 5 features; for a, {two}"
    results["discovery"] = _tests({"a": False, "b": False}, passes=False)  # no candidate
    assert _answer(results, Status.NOT_ASSESSED) == "1 of 5 features"


def test_the_data_is_clean_only_when_every_check_was_made():
    def word(short: str, headline: str = "", findings=None, status=Status.OK):
        document = _Document(
            short={"overview": short},
            statuses={"overview": status},
            headlines={"overview": headline},
        )
        result = SimpleNamespace(document=document, results={"findings": findings})
        return chip_words(result).get("overview")

    clean = "  ✅ Data checks: no warning.\n  ✅ Data integrity: nothing found."
    assert word(clean) is None  # "Clean" stands
    assert word(clean, findings=SimpleNamespace(unknown=None)) is None
    assert word(clean, findings=SimpleNamespace(unknown="no file")) == "Nothing found"
    assert word(f"{clean}\n  ➖ Not checked, copied field: too few.") == "Nothing found"
    assert word(clean, "data checks: no warning; copy checks not run") == "Nothing found"
    assert word(f"{clean}\n  ➖ Not checked.", status=Status.CAUTION) is None


def test_a_condition_whose_whole_table_shifted_is_not_said_not_shown():
    discovery = _tests({"a": True, "b": False, "c": False})
    said = report_status_conditions.shown_for(discovery.tests)
    assert said == ", for a; b and c not shown yet"
    document = _with(
        MicroscopistReport({}, pd.DataFrame(), inputs={}), f"1 (area){said}; x", Status.OK
    )
    tests = pd.DataFrame(
        {"table": "image", "condition": ["b"], "control": "ctrl", "q_repeats": [0.01]}
    )
    whole = SimpleNamespace(tests=tests, significant=lambda: tests)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("morphocoverage.workflows._whole_table.whole_table_lines", lambda r: ["  -"])
        after = with_whole_table(document, {"whole_table": whole, "discovery": discovery}, True)
    assert (
        "1 (area), for a; c not shown yet; no single feature yet for b; x"
        in (after.headlines["conditions"])
    )
