"""Sentences an outside reader of the reports found untrue or easy to misread (December 2026)."""

from __future__ import annotations

from dataclasses import dataclass, field
from types import SimpleNamespace

import pandas as pd
from _helpers_rare_fingerprint import _screen, _setup

from morphocoverage._integrity_text import integrity_summary
from morphocoverage._style import Status
from morphocoverage.retrospective import report_status, report_status_conditions
from morphocoverage.retrospective.report_resolved import _notes
from morphocoverage.workflows._acquisition_block import with_acquisition
from morphocoverage.workflows._html_plan import _live_mean
from morphocoverage.workflows._html_plotly_script import PLOTLY_SCRIPT
from morphocoverage.workflows._html_render import chip
from morphocoverage.workflows._population_spaces import found_words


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
