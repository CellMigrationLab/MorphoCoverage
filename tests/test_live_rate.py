"""What the live rules' limit means, and the measured rate of stopping too early
(``workflows._live_rate``)."""

from __future__ import annotations

import pytest
from _helpers_html import _tables

from morphocoverage.strategies import FixedFOVStrategy, RareIncidenceStrategy
from morphocoverage.strategies import ScalarPrecisionStrategy as Precision
from morphocoverage.workflows import LiveTables, Setup, live_session, report
from morphocoverage.workflows._html_plan import plan_card
from morphocoverage.workflows._live_rate import EARLY, LIVE, about_limit

# live_default in results/summary.csv of the study, its six kinds of wells with fields in random
# order and without a true difference: wrong_stop, 250 experiments of 6 wells each.
MEASURED = {
    "even": 0.0507,
    "mixed": 0.1153,
    "strong": 0.1853,
    "niche": 0.186,
    "usual": 0.2013,
    "wells_differ": 0.2033,
}
RATE = "in 16% of the wells while the mean was still more than 5% off (5% to 20%, depending"
MEANS = "5% is a limit on the standard error."


def _flat(text: str) -> str:
    return " ".join(text.split())


def _pair(limit: float) -> list[Precision]:
    return [Precision("area", limit, unit, "upper_95") for unit in ("object", "fov")]


def _about(rules) -> str:
    return _flat(" ".join(about_limit(rule.parameters for rule in rules)))


def test_the_rate_is_the_one_of_the_study() -> None:
    shares = MEASURED.values()
    assert EARLY.share == pytest.approx(sum(shares) / len(shares), abs=5e-4)
    assert (EARLY.lowest, EARLY.highest) == pytest.approx((min(shares), max(shares)), abs=5e-4)
    assert (EARLY.limit, EARLY.kinds, EARLY.wells, EARLY.fields) == (0.05, len(shares), 1500, 60)


def test_the_rate_is_said_of_the_rules_it_was_measured_for_only() -> None:
    said = _about(_pair(0.05))
    assert said.startswith(MEANS) and RATE in said
    assert "6 kinds of wells, 1,500 of each, at most 60 fields" in said
    other = _about(_pair(0.025))
    assert other.startswith("2.5% is a limit") and "simulated" not in other
    assert "simulated" not in _about(_pair(0.05)[1:])  # patches: the rule per field alone
    for rules in (
        [],
        [FixedFOVStrategy(8)],
        [*_pair(0.05), RareIncidenceStrategy("rare", 1.0, 1.0, 0.05)],
        [Precision("area", 0.05, "fov", "point")],
    ):
        assert about_limit(rule.parameters for rule in rules) == []


def test_the_page_and_a_live_stop_say_it() -> None:
    objects, fovs = _tables()
    setup = Setup(readout="area", control={"condition": "ctrl"}, observation_unit="cell")
    page = _flat(plan_card(report(objects, fovs, setup), objects, fovs, str))
    assert MEANS in page and RATE in page and _flat(LIVE["spread"]) in page
    one = {"biological_repeat": "r1", "repeat_group": "r1"}  # 15 fields a well: enough to stop
    fovs = fovs.assign(biological_repeat="r1")
    updates = LiveTables(live_session(setup)).update(objects.assign(**one), fovs)
    said = {_flat(u.summary()).count(RATE) for u in updates}
    assert said == {0, 1}
    for update in updates:
        for detail in ("short", "full"):
            text = _flat(update.summary(detail))
            decided = [r.component_decisions["population"] for r in update.results]
            stopped = decided == ["stop", "stop"]
            assert (MEANS in text) == (_flat(LIVE["spread"]) in text) == (RATE in text) == stopped
