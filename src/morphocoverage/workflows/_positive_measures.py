"""What the measured features say of the positive control (private; ``_document``; owner, 26
December 2026).

“Would I see a known effect?” asks whether the features can see a known change. The features
answer first: those reproducible across repeats for the positive control's condition, else those
whose difference shows within a repeat. The check for new kinds of cells
(``representation_control``) comes after: it looks only for cells unlike any of the reference, so
a drug that shifts every cell a little can be plain in the features and missed by it.

- ✅ when a feature is reproducible across repeats for the positive control;
- ⚠️ when a feature shows it only within single repeats, or none does;
- unchanged when the features were not compared for it (its fields are not one condition, or
  no comparison with the control was made).
"""

from __future__ import annotations

import html
from collections.abc import Mapping
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import pandas as pd

from .._style import Status, wrap
from .._wording import count, listing, percent
from ..metadata import CONDITION_COLUMN
from ..retrospective.report_resolved import assessable
from ..sampling_unit._group_text import selector_values
from ..sampling_unit.contrast_repeats import MIN_REPEATS
from ._html_next import NO_CONTROL

if TYPE_CHECKING:
    from ..retrospective import MicroscopistReport
    from .setup import Setup

_NAMED = 3


def _seen_across(results: Mapping[str, Any], condition: Any) -> tuple[list[str], int]:
    """The features reproducible across repeats for ``condition``, best first, and how many
    features were tested for it across repeats."""
    discovery = results.get("discovery")
    if discovery is None:
        return [], 0
    tests = discovery.tests
    mine = tests[(tests["condition"] == condition) & tests["p_paired"].notna()]
    found = mine[mine["confirmed"].fillna(False).astype(bool)]
    best = found.assign(_effect=-found["d"].abs()).sort_values(["_effect"])
    return best["feature"].astype(str).tolist(), len(mine)


def _seen_within(results: Mapping[str, Any], condition: Any) -> tuple[list[str], int]:
    """The features whose difference from the control shows in at least one repeat for
    ``condition``, and how many could be assessed in one."""
    enough, contrast = results.get("enough_features"), results.get("contrast")
    contrasts = dict(enough.contrasts) if enough is not None else {}
    if not contrasts and contrast is not None:
        contrasts = {str(contrast.settings.get("feature")): contrast}
    shown, judged = [], 0
    for feature, each in contrasts.items():
        rows: pd.DataFrame = each.table
        rows = rows[(rows["condition"] == condition) & assessable(rows)]
        judged += bool(len(rows))
        if rows["resolved"].any():
            shown.append(str(feature))
    return shown, judged


def measures_answer(results: Mapping[str, Any], setup: Setup) -> tuple[Status, str] | None:
    """``BI-2536 is seen: 16 of 36 features reproducible across repeats (...)``, with its
    status; ``None`` when no feature was compared for the positive control."""
    selector = dict(setup.positive.selector) if setup.positive is not None else {}
    condition = selector.get(CONDITION_COLUMN)
    if len(selector) != 1 or condition is None or isinstance(condition, list | tuple | set):
        return None
    found, tested = _seen_across(results, condition)
    if found:
        of = f"{len(found)} of {count(tested, 'feature')}"
        return Status.OK, (
            f"yes, the features see {condition}: {of} reproducible across repeats "
            f"({listing(found, _NAMED)})"
        )
    shown, judged = _seen_within(results, condition)
    if shown:
        of = f"{len(shown)} of {count(judged, 'feature')}"
        return Status.CAUTION, (
            f"the features see {condition} within single repeats: {of} ({listing(shown, _NAMED)}); "
            "not shown to be reproducible across repeats"
        )
    if not tested and not judged:
        return None
    return Status.CAUTION, f"no feature shows {condition} here"


def seen_line(results: Mapping[str, Any], setup: Setup) -> str:
    """The page's answer: whether the features see the positive control; empty when none was
    compared for it. The check for new kinds is in Details."""
    found = measures_answer(results, setup)
    if found is None:
        return ""
    condition = setup.positive.selector[CONDITION_COLUMN]
    across, tested = _seen_across(results, condition)
    if across:
        return (
            f"<strong>Yes.</strong> {html.escape(str(condition))} is seen: {len(across)} of "
            f"{count(tested, 'feature')} {'is' if len(across) == 1 else 'are'} reproducible."
        )
    shown, judged = _seen_within(results, condition)
    if not shown:
        return f"<strong>No.</strong> No feature shows {html.escape(str(condition))}."
    repeats = int(results["discovery"].tests["repeats"].max()) if "discovery" in results else 0
    place = "in this repeat" if repeats == 1 else "in at least one repeat"
    return (
        f"<strong>{html.escape(str(condition))} is seen {place}:</strong> {len(shown)} of "
        f"{count(judged, 'feature')}. Reproducible: "
        + ("not known." if repeats < MIN_REPEATS else "not shown.")
    )


def not_known_line(results: Mapping[str, Any], setup: Setup) -> str:
    """The page's answer when the check for new kinds recognises the declared positive control no
    more often than the reference, so that it says nothing; empty without a check."""
    rates = getattr(results.get("controls"), "pooled", None)
    if setup.positive is None or rates is None or not len(rates):
        return ""
    rates = rates.set_index("candidate")["rate"]
    seen, alarms = rates.get("planted", rates.get("positive")), rates.get("reference")
    if pd.isna(seen) or pd.isna(alarms):
        return ""
    name = html.escape(selector_values(setup.positive.selector) or "")
    return (
        f"<strong>Not known.</strong> Your positive control {name} was recognised in "
        f"{percent(seen)} of checks, but so were the control fields ({percent(alarms)})."
    )


def control_answer(result: Any, headline: str) -> tuple[str, bool]:
    """The page's answer to "Would I see a known effect?", else ``headline``, and whether no
    positive control could answer it."""
    if seen := seen_line(result.results, result.setup):
        return seen, False
    if result.document.statuses.get("controls") is not Status.NOT_ASSESSED:
        return headline, False
    unknown = not_known_line(result.results, result.setup)
    return unknown or NO_CONTROL, not unknown


def with_measures(
    document: MicroscopistReport, results: Mapping[str, Any], setup: Setup
) -> MicroscopistReport:
    """“Would I see a known effect?” with the features' answer first, then the check for new
    kinds, which no
    longer sets the status when the features answer (see the module)."""
    answer = measures_answer(results, setup)
    if answer is None or "controls" not in document.statuses:
        return document
    status, said = answer
    check = document.headlines.get("controls", "")
    headline = f"{said}; the separate check for new kinds (exploratory): {check}"
    line = wrap(f"{said[:1].upper()}{said[1:]}.", 2, hang=4)
    sections, short = dict(document.sections), dict(document.short)
    sections["controls"] = f"{line}\n\n{sections.get('controls', '')}".rstrip()
    if "controls" in short:
        short["controls"] = f"{line}\n{short['controls']}"
    return replace(
        document,
        sections=sections,
        short=short,
        statuses={**document.statuses, "controls": status},
        headlines={**document.headlines, "controls": headline},
    )


__all__ = ["measures_answer", "seen_line", "with_measures"]
