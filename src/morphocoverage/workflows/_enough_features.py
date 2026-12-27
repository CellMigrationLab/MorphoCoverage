"""Did I image enough? for every feature alike (private; ``retrospective``, ``_document``).

The report is neutral (owner, 2026-10-01): the readout is what optimise and live target, not
the report's answer, so with several features “Did I image enough?” asks each of them the same two
questions and says, for each, when it is enough as well as when it is not:

- **enough to compare with the control?** per repeat and condition, whether the 95% interval
  of d gives an answer with the fields acquired: it excludes 0, or it leaves room for a small
  difference only (``contrast_sampling``; owner, 26 December 2026), from a contrast per
  feature without its cell-level test (``condition_contrast(cell_test=False)``, the slow
  part, read in “Do the conditions differ?”);
- **enough to pin down each well's own mean?** the readout's mean-precision rules, read on
  each feature with the fields acquired (``rules_on_acquired``): when a field holds several
  observations, the rule per field answers and the one per observation is shown beside it
  (owner, 26 December 2026).

A feature shown here that is no candidate once every feature is corrected for is ``ALONE``, not
enough: "just shown when looked at alone" (owner, 26 December 2026).

``enough_by_feature`` returns a ``FeatureEnough``: one row per feature (``table``, the order
of the feature discovery: reproducible across repeats first), the contrast of each feature
(for its detail, one feature at a time) and the precision tally of each. ``with_features``
puts it at the head of “Did I image enough?” of the text report: its answer and status, a table
across the features, and in the full report every feature's resolution. The stopping rules on the
readout stay below it, as optimise and live run them. The HTML page reads the same results its
own way (``_html_enough``: one sentence and a table, then a tab per feature, the stopping rules
left to the plan of the next experiment); ``features_status`` is the headline of both, and of "In
short"."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from .._caveats import pool_assumptions
from .._parallel import UNITS_PER_WORKER, map_units
from .._progress import stage, steps
from .._rule_tallies import answering_first, rule_tallies, several_per_field
from .._style import Status, indented, table, wrap
from .._unpaired_declared import declared_unpaired
from .._wording import count, listing, unpaired_code
from ..retrospective.report_resolved import (
    NOT_PROJECTED,
    SMALL,
    _needing,
    _table,
    _unassessed,
    between_wells,
    has_resolution,
    not_settled,
    other_wells,
    resolved_full,
    resolved_notes,
    small_and_beyond,
    unassessed_reason,
)
from ..sampling_unit._fields_text import fields_needed, fields_short, rounded_fields
from ..sampling_unit.contrast import contrasts_by_feature
from ..sampling_unit.contrast_sampling import (
    MORE_WELLS,
    PRACTICAL,
    WELLS_DIFFER,
    units_said,
)
from ..sampling_unit.repeat_plan_text import field_words
from ..strategies._averaging_cv import BOUND_FIELDS
from ..sufficiency import rules_on_acquired
from ..sufficiency_short import met_count
from ._setup_parts import report_jobs

# Features compared in one job, their tables checked once: few enough to say how far it is.
FEATURES_A_JOB = 20

if TYPE_CHECKING:
    from ..retrospective import MicroscopistReport
    from ..retrospective._report_assembly import AdequacyGate
    from .setup import Setup

ENOUGH, PARTLY, NOT_YET = "enough", "partly", "not yet"
# Every comparison answered, and the feature no candidate over all features (owner, 26 December
# 2026).
ALONE = "just shown when looked at alone"
# Every comparison of a feature with fewer than MIN_FIELDS fields a side (audit 10, owner,
# 2026-10-06).
NOT_ASSESSABLE = "not assessable"
# Where the readout's own resolution ends in the short form and its rules begin.
_RULES_HEAD = "The precision of each group's own mean:"


@dataclass(frozen=True)
class FeatureEnough:
    """“Did I image enough?” per feature (see the module)."""

    table: pd.DataFrame
    contrasts: dict[str, Any]
    # Each feature's mean-precision tallies: the rule that answers first (``_precision``).
    precision: dict[str, list[dict[str, Any]]]
    # The code under which the conditions were screened over the whole table (decision 68, or
    # an unpaired design), so the answer says the comparison is the exploratory screen; ``None``
    # too when that screen was not run, for too few values.
    screened: str | None = None

    def projected(self) -> dict[str, bool]:
        """Whether the fields each feature would need are given: for a feature that differs, a
        candidate or significant, alone (audit 10, owner, 2026-10-06, C25)."""
        if "flagged" not in self.table:
            return {}
        return dict(zip(self.table["feature"], self.table["flagged"].astype(bool), strict=True))


def _order(features: list[str], discovery: Any) -> list[str]:
    """The features in the discovery's order (reproducible across repeats first, then the
    candidates by |d|), the rest after them as declared."""
    if discovery is None or not len(getattr(discovery, "ranking", ())):
        return features
    first = [f for f in discovery.ranking["feature"] if f in features]
    return first + [f for f in features if f not in first]


def _precision(
    objects: pd.DataFrame, fovs: pd.DataFrame, setup: Setup, features: list[str]
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, str]]:
    """The mean-precision tallies of ``features``: the readout's own mean-precision rules, read
    on each feature in turn, the rule that answers first (``answering_first``). "Met with the
    fields acquired" does not depend on the order, so no order is replayed: where a rule was first
    met is said for the readout only. Then, for each feature whose rules are undefined in every
    group, why."""
    template = [r for r in setup.stopping_rules() if getattr(r, "feature", None) == setup.readout]
    rules, owner = [], {}
    for feature in features:
        for rule in template:
            own = replace(rule, feature=feature)
            rules.append(own)
            owner[own.config_id] = feature
    if not rules:
        return {}, {}
    acquired = rules_on_acquired(
        objects,
        fovs,
        feature_cols=features,
        strategies=rules,
        objective=setup.objective(),
        **setup.common,
    )
    tallies: dict[str, list[dict[str, Any]]] = {}
    for tally in rule_tallies(acquired):
        feature = owner[tally["config_id"]]
        defined = tally["data_rule"] and tally["undefined"] < tally["groups"]
        if defined:
            del tally["lost"]  # met and then lost: known from a replay only
            tallies.setdefault(feature, []).append(tally)
    reasons = {
        owner[config]: rows["undefined_reason"].dropna().astype(str)
        for config, rows in acquired.final.groupby("config_id", sort=False)
        if owner[config] not in tallies
    }
    undefined = {f: _why_undefined(reasons[f]) for f in features if f in reasons}
    several = several_per_field(acquired)
    return {f: answering_first(tallies[f], several) for f in features if f in tallies}, undefined


def _why_undefined(reasons: pd.Series) -> str:
    """Why a feature's rule could not be worked out in any group, in plain words."""
    if reasons.str.startswith("missing values").any():
        return "some values were not measured"
    return reasons.iloc[0].split(";")[0] if len(reasons) else "the rule is not defined here"


def _row(
    feature: str,
    contrast: Any,
    tallies: list[dict[str, Any]] | None,
    undefined: str | None = None,
    flagged: bool = True,
) -> dict[str, Any]:
    """One feature's row: its comparisons, those shown, its verdict, the fields to resolve the
    rest, and its mean-precision ``tallies`` or why its rule is ``undefined`` in every group;
    ``flagged``: a candidate or significant over all features."""
    rows = _table(contrast)
    shown, small, beyond, wells = _resolved_counts(rows)
    tally = tallies[0] if tallies else None
    needing = _needing(rows) if len(rows) else rows
    unassessed = _unassessed(rows) if len(rows) else 0
    return {
        "feature": feature,
        "comparisons": len(rows),
        "shown": shown,
        "flagged": flagged,
        "verdict": _verdict(len(rows), shown, small, unassessed, flagged),
        "needing": len(needing),
        **fields_needed(needing),
        "small": small,
        "beyond": beyond,
        "between_wells": wells,
        "unassessed": unassessed,
        "reason": unassessed_reason(rows, field_words(contrast)[1]),
        "precision_rule": tally["label"] if tally else None,
        "precision_met": tally["met"] if tally else np.nan,
        "precision_groups": tally["groups"] if tally else np.nan,
        "precision_waiting": tally["waiting"] if tally else np.nan,
        "precision_not_defined": tally["undefined"] if tally else np.nan,
        "precision_undefined": undefined,
    }


def _resolved_counts(rows: pd.DataFrame) -> tuple[int, int, int, int]:
    """The comparisons shown, with a small difference at most, beyond a practical number of
    fields and apart between wells (0 without any)."""
    if not len(rows):
        return 0, 0, 0, 0
    return (
        int(rows["resolved"].sum()),
        *small_and_beyond(rows),
        int(between_wells(rows).sum()),
    )


def _verdict(comparisons: int, shown: int, small: int, unassessed: int, flagged: bool) -> str:
    """A feature's verdict from its comparisons: those shown, those with a ``small`` difference
    at most and those not assessable; ``flagged``: a candidate over all features."""
    if unassessed == comparisons:  # none at all included: nothing was compared
        return NOT_ASSESSABLE
    if shown + small < comparisons:
        return PARTLY if shown + small else NOT_YET
    return ALONE if shown and not flagged else ENOUGH


def _contrasts(
    prepared: pd.DataFrame, fovs: pd.DataFrame, features: list[str], setup: Setup
) -> list[Any]:
    """Some features against the control, their sampling only (no cell-level test)."""
    return list(
        contrasts_by_feature(
            prepared,
            fovs,
            {feature: setup.scale_of(feature) for feature in features},
            **setup.contrast_arguments,
            random_state=setup.random_state,
            fields_independent=setup.fields_independent,
            object_counts=(),
            cell_test=False,
            **setup.common,
        )
    )


def enough_by_feature(
    objects: pd.DataFrame,
    fovs: pd.DataFrame,
    prepared: pd.DataFrame,
    setup: Setup,
    discovery: Any = None,
) -> FeatureEnough | None:
    """“Did I image enough?” for every declared feature (see the module), or ``None`` with one
    feature or
    no control; ``prepared`` holds the values the contrasts read (normalised as declared),
    ``objects`` the raw ones the rules read."""
    features = list(setup.columns)
    if len(features) < 2 or not setup.compares:
        return None
    ordered = _order(features, discovery)
    # One light contrast per feature, in worker processes when the setup allows them; the
    # tables are checked once for the few features of one job.
    stage("was enough imaged? One measurement after the other")
    workers = report_jobs(setup)
    size = min(FEATURES_A_JOB, -(-len(ordered) // (workers * UNITS_PER_WORKER)))
    parts = [ordered[first : first + size] for first in range(0, len(ordered), size)]
    jobs = [(prepared, fovs, part, setup) for part in parts]
    said = steps("measurement", len(ordered))
    found = map_units(_contrasts, jobs, workers, done=lambda n: said(min(n * size, len(ordered))))
    contrasts = dict(zip(ordered, [c for part in found for c in part], strict=True))
    if not any(has_resolution(c) for c in contrasts.values()):
        return None  # a feature without any interval stays, "not assessable" (#252)
    # One correction family on the page: each feature's verdicts are the discovery's
    # (corrected over every feature and condition), never their own conditions' alone.
    from ._families import shared_family

    contrasts = {f: shared_family(c, discovery, f) for f, c in contrasts.items()}
    precision, undefined = _precision(objects, fovs, setup, list(contrasts))
    # The fields to show a difference are projected only for a feature that differs, a
    # candidate or significant: never for a null one (audit 10, owner, 2026-10-06, C25).
    flagged = set(discovery.top(len(features))) if discovery is not None else set(contrasts)
    rows = [
        _row(f, c, precision.get(f), undefined.get(f), f in flagged) for f, c in contrasts.items()
    ]
    return FeatureEnough(pd.DataFrame(rows), contrasts, precision)


def _fields(features: FeatureEnough) -> str:
    return field_words(next(iter(features.contrasts.values())))[1]


def _needed(row: dict[str, Any], fields: str) -> str:
    """``about 42 to 56 cells a side for 1 experiment of 2, 85 to 120 for 4 of 5``, ``–`` when
    nothing is needed."""
    parts = []
    if row["needing"] and row.get("flagged", True):
        parts.append(fields_short(row, fields))
    elif row["needing"]:  # counted, not projected: the counts add up (audit A4)
        parts.append(f"{row['needing']} {NOT_PROJECTED}")
    if row["beyond"]:
        parts.append(f"{row['beyond']} not settled (more than {PRACTICAL} times the {fields})")
    if row.get("between_wells", 0):
        wells = int(row["between_wells"])  # "1 needs more wells ..." (audit 10, A19)
        parts.append(f"{wells} {'needs' if wells == 1 else 'need'} {MORE_WELLS}")
    if row.get("unassessed", 0):
        parts.append(f"{row['unassessed']} not assessable ({row['reason']})")
    return "; ".join(parts) or "–"


def _shown_cell(row: dict[str, Any], features: int) -> str:
    """``partly: shown in 4 of 6, a small difference at most in 1``: a feature's answer."""
    if row["verdict"] == NOT_ASSESSABLE:
        return f"{NOT_ASSESSABLE}: {row['reason']}"
    said = f"{row['verdict']}: shown in {row['shown']} of {row['comparisons']}"
    if row["small"]:
        said += f", a small difference at most in {row['small']}"
    if row["shown"] and not row["flagged"]:
        said += f"; {not_after_correction(features)}"
    return said


def not_after_correction(features: int) -> str:
    """Why a feature shown alone is no more than that (owner, 26 December 2026)."""
    return f"not after correction for {count(features, 'feature')}"


def _precision_cells(
    row: dict[str, Any], tallies: list[dict[str, Any]], word: str, rules: int
) -> list[str]:
    """One cell per mean-precision rule: in how many groups it was met."""
    if not tallies:
        missing = "–" if pd.isna(row.get("precision_undefined")) else "could not be worked out"
        return [missing] * rules
    return [met_count(tally, word) for tally in tallies]


def precision_labels(features: FeatureEnough) -> list[str]:
    """The names of the mean-precision rules shown, the one that answers first."""
    named = next(iter(features.precision.values()), [])
    return [str(tally["label"]) for tally in named]


def features_table(features: FeatureEnough, word: str = "well", indent: int = 2) -> str:
    """One row per feature: the comparisons shown within single repeats, what more would
    show the others, and the wells whose own mean meets the precision asked."""
    fields = _fields(features)
    rules = precision_labels(features)
    rows = [
        [
            r["feature"],
            _shown_cell(r, len(features.table)),
            _needed(r, fields),
            *_precision_cells(r, features.precision.get(r["feature"], []), word, len(rules)),
        ]
        for r in features.table.to_dict("records")
    ]
    # Each header says what its column is: the difference from the control shown within
    # single repeats, and the wells whose own mean meets the precision rule, two different
    # goals (ChatGPT audit B6, 2026-10-02); "to show the rest" as on the page.
    columns = [
        "feature",
        "difference from the control shown",
        "to show the rest",
        *(f"{word}s whose mean meets the {_short_rule(rule, len(rules))}" for rule in rules),
    ]
    body = table(rows, columns, indent=indent)
    return units_said(body, next(iter(features.contrasts.values()), None))


def default_precision(setup: Setup) -> bool:
    """Whether the mean-precision rules are the workflows' default: no ``rules`` and the
    default first tolerance (``Setup.stopping_rules``)."""
    from dataclasses import fields

    from .setup import Setup

    tolerance = next(f.default for f in fields(Setup) if f.name == "tolerances")[0]
    return setup.rules is None and setup.tolerances[:1] == (tolerance,)


def _for(names: list[str], total: int) -> str:
    """``for all 13``, ``for both``, or ``for 2 (a and b)``: the features of one verdict."""
    if len(names) == total and total > 2:
        return f"for all {total}"
    if len(names) == total == 2:
        return "for both"
    return f"for {len(names)} ({listing(names, 3)})"


def _short_rule(label: str, rules: int) -> str:
    """The rule in a column's header: its unit alone (``rule per field, 5%``) when two are
    shown, else ``rule``."""
    return "rule" if rules == 1 else label.replace("mean-precision rule, per", "rule per")


def _small_part(small: pd.DataFrame, features: int) -> str:
    """The comparisons that leave room for a small difference only."""
    many = count(int(small["small"].sum()), "comparison")
    # The comparisons are counted over the features named, not per feature.
    names = list(small["feature"].astype(str))
    where = (
        f"over all {features} features"
        if len(small) == features and features > 2
        else f"of {names[0]}"
        if len(names) == 1
        else f"over {listing(names, 3)}"
    )
    return f"; in {many} {where} {SMALL}"


def _precision_part(precise: pd.DataFrame, word: str, default: bool) -> str:
    """For how many features each well's own mean meets the precision rule in every well."""
    every = int((precise["precision_met"] == precise["precision_groups"]).sum())
    named = f"{'the default' if default else 'the'} {precise['precision_rule'].iloc[0]}"
    waiting, undefined = precise["precision_waiting"], precise["precision_not_defined"]
    if (waiting + undefined == precise["precision_groups"]).all() and waiting.any():
        else_ = " or, for some features, no value to judge" if undefined.any() else ""
        return (
            f"; every {word} holds too few fields for {named} (it needs {BOUND_FIELDS}){else_}, so "
            f"no {word}'s own mean is judged"
        )
    if len(precise) == 1:
        met, groups = (int(precise[c].iloc[0]) for c in ("precision_met", "precision_groups"))
        return (
            f"; for {precise['feature'].iloc[0]}, {met} of {count(groups, word)} "
            f"{'meets' if groups == 1 else 'meet'} {named}, a different goal from the comparison"
        )
    share = (
        f"all {len(precise)}"
        if every == len(precise)
        else f"none of the {len(precise)}"
        if not every
        else f"{every} of {len(precise)}"
    )
    return (
        f"; each {word}'s own mean meets {named} in "
        f"every {word} for {share} features, a different goal from the comparison"
    )


def _undefined_part(rows: pd.DataFrame, word: str) -> str:
    """The features for which no well's own mean could be judged, and why."""
    if "precision_undefined" not in rows:
        return ""
    return "".join(
        f"; how precise each {word}'s own mean is could not be worked out for "
        f"{listing(list(those['feature'].astype(str)), 3)}: {why}"
        for why, those in rows.groupby("precision_undefined", sort=False)
    )


def _need(needed: Mapping[str, Any]) -> tuple[float, ...]:
    """What orders features, or comparisons, by the fields they need (``fields_needed``), as the
    table prints them: the largest number known, then a range without an upper end, then the
    fields for 4 of 5 (no number given: the most)."""
    no_number = needed["never_4_of_5"] or needed["beyond_4_of_5"]
    power = np.inf if no_number else rounded_fields(needed["power_fields_most"])
    return (
        rounded_fields(needed["fields_most"]),
        np.isinf(needed["fields_high"]),
        power,
        np.isinf(needed["power_fields_high"]),
    )


def features_status(
    features: FeatureEnough, word: str = "well", default: bool = False
) -> tuple[Status, str]:
    """“Did I image enough?” status and headline over the features: for which it is enough, partly
    or not yet, the feature needing the most, and the precision of each well's mean (by the
    rule named; ``default``: the workflows' default rule, said so)."""
    rows = features.table
    fields = _fields(features)
    parts = []
    for verdict in (ENOUGH, ALONE, PARTLY, NOT_YET, NOT_ASSESSABLE):
        names = list(rows.loc[rows["verdict"] == verdict, "feature"].astype(str))
        if names:
            why = f", {not_after_correction(len(rows))}," if verdict == ALONE else ""
            parts.append(f"{verdict}{why} {_for(names, len(rows))}")
    # Compared over the whole table (no repeat column, or repeats that could not be paired).
    whole = any(c.settings.get("repeat_col") is None for c in features.contrasts.values())
    within = "over the whole table" if whole else "within single repeats"
    if features.screened is not None:  # repeats not paired: decision 68, an unpaired design
        within += " (the exploratory screen)"
    head = f"to compare with the control, {within}, of " + count(len(rows), "feature")
    text = f"{head}: {'; '.join(parts)}"
    small = rows[rows["small"] > 0]
    flagged = rows.get("flagged", True)
    open_ = rows[(rows["needing"] > 0) & flagged]
    if len(small):
        text += _small_part(small, len(rows))
    beyond = int(rows["beyond"].sum())
    if beyond:
        text += f"; {count(beyond, 'comparison')} not settled: {not_settled(fields)}"
    wells = int(rows["between_wells"].sum()) if "between_wells" in rows else 0
    if wells:
        # More fields will not resolve these (owner, 2026-10-05; words of 25 December 2026).
        text += f"; in {count(wells, 'comparison')} {WELLS_DIFFER}: {MORE_WELLS} would help"
    if len(open_):
        worst = max(open_.to_dict("records"), key=_need)
        needing = _needing(_table(features.contrasts[worst["feature"]]))
        hardest = max((fields_needed(needing.iloc[[i]]) for i in range(len(needing))), key=_need)
        which = "of the rest, " if len(small) or beyond else ""
        text += (
            f"; {which}{worst['feature']} needs the most if its difference is real "
            f"({fields_short(hardest, fields)})"
        )
    precise = rows[rows["precision_met"].notna()]
    if len(precise):
        text += _precision_part(precise, word, default)
    text += _undefined_part(rows, word)
    status = Status.OK if (rows["verdict"] == ENOUGH).all() else Status.CAUTION
    return status, units_said(text, next(iter(features.contrasts.values()), None))


def _first(contrast: Any) -> str:
    """The features listed first: those reproducible across repeats, or under a declared
    unpaired design those that differ between these biological repeats (owner, 16 Dec 2026)."""
    settings = getattr(contrast, "settings", None)
    if declared_unpaired(unpaired_code(settings)):
        return "those that differ between these biological repeats"
    return "reproducible across repeats"


def with_features(
    document: MicroscopistReport,
    features: FeatureEnough | None,
    contrast: Any,
    word: str,
    default: bool = False,
    gate: AdequacyGate | None = None,
) -> MicroscopistReport:
    """The report with “Did I image enough?” answered over the features (see the module): its
    status and
    headline, the table across the features first in the short form (the readout's own
    resolution, now one row of it, left out), and every feature's resolution in the full
    form. ``default``: the mean-precision rules are the default ones, and the headline says
    so (with one feature, in its precision words). ``gate``: what the representation control
    says before this answer, kept in front of the new one, never replaced by it (#510)."""
    if features is None:
        return _default_named(document, default)
    answer = features_status(features, word, default)
    status, headline = answer if gate is None else gate.answer(answer)
    rules = precision_labels(features)
    own = f"; the rule of the last column: the {rules[0]}" if len(rules) == 1 else ""
    intro = wrap(
        "Each feature alike, " + count(len(features.table), "feature") + ", ordered as in "
        f"“Do the conditions differ?” ({_first(contrast)} first){own}:",
        2,
        hang=4,
    )
    other = wrap(other_wells(next(iter(features.contrasts.values()))), 2, hang=4)
    summary = f"{intro}\n{features_table(features, word, indent=4)}\n{other}"
    short, sections = dict(document.short), dict(document.sections)
    opening = "" if gate is None else gate.line
    rest = short.get("enough", "").removeprefix(f"{opening}\n")
    if _RULES_HEAD in rest:
        rest = "  The stopping rules, as optimise and live run them (on the readout):\n" + (
            rest[rest.index(_RULES_HEAD) + len(_RULES_HEAD) :].lstrip("\n")
        )
    elif has_resolution(contrast):
        rest = ""
    short["enough"] = "\n\n".join(p for p in (opening, summary, rest) if p.strip())
    said = "" if gate is None else indented(gate.text)
    full = sections.get("enough", "").removeprefix(said).lstrip("\n")
    if has_resolution(contrast):
        full = full.replace(indented(resolved_full(contrast)), "").lstrip("\n")
    # The notes once, after every feature's table, not once per feature (audit 10, A22).
    project = features.projected()
    blocks = [
        indented(resolved_full(c, notes=False, project=project.get(f, True)))
        for f, c in features.contrasts.items()
    ]
    notes = "\n".join(resolved_notes(next(iter(features.contrasts.values()))))
    every = "\n\n".join([*blocks, notes])
    sections["enough"] = pool_assumptions(
        "\n\n".join(p for p in (said, summary, every, full) if p.strip())
    )
    statuses = {**document.statuses, "enough": status}
    headlines = {**document.headlines, "enough": headline}
    return replace(document, short=short, sections=sections, statuses=statuses, headlines=headlines)


def _default_named(document: MicroscopistReport, default: bool) -> MicroscopistReport:
    """The one-feature headline with its precision rule named the default one."""
    headline = document.headlines.get("enough", "")
    match = re.search(r"own mean by the (?=\S)", headline)
    if not default or match is None:
        return document
    named = headline[: match.end()] + "default " + headline[match.end() :]
    return replace(document, headlines={**document.headlines, "enough": named})
