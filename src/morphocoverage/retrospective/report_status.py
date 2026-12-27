"""The status and headline of every answer of the microscopist's report, written once.

Each function below reads one question's results and returns ``(Status,
headline)``: the marker of the answer (``_style``: ✅ answered and good for
the user's goal, ⚠️ answered but look at this, ❌ a problem that changes how
the answers are read or acted on, ➖ not assessed) and its answer in one
line, for the report's "In short" block and its section header. Nothing is
recomputed: the statuses read the result tables.

**Cautions and assumptions** (the project owner's decision, ``_caveats``): ⚠️
is used only for a caution found in these data (a measured property, count
or condition of this dataset that should change how the answer is read, such
as a non-normal readout, field size related to field mean, only three
repeats or unstable labels; or a missing declaration that kept a check from
running, such as no acquisition order for the order check). The standing
assumptions of a method, true of every dataset (the random-sample assumption
of a stop when the order check ran and found nothing, the approximate
next-field bound, novelty bounds at a number of fields fixed in advance,
hold-outs that are not independent experiments, a fixed amount of effort
that says nothing about the data), are listed once per section under a plain
"Assumptions:" heading: they are never dropped and never raise a status, so a
section whose only caveats are assumptions can be ✅. A section that states a
caution (a ⚠️ line) is at least ⚠️ (``caveat_status``), whatever its rule
below says.

The rules, question by question:

- **What is in the dataset** (``overview_status``): the data checks
  (``check_tables``) ✅ without a warning, ⚠️ with one, ➖ not run; the
  data-integrity checks ✅ with no finding, ❌ with a finding (every answer
  counts those fields as independent), ➖ not run or not applicable. The
  worse of the two.
- **Foundation** (``unit_status``): ⚠️ when the mean-precision object-count rule missed its
  target with whole fields in some group, when whole-field samples never stayed within the
  random-object descriptor spread in some group, or when a group's variability could not be
  estimated (one observation per field is estimated: fields and observations coincide, owner
  2026-10-06); ➖ when no check judged any group; ✅ otherwise. Headline: how much more a mean from
  whole fields varies (the median design effect), and in how many groups the mean-precision rule
  held with whole fields; groups that could not be checked are counted apart (owner, 2026-10-05).
- **1. Controls** (``controls_status``): ❌ when the declared positive control (the planted
  objects when declared) was recognized in fewer than ``minimum_detection`` of checks (weak
  representation); ➖ "cannot tell the positive control from the reference with this
  definition of new", not judged, when it was recognized no more often than the reference's
  false alarms (owner, 2026-10-06, audit 10; ``report_status_controls``); ⚠️ when a stratum
  could not be judged (named, with the reason), the
  false-alarm rate was not assessed or is above ``FALSE_ALARM_CAUTION``; ➖ without a control; ✅
  otherwise. The rates are pooled over the control's strata, and the headline says so (owner,
  2026-10-05).
- **2. Did I image enough?** (``enough_status``): over the rules that judge
  the data (not the fixed amounts of effort), each by its own threshold: ⚠️
  "Not yet" when none was met in any group; ✅ when every one was met in every group,
  none carries a caution of its own where it was met (a non-normal readout,
  field size related to field mean), the order check flagged no group, no
  rule was met and then lost, and in the held-back check (calibration) no
  rule stopped where the criterion was not preserved in more than
  ``PREMATURE_CAUTION`` of the acquisitions of a group and order kind; ⚠️
  otherwise (met in some groups or by some rules only, or a caution). Only
  fixed amounts of effort: ⚠️ (reaching a target is not evidence).
  With a control and other conditions, the answer is first whether the
  fields acquired resolve the difference from the control in each repeat
  (``report_resolved``): ✅ when every difference is resolved or too small to
  settle with a practical number of fields, ⚠️ when some would be resolved
  with more (the headline says about how many a side); the precision of each
  group's mean follows without a marker of its own.
  When the check for new kinds misses the positive control, never ✅ and never ❌ for it
  (``weak_status``), as for “How many fields should I image next time?” and “What did the extra
  fields buy?”. When the check was not judged (planted objects that could not be tested, a control
  not judged or not told from the reference), their ✅ is ⚠️ and the headline opens with it
  (``_report_assembly.AdequacyGate``).
- **3. What is limiting my sampling?** (``profile_status``): ⚠️ when a labelled state is
  clustered in a few fields (q <= 0.05) in some group, when the unusual-object labels are
  unstable (refits agree on fewer than 90% of them) in some group, or when the largest source
  of the variance of the mean is not established (few samples, an interval including zero) in
  some stratum; ✅ when something was measured and none of these holds. Headline: the design
  effect of whole fields, the clustered states, and where most of the variance of the mean
  lies.
- **4. Next time** (``next_time_status``): per declared criterion, the
  fewest listed fields from which every sample that could be judged was
  adequately represented at every larger count, in every stratum
  (``protocol_text.served_from``); the headline gives the largest of these
  over the criteria that reached one. ❌ when no criterion reached one and
  some samples needed more fields than could be judged; ⚠️ when some criteria
  did not reach one (not reached; not shown: every unserved sample capped
  by its held-back fields; or not judged at any depth), or when some samples were never
  judged or were skipped for too few fields (counted in the headline); ✅ otherwise, fewer
  than ``FEW_UNITS`` (5) independent units behind the counts being said in
  the headline, not flagged (a usual design). Reliability curves alone (no
  protocol): the fewest listed fields from which ``RELIABLE_SHARE`` (90%) of
  random acquisitions were enough in every group, per criterion; ❌ when no
  criterion reached it, ⚠️ otherwise, since nothing was checked across
  samples (a count that served these samples is not yet a protocol).
- **5. What did the extra fields buy?** (``bought_status``): over the replayed acquisitions
  that could be judged, ⚠️ when some never had everything wanted reliably confirmed by
  held-back fields or some acquisition could not be judged (counted), ✅ otherwise; the
  headline gives the median field from which it was, and the field by which 90% of runs had it.
- **6. Which fields have unusual measurements?** (``inspect_status``): ⚠️ when fields are listed (the
  headline counts them, their groups and each reason), or when none is but some reason could
  not be judged in some group; ➖ when no reason could be judged anywhere; ✅ when none is listed
  and every reason turned on was judged.
- **7. More fields or more samples?** (``effort_status``): ⚠️ when the
  comparison cannot tell in some stratum although ``FEW_UNITS`` (5) or more
  samples stand behind it, ✅ when a better split of the same total of
  fields is resolved in every stratum, or when fewer samples (the design)
  leave it not established, said in the headline. The headline names the
  samples per stratum and in how many strata most of the variance of the
  mean lies between samples.
- **8. Could I have sampled more efficiently?** (``order_status``): ⚠️ when the orders differ
  by more than one field in some group, or some replayed runs never reached the criterion; ✅
  otherwise. The headline says whether another order than the recorded one needed fewer fields,
  and in how many groups (``order_text.group_comparison``).
- **9. Do the conditions differ?** (``conditions_status``): with biological
  repeats kept apart, the headline leads with the answer across them (the
  repeat is the replicate, ``contrast_repeats``): the conditions compared, how
  many are on one side of the control in every repeat (lower and higher), and
  how many are significant on the repeat means (paired t-test, q ≤ 0.05 with
  Benjamini-Hochberg within each sub-experiment; the sign-flip test's floor is said
  in the section). With several features, the features lead: how many are
  reproducible across repeats (named), then the readout's own verdict; ✅ when
  any feature is reproducible across repeats for a condition, whichever was
  declared the readout (owner, 2026-10-01). ⚠️ when none is: a trend at most is
  never a green answer. Then the
  contrasts within repeats: without the across-repeat answer, their number and
  the range of |d| on field means; how many tested contrasts differ after the
  Bonferroni correction; and how many features pass the ranking's gate. One
  well or dish per condition and repeat is the usual design, so when a
  condition has a test across repeats neither the untested contrasts within
  repeats nor a ranking without tests is a caution. ⚠️ when some contrast
  within a repeat has no randomization test (one technical repeat or too few
  fields on a side, wells unknown, no control) and no condition has a test
  across repeats, when a condition differs from the control at p <= 0.05 in
  opposite directions in different repeats, or when the feature ranking could
  test no contrast and nothing was tested across repeats; ➖ when no test could
  run because of the design (few technical repeats a side, fewer than 3 biological
  repeats): the effect sizes are given, a test that cannot help is left out, not
  flagged; ➖ when no repeat could be paired (only the screen ran); ✅ otherwise.
- **optimise's rule check** (``calibration_status``, P5 and P6: how reliable
  is each stopping rule?): ⚠️ when some rule stopped where a criterion was
  not preserved in held-back fields in more than ``PREMATURE_CAUTION`` of the
  acquisitions of a group and order kind, ✅ otherwise, ➖ with no replayed
  stop.

A text added later to a question (``workflows._document.with_text``) may raise
its status; it never lowers one. These rules are the first ones: each
question's restyle may refine its own, here.
"""

from __future__ import annotations

import statistics
from collections.abc import Mapping, Sequence
from typing import Any

import pandas as pd

from .._caveats import has_caution
from .._integrity_text import rows_only
from .._rule_tallies import rule_tallies
from .._style import Status, among, worst
from .._unpaired import influence_note
from .._wording import count, listing, percent
from ..metadata import TECHNICAL_REPEAT_COLUMN
from ..sampling_unit.variability import ONE_PER_FIELD
from ..schema import observation_words
from ..sufficiency_short import met_where
from ._text import rule_names
from .calibration import PREMATURE_CAUTION
from .inspection import SKIPPED_KEYS, SMALL_GROUP
from .inspection_text import reason_counts, tally
from .order_text import group_comparison
from .report_resolved import has_resolution, precision_words, resolved_headline
from .report_sampling import (
    clustered_states,
    largest_sources,
    profile_answer,
    rule_held,
    rule_unchecked,
    spread_headline,
    unstable_labels,
    unusual_alone,
)
from .report_status_conditions import conditions_status
from .report_status_controls import FALSE_ALARM_CAUTION, controls_status
from .report_status_plan import (
    FEW_UNITS,
    RELIABLE_SHARE,
    bought_status,
    effort_status,
    next_time_status,
)

# The reasons of “Which fields have unusual measurements?” in a word or two, for its headline.
_REASONS = {"count": "unusual count", "neighbours": "unlike neighbours"}

Answer = tuple[Status, str]
# How a microscopist gets the checks the opening reports as not run.
NO_COPY_CHECKS = "copy checks not run (report(..., integrity=True) runs them)"
_BOTH_RUN = "report(..., integrity=True) runs both)"


# The question whose marker says what the answer found (owner, 2026-10-01): a caution in its
# section is read there, it does not turn "Differs" into a caution. "Did I image enough?"
# keeps the cautions of its rules (an unchecked order, say): they are part of its answer.
RESULT_QUESTIONS = ("conditions", "populations")


def caveat_status(status: Status, text: str, key: str = "") -> Status:
    """``status`` raised to ⚠️ when its section ``text`` states a caution about these data
    (a ⚠️ line); its assumptions never raise it, a question not assessed stays so, and a
    question whose marker says the result (``RESULT_QUESTIONS``) keeps it."""
    if status is Status.NOT_ASSESSED or key in RESULT_QUESTIONS or not has_caution(text):
        return status
    return worst([status, Status.CAUTION])


def data_check_status(overview: Any) -> Answer:
    """The data checks of the overview: none run, no warning, or the warnings' titles."""
    if overview is None or overview.settings.get("data_checked") is False:
        return Status.NOT_ASSESSED, "data checks not run (report() runs them)"
    warnings = list(overview.warnings)
    if not warnings:
        return Status.OK, "data checks: no warning"
    titles = listing([problem.title for problem in warnings], limit=2)
    return Status.CAUTION, f"data checks: {count(len(warnings), 'warning')} ({titles})"


def integrity_status(integrity: Any) -> Answer:
    """The data-integrity checks: not run, nothing found, or the fields they name."""
    if integrity is None:
        return Status.NOT_ASSESSED, NO_COPY_CHECKS
    if not integrity.findings.empty:
        fields = integrity.fields_involved()
        found = count(len(integrity.findings), "finding")
        return (
            Status.PROBLEM,
            f"integrity: {found} in {count(len(fields), 'field')}; check them first",
        )
    if integrity.status is Status.NOT_ASSESSED:  # no check applied to these features
        return Status.NOT_ASSESSED, "integrity checks not applicable"
    if rows_only(integrity):
        # Only the row checks ran: "nothing found" would claim more than was looked at.
        return (
            Status.NOT_ASSESSED,
            (
                "integrity: nothing found, but copies can only be partly checked here (fields too "
                "small or too few features to compare)"
            ),
        )
    return Status.OK, "integrity: nothing found"


def overview_status(overview: Any, integrity: Any = None) -> Answer:
    """The opening: the worse of the data checks and the integrity checks."""
    parts = [data_check_status(overview), integrity_status(integrity)]
    if all(status is Status.NOT_ASSESSED for status, _ in parts) and integrity is None:
        return Status.NOT_ASSESSED, "data checks and copy checks not run (" + _BOTH_RUN
    # The checks of the values themselves (fields more alike than chance, one value).
    checks = getattr(overview, "value_checks", ())
    if checks:
        # A check said once per group (related features) is named once.
        names = listing(list(dict.fromkeys(c.partition(":")[0].lower() for c in checks)), 2)
        parts.append((Status.CAUTION, f"values: {names}"))
    return worst(s for s, _ in parts), "; ".join(text for _, text in parts)


def _variability_parts(variability: Any) -> tuple[bool, list[str]]:
    """The Foundation's variability in words, and whether some group was not estimated."""
    groups, words = variability.groups, observation_words(variability.settings)[1]
    ok, single = (groups[groups["status"] == s] for s in ("ok", ONE_PER_FIELD))
    parts = []
    if len(ok):
        effect = statistics.median(ok["design_effect"].astype(float) ** 0.5)
        parts.append(
            f"the error of a mean from whole fields is {effect:.1f}x that from as many random "
            f"{words} (median)"
        )
    elif len(single):  # one observation per field: the fields are the observations
        parts.append(f"each field holds one of the {words}, so fields and {words} coincide")
    if len(ok) + len(single) >= len(groups):
        return False, parts
    missing = among(len(groups) - len(ok) - len(single), len(groups), group_word(variability))
    parts.append(f"variability not estimated in {missing}")
    return True, parts


def _count_rule_part(object_rules: Any) -> tuple[bool, str]:
    """The mean-precision count rule with whole fields in words, and whether it missed."""
    kept, total = rule_held(object_rules)
    word = group_word(object_rules)
    # Groups that could not be checked are counted apart, neither held nor missed (#272).
    unchecked, why = rule_unchecked(object_rules)
    apart = f"; {unchecked} more not assessed ({why})" if unchecked and total else ""
    if not total:
        known = [r for r in why.split("; ") if r and r != "not applicable"]
        reason = f" ({'; '.join(known)})" if known else ""
        return False, f"mean-precision count rule not applicable{reason}"
    if kept == total:
        held = f"the {count(total, word)} assessed" if apart else among(kept, total, word)
        return False, f"the mean-precision count rule still held with whole fields in {held}{apart}"
    missed = total - kept
    missed = (
        f"{missed} of the {count(total, word)} assessed" if apart else among(missed, total, word)
    )
    return True, f"the mean-precision count rule missed with whole fields in {missed}{apart}"


def _any_judged(rules: Any, spread: Any) -> bool:
    """Whether either check judged a group; without one nothing was found, never ✅ (#272)."""
    ruled = rules is not None and rule_held(rules)[1] > 0
    return ruled or (spread is not None and len(spread.at_threshold) > 0)


def unit_status(variability: Any, object_rules: Any, descriptor_spread: Any) -> Answer:
    """Foundation: would object counts have held with whole fields? (see the module)."""
    if variability is None and object_rules is None and descriptor_spread is None:
        return Status.NOT_ASSESSED, "not assessed"
    status, parts = Status.OK, []
    if variability is not None:
        caution, own = _variability_parts(variability)
        status = Status.CAUTION if caution else status
        parts += own
    if object_rules is not None:
        caution, part = _count_rule_part(object_rules)
        status = Status.CAUTION if caution else status
        parts.append(part)
    if descriptor_spread is not None:
        never, phrase = spread_headline(descriptor_spread, group_word(descriptor_spread))
        status = Status.CAUTION if never else status
        parts += [phrase] if phrase else []
    if variability is None and not _any_judged(object_rules, descriptor_spread):
        status = Status.NOT_ASSESSED
    return status, "; ".join(parts) or "assessed"


def _premature(calibration: Any) -> float | None:
    """The largest share of stops where a criterion was not preserved, of any group and kind."""
    if calibration is None or calibration.table.empty:
        return None
    shares = calibration.table["not_preserved_at_stop"].dropna()
    return float(shares.max()) if len(shares) else None


def calibration_status(calibration: Any) -> Answer:
    """``optimise``'s rule check (P5, P6): how often each rule's stop lost a criterion.

    ➖ without a calibration or with nothing replayed; ⚠️ when some rule stopped
    where a criterion was not preserved in held-back fields in more than
    ``PREMATURE_CAUTION`` of the acquisitions of a group and order kind; ✅
    otherwise. The headline names the rule with the largest share.
    """
    premature = _premature(calibration)
    if premature is None:
        return Status.NOT_ASSESSED, "not assessed (no replayed stop)"
    table = calibration.table
    worst_row = table.loc[table["not_preserved_at_stop"].astype(float).idxmax()]
    names = rule_names(calibration.settings)
    rule = names.get(worst_row["config_id"], worst_row["strategy"])
    kinds = {"recorded": "the recorded order", "permuted": "random orders"}
    kind = kinds.get(worst_row["order"], f"{worst_row['order']} orders")
    if premature > PREMATURE_CAUTION:
        text = (
            f"{rule}: in some group up to {percent(premature)} of its stops came before the "
            f"held-back fields confirmed every target ({kind})"
        )
        return Status.CAUTION, text
    text = (
        f"at most {percent(premature)} of any rule's stops came before the held-back fields "
        "confirmed every target"
    )
    return Status.OK, text


def _unconfirmed(share: float) -> str:
    """The stops the held-back fields did not confirm (too early, or not judged later, #455)."""
    stops = f"(up to {percent(share)} of their stops)"
    return f"held-back fields: some rules stopped before the target was confirmed {stops}"


def _resolved_status(
    sufficiency: Any, calibration: Any, contrast: Any, tallies: list[dict[str, Any]]
) -> Answer:
    """2. with a control: whether the fields resolve the difference, with the rules' precision
    and the stops that came too early."""
    status, text = resolved_headline(contrast)
    precision = precision_words(sufficiency, tallies, group_word(sufficiency)) if tallies else None
    premature = _premature(calibration)
    if premature is not None and premature > PREMATURE_CAUTION:
        status = Status.CAUTION
        precision = "; ".join(p for p in (precision, _unconfirmed(premature)) if p)
    return status, text + (f"; {precision}" if precision else "")


def _rules_said(tallies: list[dict[str, Any]], word: str, groups: int) -> list[str]:
    """How many rules said enough, counted as the table lists them (the fixed amounts of
    effort included), and the first two that did not."""
    enough = [t for t in tallies if t["met"] == t["groups"]]
    every = f"every {word}" if groups > 1 else f"the {word}"
    parts = [
        f"every rule said enough in {every}"
        if len(enough) == len(tallies)
        else f"{len(enough)} of {count(len(tallies), 'rule')} said enough in {every}"
    ]
    for missed in [t for t in tallies if t["met"] < t["groups"]][:2]:
        label, met = missed["label"], missed["met"]
        if label.startswith("nothing new") and not met:
            parts.append("'nothing new' not yet shown")
        else:
            parts.append(f"{label}: in {met} of {missed['groups']}")
    return parts


def enough_status(sufficiency: Any, calibration: Any = None, contrast: Any = None) -> Answer:
    """Did I image enough? (see the module)."""
    tallies = rule_tallies(sufficiency) if sufficiency is not None else []
    if has_resolution(contrast):
        return _resolved_status(sufficiency, calibration, contrast, tallies)
    premature = _premature(calibration)
    if not tallies and premature is None:
        return Status.NOT_ASSESSED, "not assessed"
    late = premature is not None and premature > PREMATURE_CAUTION
    held = _held_words(premature)
    data = [t for t in tallies if t["data_rule"]]
    if not data:
        if not tallies:
            return (Status.CAUTION if late else Status.OK), held
        return Status.CAUTION, "only fixed amounts of effort, which say nothing about the data"
    return _data_rules_status(tallies, data, group_word(sufficiency), late, held)


def _held_words(premature: float | None) -> str:
    """What the held-back fields said of the stops ('' without a calibration)."""
    return (
        ""
        if premature is None
        else "held-back fields: no rule stopped too early"
        if premature == 0
        else _unconfirmed(premature)
    )


def _data_rules_status(
    tallies: list[dict[str, Any]], data: list[dict[str, Any]], word: str, late: bool, held: str
) -> Answer:
    """2. from the rules that read the data (``data``, of every rule in ``tallies``): met
    nowhere, everywhere or in some groups (``word``: what a group is), and the stops that
    came too early (``late``, said by ``held``)."""
    groups = max(t["groups"] for t in data)
    everywhere = [t for t in data if t["met"] == t["groups"]]
    nowhere = [t for t in data if t["met"] == 0]
    if len(nowhere) == len(data):
        where = f"the {word}" if groups == 1 else f"any of the {count(groups, word)}"
        # A rule no group could judge is said apart: it was not missed, it needs more fields.
        few = [f"{t['label']}, {met_where(t, word)}" for t in data if t.get("waiting") == groups]
        return Status.CAUTION, "; ".join([f"no rule met in {where}", *few])  # audit 10, C19
    cautions = any(t["warned"] or t["flagged"] or t["lost"] for t in data)
    status = Status.OK if len(everywhere) == len(data) and not cautions else Status.CAUTION
    if late:
        status = Status.CAUTION
    parts = _rules_said(tallies, word, groups)
    if held and late:
        parts.append(held)
    return status, "; ".join(parts)


def group_word(result: Any) -> str:
    """What one analysis group of ``result`` is, for a headline: a well (the technical repeat:
    a well, dish or coverslip) when they are kept apart (the declared ``technical_repeat``
    column), else a group."""
    keys = list(getattr(result, "group_cols", ()) or ())
    return "well" if TECHNICAL_REPEAT_COLUMN in keys else "group"


def weak_status(answer: Answer) -> Answer:
    """“Did I image enough?”, “How many fields should I image next time?” and “What did the extra
    fields buy?” when the check for new kinds misses the positive control: never ✅,
    and never ❌ for it, the headline saying it last (owner, 26 December 2026)."""
    status, headline = answer
    raised = Status.CAUTION if status is Status.OK else status
    return raised, f"{headline}; the check for new kinds misses the positive control"


def profile_status(
    profile: pd.DataFrame, clustering: Sequence[Any] = (), unusual: Any = None, fields: Any = None
) -> Answer:
    """What is limiting my sampling? (see the module)."""
    _, clustered, seen = clustered_states(clustering)
    if not len(profile) and not seen and not unusual_alone(unusual, clustering):
        return Status.NOT_ASSESSED, "not assessed"
    parts = profile_answer(profile, clustering, unusual, fields)  # fields: fov_variability
    _, uncertain = largest_sources(profile)
    status = Status.CAUTION if clustered or uncertain or unstable_labels(unusual) else Status.OK
    return status, "; ".join(parts) or f"{count(len(profile), 'quantity', 'quantities')} measured"


def inspect_status(inspection: Any) -> Answer:
    """Which fields have unusual measurements? (see the module)."""
    if inspection is None:
        return Status.NOT_ASSESSED, "not assessed"
    settings = inspection.settings
    keys = (*SKIPPED_KEYS, "uninformative_novelty", "skipped_unpaired", "skipped_one_repeat")
    skipped = sum(len(settings.get(key, [])) for key in keys)
    small = settings.get("skipped_small", [])
    # No group compared in its repeat, or one repeat only: influence not assessed, said
    # with why (#473, #711).
    unpaired = influence_note(settings)
    if inspection.fovs.empty and unpaired:
        if not settings["checked"]:
            return Status.NOT_ASSESSED, f"not assessed: {unpaired}"
        return Status.CAUTION, f"no field stands out; {unpaired}"
    if inspection.fovs.empty:
        if settings.get("checked") == []:
            return Status.NOT_ASSESSED, "no reason could be judged in any group"
        if small and not skipped:
            where = count(len(small), group_word(inspection))
            words = f"influence not judged in {where} ({SMALL_GROUP})"
            return Status.CAUTION, f"no field stands out; {words}"
        if skipped or small:
            return Status.CAUTION, "no field stands out; some reasons not judged in some groups"
        return Status.OK, "no field stands out"
    fields, groups = tally(inspection)
    reasons = ", ".join(
        f"{_REASONS.get(reason, reason)} in {n}" for reason, n in reason_counts(inspection)
    )
    where = count(groups, group_word(inspection))
    found = f"{count(fields, 'field')} to reopen in {where} ({reasons})"
    return Status.CAUTION, f"{found}; {unpaired}" if unpaired else found


def order_status(efficiency: Any) -> Answer:
    """Could I have sampled more efficiently? (see the module)."""
    if efficiency is None or efficiency.table.empty:
        return Status.NOT_ASSESSED, "not assessed"
    compared = group_comparison(efficiency)
    n, word = len(compared), group_word(efficiency)
    differ = [c for c in compared if c["verdict"] == "differ"]
    slower = [c for c in compared if c["recorded_slower"]]
    same = sum(c["verdict"] == "same" for c in compared)
    recorded = any("recorded" in c["medians"] for c in compared)
    if slower:
        gaps = [c["recorded_gap"] for c in slower if c["recorded_gap"] is not None]
        up_to = f" (up to {count(max(gaps), 'field')})" if gaps else ""
        text = f"another order needed fewer fields in {among(len(slower), n, word)}{up_to}"
    elif recorded:
        text = "no order beat the recorded one by more than one field"
        if differ:
            text += f"; orders differ in {among(len(differ), n, word)}"
    elif differ:
        text = f"the orders differ by more than one field in {among(len(differ), n, word)}"
    else:
        text = "no order better by more than one field"
        if same < n:
            text += f" in {among(same, n, word)}"
    unreached = bool((efficiency.table["reached"].fillna(0) < 1).any())
    if unreached:
        text += "; some runs never reliably enough"
    return (Status.CAUTION if differ or unreached else Status.OK), text


def question_statuses(
    results: Mapping[str, Any], profile: pd.DataFrame, minimum_detection: float
) -> dict[str, Answer]:
    """Every question's ``(Status, headline)`` from the report's results (see the module)."""
    get = results.get
    return {
        "unit": unit_status(get("variability"), get("object_rules"), get("descriptor_spread")),
        "controls": controls_status(get("controls"), minimum_detection),
        "enough": enough_status(get("sufficiency"), get("calibration"), get("contrast")),
        "profile": profile_status(profile, [get("clustering")], get("unusual"), get("variability")),
        "next_time": next_time_status(get("reliability"), get("protocol")),
        "bought": bought_status(get("adequacy")),
        "inspect": inspect_status(get("inspection")),
        "effort": effort_status(get("effort")),
        "order": order_status(get("efficiency")),
        "conditions": conditions_status(get("contrast"), get("ranking"), get("discovery")),
        "populations": (Status.NOT_ASSESSED, "not assessed"),  # set by _populations
    }


__all__ = [
    "FALSE_ALARM_CAUTION",
    "FEW_UNITS",
    "NO_COPY_CHECKS",
    "RELIABLE_SHARE",
    "RESULT_QUESTIONS",
    "bought_status",
    "calibration_status",
    "caveat_status",
    "conditions_status",
    "controls_status",
    "data_check_status",
    "effort_status",
    "enough_status",
    "group_word",
    "inspect_status",
    "integrity_status",
    "next_time_status",
    "order_status",
    "overview_status",
    "profile_status",
    "question_statuses",
    "unit_status",
    "weak_status",
]
