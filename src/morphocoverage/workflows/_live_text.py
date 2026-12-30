"""The text of one live update (private; ``LiveUpdate.summary`` uses it).

It is read during acquisition, one block per field, so the short form (the
default) is compact:

- a headline: the field's number in its group, the group
  (``MOCK · 1A · B6``) and the decision. ``✅`` when the objective's targets
  are met, called ``enough in this well, repeat 1 of 3`` until every planned
  repeat is in and ``stop`` from then on (``_live_repeats``); ``⚠️`` when they
  are but the acquisition-order check flags the fields; ``⏳ continue`` while a
  rule a target needs says not yet (the ⏳ marker is the live view's own); ``➖`` while
  a declared target has no rule, or a decision is undefined;
- the field's counts: its observations, the group's so far, the read time;
- one table of the rules: each one's own verdict, its evidence now and its
  threshold; a quantity not yet computable says why below it;
- when more than one target is shown, one line with each target's decision;
- unless the objective says continue (no stop is acted on yet), when a rule
  says stop: what the stop rests on, each caveat once (``_caveats``). A flag
  of the order check, or no check run, is a ⚠️ caution about these fields;
  the standing assumptions (the fields as a random sample of the well's
  positions when the check found nothing, where a rare-phenotype stop has
  looked, the rules that treat observations as independent, what the limit of
  the standard error is at an overall stop of the population summary) are listed
  under "Assumptions:". The full form states them beside every stop, as
  ``explain`` does. An overall stop also says how many biological repeats of the
  condition were seen, and whether the rules were changed on the way;
- the answer for the whole biological repeat, its wells together, beside the well's own
  (``_live_repeats``), which never decides;
- the watched rules, if any, in a table of their own: they never decide. One that could
  not read the fields says ``no answer``, and why.

The full form keeps every line the view printed before: the field's
metadata, every rule's ``StrategyResult.explain`` line and every entry of
``decision_view``, one per line with its marker.

The text is a pure function of the update (its results, order check and
counts): a replay of the same fields gives the same results
(``tests/test_guards.py``), hence the same text but for the read time.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .._caveats import assumption, caveat_lines
from .._stopping_settings import min_fovs_words
from .._style import (
    CAUTION,
    DASH,
    NOT_ASSESSED,
    OK,
    SEPARATOR,
    WAITING,
    check_detail,
    group_label,
    rule_label,
    table,
    wrap,
)
from .._wording import count, listing, plural
from ..evidence import Component
from ..metadata import CONDITION_COLUMN
from ..order_check import order_caveat
from ..results import (
    COMPONENT_WORDS,
    NO_TARGET_WORDS,
    Decision,
    StrategyResult,
    _averaging_cv_note,
    _distinct,
    _effort_now,
    _standard_error_words,
    _target_decisions,
    stop_caution_parts,
)
from ..sampling_unit.contrast_repeats import MIN_REPEATS
from ._live_minimum import chosen_fields, waits_for
from ._live_rate import LIVE, about_limit
from ._live_repeats import enough, pooled_words, verdict_words
from ._manifest import OBJECTS_FILE
from ._watched_rules import no_answer

if TYPE_CHECKING:
    from .live import LiveUpdate

_PROJECTED = {"averaging_cv": "", "pilot_projected_averaging_cv": "projected "}
INDEPENDENT_OBSERVATIONS = "observations as independent: assumes a spatially uniform sample"


def mark(decision: Decision | None) -> str:
    """The live marker of a decision: ✅ stop, ⏳ continue, ➖ undefined or unsupported."""
    if decision is Decision.STOP:
        return OK
    return WAITING if decision is Decision.CONTINUE else NOT_ASSESSED


def _says(decision: Decision | None) -> str:
    """A rule's own verdict in a table cell: ``✅ enough``, ``⏳ not yet``, ``➖ undefined``."""
    words = {Decision.STOP: "enough", Decision.CONTINUE: "not yet"}
    return f"{mark(decision)} {words.get(decision, 'undefined')}"


def _label(result: StrategyResult, unit: str, detail: str = "short") -> str:
    """The rule in words (``_style.rule_label``), from what its result records."""
    row = {
        "strategy": result.strategy,
        "policies": list(result.configuration.get("policies", [])),
        "parameters": dict(result.parameters),
        "config_id": result.config_id,
    }
    return rule_label(row, unit, detail=detail)


def _effort_words(effort: str, unit: str) -> tuple[str, str]:
    """The singular and plural of an effort such as ``n_fovs`` (fields) or observations."""
    if effort == "n_fovs":
        return "field", "fields"
    if effort in ("n_observations", "n_objects"):
        return unit, plural(unit)
    words = effort.replace("_", " ")
    return words, words


@dataclass(frozen=True)
class Reading:
    """One policy of a rule read for one field: the ``quantity`` it compares, its ``value`` now
    (``None``: not computable, ``reason`` says why) and the ``limit`` it stops at. ``effort``:
    a number of fields or observations, not an estimate."""

    quantity: str
    value: float | None = None
    limit: float | None = None
    lower_is_better: bool = False
    effort: bool = False
    reason: str = ""


# Policies that compare two numbers of the evidence, neither of them in their settings: what is
# counted (a quantity, or the fields) and the quantity that holds the planned number.
_PLANNED = {
    "planned_count": ("measured_objects", "planned_required_objects"),
    "planned_fovs": ("n_fovs", "planned_fovs_for_rare_target"),
}


def readings(result: StrategyResult) -> list[Reading]:
    """Each policy of the rule once: what it compares now, and with which limit."""
    found = []
    quantities = result.evidence.quantities
    for policy in result.configuration.get("policies", []):
        parameters, name = policy.get("parameters", {}), policy.get("name", "policy")
        quantity = quantities.get(parameters.get("quantity"))
        if no_answer(result):  # nothing measured: the limit alone
            name = parameters.get("quantity", name)
            found.append(Reading(name, limit=parameters.get("threshold")))
        elif quantity is not None and "threshold" in parameters:
            lower = quantity.direction.value == "lower_is_better"
            limit, reason = parameters["threshold"], quantity.reason or ""
            found.append(
                Reading(parameters["quantity"], quantity.value, limit, lower, reason=reason)
            )
        elif "effort" in parameters and "target" in parameters:
            effort = parameters["effort"]
            now = _effort_now(result, effort)
            found.append(Reading(effort, now, parameters["target"], effort=True))
        elif name in _PLANNED:
            counted, planned = _PLANNED[name]
            now = result.n_fovs if counted == "n_fovs" else quantities[counted].value
            limit, reason = quantities[planned].value, quantities[planned].reason or ""
            effort = counted if counted == "n_fovs" else "n_objects"
            found.append(Reading(effort, now, limit, effort=True, reason=reason))
        else:
            found.append(Reading(name))
    return found


def _limited(result: StrategyResult, reading: Reading) -> str:
    """``upper limit of the standard error`` for the quantity of a mean-precision rule, else
    ``""``."""
    if reading.quantity not in _PROJECTED:
        return ""
    upper = result.parameters.get("sd_estimate") == "upper_95"
    return f"{_PROJECTED[reading.quantity]}{_standard_error_words(upper)}"


def _fixed_evidence(r: Reading, unit: str) -> tuple[str, str, list[str], list[str]]:
    """:func:`_evidence` of a fixed amount."""
    one, many = _effort_words(r.quantity, unit)
    now = "unknown" if r.value is None else count(int(r.value), one, many)
    stop_at = DASH if r.limit is None else f"≥{r.limit:g}"
    if r.reason:
        return now, stop_at, [], [f"no planned number ({r.reason})"]
    if r.value is None or r.limit is None or r.value >= r.limit:
        return now, stop_at, [], []
    more = count(int(r.limit - r.value), f"more {one}", f"more {many}")
    return now, stop_at, [more], []


def _evidence(result: StrategyResult, unit: str) -> tuple[str, str, list[str], list[str]]:
    """The rule's evidence now, its thresholds, what a fixed amount still needs, and the
    reasons a quantity is not yet computable: each policy of the rule once."""
    now, stop_at, needs, unavailable = [], [], [], []
    for r in readings(result):
        if r.effort:
            amount, enough, more, missing = _fixed_evidence(r, unit)
            now.append(amount)
            stop_at.append(enough)
            needs.extend(more)
            unavailable.extend(missing)
        elif r.limit is None:
            now.append(r.quantity)
        else:
            limited = _limited(result, r)
            words = limited or r.quantity.replace("_", " ")
            better = "≤" if r.lower_is_better else "≥"
            if r.value is None:
                now.append("not computable yet")
                stop_at.append(f"{better}{r.limit:g}")
                unavailable.append(f"{words} not computable yet ({r.reason})")
            else:
                value, threshold = _distinct(r.value, r.limit)
                now.append(f"{value} of the mean" if limited else f"{words} {value}")
                stop_at.append(f"{better}{threshold}")
    if least := waits_for(result):  # its limit is met, in too few fields
        stop_at.append(f"≥{count(least, 'field')}")
        needs.append(count(least - (result.n_fovs or 0), "more field"))
    return ", ".join(now) or DASH, ", ".join(stop_at) or DASH, needs, unavailable


def _needs(result: StrategyResult, target: Component) -> bool:
    """Whether the rule decides ``target`` and has not met it."""
    decision = result.component_decisions.get(target.value, Decision.UNSUPPORTED)
    return decision is not Decision.UNSUPPORTED and decision is not Decision.STOP


def _saying(k: int, n: int) -> str:
    """``all 3 rules say``, ``2 of 3 rules say``, ``the rule says``, ``no rule says``."""
    if n == 1:
        return "the rule says" if k else "the rule does not yet say"
    if k == n:
        return "both rules say" if n == 2 else f"all {n} rules say"
    return f"none of {n} rules say" if k == 0 else f"{k} of {n} rules say"


def _enough(
    results: Sequence[StrategyResult],
    required: Collection[Component],
    overall: Decision | None,
) -> str:
    """``the rule says enough``: how many rules say it. At an overall stop where a rule's own
    verdict asks for more than the stop needs (a plateau also of the spread, where only the
    average must be covered): how many say enough for the targets required."""
    stops = [r for r in results if r.rule_decision is Decision.STOP]
    deciding = [
        r
        for r in results
        if any(r.component_decisions.get(c.value) is Decision.STOP for c in required)
    ]
    if overall is not Decision.STOP or all(r.rule_decision is Decision.STOP for r in deciding):
        return f"{_saying(len(stops), len(results))} enough"
    targets = listing([COMPONENT_WORDS[c].lower() for c in Component if c in required])
    return f"{_saying(len(deciding), len(results))} enough for the {targets}, all a stop needs here"


def _suffices(update: LiveUpdate, required: Collection[Component]) -> str:
    """What is enough at an overall stop on averages alone (owner, 25 December 2026):
    ``enough fields here for the average of area, all this session was asked for``; ``""`` when
    a stop must cover more, or a rule reads no single feature."""
    features = {r.parameters.get("feature") for r in update.results}
    if set(required) != {Component.POPULATION} or None in features:
        return ""
    said = (
        f"enough fields here for the average of {listing(sorted(map(str, features)))}, all this "
        "session was asked for"
    )
    state = update._repeats
    if (
        state is not None
        and state.planned is not None
        and state.seen >= max(state.planned, MIN_REPEATS)
    ):
        return said
    return f"{said}; whether the result repeats needs more biological repeats"


def _minimum(result: StrategyResult, least: int | None) -> str:
    """What the minimum number of fields does to this rule, in words (owner, 26 December
    2026): it is held back, or it is the user's own smaller number of fields; else ``""``."""
    if least is None:
        return ""
    if waits_for(result):
        return f'no rule says "enough" before {min_fovs_words(least)}'
    chosen = chosen_fields(result)
    if chosen is None or chosen >= least:
        return ""
    return (
        f"your own number of fields, {chosen}, applies here, not the minimum of "
        f"{min_fovs_words(least)}"
    )


def _whole_repeat(update: LiveUpdate) -> list[str]:
    """The answer for the field's biological repeat, all its wells together."""
    state = update._repeats
    if state is None or not state.results:
        return []
    wells = "this well so far" if state.wells == 1 else f"its {state.wells} wells together"
    decision = _target_decisions(state.results)[-1].decision
    fields = count(state.results[0].n_fovs or 0, "field")
    whole = f"repeat {state.repeat} ({wells}, {fields}): {_says(decision)}"
    well = _says(_target_decisions(update.results)[-1].decision)
    return [wrap(f"This well: {well}{SEPARATOR}{whole}", 2)]


def _not_yet(results: Sequence[StrategyResult], unit: str) -> str:
    """The rules that ask for more, each with what a fixed amount still needs, or ``""``."""
    waiting = []
    for result in results:
        if any(_needs(result, c) for c in results[0].objective.required_components):
            _, _, needs, _ = _evidence(result, unit)
            more = f" ({listing(needs)})" if needs else ""
            waiting.append(f"{_label(result, unit)}{more}")
    return f"; not yet: {'; '.join(waiting)}" if waiting else ""


def headline(update: LiveUpdate) -> str:
    """``✅ field 8 · MOCK · repeat 1A · B6 — enough in this well, repeat 1 of 3: ...`` (see
    the module)."""
    results = update.results
    if not results:
        return f"{NOT_ASSESSED} {_field(update)} {DASH} no rule was run"
    unit = update.observation_unit
    entries = _target_decisions(results, update.order_check)
    overall = entries[-1].decision
    required = results[0].objective.required_components
    saying = _enough(results, required, overall)
    not_yet = _not_yet(results, unit)
    if overall is Decision.UNSUPPORTED and not required:
        verdict = f"not decided: {NO_TARGET_WORDS}; {saying}"
    elif overall is Decision.UNSUPPORTED:
        missing = [
            COMPONENT_WORDS[e.component].lower()
            for e in entries
            if e.decision is Decision.UNSUPPORTED and e.component is not None
        ]
        verdict = f"not decided: no rule decides the {listing(missing)}; {saying}{not_yet}"
    elif overall is Decision.STOP:
        verdict = f"{verdict_words(update._repeats)}: {_suffices(update, required) or saying}"
        if update.order_check is not None and update.order_check.flagged:
            verdict += "; but the order check flags these fields (below)"
            return wrap(f"{CAUTION} {_field(update)} {DASH} {verdict}", hang=3)
    elif overall is Decision.CONTINUE:
        verdict = f"continue: {saying}{not_yet}"
    else:
        undefined = [_label(r, unit) for r in results if r.rule_decision is None]
        verdict = f"undefined: {listing(undefined) or 'a rule'} cannot decide yet; {saying}"
    return wrap(f"{mark(overall)} {_field(update)} {DASH} {verdict}", hang=3)


def _field(update: LiveUpdate) -> str:
    """``field 8 · MOCK · 1A · B6``: the field's number in its group, and the group."""
    results = update.results
    if not results:
        return "field"
    number = "field" if results[0].n_fovs is None else f"field {results[0].n_fovs}"
    group = dict(results[0].group)
    return f"{number}{SEPARATOR}{group_label(group)}" if group else number


def _identity(update: LiveUpdate) -> str:
    """The field's identifier (its FOV column's value), or its metadata when unknown."""
    key = update.results[0].fov_key if update.results else ()
    if key and key[-1] in update.fov_metadata:
        return str(update.fov_metadata[key[-1]])
    return _where(update)


def _where(update: LiveUpdate) -> str:
    """Every metadata value of the field, as ``condition=MOCK, repeat=1A, ...``."""
    return ", ".join(f"{k}={v}" for k, v in update.fov_metadata.items() if k != OBJECTS_FILE)


def _read(update: LiveUpdate) -> str:
    objects = count(update.n_objects, update.observation_unit)
    return f"{objects} (read in {1000 * update.read_seconds:.0f} ms)"


def _pending(update: LiveUpdate) -> list[str]:
    """The observation rows still waiting for their FOV row, when there are any."""
    if not update.pending_objects:
        return []
    unit = update.observation_unit
    waiting = (
        f"1 {unit} row waits for its FOV row"
        if update.pending_objects == 1
        else f"{update.pending_objects} {unit} rows wait for their FOV rows"
    )
    return [f"  {waiting} (not yet counted in any field)"]


def _cautions(update: LiveUpdate) -> list[str]:
    """What the stops of this update rest on, each once (see the module)."""
    results = update.results
    unit = update.observation_unit
    stopped = [r for r in results if Decision.STOP in (r.decision, r.rule_decision)]
    entries = _target_decisions(results, update.order_check) if results else []
    overall = entries[-1].decision if entries else None
    # While the objective says continue, no stop is acted on: its caveats wait for it.
    if not stopped or overall is Decision.CONTINUE:
        return []
    overall_stop = overall is Decision.STOP
    rare = any(r.decides_rare for r in stopped) or (
        overall_stop
        and any(r.component_decisions.get(Component.RARE.value) is Decision.STOP for r in results)
    )
    # A flag, or no check run, is a caution about these fields; a check that ran and found
    # nothing leaves the standing random-sample assumption (order_check.order_caveat).
    cautions = stop_caution_parts(update.order_check, rare=rare)
    cautions[0] = order_caveat(cautions[0])
    if rare:
        cautions[-1] = assumption(f"the rare-phenotype stop: {cautions[-1]}")
    cautions += _independent(stopped, unit)
    population = next((e for e in entries if e.component is Component.POPULATION), None)
    if population is not None and population.decision is Decision.STOP:
        deciding = [
            r
            for r in results
            if r.component_decisions.get(Component.POPULATION.value) is Decision.STOP
        ]
        if note := _averaging_cv_note(deciding):
            cautions.append(assumption(note))
    return caveat_lines([*cautions, *_beside_a_stop(update)], indent=2)


def _independent(stopped: Sequence[StrategyResult], unit: str) -> list[str]:
    """The note on the rules that said enough and read the observations as independent."""
    rules = [_label(r, unit) for r in stopped if r.treats_observations_as_independent]
    if not rules:
        return []
    verb = "treats" if len(rules) == 1 else "treat"
    return [assumption(f"{listing(rules)} {verb} {INDEPENDENT_OBSERVATIONS}")]


def _beside_a_stop(update: LiveUpdate) -> list[str]:
    """What every stop says of the acquisition around it: the rules changed on the way, and
    the biological repeats it was reached in (an overall stop only; else nothing)."""
    if not enough(update.results):
        return []
    notes = []
    if update.rule_changes:
        seen = listing([count(n, "field") for n in update.rule_changes])
        notes.append(
            "the stopping rules, or their minimum number of fields, were changed after "
            f"{seen} had been seen: a rule chosen with the data in view can stop too early"
        )
    state = update._repeats
    if pooled := pooled_words(state):
        notes.append(pooled)
    least = update.min_fovs
    if least is not None and not any(_minimum(r, least) for r in update.results):
        notes.append(assumption(f'no rule could say "enough" before {min_fovs_words(least)}'))
    seen, word = "the fields name no biological repeat", "the stop"
    if state is not None and state.seen:
        condition = dict(update.results[0].group).get(CONDITION_COLUMN)
        of = "" if condition is None else f" of {condition}"
        seen = f"{count(state.seen, 'biological repeat')}{of} seen so far"
        word = "the stop" if state.complete else '"enough"'
    about = (
        f"{word} is about the number of fields, and says nothing about whether a result would "
        "repeat in another biological repeat"
    )
    # Without a ``live_session`` nobody looked for the repeats.
    notes.append(assumption(about if state is None else f"{seen}: {about}"))
    return notes


def _limit_words(update: LiveUpdate) -> list[str]:
    """At a stop on the mean-precision rules: what their limit means, and where to image."""
    said = about_limit(r.parameters for r in update.results) if enough(update.results) else []
    return [wrap(" ".join([*said, LIVE["spread"]]), 2)] if said else []


def _watched(update: LiveUpdate) -> list[str]:
    """The rules only shown, in a table of their own, with the note a stop of theirs needs."""
    if not update.watched:
        return []
    unit = update.observation_unit
    rows, notes = _rule_rows(update.watched, unit, update.min_fovs)
    said = [r for r in update.watched if r.rule_decision is Decision.STOP]
    lines = ["  Only shown, these never decide:"]
    lines.append(table(rows, ["rule", "says", "now", "stop at"], indent=4))
    lines += [wrap(f"{note}.", 4) for note in notes]
    return lines + caveat_lines(_independent(said, unit), indent=4)


def _rule_rows(
    results: Sequence[StrategyResult], unit: str, least: int | None
) -> tuple[list[list[str]], list[str]]:
    """One table row per rule, what its share of the mean is, why a quantity is not yet
    computable, and what the minimum number of fields does."""
    rows, notes, shares, minimum = [], [], [], []
    for result in results:
        label = _label(result, unit)
        if why := no_answer(result):
            rows.append([label, f"{NOT_ASSESSED} no answer", DASH, DASH])
            notes.append(f"{label}: {why}")
            continue
        now, stop_at, _, unavailable = _evidence(result, unit)
        rows.append([label, _says(result.rule_decision), now, stop_at])
        notes += [f"{label}: {reason}" for reason in unavailable]
        minimum.append(_minimum(result, least))
        limits = [_limited(result, r) for r in readings(result) if r.value is not None]
        shares += [f'"of the mean": the {words}' for words in limits if words]
    return rows, [*dict.fromkeys(shares), *notes, *dict.fromkeys(filter(None, minimum))]


def _targets(update: LiveUpdate) -> list[str]:
    """One line with each target's decision, when the view shows more than one target."""
    entries = [e for e in _target_decisions(update.results) if e.component is not None]
    if len(entries) < 2:
        return []
    required = update.results[0].objective.required_components
    parts = []
    for entry in entries:
        words = {Decision.STOP: "enough", Decision.CONTINUE: "continue"}
        said = words.get(entry.decision, "undefined")
        if entry.decision is Decision.UNSUPPORTED:
            said = "no rule decides it"
        extra = "" if entry.component in required else " (not required)"
        target = COMPONENT_WORDS[entry.component].lower()
        parts.append(f"{target} {mark(entry.decision)} {said}{extra}")
    return [wrap(f"Targets: {SEPARATOR.join(parts)}", 2)]


def _short(update: LiveUpdate) -> str:
    lines = [headline(update)]
    results = update.results
    unit = update.observation_unit
    counts = f"{_identity(update)}: {_read(update)}"
    if results and results[0].n_observations is not None and results[0].n_fovs is not None:
        so_far = count(results[0].n_observations, unit, plural(unit))
        counts += f"; {so_far} in {count(results[0].n_fovs, 'field')} so far"
    lines.append(wrap(counts, 2))
    rows, notes = _rule_rows(results, unit, update.min_fovs)
    if rows:
        lines.append(table(rows, ["rule", "says", "now", "stop at"], indent=4))
    lines += [wrap(f"{note}.", 4) for note in notes]
    lines += _whole_repeat(update)
    lines += _targets(update)
    lines += _cautions(update) + _limit_words(update)
    lines += _watched(update)
    lines += _pending(update)
    return "\n".join(lines)


def _full(update: LiveUpdate) -> str:
    lines = [headline(update), wrap(f"{_where(update)}: {_read(update)}", 2, hang=4)]
    unit = update.observation_unit
    for result in update.results:
        own = f"{mark(result.rule_decision)} {_label(result, unit, 'full')}:"
        lines.append(wrap(own, 2, hang=5))
        lines.append(wrap(result.explain(update.order_check), 5))
        if said := _minimum(result, update.min_fovs):
            lines.append(wrap(f"{said}.", 5))
    if update.results:
        lines.append("  Targets and the overall decision:")
        words = verdict_words(update._repeats)
        for entry in _target_decisions(update.results, update.order_check, words):
            lines.append(wrap(f"{mark(entry.decision)} {entry.text}", 4, hang=7))
        lines += _whole_repeat(update)
        lines += caveat_lines(_beside_a_stop(update), indent=2) + _limit_words(update)
    if update.watched:
        lines.append("  Only shown, these never decide:")
        for result in update.watched:
            own = f"{mark(result.rule_decision)} {_label(result, unit, 'full')}:"
            lines.append(wrap(own, 4, hang=7))
            lines.append(wrap(result.explain(update.order_check), 7))
            if said := _minimum(result, update.min_fovs):
                lines.append(wrap(f"{said}.", 7))
    lines += _pending(update)
    return "\n".join(lines)


def live_summary(update: LiveUpdate, detail: str = "short") -> str:
    """The update's text: ``"short"`` (the default) or ``"full"`` (see the module)."""
    check_detail(detail)
    return _short(update) if detail == "short" else _full(update)
