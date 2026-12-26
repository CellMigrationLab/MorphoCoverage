"""The last section of the HTML page, "Plan the next experiment" (private; ``html_report``;
owner, 2026-10-02): the reader picks what the next experiment should get right, or what the
microscope should watch for, and gets the code, filled in with this dataset's values.

- **Want to optimise your imaging?** The mean of a feature in every well, a group of cells
  (from "Are there populations or groups of cells?") or the declared rare phenotype seen in
  enough fields of every well, the declared fingerprint: ``optimise`` on these data. A
  difference from the control is planned in repeats, not fields: the repeats a paired t-test
  on the repeat means needs (``repeat_plan``), with no code.
- **Want to focus on a specific phenotype on the microscope?** Stop each well once the mean
  of a feature is known, or once a group or the rare phenotype has been seen in enough
  fields: ``live_session`` with the rule that decides it, the acquisition labelling each
  field's cells as it writes them.

Each picker is a ``<select>`` showing one panel at a time (``_html_script``). The code reads
``result`` (the ``Report``), ``objects`` and ``fovs``, as in
``docs/advanced/report/running_a_report.md``.
"""

from __future__ import annotations

import html
from collections.abc import Callable, Sequence
from typing import Any, NamedTuple

import pandas as pd

from .._identity import IdentityKey, identity_key, typed_frame, typed_labels
from .._style import rule_label
from .._wording import count, listing, percent_fine, plural, rate
from ..data_check import validate_input_tables
from ..retrospective.report_status import group_word
from ..sampling_unit.reading_text import CONFIRMED, condition_readings
from ..sampling_unit.repeat_plan import POWER
from ._enough_targets import held_back_note
from ._feature_space import table_columns
from ._html_next import (
    _GUARD,
    RESERVOIR,
    _chosen_population,
    _labelled,
    _mean_tolerances,
    _optimise_code,
    _repeats_line,
    fov_counts,
    pilot_conditions,
)
from ._html_plan_repeats import (
    NOT_ASSESSABLE,
    _plan_rows,
    _plan_table,
    _repeat_conditions,
    few_note,
    not_everywhere,
)
from ._html_render import text_html
from ._html_tabs import NOTHING_LIVE, choose
from ._population_rule_words import relative_rules, rule_words
from ._rule_values import group_labels, labels_code, live_labels_code, live_labels_words
from ._sampling_unit import NO_FIELD, UNIT_KEY, no_field

# Seeing a phenotype: the chance asked (a rule's risk is its complement) and the fields.
DETECTION = 0.95
OCCURRENCES = 3
# The folder the acquisition writes each field to, and the watcher reads.
LIVE_FOLDER = "live"


# The headings the stopping rules sit under in the text report's "Did I sample enough?".
_RULES_HEADS = (
    "The stopping rules, as optimise and live run them (on the readout):",
    "The precision of each group's own mean:",
)


def _rules_note(result: Any) -> str:
    """How the stopping rules did on these fields, on the readout: the table the text report
    gives in "Did I sample enough?", its assumptions left there."""
    text = result.document.short.get("enough", "")
    head = next((h for h in _RULES_HEADS if h in text), None)
    if head is None:
        return ""
    rest = text[text.index(head) + len(head) :].lstrip("\n")
    kept = []
    for line in rest.splitlines():
        if line.strip().startswith("Assumptions"):
            break
        kept.append(line)
    body = "\n".join(kept).strip("\n")
    if not body:
        return ""
    return (
        f"<p>How the stopping rules did on these fields, on the mean of "
        f"{html.escape(result.setup.readout)}:</p>" + text_html(body)
    )


def _fingerprint_note(result: Any) -> str:
    """What optimise's held-back fields can confirm of the fingerprint, per criterion."""
    precision = result.results.get("fingerprint_precision")
    if precision is None or not len(precision):
        return ""
    judged = precision[precision["met"].notna()]
    word = group_word(result.results.get("sufficiency"))
    notes = [
        held_back_note(rows, word, plural("field"))
        for _, rows in judged.groupby("criterion", sort=False)
    ]
    return "".join(f"<p>{html.escape(n)}</p>" for n in notes if n)


def _features(result: Any) -> list[str]:
    """The declared features, the readout first, then those reproducible across repeats in
    their rank, then the rest as declared."""
    columns = list(result.setup.columns)
    readout = result.setup.readout
    confirmed = _significant(result)
    ranked = [f for f in result.discovery.ranking["feature"] if f in confirmed] if confirmed else []
    order = [readout, *ranked, *columns]
    return [f for f in dict.fromkeys(order) if f in columns]


def _confirmed(result: Any) -> pd.DataFrame | None:
    """The tests of the discovery reproducible across repeats; None without any test."""
    discovery = result.discovery
    if discovery is None or discovery.tests is None or not len(discovery.tests):
        return None
    tests = discovery.tests
    return tests[tests["confirmed"].fillna(False).astype(bool)]


def _significant(result: Any) -> set[str]:
    confirmed = _confirmed(result)
    return set() if confirmed is None else set(confirmed["feature"])


class _Rarest(NamedTuple):
    """Where a phenotype is planned: the share of fields holding it in the condition where it
    is rarest among those that show it, and the conditions no field of which shows it."""

    incidence: float
    condition: str
    absent: tuple[str, ...]

    def words(self) -> tuple[str, str]:
        """What follows "rarest" and the condition's name when other conditions never show it:
        nothing is planned for those (#343); both empty when every condition shows it."""
        if not self.absent:
            return "", ""
        unseen = listing(list(self.absent), 4)
        return " among those that show it", f" (not seen in {unseen}, so not planned for there)"


def _incidence(
    result: Any, objects: pd.DataFrame, fovs: pd.DataFrame, labelled: pd.Series
) -> _Rarest | None:
    """The share of fields holding at least one labelled observation in the condition where
    it is rarest among those that show it (the hardest well to find it in), that condition and
    the conditions that never show it; ``None`` when no field holds it. Every acquired field
    counts, a field without observations as one without it; a missing label is unknown (owner,
    2026-10-05), so a field whose observations all lack one was not looked at and is left out,
    as ``fov_clustering`` does."""
    # Validated by one column; an embedding-only report has no explainable one.
    columns = list(result.setup.columns) or table_columns(result.setup)
    data = validate_input_tables(
        objects, fovs=fovs, feature_cols=columns[:1], **result.setup.common
    )
    key = [c for c in data.fov_key if c in data.objects]
    if "condition" not in key:
        return None
    flags = labelled.reindex(data.objects.index)
    known = flags.notna().to_numpy()
    positive = known & (flags.where(flags.notna(), False).astype(bool)).to_numpy()
    observed = typed_frame(data.objects, key)  # field 1 is not field "1" (#420)
    held = pd.MultiIndex.from_frame(observed.loc[positive])
    unknown = pd.MultiIndex.from_frame(observed).difference(
        pd.MultiIndex.from_frame(observed.loc[known])
    )
    index = pd.MultiIndex.from_frame(typed_frame(data.fovs, key))
    fields = pd.DataFrame({"condition": typed_labels(data.fovs["condition"])})
    fields = fields.assign(_held=index.isin(held))[~index.isin(unknown)]
    by = fields.groupby("condition", sort=False)["_held"].mean()
    absent = tuple(str(c) for c in by.index[by == 0])
    by = by[by > 0]
    if by.empty:
        return None
    return _Rarest(float(by.min()), str(by.idxmin()), absent)


def _meta_comment(fovs: pd.DataFrame) -> str:
    """The metadata a field is written with, named from this dataset's own columns."""
    names = [
        c
        for c in ("condition", "biological_repeat", "technical_repeat", "position_id", "image_file")
        if c in fovs
    ]
    return "{" + ", ".join(f'"{c}": ...' for c in names) + "}"


def _panel(sentence: str, code: str = "", extra: str = "") -> str:
    """A choice's panel: what it does, its code, and what goes with it."""
    block = f"<pre><code>{html.escape(code)}</code></pre>" if code else ""
    return f"<p>{html.escape(sentence)}</p>{extra}{block}"


def _tolerances(result: Any) -> str:
    planned = _mean_tolerances(result.setup)[0]
    return listing([rate(t) for t in planned], 4).replace(", and ", " and ")


def _mean_goal(result: Any, feature: str, counts: list[int], extra: str) -> tuple[str, str]:
    readout = result.setup.readout
    # The features reproducible across repeats come first (``_features``): no suffix, which
    # would read as if optimise planned that significance (ChatGPT audit A1, 2026-10-02).
    option = f"The mean of {feature} in every well"
    if not counts:
        sentence = (
            "These wells hold too few fields for optimise to replay: image more fields per "
            f"well first, then plan the fields for {feature}."
        )
        return option, _panel(sentence, extra=extra)
    sentence = (
        f"Optimise replays each well's fields against fields held back from it: how many "
        f"fields hold the mean of {feature} within {_tolerances(result)}, in “How many "
        "fields next time?”, and how reliable each stopping rule was, which says the rule "
        "to run live."
    )
    declared = _mean_tolerances(result.setup)[1]
    return option, _panel(sentence, _optimise_code(feature, counts, readout, declared), extra)


def _plans(result: Any) -> list[tuple[str, Any]]:
    """Each feature's repeat plan, in the order of ``_features``."""
    features = result.results.get("enough_features")
    contrasts = getattr(features, "contrasts", None) or {}
    contrast = result.results.get("contrast")
    if not contrasts and contrast is not None:
        contrasts = {result.setup.readout: contrast}
    return [(f, contrasts[f]) for f in _features(result) if f in contrasts]


def _confirmed_pairs(result: Any) -> set[tuple[IdentityKey, IdentityKey]]:
    """The (feature, condition) pairs reproducible across repeats."""
    confirmed = _confirmed(result)
    if confirmed is None:
        return set()
    pairs = zip(confirmed["feature"], confirmed["condition"], strict=True)
    return {(identity_key(f), identity_key(c)) for f, c in pairs}


def _difference_goal(result: Any) -> tuple[str, str] | None:
    """The repeats each condition not yet reproducible across repeats would need, per
    feature; with too few repeats, how many to plan."""
    discovery = result.discovery
    few = (
        _repeats_line(discovery)
        if discovery is not None and discovery.tests is not None and len(discovery.tests)
        else ""
    )
    option = "A difference from the control"
    pilots = pilot_conditions(discovery)
    plans = _plans(result)
    # Every condition a pilot: only how many repeats to plan. Some: the others' plan, then
    # the pilots named (stress test, 2026-10-02).
    if few and (not plans or len(pilots) == len(_repeat_conditions(discovery))):
        return option, _panel(few)
    if not plans:
        return None
    rows, shown = _plan_rows(plans, pilots, _done(result))
    already = list(dict.fromkeys(shown))
    known = f" Reproducible across repeats already: {listing(already, 6)}." if already else ""
    pilot = f"<p>{html.escape(few)}</p>" if few else ""
    if not rows:
        of = " with 3 or more repeats" if few else ""
        named = f" for {listing(already, 6)}" if already else ""  # never for every feature
        done_words = f"Every condition{of} is reproducible across repeats{named}."
        return option, _panel(done_words + not_everywhere(result, already), extra=pilot)
    sentence = (
        "Optimise plans each well's own measurements, not a comparison: a difference from "
        "the control is planned in biological repeats. For each condition not yet "
        "reproducible across repeats, the repeats a paired t-test on the repeat means needs "
        f"for {rate(POWER)} power, if the change and the variation seen here recur, each "
        f"repeat with its own control.{known}"
    )
    if any(row[3].startswith(NOT_ASSESSABLE) for row in rows):  # said, never dropped (#90)
        sentence += " Not assessable: these data give no plan, for the reason in its row."
    return option, _panel(sentence, extra=_plan_table(rows) + few_note(plans, rows) + pilot)


def _done(result: Any) -> set[tuple[IdentityKey, IdentityKey]]:
    """The (feature, condition) pairs reproducible across repeats; without a feature
    discovery (one feature), the readout's own verdicts."""
    done = _confirmed_pairs(result)
    contrast = result.results.get("contrast")
    if not done and contrast is not None:
        readings = condition_readings(contrast)
        if len(readings):
            confirmed = readings.loc[readings["verdict"] == CONFIRMED, "condition"]
            done = {(identity_key(result.setup.readout), identity_key(c)) for c in confirmed}
    return done


def _group(result: Any) -> Any | None:
    """The group of "Are there populations or groups of cells?" to plan for, with a rule
    and not the declared rare label's; ``None`` otherwise."""
    populations = (getattr(result, "results", {}) or {}).get("populations")
    row = _chosen_population(populations) if populations is not None else None
    if row is None or not row["rule"]:
        return None
    if _labelled(populations, str(row.name), result.setup.rare_label):
        return None
    return row


def _target_code(name: str, incidence: float, prevalence: float | None, phenotype: str) -> str:
    share = f"object_prevalence={round(prevalence, 4)}, " if prevalence is not None else ""
    return (
        f"target = RareTarget(fov_incidence={round(incidence, 4)}, {share}"
        f"detection_probability={DETECTION},\n"
        f"                    min_fov_occurrences={OCCURRENCES}, phenotype={phenotype!r})\n"
    )


def _cleared(setup: Any, keep_rare: bool = False) -> str:
    """The setup's other declared targets, cleared so a stop waits for the one chosen."""
    parts = []
    if setup.fingerprint:
        parts.append("fingerprint=()")
    if not keep_rare and setup.rare is not None:
        parts += ["rare=None", "rare_label=None"]
    return "".join(f", {p}" for p in parts)


def _group_goals(
    result: Any, objects: pd.DataFrame | None, fovs: pd.DataFrame, counts: list[int]
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """The group's optimise and live choices: label it with its rule, then plan its fields
    or stop each well once it has been seen."""
    row = _group(result)
    if row is None or objects is None:
        return [], []
    name, terms = str(row.name), list(row["rule_terms"])
    labelled = group_labels(result, objects, fovs, terms)
    found = _incidence(result, objects, fovs, labelled)
    if found is None:
        return [], []
    incidence = found.incidence
    prevalence = float(labelled.mean())
    phenotype = f"{name}: {row['rule']}"
    among, unseen = found.words()
    rarest = (
        f"It is planned on the condition where it is rarest{among}, {found.condition}{unseen}: "
        f"{percent_fine(incidence)} of its fields hold it."
    )
    seen = f"{name} seen in at least {count(OCCURRENCES, 'field')} of every well"
    labels = labels_code(result, name, terms, labelled)
    plan_code = (
        _GUARD + "from dataclasses import replace\n"
        "from morphocoverage import RareTarget\n"
        "from morphocoverage.workflows import optimise\n\n"
        + labels
        + _target_code(name, incidence, prevalence, phenotype)
        + f"setup = replace(result.setup, rare=target, rare_label={name!r})\n"
        f"plan = optimise(objects, fovs, setup, fov_counts={counts}, "
        f"reservoir_fraction={RESERVOIR})\n"
        "print(plan.summary())"
    )
    relative = relative_rules(result.results["populations"], result.setup)
    rule = rule_words(row, result.setup.unit_words, relative)
    plan_sentence = (
        f"Once {name} is validated on the images, label its {result.setup.unit_words} with "
        f"its rule, {rule}, and declare it: optimise says "
        f"how many fields find it in at least {count(OCCURRENCES, 'field')} of every well, in "
        f"“How many fields next time?”. {rarest}"
    )
    optimise = [(seen, _panel(plan_sentence, plan_code if counts else ""))]
    live = [_live_rare(result, fovs, name, found, None, phenotype, terms)]
    return optimise, live


def _live_rare(
    result: Any,
    fovs: pd.DataFrame,
    name: str,
    rarest: _Rarest,
    prevalence: float | None,
    phenotype: str,
    terms: Sequence[Sequence[Any]] | None,
) -> tuple[str, str]:
    """Stop each well once ``name`` has been seen in ``OCCURRENCES`` fields, or once enough
    fields without it show it rarer than in ``rarest``'s condition."""
    setup, incidence = result.setup, rarest.incidence
    risk = round(1 - DETECTION, 4)
    label = (
        live_labels_code(result, name, terms)
        if terms
        else f"#   field_objects[{name!r}]: each {setup.unit_word}'s label, True or False\n"
    )
    code = (
        "from dataclasses import replace\n"
        "from morphocoverage import ObjectiveConfig, RareTarget\n"
        "from morphocoverage.strategies import RareIncidenceStrategy\n"
        "from morphocoverage.workflows import LiveFolder, live_session\n\n"
        + _target_code(name, incidence, prevalence, phenotype)
        + f"setup = replace(result.setup, rare=target, rare_label={name!r}"
        + _cleared(setup, keep_rare=True)
        + ")\n"
        f"rule = RareIncidenceStrategy({name!r}, prior_a=1.0, prior_b=1.0, max_risk={risk})\n"
        "session = live_session(setup, rules=(rule,),\n"
        '                       objective=ObjectiveConfig("rare_discovery", rare=target))\n\n'
        "# On the acquisition computer, once per completed field "
        f"(field_objects: its {setup.unit_words}):\n"
        "#   from morphocoverage.workflows import write_fov\n"
        + label
        + f"#   write_fov({LIVE_FOLDER!r}, field_objects, {_meta_comment(fovs)})\n"
        f'LiveFolder({LIVE_FOLDER!r}, session).watch(interval=1.0, until_stop="latest_group")'
    )
    labelling = (
        f"The acquisition labels each field's {setup.unit_words} with {name}'s rule as it "
        f"writes them.{live_labels_words(result)}"
        if terms
        else f"The acquisition writes each {setup.unit_word}'s {name} label with its field."
    )
    among, unseen = rarest.words()
    sentence = (
        f"Each well stops once {name} has been seen in {count(OCCURRENCES, 'field')}, or once "
        f"enough fields without it show it in fewer than {percent_fine(incidence)} of fields, "
        f"as in {rarest.condition}, where it is rarest{among} here{unseen}; "
        f"the posterior risk of stopping too early is {rate(risk)}. {labelling}"
    )
    return f"…{name} has been seen in {count(OCCURRENCES, 'field')}", _panel(sentence, code)


def _declared_goals(
    result: Any,
    objects: pd.DataFrame | None,
    fovs: pd.DataFrame,
    counts: list[int],
    notes: dict[str, str],
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """The declared rare phenotype and fingerprint: optimise judges them as declared; live
    stops on the rare phenotype once it has been seen."""
    setup = result.setup
    optimise, live = [], []
    code = (
        (
            _GUARD + "from morphocoverage.workflows import optimise\n\n"
            f"plan = optimise(objects, fovs, result.setup, fov_counts={counts}, "
            f"reservoir_fraction={RESERVOIR})\n"
            "print(plan.summary())"
        )
        if counts
        else ""
    )
    label = setup.rare_label
    if setup.rare is not None and label is not None:
        fields = setup.rare.min_fov_occurrences
        sentence = (
            f"{label} is declared: optimise says how many fields find it in at least "
            f"{count(fields, 'field')} of every well, in “How many fields next time?”."
        )
        optimise.append(
            (
                f"{label} seen in at least {count(fields, 'field')} of every well",
                _panel(sentence, code, notes.get("rare", "")),
            )
        )
        if objects is not None and label in objects:
            found = _incidence(result, objects, fovs, objects[label])
            if found is not None:
                declared = setup.rare.fov_incidence
                if declared is not None:
                    found = found._replace(incidence=float(declared))
                live.append(
                    _live_rare(
                        result,
                        fovs,
                        label,
                        found,
                        setup.rare.object_prevalence,
                        setup.rare.phenotype or label,
                        None,
                    )
                )
    precision = result.results.get("fingerprint_precision")
    unread = precision is not None and "not_assessable" in precision
    # Not assessable in any table: nothing optimise could judge (question 2 says why).
    if setup.fingerprint and not (unread and precision["not_assessable"].notna().all()):
        sentence = (
            "The fingerprint is declared: optimise judges each of its criteria on fields "
            "held back from each well, in “How many fields next time?”."
        )
        markup = _panel(sentence, code, notes.get("fingerprint", ""))
        optimise.append(("The fingerprint in every well", markup))
    return optimise, live


def _live_mean(result: Any, feature: str, fovs: pd.DataFrame) -> tuple[str, str]:
    setup = result.setup
    readout = "" if feature == setup.readout else f", readout={feature!r}"
    tolerances, declared = _mean_tolerances(setup)
    cleared = _cleared(setup) + declared
    head = "from dataclasses import replace\n" if readout or cleared else ""
    made = (
        f"setup = replace(result.setup{readout}{cleared})\n"
        if readout or cleared
        else "setup = result.setup\n"
    )
    code = (
        head
        + "from morphocoverage.workflows import LiveFolder, live_session\n\n"
        + made
        + "\n# On the acquisition computer, once per completed field "
        f"(field_objects: its {result.setup.unit_words}):\n"
        "#   from morphocoverage.workflows import write_fov\n"
        f"#   write_fov({LIVE_FOLDER!r}, field_objects, {_meta_comment(fovs)})\n"
        f"LiveFolder({LIVE_FOLDER!r}, live_session(setup)).watch(interval=1.0, "
        'until_stop="latest_group")'
    )
    option = f"…the mean of {feature} is known"
    stops = (
        f"its stopping rules estimate the standard error of the mean of {feature} at no more "
        f"than {rate(tolerances[0])} of it (a 95% interval reaches about twice as far either side)"
    )
    if setup.rules is not None:  # the user's own rules, which may read no precision (#550)
        named = listing([rule_label(r, setup.unit_word) for r in setup.rules], 4)
        option = f"…the declared stopping rules are met (readout {feature})"
        stops = f"the stopping rules declared are met: {named}"
    sentence = (
        f"Each well stops once {stops}. Optimise, above, says how reliable each rule was on "
        "these data."
    )
    return option, _panel(sentence, code)


def _repeats_only(result: Any) -> str:
    """The body when no field was recorded: nothing planned in fields, only the repeats."""
    said = (
        f"<p>How many fields to image, and when the microscope should stop: {NO_FIELD}.</p>"
        "<h3>What should the next experiment get right?</h3>"
    )
    difference = _difference_goal(result)
    if difference is None:
        return said + "<p>No number of repeats can be planned from these data.</p>"
    option, panel = difference
    return f"{said}<p><b>{html.escape(option)}</b></p>{panel}"


def plan_card(
    result: Any,
    objects: pd.DataFrame | None,
    fovs: pd.DataFrame,
    annotate: Callable[[str], str],
    notes: dict[str, str] | None = None,
) -> str:
    """The section's body (see the module); ``notes`` are the report's own words to show
    with a choice, by default ``"rules"`` (how the stopping rules did, with the readout's
    mean) and ``"fingerprint"`` (what optimise's held-back fields can confirm of it)."""
    if no_field((result.settings or {}).get(UNIT_KEY)):
        return annotate(_repeats_only(result))
    notes = (
        {"rules": _rules_note(result), "fingerprint": _fingerprint_note(result)}
        if notes is None
        else notes
    )
    counts = fov_counts(fovs, result.setup.group_cols)
    readout = result.setup.readout
    means = {
        f: _mean_goal(result, f, counts, notes.get("rules", "") if f == readout else "")
        for f in _features(result)
    }
    first = [f for f in means if f == readout or f in _significant(result)]
    group_plan, group_live = _group_goals(result, objects, fovs, counts)
    declared_plan, declared_live = _declared_goals(result, objects, fovs, counts, notes)
    difference = _difference_goal(result)
    # The readout and the features reproducible across repeats, the groups and declared
    # targets, the difference from the control, then the other features.
    optimise = [
        *(means[f] for f in first),
        *group_plan,
        *declared_plan,
        *([difference] if difference is not None else []),
        *(means[f] for f in means if f not in first),
    ]
    live = [*group_live, *declared_live, *(_live_mean(result, f, fovs) for f in _features(result))]
    body = (
        "<p>Pick what the next experiment should get right, or what the microscope should "
        "watch for: the code below continues the session that made this report "
        "(objects, fovs and result).</p>"
        "<h3>Want to optimise your imaging?</h3>"
        + choose("plan-optimise", "What should the next experiment get right?", optimise)
        + "<h3>Want to focus on a specific phenotype on the microscope?</h3>"
        + choose("plan-live", "Stop each well once…", live, NOTHING_LIVE)
        + '<p class="note">Live decides when to stop imaging a well, not where to image.</p>'
    )
    return annotate(body)
