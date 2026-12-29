"""The declaration of a ``Setup`` in sentences (private): what the acquisition must preserve.

``Setup.declaration()`` returns ``declaration(setup)``: one sentence per
target, then the representation, the novelty rule, the positive control, the
stopping rules (the limit of a standard error named as one), the order
check beside every stop (or the random-sample assumption it rests on without
one), the values the rules read, and the live decision. Every preset
a workflow applies without being asked (``minimum_detection``, the default
stopping rules, the pairing of the positive control) is named here, so the
report never rests on a setting it does not print.

Shared-private: ``declaration`` is used by ``workflows.setup``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from .._caveats import assumption, caveat_lines
from .._control import control_name
from .._style import rule_label, wrap
from .._unpaired_declared import PAIRED, design_line
from .._wording import count, listing, percent, plural, rate
from ..described import targets_line
from ..evidence import Component
from ..order_check import RANDOM_SAMPLE_ASSUMPTION
from ..results import COMPONENT_WORDS, NO_TARGET_WORDS, _standard_error_words
from ..retrospective.replay import strategy_label
from ..sampling_unit._text_bank import section
from ..schema import resolve_observation_unit
from ..strategies import ScalarPrecisionStrategy
from ._contrasts import controls_sentence, normalised_readers
from ._declaration_rare import NO_RULES, novelty_line, novelty_short, rare_line, rare_short
from ._fingerprint_space import fingerprint_line
from ._one_per_field import field_unit

if TYPE_CHECKING:
    from .setup import Setup

TEXT = section("declared")


def declaration(
    setup: Setup, per_field: bool = True, unassessed: Sequence[str] = (), in_fields: bool = True
) -> tuple[str, ...]:
    """What ``setup`` asks the acquisition to preserve, in sentences (see the module);
    ``per_field=False`` (one observation per field) leaves out what then does not run;
    ``unassessed``: the fingerprint criteria the report could not judge, by label;
    ``in_fields=False``: none was recorded."""
    tolerances = " and ".join(rate(t) for t in setup.tolerances)
    units = setup.unit_words
    within = TEXT.mean["within"].format(tolerances=tolerances) if in_fields else ""
    lines = [
        TEXT.mean["text"].format(readout=setup.readout, many=units, within=within)
        if setup.mean_target
        else _no_mean(setup),
        _fingerprint(setup, unassessed),
    ]
    if setup.rare is not None:
        lines.append(rare_line(setup, in_fields))
    else:
        lines.append(TEXT.rare["not declared"])
    lines.append(_representation_line(setup, per_field))
    controls = controls_sentence(setup)
    if controls:  # several controls (owner, 2026-10-05)
        lines.append(f"{controls}.")
    lines += _described(setup)
    if setup.design != PAIRED:  # the default is not said (Spec ADR 0017, UD2)
        lines.append(design_line(setup.compares))
    if novelty_runs(setup):  # the positive control is judged by it
        lines.append(novelty_line(setup, in_fields))
        lines += [_positive(setup)] if setup.positive is not None else []
    if setup.stopping_rules() and in_fields:  # none without a readout (NO_READOUT says why)
        lines.append(_rules(setup))
    lines.append(_order(setup) if in_fields else NO_RULES)
    values = _values(setup, controls)
    lines += [values] if values else []
    lines += [_live_decision(setup)] if in_fields else []
    return tuple(lines)


def _described(setup: Setup) -> list[str]:
    """Where the controls come from on a described export (the override beside the
    description's reference) and the confirmed targets (MC-2); empty otherwise."""
    lines = setup.described.sentences() if setup.described is not None else []
    targets = targets_line(setup.targets)
    return [*lines, *([targets] if targets else [])]


def _fingerprint(setup: Setup, unassessed: Sequence[str]) -> str:
    """The fingerprint line of the declaration, or why it is not declared."""
    if setup.fingerprint:
        return fingerprint_line(setup, unassessed, short=False)
    if setup.readout is None:
        return TEXT.fingerprint["no readout"]
    return TEXT.fingerprint["not declared"]


def _values(setup: Setup, controls: str) -> str | None:
    """The values the analyses read when ``normalize`` is set (``None`` without it)."""
    if setup.normalize is not None and setup.readout is None:
        return TEXT.values["tables"]
    if setup.normalize is not None and controls:
        return TEXT.values["own controls"].format(
            many=setup.unit_words, readers=normalised_readers(several=True)
        )
    if setup.normalize is not None:
        return TEXT.values["text"].format(
            control=control_name(setup.reference_control),
            many=setup.unit_words,
            readers=normalised_readers(),
        )
    return None


def _live_decision(setup: Setup) -> str:
    """The live decision: what a stop needs, or that no target is declared."""
    objective = setup.objective()
    targets = " and ".join(
        COMPONENT_WORDS[c].lower() for c in Component if c in objective.required_components
    )
    return (
        f"Live decision: {NO_TARGET_WORDS}."
        if not targets
        else TEXT.decision["text"].format(needed=_needed(setup), targets=targets)
    )


def _needed(setup: Setup) -> str:
    """What a stop needs: every declared target, or the declared objective's targets."""
    chosen = setup.sampling_objective
    if chosen is None:
        return "every declared target"
    return TEXT.decision["objective"].format(objective=chosen.value)


def _no_mean(setup: Setup) -> str:
    """The population-summary line without a mean target: ``NO_READOUT``, or ``NO_MEAN``."""
    return NO_READOUT if setup.readout is None else NO_MEAN.format(readout=setup.readout)


# A readout with tolerances=(), the guided "whole distribution" (owner, 2026-10-06).
NO_MEAN = TEXT.mean["not declared"]
# An embedding-only Setup's population summary, the one place it is said (owner, 2026-10-06).
NO_READOUT = TEXT.mean["no readout"]


def novelty_runs(setup: Setup) -> bool:
    """Whether new phenotypes are judged: a definition of new (with one observation per field,
    its field version, ``support_novelty.per_field``, plan v2)."""
    return setup.novelty is not None


def _unusual_missing(setup: Setup) -> str:
    """Why unusual observations are not assessed (empty when they are): they need the
    control."""
    return "not assessed without a control" if setup.reference_control is None else ""


def _unusual_words(setup: Setup, per_field: bool, label: bool = True) -> str:
    """``unusual cells (against the control cells, each relative to its own control in its
    repeat; exploratory)``: biological unusualness (plan v2); with one observation per field,
    unusual images. ``label=False`` leaves "exploratory" to the caller's sentence."""
    units = setup.unit_words if per_field else plural(field_unit(setup) or setup.unit_word)
    against = (
        TEXT.representation["own controls"]
        if setup.contrast_table is not None
        else TEXT.representation["one control"]
    )
    return f"unusual {units} (against {against}{'; exploratory' if label else ''})"


def _representation_line(setup: Setup, per_field: bool = True) -> str:
    """``Representation: readout area; ...``, or what an embedding-only Setup reads."""
    if setup.readout is None:
        tables = setup.feature_tables or {}
        space = (
            "their weighted combined space"
            if len(tables) > 1
            else f"the {count(sum(len(c) for c in tables.values()), 'column')} of "
            f"{next(iter(tables), 'the table')}"
        )
        missing = _unusual_missing(setup)
        relative = (  # as the values read: centred tables, or each own control's mean (B7)
            TEXT.representation["tables centred"]
            if setup.normalize is not None
            else TEXT.representation["tables relative"]
        )
        unusual = (
            f"{setup.unit_words} {missing}"
            if missing
            else f"{setup.unit_words} on {space} ({relative})"
        )
        then = "; no" if missing else ", no"
        return TEXT.representation["tables only"].format(unusual=unusual, then=then)
    return f"Representation: readout {setup.readout}; {_representation(setup, per_field)}."


def _representation(setup: Setup, per_field: bool = True) -> str:
    """What the declared features are used for; unusual observations need the control."""
    units = setup.unit_words
    if not setup.features:
        # Unusual observations and novelty read the declared features only (see report);
        # beside other tables, unusual observations read the readout alone (audit 8, seed 2).
        if setup.feature_tables and not _unusual_missing(setup):
            return TEXT.representation["readout alone"].format(many=units)
        return TEXT.representation["no features"].format(many=units)
    # The other feature tables never enter unusual observations or novelty (owner,
    # 2026-10-06): the declared features alone.
    columns = count(len(setup.features), "declared feature column")
    unusual = _unusual_words(setup, per_field)
    if setup.novelty is None:
        new = TEXT.representation["no novelty"]
        # A contrast table alone gives own controls: unusual observations read them.
        if setup.reference_control is None:
            return TEXT.representation["no novelty, no control"].format(
                columns=columns, new=new, many=units
            )
        return f"{columns} for {unusual}; {new}"
    # One observation per field: a state seen once, exploratory (module P10, plan v2); said
    # once with the unusual images, both exploratory.
    new = f"new phenotypes (new: {_new_words(setup)})"
    if setup.reference_control is None:
        seen = new if per_field else new.replace(" (", ", exploratory (", 1)
        return TEXT.representation["no control"].format(columns=columns, seen=seen, many=units)
    if not per_field:
        return TEXT.representation["one per field"].format(
            columns=columns, unusual=_unusual_words(setup, per_field, False), new=new
        )
    return f"{columns} for {unusual} and {new}"


def _new_words(setup: Setup) -> str:
    """What counts as new, plainly: ``at least 3 similar cells that no other field shows``, or
    on fields of one observation ``a cell that no other field shows``."""
    least = getattr(setup.novelty, "min_novel_observations", None)
    similar = f"at least {least} similar {setup.unit_words}" if least else "similar observations"
    one = f"{'an' if setup.unit_word[:1] in 'aeiou' else 'a'} {setup.unit_word}"
    similar = one if least == 1 else similar
    others = getattr(setup.novelty, "min_other_fovs", 1)
    if others == 1:
        return f"{similar} that no other field shows"
    return f"{similar} that fewer than {count(others, 'other field')} show"


def _positive(setup: Setup) -> str:
    """The positive control: what is checked, how fields are paired, the preset it must meet."""
    positive = setup.positive
    assert positive is not None
    if positive.pair_cols is None:
        paired = TEXT.positive["default"]
    elif positive.pair_cols:
        paired = TEXT.positive["columns"].format(columns=listing(positive.pair_cols))
    else:
        paired = TEXT.positive["pooled"]
    # Several own controls are one reference, pooled: named, never as a dict (F10).
    reference = setup.reference_control or {}
    pooled = [str(v) for spec in reference.values() if isinstance(spec, tuple) for v in spec]
    against = f"the control {control_name(reference)}"
    if len(pooled) > 1:
        against = f"the controls {listing(pooled)} pooled"
    return TEXT.positive["text"].format(
        positive=control_name(positive.selector),
        against=against,
        fields=count(positive.fovs_seen, "reference field"),
        paired=paired,
        minimum=percent(setup.minimum_detection),
    )


def _rules(setup: Setup) -> str:
    """The stopping rules the workflows assess, calibrate and run live; the default says so."""
    unit = resolve_observation_unit(setup.observation_unit)[0]
    named = listing(
        [f"{rule_label(rule, unit)} [{strategy_label(rule)}]" for rule in setup.stopping_rules()],
        limit=10,
    )
    if setup.rules is None:
        # Per field only for units other than objects (Setup.stopping_rules).
        sides = " and ".join(
            f"per {unit if rule.resampling_unit == 'object' else 'field'}"
            for rule in setup.stopping_rules()
        )
        named += TEXT.rules["default"].format(sides=sides, tolerance=rate(setup.tolerances[0]))
    else:
        named += " (rules)"
    line = TEXT.rules["text"].format(named=named)
    targets = sorted(
        {r.target_cv for r in setup.stopping_rules() if isinstance(r, ScalarPrecisionStrategy)}
    )
    if targets:
        # The JCB criterion is the paper's: a CV of the mean, not a tolerance on it.
        cvs = " and ".join(rate(t) for t in targets)
        judged = (
            TEXT.rules["judged"].format(tolerances=" and ".join(rate(t) for t in setup.tolerances))
            if setup.tolerances
            else TEXT.rules["no tolerance"]
        )
        line += " " + TEXT.rules["mean"].format(
            limit=_limited(setup), target=cvs, bound=rate(targets[0]), judged=judged
        )
    return line


def _limited(setup: Setup) -> str:
    """What the setup's mean-precision rules limit: the standard error, or its upper limit."""
    kinds = {
        rule.sd_estimate == "upper_95"
        for rule in setup.stopping_rules()
        if isinstance(rule, ScalarPrecisionStrategy)
    }
    return " or the ".join(_standard_error_words(upper) for upper in sorted(kinds))


def _order(setup: Setup) -> str:
    """The acquisition-order check printed beside every stop, or the assumption without it."""
    order, stage = setup.acquisition_order_col, setup.stage_cols
    if order is None and stage is None:
        return TEXT.order["not recorded"].format(assumption=RANDOM_SAMPLE_ASSUMPTION)
    tests = []
    if order is not None:
        tests.append(TEXT.order["trend"].format(readout=setup.readout, order=order))
    if stage is not None:
        tests.append(TEXT.order["neighbours"].format(columns=listing(stage)))
    return TEXT.order["text"].format(tests=" and ".join(tests))


def _order_short(setup: Setup) -> tuple[str | None, list[str]]:
    """The order check in one line, and its caveat."""
    order, stage = setup.acquisition_order_col, setup.stage_cols
    if order is None and stage is None:
        return None, [
            assumption(
                TEXT.order["not recorded, short"].format(assumption=RANDOM_SAMPLE_ASSUMPTION)
            )
        ]
    tests = []
    if order is not None:
        tests.append(f"a trend with {order!r}")
    if stage is not None:
        tests.append(f"alike neighbours by {listing(stage)} (Moran's I)")
    line = TEXT.order["beside"].format(tests=" and ".join(tests))
    return line, [assumption(TEXT.order["short"])]


def declaration_short(
    setup: Setup, per_field: bool = True, unassessed: Sequence[str] = (), in_fields: bool = True
) -> str:
    """The declaration in a line per target and setting, each caveat once (a missing
    declaration as a ⚠️ line, a standing assumption under "Assumptions:"), with the arguments
    of ``declaration``: the report's "What this acquisition was asked to preserve";
    ``declaration(setup)`` keeps every sentence.
    """
    tolerances = " and ".join(rate(t) for t in setup.tolerances)
    within = TEXT.mean["within, short"].format(tolerances=tolerances) if in_fields else ""
    lines = [
        TEXT.mean["text"].format(readout=setup.readout, many=setup.unit_words, within=within)
        if setup.mean_target
        else _no_mean(setup)
    ]
    cautions = []
    if setup.fingerprint:
        lines.append(fingerprint_line(setup, unassessed, short=True))
    else:
        cautions.append(_no_fingerprint_short(setup))
    rare, rare_cautions = rare_short(setup, in_fields)
    lines += [rare] if rare else []
    cautions += rare_cautions
    lines.append(_representation_line(setup, per_field))
    controls = controls_sentence(setup)
    lines += [f"{controls}."] if controls else []
    lines += _described(setup)
    if novelty_runs(setup):
        lines.append(novelty_short(setup, in_fields))
    if setup.positive is not None and novelty_runs(setup):
        positive, pooled = _positive_short(setup)
        lines.append(positive)
        cautions += pooled
    in_field_lines = (_rules_short(setup, tolerances), _order_short(setup))
    for line, assumed in in_field_lines if in_fields else ((NO_RULES, []),):
        lines += [line] if line else []
        cautions += assumed
    values = _values_short(setup, controls)
    lines += [values] if values else []
    lines += [_live_decision_short(setup)] if in_fields else []
    text = [wrap(line, 2, hang=4) for line in lines]
    return "\n".join([*text, *caveat_lines(cautions, indent=2)])


def _no_fingerprint_short(setup: Setup) -> str:
    """The caveat of a Setup without a phenotypic fingerprint."""
    return assumption(
        TEXT.fingerprint["not declared, short"]
        if setup.readout is not None
        else TEXT.fingerprint["no readout, short"]
    )


def _positive_short(setup: Setup) -> tuple[str, list[str]]:
    """The positive control in one line, and the caveat of fields paired across the table."""
    positive = setup.positive
    assert positive is not None
    pooled = positive.pair_cols is not None and not positive.pair_cols
    line = TEXT.positive["short"].format(
        positive=control_name(positive.selector),
        control=control_name(setup.reference_control),
        minimum=percent(setup.minimum_detection),
    )
    if not pooled:
        return line, []
    return line, [TEXT.positive["pooled, short"]]


def _rules_short(setup: Setup, tolerances: str) -> tuple[str | None, list[str]]:
    """The stopping rules in one line (``None`` without any), and the caveat of the
    mean-precision rules' limit."""
    unit = resolve_observation_unit(setup.observation_unit)[0]
    rules = listing([rule_label(rule, unit) for rule in setup.stopping_rules()], limit=10)
    default = " (the default)" if setup.rules is None else ""
    line = None
    if setup.stopping_rules():  # an embedding-only Setup has none (NO_READOUT says why)
        line = TEXT.rules["short"].format(rules=rules, default=default)
    targets = sorted(
        {r.target_cv for r in setup.stopping_rules() if isinstance(r, ScalarPrecisionStrategy)}
    )
    if not targets:
        return line, []
    cvs = " and ".join(rate(t) for t in targets)
    judged = TEXT.rules["judged, short"].format(tolerances=tolerances) if setup.tolerances else ""
    return line, [
        assumption(
            TEXT.rules["mean, short"].format(
                limit=_limited(setup), target=cvs, bound=rate(targets[0]), judged=judged
            )
        )
    ]


def _values_short(setup: Setup, controls: str) -> str | None:
    """The values the analyses read when ``normalize`` is set, in one line."""
    if setup.normalize is not None and setup.readout is None:
        return TEXT.values["tables"]
    if setup.normalize is not None and controls:
        return TEXT.values["own controls, short"].format(readers=normalised_readers(several=True))
    if setup.normalize is not None:
        return TEXT.values["short"].format(readers=normalised_readers())
    return None


def _live_decision_short(setup: Setup) -> str:
    """The live decision in one line."""
    objective = setup.objective()
    targets = listing(
        [COMPONENT_WORDS[c].lower() for c in Component if c in objective.required_components]
    )
    return (
        f"Live decision: {NO_TARGET_WORDS}."
        if not targets
        else TEXT.decision["short"].format(needed=_needed(setup), targets=targets)
    )
