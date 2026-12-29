"""The Foundation's checks in words (private): field variability and the object-count rules.

``FOVVariability``, ``ObjectRuleCheck`` and ``DescriptorSpreadCheck`` print
through this module, short and full (``summary(detail=...)``):

- **short**: one sentence with the answer over the analysis groups, then one
  aligned table (the groups' numbers for the field variability; one row per
  target or descriptor, with ranges over the groups, for the rules), and each
  caveat once at the end;
- **full**: every number of each group in one table, the columns named once,
  and each caveat once.

``*_parts(result, indent)`` return ``(lines, cautions)`` so that the report
can pool the caveats of the three checks at the end of its Foundation.
Shared-private: used by ``variability``, ``object_rules`` and
``retrospective.report_sampling``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import pandas as pd

from .._caveats import caveat_lines
from .._plain_words import alone
from .._style import among, group_columns, span, table, wrap
from .._wording import column_word, count, listing, number, percent, percent_fine, rate
from ..schema import observation_words
from ._group_text import (
    count_groups,
    group_key,
    namer,
    present,
    row_label,
    selector_values,
    skipped_label,
)
from ._text_bank import section

BANK = section("sampling")
FIELDS, RULE, DESCRIPTORS = BANK.fields, BANK.rule, BANK.descriptors


def _one(value: float) -> str:
    """A ratio with one decimal, as the sentences wrote it (``1.0``, ``2.4``)."""
    return f"{float(value):.1f}"


def _ones(values: Sequence[float]) -> str:
    """The lowest and highest ratio with one decimal: ``1.0 to 3.4``, or ``1.2`` when
    alike."""
    low, high = _one(min(values)), _one(max(values))
    return low if low == high else f"{low} to {high}"


def _held(k: int, n: int) -> str:
    """``12 of 12`` (a table cell), ``yes`` or ``no`` for one group."""
    return ("yes" if k else "no") if n == 1 else f"{k} of {n}"


def _per_field(value: float) -> str:
    """Observations per field as read: ``12``, ``0.4``, and never ``0`` when some exist."""
    written = number(value)
    return f"{value:.1g}" if written == "0" and value > 0 else written


def _named(
    rows: Sequence[Mapping[str, Any]], keys: Sequence[str], name: Callable[[Mapping], str]
) -> list[str]:
    """The labels of the distinct groups of ``rows`` (identity, not label, decides)."""
    distinct = {group_key(row, keys): row for row in rows}
    return [name(row) for row in distinct.values()]


def _by_reason(rows: Sequence[Mapping[str, Any]], keys: Sequence[str], what: str) -> list[str]:
    """``not estimated in MOCK · 1A · B6 and LATS1 · 1A · I23: <reason>``, one per reason."""
    reasons: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        reasons.setdefault(str(row["status"]), []).append(row)
    name = namer(rows, keys)
    return [
        f"{what} in {listing(_named(own, keys, name), limit=3)}: {reason}"
        for reason, own in reasons.items()
    ]


def join(
    lines: Sequence[str], cautions: Sequence[str], indent: int = 0, detail: str = "short"
) -> str:
    """The lines, then each caveat once under ``indent`` (``_caveats.caveat_lines``)."""
    return "\n".join([*lines, *caveat_lines(cautions, indent=indent, detail=detail)])


# --- Field variability --------------------------------------------------------


# ``variability.ONE_PER_FIELD``, not imported: ``variability`` imports this module.
_ONE_PER_FIELD = "one observation per field"


def _variability_rows(result: Any) -> tuple[list[dict], list[dict]]:
    rows = result.groups.to_dict("records")
    return rows, [row for row in rows if row["status"] == "ok"]


def _single_rows(rows: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    """The groups whose every field holds one observation (``variability.ONE_PER_FIELD``)."""
    return [row for row in rows if row["status"] == _ONE_PER_FIELD]


def _cv(row: Mapping[str, Any]) -> float | None:
    """The spread over fields as a share of the mean, ``None`` for a mean of 0."""
    mean = float(row["mean"])
    return float(row["fov_mean_sd"]) / abs(mean) if mean else None


def _single_parts(result: Any, rows: Sequence[Mapping[str, Any]], indent: int) -> list[str]:
    """One observation per field (owner, 2026-10-06): the spread over fields, which is the
    observations' own, with a design effect of 1 by construction; one sentence, one table."""
    unit, words = observation_words(result.settings)
    keys = list(result.group_cols)
    feature = result.settings["feature"]
    cvs = [c for c in (_cv(r) for r in rows) if c is not None]
    answer = alone(FIELDS, "one per field", unit).format(feature=feature, unit=unit, words=words)
    if cvs:
        median, groups = percent(float(pd.Series(cvs).median())), count(len(rows), "group")
        spread = span(cvs, "percent")
        answer += " " + FIELDS["spread"].format(spread=spread, median=median, groups=groups)
    lines = [wrap(answer, indent, hang=indent + 2)]
    cells = [
        [
            row_label(r, keys),
            int(r["fovs"]),
            f"{float(r['mean']):.3g}",
            f"{float(r['fov_mean_sd']):.3g}",
            percent(c) if (c := _cv(r)) is not None else None,
        ]
        for r in rows
    ]
    columns = ["group", "fields", "mean", "SD over fields", "CV"]
    lines.append(table(cells, columns, indent=indent + 2, align="lrrrr"))
    return lines


def one_per_field_rows(result: Any, observations: str) -> list[dict]:
    """The sampling profile's row for groups of one observation per field (none without):
    fields and observations coincide, a design effect of 1 (``report_profile``)."""
    single = _single_rows(result.groups.to_dict("records"))
    if not single:
        return []
    return [
        {
            "item": "fields against random objects",
            "where": count(len(single), "group"),
            "value": 1.0,
            "statement": alone(FIELDS, "one per field, statement", observations).format(
                words=observations
            ),
            "source": "fov_variability",
        }
    ]


def _variability_cautions(result: Any, rows: list[dict], words: str) -> list[str]:
    keys = list(result.group_cols)
    unanswered = [r for r in rows if r["status"] not in ("ok", _ONE_PER_FIELD)]
    cautions = _by_reason(unanswered, keys, "not estimated")
    missing = [r for r in rows if int(r.get("missing_values") or 0)]
    if missing:
        numbers = span([int(r["missing_values"]) for r in missing])
        where = f" per group in {among(len(missing), len(rows))}" if len(rows) > 1 else ""
        cautions.append(FIELDS["no value"].format(words=words, numbers=numbers, where=where))
    flat = [r for r in rows if r["status"] == "ok" and not present(r["unusual_fov_share"])]
    if flat:
        groups = listing([row_label(r, keys) for r in flat], limit=3)
        cautions.append(FIELDS["flat"].format(words=words, groups=groups))
    return cautions


def variability_parts(result: Any, indent: int = 0) -> tuple[list[str], list[str]]:
    """The short form of ``fov_variability``: one answer sentence, one table of the groups."""
    words = observation_words(result.settings)[1]
    keys = list(result.group_cols)
    rows, ok = _variability_rows(result)
    cautions = _variability_cautions(result, rows, words)
    feature = result.settings["feature"]
    if not ok:
        if single := _single_rows(rows):
            return _single_parts(result, single, indent), cautions
        answer = FIELDS["not estimated"].format(feature=feature)
        return [wrap(answer, indent, hang=indent + 2)], cautions
    ratios = [float(r["error_ratio"]) for r in ok]
    answer = FIELDS["answer"].format(
        feature=feature,
        ratios=_ones(ratios),
        words=words,
        median=_one(float(pd.Series(ratios).median())),
        groups=count(len(ok), "group"),
    )
    cells = [
        [
            row_label(r, keys),
            int(r["fovs"]),
            int(r["observations"]),
            percent(r["icc"]),
            _one(r["design_effect"]),
            percent(r["unusual_fov_share"]) if present(r["unusual_fov_share"]) else None,
        ]
        for r in ok
    ]
    columns = ["group", "fields", words, "between fields", "design effect", "fields that differ"]
    groups = f"Groups: {group_columns(keys)}. " if keys else ""
    named = f"{groups}{FIELDS['columns'].format(words=words)}"
    lines = [
        wrap(answer, indent, hang=indent + 2),
        table(cells, columns, indent=indent + 2, align="lrrrrr"),
        wrap(named, indent, hang=indent + 2),
    ]
    return lines, cautions


def variability_full(result: Any, indent: int = 0) -> str:
    """Every number of ``fov_variability``, one row per group."""
    words = observation_words(result.settings)[1]
    keys = list(result.group_cols)
    rows, ok = _variability_rows(result)
    if not ok and _single_rows(rows):  # one observation per field: the short form is all
        lines = _single_parts(result, _single_rows(rows), indent)
        return join(lines, _variability_cautions(result, rows, words), indent, "full")
    feature, groups = result.settings["feature"], group_columns(keys)
    head = FIELDS["head, full"].format(feature=feature, groups=groups)
    lines = [wrap(head, indent, hang=indent + 2)]
    missing = any(int(r.get("missing_values") or 0) for r in rows)
    columns = ["group", "fields", words, "per field"]
    columns += ["no value, left out"] if missing else []
    columns += ["between", "design effect", "error ratio", "differ"]
    cells = []
    for r in rows:
        cell = [row_label(r, keys), int(r["fovs"]), int(r["observations"])]
        cell.append(_per_field(r["observations_per_fov"]))
        cell += [int(r.get("missing_values") or 0)] if missing else []
        if r["status"] == "ok":
            share = r["unusual_fov_share"]
            cell += [percent(r["icc"]), _one(r["design_effect"]), _one(r["error_ratio"])]
            cell.append(percent(share) if present(share) else None)
        else:
            cell += [None, None, None, None]
        cells.append(cell)
    lines.append(table(cells, columns, indent=indent + 2, align="l" + "r" * (len(columns) - 1)))
    lines.append(wrap(FIELDS["columns, full"].format(words=words), indent, hang=indent + 2))
    return join(lines, _variability_cautions(result, rows, words), indent, "full")


# --- The mean-precision object-count rule ----------------------------------------------------


def rule_reference(settings: Mapping[str, Any], words: str) -> str:
    """The reference mean of the mean-precision check, in words."""
    control = settings.get("control")
    if not control:
        return str(settings["reference"])
    repeat = settings.get("repeat_col")
    within = f" of the same {column_word(repeat)}" if repeat else ", every repeat pooled"
    return f"the mean of all {selector_values(control)} {words}{within}"


def _rule_cautions(result: Any, rows: list[dict]) -> list[str]:
    cautions = []
    shift = result.settings.get("reference_shift")
    if shift:
        cautions.append(shift)
    skipped = [r for r in rows if r["status"] != "ok"]
    reasons: dict[str, list[str]] = {}
    for row in skipped:
        where = f"{row_label(row, result.group_cols)} ({rate(row['target'])})"
        reasons.setdefault(str(row["status"]), []).append(where)
    for reason, where in reasons.items():
        cautions.append(RULE["not checked"].format(groups=listing(where, limit=3), reason=reason))
    return cautions


def object_rule_parts(result: Any, indent: int = 0) -> tuple[list[str], list[str]]:
    """The short form of ``object_rule_check``: one row per target, ranges over the groups."""
    words = observation_words(result.settings)[1]
    keys = list(result.group_cols)
    rows = result.table.to_dict("records")
    ok = [r for r in rows if r["status"] == "ok"]
    groups = count_groups(rows, keys)
    lines, cells, missed = [], [], []
    for target in result.settings["targets"]:
        own = [r for r in ok if float(r["target"]) == float(target)]
        if not own:
            continue
        held = [r for r in own if r["meets_target"]]
        misses = [row_label(r, keys) for r in own if not r["meets_target"]]
        missed += [f"{rate(target)} in {listing(misses, limit=3)}"] if misses else []
        ratios = [float(r["error_ratio"]) for r in own if present(r["error_ratio"])]
        predicted = span((float(r["predicted_error"]) for r in own), "percent")
        real = span((float(r["real_error"]) for r in own), "percent")
        times = f" ({_ones(ratios)}x)" if ratios else ""
        fields = span(int(r["fov_rule_acquired"]) for r in own)
        upper = span(int(r["fov_rule_acquired_upper95"]) for r in own)
        cells.append(
            [
                rate(target),
                _held(len(held), len(own)),
                span(int(r["rule_objects"]) for r in own),
                span(float(r["fovs_used"]) for r in own),
                f"{predicted} → {real}{times}",
                f"{fields} ({upper})",
            ]
        )
    if cells:
        head = RULE["head"].format(words=words, reference=rule_reference(result.settings, words))
        lines.append(wrap(head, indent, hang=indent + 2))
        columns = [column.format(words=words) for column in RULE["heads"]]
        lines.append(table(cells, columns, indent=indent + 2, align="llrrll"))
        text = (RULE["ranges"] if groups > 1 else "") + RULE["columns"].format(words=words)
        lines.append(wrap(text, indent, hang=indent + 2))
    if missed:
        text = RULE["missed"].format(where="; ".join(missed))
        lines.append(wrap(text, indent, hang=indent + 2))
    return lines, _rule_cautions(result, rows)


def object_rule_full(result: Any, indent: int = 0) -> str:
    """Every number of ``object_rule_check``, one row per group and target."""
    words = observation_words(result.settings)[1]
    keys = list(result.group_cols)
    rows = result.table.to_dict("records")
    ok = [r for r in rows if r["status"] == "ok"]
    head = RULE["head, full"].format(
        feature=result.settings["feature"],
        reference=rule_reference(result.settings, words),
        groups=group_columns(keys),
    )
    lines = [wrap(head, indent, hang=indent + 2)]
    partial = any(int(r["fovs_with_observations"]) != int(r["fovs"]) for r in ok)
    cells = []
    for r in ok:
        ratio = r["error_ratio"]
        times = f" ({_one(ratio)}x)" if present(ratio) else ""
        verdict = "met" if r["meets_target"] else "missed"
        cell = [row_label(r, keys), f"{rate(r['target'])} {verdict}", int(r["rule_objects"])]
        cell += [_one(r["fovs_used"])]
        # One decimal below 10%, so a missed 5% never reads 5% → 5% (audit, 2026-10-02).
        cell += [f"{percent_fine(r['predicted_error'])} → {percent_fine(r['real_error'])}{times}"]
        cell += [f"{int(r['fov_rule_fovs'])} ({int(r['fov_rule_fovs_upper95'])})"]
        if partial:
            cell += [f"{int(r['fovs_with_observations'])} of {int(r['fovs'])}"]
            cell += [f"{int(r['fov_rule_acquired'])} ({int(r['fov_rule_acquired_upper95'])})"]
        else:
            cell += [int(r["fovs"])]
        cells.append(cell)
    if cells:
        columns = ["group", "target", f"{words} asked", "fields taken", "SD/sqrt(n) → real"]
        columns += ["as fields"]
        columns += [f"fields with {words}", "to acquire"] if partial else ["of"]
        lines.append(table(cells, columns, indent=indent + 2, align="llrrlrrr"[: len(columns)]))
        counted = RULE["some empty" if partial else "none empty"].format(words=words)
        text = RULE["columns, full"]
        text = text.format(Words=words.capitalize(), words=words, counted=counted)
        lines.append(wrap(text, indent, hang=indent + 2))
    return join(lines, _rule_cautions(result, rows), indent, "full")


# --- The JCS descriptor spread -------------------------------------------------


def _match(row: Mapping[str, Any]) -> str:
    """``from 40`` (the smallest sample matching the random-object spread), or not within."""
    match = row["objects_to_match"]
    if present(match):
        return f"from {int(match)}"
    return f"not by {int(row['largest_size_tried'])}"


def _ratio(row: Mapping[str, Any]) -> str:
    ratio = row["ratio"]
    return f"{_one(ratio)}x" if present(ratio) else "no ratio"


def _spread_cautions(result: Any, words: str) -> list[str]:
    cautions = []
    rows = result.at_threshold
    if len(rows) and rows["ratio"].isna().any():
        cautions.append(DESCRIPTORS["no ratio"])
    threshold = result.settings["threshold"]
    skipped_groups = list(result.settings.get("skipped_groups", []))
    for skipped in skipped_groups:
        said = {"group": skipped_label(skipped, skipped_groups), "n": skipped["observations"]}
        text = DESCRIPTORS["too few"].format(words=words, threshold=threshold, **said)
        cautions.append(text)
    return cautions


def _spread_head(result: Any, words: str) -> str:
    said = {key: result.settings[key] for key in ("feature", "n_draws", "threshold")}
    return DESCRIPTORS["head"].format(words=words, **said)


def descriptor_spread_parts(result: Any, indent: int = 0) -> tuple[list[str], list[str]]:
    """The short form of ``descriptor_spread_check``: one row per descriptor over the groups."""
    words = observation_words(result.settings)[1]
    keys = list(result.group_cols)
    rows = result.at_threshold
    lines = [wrap(f"{_spread_head(result, words)}:", indent, hang=indent + 2)]
    cells = []
    for descriptor, own in rows.groupby("descriptor", sort=False) if len(rows) else []:
        ratios = own["ratio"].dropna().astype(float)
        matched = own["objects_to_match"].dropna().astype(int)
        never = own[own["objects_to_match"].isna()].to_dict("records")
        groups = len(own)
        cells.append(
            [
                descriptor,
                f"{_ones(list(ratios))}x" if len(ratios) else "no ratio",
                _held(len(matched), groups),
                span(matched) if len(matched) else None,
                listing([row_label(r, keys) for r in never], limit=2) if never else None,
            ]
        )
    if cells:
        columns = ["descriptor", "spread ratio", "matched in", "from", "never matched in"]
        lines.append(table(cells, columns, indent=indent + 2, align="lrlrl"))
        text = DESCRIPTORS["columns"].format(words=words)
        lines.append(wrap(text, indent, hang=indent + 2))
    return lines, _spread_cautions(result, words)


def descriptor_spread_full(result: Any, indent: int = 0) -> str:
    """Every number of ``descriptor_spread_check``: one row per group, one column per
    descriptor (the spread ratio, and from how many objects whole fields match)."""
    words = observation_words(result.settings)[1]
    keys = list(result.group_cols)
    rows = result.at_threshold
    columns = DESCRIPTORS["columns, full"].format(groups=group_columns(keys), words=words)
    lines = [wrap(f"{_spread_head(result, words)}; {columns}", indent, hang=indent + 2)]
    descriptors = list(dict.fromkeys(rows["descriptor"])) if len(rows) else []
    cells = []
    parts = rows.groupby(keys, sort=False) if keys and len(rows) else [((), rows)]
    for _, own in parts if len(rows) else []:
        records = own.to_dict("records")
        by_name = {r["descriptor"]: r for r in records}
        cell = [row_label(records[0], keys)]
        cell += [
            f"{_ratio(by_name[d])} ({_match(by_name[d])})" if d in by_name else None
            for d in descriptors
        ]
        cells.append(cell)
    if cells:
        lines.append(table(cells, ["group", *descriptors], indent=indent + 2))
    return join(lines, _spread_cautions(result, words), indent, "full")
