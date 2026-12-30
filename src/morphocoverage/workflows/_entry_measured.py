"""What a feature output says was not measured, read by the entry (#603): the values with a
reason in the set's ``applicability`` table, left out of the analysis (``applicability``; owner,
2026-11-03), and the observations the feature brick left out before, per field.

``coverage.json`` gives the number of ``applicability`` rows (``applicability_rows``; the table
is read when there are some, and refused when it holds another number), the features removed for
having no value (``removed_all_missing``), and the observations kept and left out of every field
with the reason (``observations_per_fov``, ``dropped_by``; ``left_out_fovs``: fields whose
observations were all left out, which are not in the FOV table and so never read as empty
fields). A key that is
absent says nothing; one of another shape is ``EXPORT_MALFORMED``. The report says both first
(``Prepared.notes``), and before them the failed images its record lists
(``without_field``, ``failed_note``).
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

import pandas as pd
from morphobricks_preprocessing import position_id

from .._described_shape import EXPORT_MALFORMED, DescriptionRefused
from .._observation_units import unit_words
from .._wording import count, listing
from ..applicability import DETAIL, PROVIDER, STATE, Measured
from ..described import ExperimentBlock
from ..metadata import MORPHOBRICKS_GROUP_COLUMNS
from .answers import limits
from .answers.words import Words

ROWS = "applicability_rows"
REMOVED = "removed_all_missing"
PER_FOV, DROPPED_BY, LEFT_OUT = "observations_per_fov", "dropped_by", "left_out_fovs"
_REASONS = 5
# A cell this much smaller than the typical cell with a nucleus is a speck (its area below this
# share of their median): of 12,294 public Cell Painting cells (JUMP) none is that small, the
# smallest being at 16% (owner asked for the warning, 26 December 2026; the limit is a preset).
SPECK_AREA = 0.1
# Said when at least this share of the cells are specks, most of them without a nucleus.
SPECK_SHARE = 0.01
_NUCLEUS = "__nucleus__"  # in the name of a feature measured in each cell's own nucleus
_FAILED = 10  # images named per condition and repeat
# An object's own number at the end of its reason: `` (31)``.
_OWN_NUMBER = re.compile(r" \([\d.,]+\)$")


def _whole(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _by_reason(value: Any) -> bool:
    """Whether ``value`` is provider -> reason -> how many."""
    return isinstance(value, Mapping) and all(
        isinstance(reasons, Mapping) and all(_whole(n) for n in reasons.values())
        for reasons in value.values()
    )


def _per_field(value: Any) -> bool:
    return isinstance(value, list) and all(
        isinstance(v, Mapping) and _whole(v.get("kept")) and _whole(v.get("dropped")) for v in value
    )


def _columns(value: Any) -> bool:
    return isinstance(value, Mapping) and all(isinstance(v, list) for v in value.values())


_SHAPES = {
    ROWS: _whole,
    REMOVED: _columns,
    PER_FOV: _per_field,
    DROPPED_BY: _by_reason,
    LEFT_OUT: _per_field,
}


def malformed_keys(record: Mapping[str, Any]) -> list[str]:
    """The keys of ``coverage.json`` read here that are given in another shape."""
    return [key for key, shaped in _SHAPES.items() if key in record and not shaped(record[key])]


def removed_features(record: Mapping[str, Any]) -> set[str]:
    """The features the brick left out of its tables for having no value."""
    return {str(c) for columns in record.get(REMOVED, {}).values() for c in columns}


def checked_rows(rows: pd.DataFrame, record: Mapping[str, Any]) -> pd.DataFrame:
    """The applicability table, refused when it has not the number of rows recorded (none
    recorded reads as 0, so marks are never ignored without a word)."""
    recorded = record.get(ROWS, 0)
    if len(rows) != recorded:
        raise DescriptionRefused(
            EXPORT_MALFORMED,
            f"the applicability table has {count(len(rows), 'row')}, and coverage.json records "
            f"{recorded}; re-export the set with MorphoFeature",
        )
    return rows


def _reason(row: Mapping[str, Any], said: Words) -> str:
    """One reason in words: ``12 in cells with a perimeter of zero``; one that has no words in the
    text bank as recorded: ``12 border_truncated (fiberfeatures: cut at the edge)``."""
    if known := limits.TEXT.not_measured.get(row[DETAIL]):
        return f"{row['values']:,} {said(known)}"
    why = ": ".join(str(row[key]) for key in (PROVIDER, DETAIL) if row[key])
    return f"{row['values']:,} {row[STATE]}" + (f" ({why})" if why else "")


def values_note(measured: Measured, unit: str | None = None) -> str | None:
    """The values left out for not being measurements, by reason; ``None`` when there are none."""
    reasons = measured.reasons
    if reasons.empty:
        return None
    said = Words(*unit_words(unit))
    total, numbers = int(reasons["values"].sum()), int(reasons["numbers"].sum())
    note = (
        f"Only measured values count: {count(total, 'value')} that the feature extraction marks "
        f"as not measured {'is' if total == 1 else 'are'} left out of every analysis: "
        f"{listing([_reason(r, said) for r in reasons.to_dict('records')], _REASONS)}."
    )
    if numbers:
        note += (
            f" {numbers:,} of them {'holds' if numbers == 1 else 'hold'} a number in the "
            "exported tables, read here as missing."
        )
    if measured.unexplained:
        note += f" {count(measured.unexplained, 'more missing value')} without a recorded reason."
    if measured.dropped:
        names = listing(list(measured.dropped), _REASONS)
        note += f" No measured value is left in {names}, which no analysis reads."
    return note


def _by_kind(dropped: Mapping[str, Mapping[str, int]]) -> list[tuple[tuple[str, str], int]]:
    """How many observations each ``(reason, provider)`` left out, the most first: a reason
    that ends with the object's own number (``smaller than 40 (31)``) is one reason."""
    totals: Counter[tuple[str, str]] = Counter()
    for provider, by_reason in dropped.items():
        for reason, n in by_reason.items():
            totals[_OWN_NUMBER.sub("", reason), provider] += n
    return totals.most_common()


def _left_out(reason: str) -> str:
    """The ``reason`` in plain words; an entry that ends with ``=`` is for what a reason starts
    with (``fewer than min_region_size=25 pixels``)."""
    start = f"{reason.partition('=')[0]}="
    if start in limits.TEXT.reasons:
        return limits.TEXT.reasons[start] + reason.removeprefix(start)
    return limits.TEXT.reasons.get(reason, reason)


def without_field(images: Sequence[str], fovs: pd.DataFrame) -> tuple[str, ...]:
    """The failed ``images`` that are no field of ``fovs``. The record lists an image that failed
    for one part only, such as the patches, and the table of the objects may still hold it. An
    image is the field its path names, ``condition/biological_repeat/technical_repeat/image``
    (``single`` for a missing level); one whose path names none stays."""
    key = [*MORPHOBRICKS_GROUP_COLUMNS, "position_id"]
    present = set(fovs[key].astype(str).itertuples(index=False, name=None))

    def field(image: str) -> tuple[str, ...]:
        *folders, name = image.split("/")
        try:
            position = position_id(name)
        except ValueError:  # fallback: only an extension, so no field: it stays named
            return ()
        return (*folders, *["single"] * (3 - len(folders)), position)

    return tuple(image for image in images if field(image) not in present)


def failed_note(images: Sequence[str], block: ExperimentBlock | None) -> tuple[str, ...]:
    """The note naming the ``images`` the feature brick recorded as failed, by the condition and
    biological repeat whose folders hold them (``block``; the whole path without one), counted
    only beyond ``_FAILED`` such places; no note without a failed image."""
    folders = {
        f"{block.conditions[name]}/{repeat}/": f"condition {name}, biological repeat {group}"
        for group, members in (block.repeat_groups if block else {}).items()
        for name, repeat in members.items()
    }
    places: dict[str, list[str]] = {}
    for image in images:
        folder = next((f for f in folders if image.startswith(f)), "")
        places.setdefault(folder, []).append(image.removeprefix(folder))
    if not places:
        return ()
    if len(places) > _FAILED:
        where = "; ".join(
            f"{folders.get(f, 'other folders')}: {count(len(names), 'image')}"
            for f, names in sorted(places.items())
        )
    else:
        where = "; ".join(
            f"{folders[f]}: {listing(names, _FAILED)}" if f else listing(names, _FAILED)
            for f, names in sorted(places.items())
        )
    note = (
        f"{count(len(images), 'image')} failed when the features were measured, and what could not "
        f"be measured is missing from this report: {where}. A failed image is left out completely: "
        "it is counted neither as an acquired field nor as an empty one. The feature output says "
        "why each one failed."
    )
    return (note,)


def specks_note(
    tables: Mapping[str, pd.DataFrame], object_set: str, identity: Sequence[str], unit: str | None
) -> str | None:
    """The warning that many small objects have no nucleus, so they are probably pieces left by
    the segmentation; ``None`` without them, or when the tables do not tell which object has a
    nucleus (no feature measured in it) or how large it is (``<object set>__area``)."""
    area = next((t.set_index([*identity])[a] for t in tables.values()
                 if (a := f"{object_set}__area") in t), None)  # fmt: skip
    inside = [
        t.set_index([*identity])[named]
        for t in tables.values()
        if (named := [c for c in t.columns if _NUCLEUS in c])
    ]
    if area is None or not inside:
        return None
    without = pd.concat([t.isna().all(axis=1) for t in inside], axis=1).all(axis=1)
    without = without.reindex(area.index)
    known = area.notna() & without.notna()
    area, without = area[known].astype(float), without[known].astype(bool)
    if without.all():  # no typical cell to compare with
        return None
    small = area < SPECK_AREA * area[~without].median()
    specks = int((small & without).sum())
    if small.mean() < SPECK_SHARE or 2 * specks <= int(small.sum()):
        return None
    said = Words(*unit_words(unit))
    return said(limits.TEXT.input["small"], n=f"{specks:,}", total=f"{len(area):,}")


def observations_note(record: Mapping[str, Any]) -> str | None:
    """The observations left out before the analysis, and the fields that lost them all;
    ``None`` when no field lost one."""
    fields = record.get(PER_FOV, [])
    kept, dropped = (sum(f[key] for f in fields) for key in ("kept", "dropped"))
    lost = record.get(LEFT_OUT, [])
    said = Words(*unit_words(record.get("observation_unit")))
    parts = []
    if dropped:
        grouped = _by_kind(record.get(DROPPED_BY, {}))
        reasons = [f"{n:,} {_left_out(reason)}" for (reason, _), n in grouped]
        if len(grouped) == 1:  # the number is said already
            reasons = [_left_out(grouped[0][0][0])]
        numbers = {"n": f"{dropped:,}", "total": f"{kept + dropped:,}"}
        why = listing(reasons, _REASONS) or "no reason was recorded"
        parts.append(said(limits.TEXT.input["left out"], reasons=why, **numbers))
        if any(reason == "border" for (reason, _), _n in grouped):
            parts.append(said(limits.TEXT.input["border"]))
    if lost:
        parts.append(
            f"{count(len(lost), 'more field')} held {said.many}, all of them left out by the "
            "feature extraction: not analysed, and not counted as empty."
        )
    return " ".join(parts) or None
