"""The fields to look at (private; ``_said``, the page and the text report).

``flagged_fields``: the fields and why, the integrity's (a copy), the acquisition anomalies'
(unusual values) and the inspection's but its new states: ``new_kinds`` lists those (owner,
2026-10-06, audit 10), exploratory, to look at, never to remove.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, NamedTuple

from .._wording import count, percent
from ..retrospective.inspection_text import _fields, _keys, field_group
from ..sampling_unit.acquisition import difference_words
from ..schema import observation_words
from .answers.fields import TEXT, unusual


class Flag(NamedTuple):
    """One field listed: its name, why and its identity, its values of the field key (None when it
    must not be offered for removal). A copy has no ``why`` but the field it is the ``same_as``."""

    field: str
    why: str
    identity: tuple[Any, ...] | None
    same_as: str = ""


def flagged_fields(results: Mapping[str, Any]) -> tuple[list[Flag], list[str]]:
    """The fields to look at, quality control (see the module), one ``Flag`` per field and
    reason, and the columns of their identities."""
    integrity, key = results.get("integrity"), []
    copies = _copies(integrity)
    flags: list[Flag] = []
    anomalies, inspection = results.get("acquisition"), results.get("inspection")
    if anomalies is not None and anomalies.found:
        key = list(anomalies.settings["fov_key"])
        flags += [_anomaly(row, key) for row in anomalies.fields.to_dict("records")]
    if inspection is not None and not inspection.fovs.empty:
        found, key = _inspected(inspection)
        flags += found
    columns = integrity.settings.get("field_columns", []) if integrity is not None else []
    key = key or list(columns)
    if list(columns) != key:  # its identities are of another key: named, never in the code
        copies = [flag._replace(identity=None) for flag in copies]
    return copies + flags, key


def _copies(integrity: Any) -> list[Flag]:
    """The integrity's fields. Of a pair of copies one is the original: the identity, for the
    code, is the other's (the copy), its typed key and never one parsed back from its label."""
    flags: list[Flag] = []
    if integrity is None or not len(integrity.findings):
        return flags
    labels, typed = (integrity.settings.get(k, {}) for k in ("field_labels", "field_keys"))
    for finding in integrity.findings.itertuples():
        field = labels.get(finding.field, finding.field)
        other = labels.get(finding.other_field, finding.other_field)
        same = isinstance(other, str) and other and other != field
        same_as = other if same else TEXT.twice
        flags.append(Flag(str(field), "", typed.get(str(finding.other_field)), same_as))
    return flags


def _anomaly(row: dict[str, Any], key: list[str]) -> Flag:
    why = unusual(row["feature"], row["z"], difference_words(row, fold=False), row["features"])
    return Flag(str(row["field"]), why, tuple(row[c] for c in key))


def _inspected_words(row: dict[str, Any], settings: Mapping[str, Any]) -> str:
    """Why the inspection lists a field: its number of observations, or its weight."""
    if row["reason"] == "count":
        held, (unit, words) = row["observations"], observation_words(settings)
        cells = count(held, unit, words) if held else f"no {words}"
        return TEXT.reasons["number"].format(cells=cells, others=f"{row['median_observations']:g}")
    if row["reason"] == "influence":
        feature = settings.get("influence_of") or settings["summaries"][0]["feature"]
        return TEXT.reasons["moves"].format(feature=feature, percent=percent(abs(row["value"])))
    return str(row["detail"])


def _inspected(inspection: Any) -> tuple[list[Flag], list[str]]:
    """The inspection's fields, but for their new states, and their key."""
    groups, fov_key, _ = _keys(inspection)
    key = [*groups, *fov_key]
    flags = []
    for group, name, own in _fields(inspection):
        label = " · ".join(p for p in (field_group(inspection, group) if groups else "", name) if p)
        own = own[own["reason"] != "new state"]
        for row in own.to_dict("records"):
            words = _inspected_words(row, inspection.settings)
            flags.append(Flag(label, words, tuple(row[c] for c in key)))
    return flags, key


def new_kinds(results: Mapping[str, Any]) -> list[tuple[str, str]] | None:
    """The fields that hold a new kind, ``(field, why)``, those that hold most first; None when
    the check was not asked for."""
    inspection = results.get("inspection")
    if inspection is None or inspection.settings.get("novelty") is None:
        return None
    rows = []
    if not inspection.fovs.empty:
        names, _, _ = _keys(inspection)
        for group, name, own in _fields(inspection):
            own = own[own["reason"] == "new state"]
            if len(own):
                where = field_group(inspection, group) if names else ""
                label = " · ".join(p for p in (where, name) if p)
                rows.append((label, "; ".join(own["detail"]), float(own["value"].sum())))
    return [row[:2] for row in sorted(rows, key=lambda row: -row[2])]


__all__ = ["Flag", "flagged_fields", "new_kinds"]
