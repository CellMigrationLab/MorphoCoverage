"""The frozen plan of an acquisition: what LIVE may run, written before it starts (#83).

A ``SamplingPlan`` holds what the live session needs and nothing it could change: the columns it
reads, each feature by name, the stopping rules with every setting, the objective a stop must
cover, how the rules were chosen and how far they were checked. It is made once
(``sampling_plan(setup)``, or ``optimise(...).sampling_plan()``), saved as one JSON file,
and read on the computer of the microscope: ``live_session(SamplingPlan.load(path))``. Later
changes of a default rule, of the Setup or of the incoming tables never change it.

**Status** (``STATUSES``), never one "validated": ``candidate`` (not checked); ``calibrated``
(judged on held-back fields of the acquisition it was chosen on, ``optimise``);
``held_out_samples`` and ``held_out_datasets`` (judged on samples or datasets it was not chosen
on, which the user declares with the ``evidence``). It is information: no decision reads it.

**The file** is the plan's values as JSON, its keys sorted, so one plan gives one text. Each rule
is its class and settings beside its ``config_id``; ``load`` builds it again and refuses a rule
whose id is not the one saved (edited by hand, or a version that reads the settings otherwise).
Only the packaged rules (``morphocoverage.strategies``) can be saved.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields, is_dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .. import strategies, transforms
from .._style import rule_label, wrap
from .._version import version_text
from .._wording import listing, percent, rate
from ..objectives import ObjectiveConfig, RareTarget
from ..retrospective.adequacy_text import ALL_CRITERIA
from ..retrospective.calibration import StoppingCalibration
from ..strategies.base import SamplingStrategy
from .setup import Setup

FORMAT = "morphocoverage_sampling_plan"
FORMAT_VERSION = 1
STATUSES = {
    "candidate": "not checked on any data",
    "calibrated": "checked on held-back fields of the acquisition it was chosen on",
    "held_out_samples": "checked on samples it was not chosen on",
    "held_out_datasets": "checked on datasets it was not chosen on",
}
# The Setup's fields a live session reads.
SETUP_FIELDS = (
    "readout",
    "features",
    "feature_tables",
    "fov_col",
    "group_cols",
    "observation_unit",
    "acquisition_order_col",
    "stage_cols",
)
# Every component that a file may name: not the base class, whose parts its fields do not hold.
_PACKAGED = {
    name: getattr(module, name) for module in (strategies, transforms) for name in module.__all__
}
del _PACKAGED["SamplingStrategy"]
_KEYS = {FORMAT, "chosen", "evidence", "made_with", "objective", "rules", "setup", "status"}


@dataclass(frozen=True)
class SamplingPlan:
    """What a live session may run (see the module): ``setup`` with the live session's columns
    and the ``rules``, the ``objective`` a stop must cover, how the rules were ``chosen``, the
    ``status`` of their check (``STATUSES``) with its ``evidence``, and the MorphoCoverage that
    made it."""

    setup: Setup
    objective: ObjectiveConfig
    status: str = "candidate"
    chosen: str = ""
    evidence: tuple[str, ...] = ()
    made_with: str = ""

    @property
    def rules(self) -> tuple[SamplingStrategy, ...]:
        """The stopping rules, exactly as saved."""
        return self.setup.stopping_rules()

    def summary(self) -> str:
        """The plan in sentences."""
        targets = listing([c.value for c in self.objective.required_components], 4)
        lines = [
            f"Rules: {listing([rule_label(r) for r in self.rules], 6)}.",
            f"Features read: {listing(list(self.setup.columns), 12)}.",
            f"A stop must cover: {targets}.",
            f"Status: {self.status.replace('_', ' ')} ({STATUSES[self.status]}).",
            *([f"Chosen: {self.chosen}"] if self.chosen else []),
            *self.evidence,
        ]
        return "\n".join(["Sampling plan for a live session", *(wrap(x, 2, hang=4) for x in lines)])

    def to_json(self) -> str:
        """The plan as one JSON text, the same for the same plan."""
        record = {
            FORMAT: FORMAT_VERSION,
            "setup": {name: _saved(getattr(self.setup, name)) for name in SETUP_FIELDS},
            "rules": [{**_saved(r), "config_id": r.config_id} for r in self.rules],
            "objective": {
                "objective": self.objective.objective.value,
                "rare": None if self.objective.rare is None else _settings(self.objective.rare),
            },
            "status": self.status,
            "chosen": self.chosen,
            "evidence": list(self.evidence),
            "made_with": self.made_with,
        }
        return json.dumps(record, indent=2, sort_keys=True, allow_nan=False, ensure_ascii=False)

    def save(self, path: str | Path) -> Path:
        """Write the plan to ``path``, which must not exist: a plan is never overwritten."""
        path = Path(path)
        with path.open("x", encoding="utf-8") as handle:
            handle.write(self.to_json() + "\n")
        return path

    @classmethod
    def from_json(cls, text: str) -> SamplingPlan:
        """The plan of ``to_json``; refused (``ValueError``) when it is not one."""
        try:
            record = json.loads(text)
        except json.JSONDecodeError as error:
            raise ValueError(f"not a sampling plan: the text is not JSON ({error})") from error
        if not isinstance(record, dict) or FORMAT not in record:
            raise ValueError(f"not a sampling plan: no key {FORMAT!r}")
        if record[FORMAT] != FORMAT_VERSION:
            raise ValueError(
                f"this sampling plan has format {record[FORMAT]!r}, and this MorphoCoverage reads "
                f"format {FORMAT_VERSION}; read it with the version that made it "
                f"({record.get('made_with') or 'not recorded'})"
            )
        if set(record) != _KEYS or set(record["setup"]) != set(SETUP_FIELDS):
            raise ValueError("this sampling plan lacks a key or has one too many: it was edited")
        setup = Setup(
            **{name: _loaded(value) for name, value in record["setup"].items()},
            rules=tuple(_rule(saved) for saved in record["rules"]),
        )
        rare = record["objective"]["rare"]
        objective = ObjectiveConfig(
            record["objective"]["objective"], None if rare is None else RareTarget(**rare)
        )
        return _checked(
            setup,
            objective,
            record["status"],
            record["chosen"],
            record["evidence"],
            record["made_with"],
        )

    @classmethod
    def load(cls, path: str | Path) -> SamplingPlan:
        """The plan saved at ``path``."""
        return cls.from_json(Path(path).read_text(encoding="utf-8"))


def _checked(
    setup: Setup,
    objective: ObjectiveConfig,
    status: str,
    chosen: str,
    evidence: Sequence[str],
    made_with: str,
) -> SamplingPlan:
    """The plan, its words checked: a status it knows, and evidence for one beyond candidate."""
    if status not in STATUSES:
        raise ValueError(f"status must be one of {list(STATUSES)}, not {status!r}")
    if not isinstance(chosen, str):
        raise TypeError("chosen must be text: how the rules were chosen")
    if isinstance(evidence, str) or not all(isinstance(line, str) for line in evidence):
        raise TypeError("evidence must be a list of sentences")
    if status != "candidate" and not evidence:
        raise ValueError(f"status {status!r} needs evidence: what was checked, and its result")
    if not setup.stopping_rules():
        raise ValueError("a sampling plan needs at least one stopping rule (Setup(rules=...))")
    return SamplingPlan(setup, objective, status, chosen, tuple(evidence), made_with)


def sampling_plan(
    setup: Setup,
    rules: Sequence[SamplingStrategy] | None = None,
    *,
    objective: ObjectiveConfig | None = None,
    status: str = "candidate",
    chosen: str = "",
    evidence: Sequence[str] = (),
) -> SamplingPlan:
    """The frozen plan of ``rules`` (default: the setup's, resolved now) on the setup's columns.

    ``objective`` is what a stop must cover (default: every target the setup declares).
    ``chosen`` says how the rules and the features were chosen, ``status`` how far they were
    checked (``STATUSES``) and ``evidence`` with what result; a status beyond ``candidate``
    needs evidence. ``optimise(...).sampling_plan()`` fills both from its replay.
    """
    if not isinstance(setup, Setup):
        raise TypeError("setup must be a morphocoverage.workflows.Setup")
    kept = tuple(setup.stopping_rules() if rules is None else rules)
    for rule in kept:
        _rule({**_saved(rule), "config_id": rule.config_id})  # refused now, not when it is read
    objective = setup.objective() if objective is None else objective
    if not isinstance(objective, ObjectiveConfig):
        raise TypeError("objective must be a morphocoverage.ObjectiveConfig")
    live = Setup(**{name: getattr(setup, name) for name in SETUP_FIELDS}, rules=kept)
    return _checked(live, objective, status, chosen, evidence, version_text())


def live_parts(
    setup: Setup | SamplingPlan,
    rules: tuple[SamplingStrategy, ...] | None,
    objective: ObjectiveConfig | None,
) -> tuple[Setup, tuple[SamplingStrategy, ...] | None, ObjectiveConfig | None]:
    """What ``live_session`` runs: its arguments, or a plan's, which takes none beside it."""
    if not isinstance(setup, SamplingPlan):
        if not isinstance(setup, Setup):
            raise TypeError("setup must be a morphocoverage.workflows.Setup or a SamplingPlan")
        if objective is not None and not isinstance(objective, ObjectiveConfig):
            raise TypeError("objective must be a morphocoverage.ObjectiveConfig")
        return setup, rules, objective
    if rules is not None or objective is not None:
        raise TypeError("a SamplingPlan is frozen: give no rules or objective with it")
    return setup.setup, setup.rules, setup.objective


def _settings(component: Any) -> dict[str, Any]:
    """A packaged rule's or transform's settings: its dataclass fields, as JSON values."""
    if not is_dataclass(component):
        return {}
    return {f.name: _saved(getattr(component, f.name)) for f in fields(component) if f.init}


def _saved(value: Any) -> Any:
    """``value`` as JSON holds it: a packaged component as its class and settings."""
    if _PACKAGED.get(type(value).__name__) is type(value):
        return {"type": type(value).__name__, "settings": _settings(value)}
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {str(key): _saved(item) for key, item in value.items()}
    if isinstance(value, tuple | list):
        return [_saved(item) for item in value]
    if value is None or isinstance(value, str | bool | int | float):
        return value
    raise TypeError(
        f"{type(value).__name__} cannot be saved in a sampling plan: only the packaged rules "
        "(morphocoverage.strategies) and their settings can"
    )


def _loaded(value: Any) -> Any:
    """``_saved`` undone: lists are tuples, as the packaged components hold them."""
    if isinstance(value, dict):
        if set(value) == {"type", "settings"} and value["type"] in _PACKAGED:
            settings = {name: _loaded(item) for name, item in value["settings"].items()}
            return _PACKAGED[value["type"]](**settings)
        return {key: _loaded(item) for key, item in value.items()}
    if isinstance(value, list):
        return tuple(_loaded(item) for item in value)
    return value


def _rule(saved: Mapping[str, Any]) -> SamplingStrategy:
    """One saved rule, built again and checked against its id."""
    rule = _loaded({key: value for key, value in saved.items() if key != "config_id"})
    if saved.get("type") not in _PACKAGED or not isinstance(rule, SamplingStrategy):
        raise ValueError(f"this sampling plan names no packaged rule: {saved.get('type')!r}")
    if rule.config_id != saved.get("config_id"):
        raise ValueError(
            f"the rule {rule_label(rule)!r} is not the one that was saved: its id is "
            f"{rule.config_id}, not {saved.get('config_id')}. The file was edited, or another "
            "version of MorphoCoverage made it; make the plan again"
        )
    return rule


def replayed_plan(
    setup: Setup,
    calibration: StoppingCalibration | None,
    rules: Sequence[SamplingStrategy] | None,
    chosen: str,
    source: str | None,
) -> SamplingPlan:
    """The plan of rules ``optimise`` replayed, with what the held-back fields said of each."""
    if calibration is None:
        raise ValueError("optimise replayed no stopping rule here; use sampling_plan(setup, rules)")
    kept = tuple(setup.stopping_rules() if rules is None else rules)
    every = calibration.table[calibration.table["criterion"] == ALL_CRITERIA]
    evidence = [
        (
            f"Replayed by optimise on one acquisition (tables {str(source)[:16]}), "
            f"{rate(calibration.settings['reservoir_fraction'])} of the fields held back."
        )
    ]
    for rule in kept:
        rows = every[every["config_id"] == rule.config_id]
        if rows.empty:
            raise ValueError(
                f"optimise did not replay {rule_label(rule)!r}: declare it in Setup(rules=...) "
                "and run optimise again, or use sampling_plan(setup, rules), as a candidate"
            )
        low, high = rows["not_preserved_at_stop"].min(), rows["not_preserved_at_stop"].max()
        share = percent(high) if low == high else f"{percent(low)} to {percent(high)}"
        evidence.append(
            f"{rule_label(rule)}: said stop before the held-back fields confirmed every target "
            f"in {share} of its runs (range over groups and orders)."
        )
    return sampling_plan(setup, kept, status="calibrated", chosen=chosen, evidence=evidence)


__all__ = ["STATUSES", "SamplingPlan", "live_parts", "replayed_plan", "sampling_plan"]
