"""What a live folder keeps of its answers (private; ``LiveFolder`` writes it).

Two files beside the fields:

- ``sampling_plan.json``: the rules in force, every setting named (``SamplingPlan``). When the
  rules change, the new ones are written beside it (``sampling_plan_2.json``, ...).
- ``decisions.csv``: one line per field, rule and limit (``COLUMNS``), only ever appended to.
  ``role`` is ``decides`` or ``watched``; ``answer`` is the overall decision of the field, for
  its group: ``enough`` while planned repeats are still to come (or none are stated), ``stop``
  once they are in. ``repeat_answer`` is the same rules' answer for all wells of the repeat.

**Changing a rule is allowed and never hidden.** A new session on the same folder reads its
fields again from the first. With the rules of the last session nothing is written twice; with
others, ``rule_set`` goes up by one, ``rule_set_after`` holds how many fields had been seen at that
change, whatever changed (a rule taken away too), and ``chosen_after`` how many when that rule took
its role: a line whose ``field`` is not above it was judged afterwards. Every field then in the
folder counts as seen, also one measured but not recorded yet.

A watched rule that gave no answer ``says`` so, with its reason (``no answer: ...``).

A file that cannot be written (a full disk, a table open in another program) never stops the
acquisition: it is said once in a warning, and the lines are tried again with the next field.

Shared-private: used by ``workflows.live``.
"""

from __future__ import annotations

import csv
import io
import warnings
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from .._input_traps import caller_stacklevel
from .._style import rule_label
from ..online import OnlineSession
from ..results import Decision, StrategyResult, _target_decisions
from ._live_order import _CheckedSession
from ._live_repeats import RepeatState
from ._live_text import readings
from ._live_update import LiveUpdate
from ._manifest import fields_listed
from ._watched_rules import no_answer
from .sampling_plan import SamplingPlan, sampling_plan

DECISIONS, PLAN = "decisions.csv", "sampling_plan.json"
DECIDES, WATCHED = "decides", "watched"
COLUMNS = (
    "field",
    "group",
    "field_in_group",
    "position",
    "answer",
    "repeat_number",
    "planned_repeats",
    "min_fovs",
    "repeat_answer",
    "must_cover",
    "role",
    "rule",
    "config_id",
    "says",
    "quantity",
    "value",
    "limit",
    "rule_set",
    "rule_set_after",
    "chosen_after",
)
_SAYS = {Decision.STOP: "enough", Decision.CONTINUE: "not yet", None: "undefined"}
_ANSWERS = {**_SAYS, Decision.CONTINUE: "continue"}
_NOT_DECIDED = "not decided"  # a declared target that no rule decides


@dataclass
class _RuleSet:
    """The rules one session ran on this folder: ``(role, config_id)`` with ``chosen_after``;
    ``after`` is the number of fields seen before it began, ``planned`` the repeats planned and
    ``least`` the fields before a rule may say enough."""

    cover: str
    after: int = 0
    planned: str = ""
    least: str = ""
    chosen_after: dict[tuple[str, str], int] = field(default_factory=dict)

    def deciding(self) -> tuple[str, str, set[str]]:
        """What a stop rested on: the targets, the fields needed before any stop, and the
        rules that decide."""
        return (
            self.cover,
            self.least,
            {config for role, config in self.chosen_after if role == DECIDES},
        )

    def same(self, other: _RuleSet) -> bool:
        """Whether both ran the same rules in the same roles, for as many planned repeats and
        from as many fields on."""
        mine = (self.cover, self.planned, self.least)
        others = (other.cover, other.planned, other.least)
        return mine == others and set(self.chosen_after) == set(other.chosen_after)


class LiveRecord:
    """The record of one live folder (see the module); nothing for a session that
    ``live_session`` did not make."""

    def __init__(self, folder: Path, session: OnlineSession) -> None:
        self.folder = folder
        self.session = session if isinstance(session, _CheckedSession) else None
        self._started = False
        self._stopped = False  # the file there is not this acquisition's: left as it is
        self._sets: list[_RuleSet] = []
        self._where: dict[int, tuple[str, str]] = {}  # each recorded field: _place
        self._written: set[tuple[int, str, str, str]] = set()  # this rule set's lines
        self._changes: tuple[int, ...] = ()
        self._unsaved: list[dict[str, Any]] = []
        self._plan_due = False
        self._told: set[str] = set()

    def changes(
        self, number: int, metadata: Mapping[str, Any], results: Sequence[StrategyResult]
    ) -> tuple[int, ...]:
        """How many fields had been seen at each change of the rules that decide, for the
        update of field ``number``; reads the record of earlier sessions first."""
        if self.session is None:
            return ()
        if not self._started:
            self._start()
        place = _place(results[0], metadata) if results else None
        if place is not None and self._where.get(number, place) != place:
            self._stop(
                f"{self.folder / DECISIONS} lists another field {number} than this folder: it is "
                "of another acquisition. Move it away; the answers are not recorded until then"
            )
        return () if self._stopped else self._changes

    def _start(self) -> None:
        """Read what earlier sessions wrote, and compare their last rules with this one's."""
        self._started = True
        session = self.session
        assert session is not None
        try:
            lines = _read(self.folder / DECISIONS)
        except (OSError, ValueError) as error:  # fallback: the acquisition goes on, unrecorded
            self._stop(f"{error}; the answers are not recorded")
            return
        self._sets = _rule_sets(lines)
        self._where = {int(line["field"]): (line["group"], line["position"]) for line in lines}
        last = self._sets[-1] if self._sets else None
        # Rules changed on the way: every field measured by now was there to be looked at.
        recorded = max((int(line["field"]) for line in lines), default=0)
        seen = 0 if last is None else max(recorded, fields_listed(self.folder))
        cover = ";".join(sorted(c.value for c in session.objective.required_components))
        planned = session.repeats.planned
        now = _RuleSet(cover, seen, "" if planned is None else str(planned), str(session.min_fovs))
        roles = [(DECIDES, rule) for rule in session.strategies]
        roles += [(WATCHED, rule) for rule in session.watched.rules]
        for role, rule in roles:
            key = (role, rule.config_id)
            kept = None
            if last is not None and last.cover == now.cover:
                kept = last.chosen_after.get(key)
            now.chosen_after[key] = seen if kept is None else kept
        if last is not None and last.same(now):
            number = str(len(self._sets))
            self._written = {_line_key(line) for line in lines if line["rule_set"] == number}
        else:
            self._sets.append(now)
            self._plan_due = True
        pairs = zip(self._sets, self._sets[1:], strict=False)
        self._changes = tuple(b.after for a, b in pairs if a.deciding() != b.deciding())

    def write(self, update: LiveUpdate, number: int) -> None:
        """Append the answers of field ``number``, and the plan before the first of them."""
        if self.session is None or self._stopped:
            return
        self._unsaved += [
            line for line in self._lines(update, number) if _line_key(line) not in self._written
        ]
        try:
            if self._plan_due:
                self._save_plan(self.session)
                self._plan_due = False
            _append(self.folder / DECISIONS, self._unsaved)
        except OSError as error:  # fallback: kept, and written with the next field
            self._warn(f"the answers are not recorded yet, {error}: tried again at each field")
            return
        self._written.update(map(_line_key, self._unsaved))
        self._unsaved = []

    def _lines(self, update: LiveUpdate, number: int) -> Iterable[dict[str, Any]]:
        """One line per rule and limit of one field."""
        if not update.results:
            return
        last = self._sets[-1]
        overall = _target_decisions(update.results)[-1].decision
        answer = _ANSWERS.get(overall, _NOT_DECIDED)
        state = update._repeats or RepeatState()
        if overall is Decision.STOP and state.complete:
            answer = "stop"
        whole = _target_decisions(state.results)[-1].decision if state.results else None
        for role, results in ((DECIDES, update.results), (WATCHED, update.watched)):
            for result in results:
                group, position = _place(result, update.fov_metadata)
                for reading in readings(result):
                    yield {
                        "field": number,
                        "group": group,
                        "field_in_group": result.n_fovs,
                        "position": position,
                        "answer": answer,
                        "repeat_number": state.number or "",
                        "planned_repeats": last.planned,
                        "min_fovs": last.least,
                        "repeat_answer": _ANSWERS.get(whole, _NOT_DECIDED) if state.results else "",
                        "must_cover": last.cover,
                        "role": role,
                        "rule": rule_label(_row(result), update.observation_unit),
                        "config_id": result.config_id,
                        "says": no_answer(result) or _SAYS.get(result.rule_decision, _NOT_DECIDED),
                        "quantity": reading.quantity,
                        "value": reading.value,
                        "limit": reading.limit,
                        "rule_set": len(self._sets),
                        "rule_set_after": last.after,
                        "chosen_after": last.chosen_after[(role, result.config_id)],
                    }

    def _save_plan(self, session: _CheckedSession) -> None:
        """Write the rules in force; an earlier rule set keeps its own file."""
        number = len(self._sets)
        path = self.folder / PLAN
        path = path if number == 1 else path.with_name(f"{path.stem}_{number}{path.suffix}")
        try:
            plan = _plan_of(session)
            text = plan.to_json() + "\n"
        except (TypeError, ValueError) as error:  # fallback: the answers name each rule's id
            self._warn(f"the rules are not written to {path.name}: {error}")
            return
        if path.exists() and path.read_text(encoding="utf-8") == text:
            return
        try:
            plan.save(path)
        except FileExistsError:  # fallback: another acquisition's file is never overwritten
            self._warn(f"{path} holds other rules than this session's, and is left as it is")

    def _stop(self, why: str) -> None:
        self._stopped = True
        self._warn(why)

    def _warn(self, why: str) -> None:
        """Say a problem of the record, once each."""
        if why not in self._told:
            self._told.add(why)
            warnings.warn(why, UserWarning, stacklevel=caller_stacklevel())


def _plan_of(session: _CheckedSession) -> SamplingPlan:
    """The plan of what ``session`` runs, its field and group columns named."""
    declared = session.declared
    if isinstance(declared, SamplingPlan):
        return declared
    assert declared is not None
    named = replace(declared, fov_col=session.fov_col, group_cols=session.group_cols)
    return sampling_plan(named, session.strategies, objective=session.objective)


def _place(result: StrategyResult, metadata: Mapping[str, Any]) -> tuple[str, str]:
    """A field's group (``condition=MOCK; biological_repeat=1A``) and its own name."""
    group = "; ".join(f"{column}={value}" for column, value in result.group.items())
    return group, str(metadata.get(result.fov_key[-1], "")) if result.fov_key else ""


def _row(result: StrategyResult) -> dict[str, Any]:
    """What ``rule_label`` reads of a result."""
    policies = list(result.configuration.get("policies", []))
    parameters = dict(result.parameters)
    return {"strategy": result.strategy, "policies": policies, "parameters": parameters}


def _line_key(line: Mapping[str, Any]) -> tuple[int, str, str, str]:
    return int(line["field"]), line["role"], line["config_id"], line["quantity"]


def _rule_sets(lines: Sequence[Mapping[str, str]]) -> list[_RuleSet]:
    """The rule sets of the lines read, in order."""
    sets: dict[int, _RuleSet] = {}
    for line in lines:
        after = int(line["rule_set_after"])
        begun = _RuleSet(line["must_cover"], after, line["planned_repeats"], line["min_fovs"])
        rules = sets.setdefault(int(line["rule_set"]), begun)
        rules.chosen_after[(line["role"], line["config_id"])] = int(line["chosen_after"])
    return list(sets.values())


def _read(path: Path) -> list[dict[str, str]]:
    """The complete lines of ``decisions.csv`` (none without a file); ``ValueError`` when it
    has other columns. A last line cut by a stopped write is left out (``_append`` ends it)."""
    if not path.exists():
        return []
    text = path.read_bytes().rpartition(b"\n")[0].decode("utf-8")
    reader = csv.DictReader(io.StringIO(text, newline=""))
    if text and tuple(reader.fieldnames or ()) != COLUMNS:
        raise ValueError(f"{path} has other columns than this version writes; move it away")
    return list(reader)


def _append(path: Path, lines: Sequence[Mapping[str, Any]]) -> None:
    """Append whole lines, after the header in a new file; a line cut before is removed."""
    if not lines:
        return
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=COLUMNS, lineterminator="\n")
    with path.open("a+b") as handle:
        size = handle.seek(0, io.SEEK_END)
        if size:
            handle.seek(size - 1)
            if handle.read(1) != b"\n":
                handle.seek(0)
                size = handle.read().rfind(b"\n") + 1
                handle.truncate(size)
        if not size:
            writer.writeheader()
        writer.writerows(lines)
        handle.write(buffer.getvalue().encode("utf-8"))


__all__ = ["DECISIONS", "PLAN", "LiveRecord"]
