"""Plan the next experiment from a feature output or a feature table in one call.

``plan_folder(path, settings=..., fov_counts=..., reservoir_fraction=...)`` is to ``optimise`` what
``run_folder`` is to ``report``: it reads the same inputs with the same settings file
(``entry.prepare``), runs ``optimise`` on them and writes the answers in one new folder. It refuses
what ``run_folder`` refuses, and more: a report without the biological repeats paired leaves out
what needs them, but a plan that needs them is refused (``PairingRefused``), as by ``optimise``.
The two design choices of a plan have no default and are asked for by name: the numbers of fields
to judge, and the share of each group's fields held back to judge them on. What is judged comes
from the settings: the readout's mean, a declared fingerprint, a labelled rare state.

The folder holds ``plan_short.txt`` and ``plan_full.txt`` (the design choices and the input's notes
first), ``fields_judged.csv`` (how often each number of fields preserved each criterion, and which
fields the FOV table holds, ``acquisition_scope``), ``scan.txt``, the answers,
``settings_used.toml`` and ``plan_choices.json``, the two design choices by their argument names:
these two files repeat the plan. It is written beside its place and renamed there once complete; an
existing folder is never written over. The plan is not an entry of MorphoBricks-Spec ADR 0007: it
writes no run record, and an equal plan is not reused.
"""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from morphobricks_preprocessing import check_output_place, staging_folder

from .. import _brick_settings as brick
from .._acquisition_scope import with_scope
from .._wording import percent
from ._entry_input import open_input
from ._entry_record import default_output
from ._entry_report import SCAN_FILE
from ._report_steps import REBUILT_LIMIT
from ._results import Plan
from .entry import SETTINGS_USED, Prepared, prepare, resolve_settings
from .guided import save_answers
from .retrospective import optimise

PLAN_FOLDER = "morphocoverage_plan"
FIELDS_JUDGED = "fields_judged.csv"
PLAN_CHOICES = "plan_choices.json"


@dataclass(frozen=True)
class PlanResult:
    """The ``plan`` computed and the folder (``output``) its files are in."""

    output: Path
    plan: Plan


def plan_folder(
    path: str | os.PathLike,
    output: str | os.PathLike | None = None,
    *,
    fov_counts: Sequence[int],
    reservoir_fraction: float,
    settings: str | os.PathLike | Mapping | None = None,
) -> PlanResult:
    """Plan the next experiment from the acquisition in ``path``, and write the plan.

    ``path`` is a feature output or a feature table, and ``settings`` the settings of
    ``run_folder`` (a file, a mapping or an earlier entry output). ``fov_counts`` are the numbers
    of fields per group to judge, for example ``[2, 4, 8, 12]``, and ``reservoir_fraction`` the
    share of each group's fields held back to judge them on (0.35 holds back about a third);
    neither is chosen for you. ``output`` is by default ``<name>__morphocoverage_plan`` beside
    the input. For tables already in Python, call ``optimise``.

    On a FOV table rebuilt from the observations, the plan's ``settings`` and the table of its
    reliability say so (``fovs_from_observations``), as a report's do.

    Raises what ``run_folder`` raises for the input and the settings; ``PairingRefused`` also where
    ``run_folder`` only leaves analyses out, when the declared targets need the biological repeats
    paired and the tables cannot pair them (no ``repeat_group``, for example); and
    ``FileExistsError`` for an output already there. Each before anything is computed.
    """
    source = open_input(Path(path))
    prepared = prepare(source, resolve_settings(source, settings))
    target = default_output(source.path, PLAN_FOLDER) if output is None else Path(output)
    target = check_output_place(target, source.path)
    _refuse_present(target)
    counts = list(fov_counts)  # read once: may be a generator
    plan = optimise(
        prepared.scan.objects,
        prepared.scan.fovs,
        prepared.setup,
        fov_counts=counts,
        reservoir_fraction=reservoir_fraction,
    )
    plan = _with_scope(plan, bool(prepared.run_folder.get("fovs_from_observations")))
    choices = {
        "fov_counts": [int(k) for k in counts],
        "reservoir_fraction": float(reservoir_fraction),
    }
    staging = staging_folder(target)
    try:
        _write(staging, prepared, plan, choices)
        _refuse_present(target)  # another call may have written it while this one computed
        staging.rename(target)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return PlanResult(target, plan)


def _refuse_present(target: Path) -> None:
    """A plan is never written over anything (``FileExistsError``)."""
    if os.path.lexists(target):
        raise FileExistsError(f"{target} is already there; name another output for this plan")


def _with_scope(plan: Plan, rebuilt: bool) -> Plan:
    """``plan`` saying which fields its FOV table holds, as a report says it: in ``settings``,
    beside every row of the reliability curve (``_acquisition_scope.with_scope``) and, rebuilt
    from the observations, in the notes of its summary (``REBUILT_LIMIT``)."""
    document = plan.document
    if rebuilt:
        document = replace(document, notes=(REBUILT_LIMIT, *document.notes))
    reliability = plan.results["reliability"]
    curve = with_scope(reliability.curve, rebuilt, "fovs_without_observations")
    return replace(
        plan,
        results={**plan.results, "reliability": replace(reliability, curve=curve)},
        document=document,
        settings={**plan.settings, "fovs_from_observations": rebuilt},
    )


def _design(choices: Mapping) -> str:
    """The two choices of the caller, in plain words."""
    counts = [str(k) for k in choices["fov_counts"]]
    asked = " or ".join(filter(None, [", ".join(counts[:-1]), counts[-1]]))
    return (
        f"The question: would {asked} fields per group have been enough? To answer it, "
        f"{percent(choices['reservoir_fraction'])} of each group's fields were set aside, and "
        "small sets drawn from the other fields were compared with them."
    )


def _write(folder: Path, prepared: Prepared, plan: Plan, choices: Mapping) -> None:
    """The plan's files in ``folder`` (see the module)."""
    save_answers(folder, prepared.answers)
    (folder / SCAN_FILE).write_text(prepared.scan.summary() + "\n", encoding="utf-8")
    notes = [_design(choices), *prepared.notes]
    for name, detail in (("plan_short.txt", "short"), ("plan_full.txt", "full")):
        text = "\n\n".join([*notes, plan.summary(detail=detail)])
        (folder / name).write_text(text + "\n", encoding="utf-8")
    plan.results["reliability"].curve.to_csv(
        folder / FIELDS_JUDGED, index=False, lineterminator="\n"
    )
    (folder / PLAN_CHOICES).write_text(json.dumps(choices, indent=2) + "\n", encoding="utf-8")
    brick.save_settings(prepared.values.as_settings(), folder / SETTINGS_USED)


__all__ = ["FIELDS_JUDGED", "PLAN_CHOICES", "PLAN_FOLDER", "PlanResult", "plan_folder"]
