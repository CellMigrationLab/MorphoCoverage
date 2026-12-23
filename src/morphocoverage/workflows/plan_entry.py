"""Plan the next experiment from a feature output or a feature table in one call.

``plan_folder(path, settings=..., fov_counts=..., reservoir_fraction=...)`` is to ``optimise``
what ``run_folder`` is to ``report``: it reads the same inputs with the same settings file and the
same refusals (``entry.prepare``), runs ``optimise`` on them and writes the answers in one new
folder. The two design choices of a plan have no default and are asked for by name: the numbers
of fields to judge, and the share of each group's fields held back to judge them on. What is
judged comes from the settings: the readout's mean, a declared fingerprint, a labelled rare state.

The folder holds ``plan_short.txt`` and ``plan_full.txt`` (the design choices and the input's notes
first), ``fields_judged.csv`` (how often each number of fields preserved each criterion),
``scan.txt``, the answers and ``settings_used.toml``. It is written beside its place and renamed
there once complete; an existing folder is never written over. The plan is not an entry of
MorphoBricks-Spec ADR 0007: it writes no run record, and an equal plan is not reused.
"""

from __future__ import annotations

import os
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from morphobricks_preprocessing import check_output_place, staging_folder

from .. import _brick_settings as brick
from .._wording import percent
from ._entry_input import open_input
from ._entry_record import default_output
from ._entry_report import SCAN_FILE
from ._results import Plan
from .entry import SETTINGS_USED, Prepared, prepare, resolve_settings
from .guided import save_answers
from .retrospective import optimise

PLAN_FOLDER = "morphocoverage_plan"
FIELDS_JUDGED = "fields_judged.csv"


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

    Raises what ``run_folder`` raises for the input and the settings, and ``FileExistsError`` for
    an output already there, each before anything is computed.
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
    staging = staging_folder(target)
    try:
        _write(staging, prepared, plan, _design(counts, reservoir_fraction))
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


def _design(counts: Sequence[int], reservoir_fraction: float) -> str:
    """The two choices of the caller, in a sentence."""
    return (
        f"You asked to judge {', '.join(map(str, counts))} fields per group on "
        f"{percent(reservoir_fraction)} of each group's fields, held back."
    )


def _write(folder: Path, prepared: Prepared, plan: Plan, design: str) -> None:
    """The plan's files in ``folder`` (see the module)."""
    save_answers(folder, prepared.answers)
    (folder / SCAN_FILE).write_text(prepared.scan.summary() + "\n", encoding="utf-8")
    notes = [design, *prepared.notes]
    for name, detail in (("plan_short.txt", "short"), ("plan_full.txt", "full")):
        text = "\n\n".join([*notes, plan.summary(detail=detail)])
        (folder / name).write_text(text + "\n", encoding="utf-8")
    plan.results["reliability"].curve.to_csv(folder / FIELDS_JUDGED, index=False)
    brick.save_settings(prepared.values.as_settings(), folder / SETTINGS_USED)


__all__ = ["FIELDS_JUDGED", "PLAN_FOLDER", "PlanResult", "plan_folder"]
