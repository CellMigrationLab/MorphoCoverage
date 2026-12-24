"""The data check's rules on the design: which biological repeats hold a control (private).

Shared-private: ``check_unpaired_design`` and ``check_control_repeats``, used by
``data_check`` once the repeats are paired. The rules on the tables are in ``_data_rules``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pandas as pd

from ._condition_ids import PairingRefused
from ._control import control_mask, control_name
from ._data_problems import Collector, _names
from ._repeat_groups import pairs_nothing_declared
from ._unpaired import UNPAIRED, unpaired_check
from ._unpaired_declared import (
    DECLARE_UNPAIRED,
    REPEAT_IN_BOTH_ARMS,
    near_identical,
    shared_repeats,
    uncounted,
    understood_design,
)
from ._wording import count
from .metadata import CONDITION_COLUMN, REPEAT_COLUMN, REPEAT_GROUP_COLUMN


def check_unpaired_design(
    c: Collector, fovs: pd.DataFrame, control: Mapping[str, Any], refused: PairingRefused | None
) -> None:
    """The check of the repeats under a declared unpaired design (Spec ADR 0017, UD6 and
    UD9), in place of the pairing's: the design understood, with the biological repeats that
    hold both a condition and a control named, and those whose names are nearly identical; or
    why the repeats cannot be counted (``refused``, why they could not be paired), so that the
    test is not run."""
    if refused is not None:
        why = uncounted(refused)
        c.understood.append(understood_design(False, refused=why.code))
        c.warning(
            f"The biological repeats cannot be counted ({why.code}): Welch's t-test is not run, "
            "only the exploratory screen can run.",
            f"the '{REPEAT_GROUP_COLUMN}' column of the FOV table.",
            f"{str(why)[0].upper()}{str(why)[1:]}.",
            code=why.code,
        )
        return
    is_control = control_mask(fovs, control)
    both = set(fovs.loc[is_control, REPEAT_COLUMN]) & set(fovs.loc[~is_control, REPEAT_COLUMN])
    c.understood.append(understood_design(not both))
    if both:
        several = isinstance(control.get(CONDITION_COLUMN), (list, tuple, set))
        issue, fix = shared_repeats(sorted(map(str, both)), several)
        c.warning(
            issue,
            f"biological repeats: {_names(sorted(map(str, both)))}.",
            fix,
            code=REPEAT_IN_BOTH_ARMS,
        )
    spelled: dict[str, list[Any]] = {}
    for repeat in fovs[REPEAT_COLUMN].drop_duplicates():
        whole = isinstance(repeat, float) and repeat.is_integer()
        text = "".join(str(int(repeat) if whole else repeat).split()).casefold()
        spelled.setdefault(text, []).append(repeat)
    if alike := [names for names in spelled.values() if len(names) > 1]:
        issue, fix = near_identical([" and ".join(map(repr, names)) for names in alike])
        c.warning(
            issue,
            f"the '{REPEAT_GROUP_COLUMN}' column of the FOV table.",
            fix,
            code="repeats_almost_alike",
        )


def check_control_repeats(
    c: Collector,
    fovs: pd.DataFrame,
    control: Mapping[str, Any],
    pairing: Any,
    own: Mapping[Any, Any] | None = None,
) -> None:
    """Warn of the biological repeats without a control field. ``fovs`` is the paired working
    table (``_repeat_groups.paired_tables``): its conditions named by their IDs and its
    repeats by their confirmed repeat groups, so ``CTRL/rep1`` and ``DrugA/experiment_23`` of
    one repeat group are one repeat with its control, and two ``rep1`` folders of two repeat
    groups are two (ChatGPT review bx, B3). The control is the declaration as given (one
    label, or several controls pooled); never read from a folder label. With several controls,
    ``own`` names each condition's own, the one it is compared with
    (``_check_own_controls``, #732)."""
    if REPEAT_COLUMN not in fovs.columns or any(k not in fovs.columns for k in control):
        return
    if own is not None:
        _check_own_controls(c, fovs, own)
        return
    is_control = control_mask(fovs, control)
    with_control = set(fovs.loc[is_control, REPEAT_COLUMN])
    lacking = [r for r in fovs[REPEAT_COLUMN].drop_duplicates() if r not in with_control]
    if not lacking:
        return
    folders = [
        f"{group}: {'/'.join(str(part) for part in folder)}"
        for (_, group), folder in pairing.folders.items()
        if group in lacking and folder[1] is not None
    ]
    detail = f"repeats without {control_name(control)}: {_names(lacking)}" + (
        f" (folders, by repeat group: {'; '.join(folders)})." if folders else "."
    )
    if not set(fovs.loc[~is_control, REPEAT_COLUMN]) & with_control:
        # No repeat holds both a condition and its control: the design pairs nothing, and
        # leaving the repeats out would leave nothing (UNPAIRED).
        issue, fix = unpaired_check(len(lacking))
        c.warning(issue, detail, f"{fix} {DECLARE_UNPAIRED}", code=UNPAIRED)
        return
    c.warning(
        f"{count(len(lacking), 'repeat')} {'has' if len(lacking) == 1 else 'have'} no "
        f"control field.",
        detail,
        "Normalising to the control and comparing conditions work within a repeat; add "
        "the control to those repeats or leave them out.",
        code="repeats_without_control",
    )


def _check_own_controls(c: Collector, fovs: pd.DataFrame, own: Mapping[Any, Any]) -> None:
    """With several controls, warn of the repeats that hold a condition without its own
    control (``own``), as the report compares them, whatever other control is there (#732)."""
    repeats = fovs.groupby(CONDITION_COLUMN, sort=False)[REPEAT_COLUMN].agg(
        lambda held: list(dict.fromkeys(held))
    )
    lacking = {
        condition: [r for r in held if r not in repeats.get(own[condition], [])]
        for condition, held in repeats.items()
        if own.get(condition, condition) != condition
    }
    lacking = {condition: missing for condition, missing in lacking.items() if missing}
    if not lacking:
        return
    detail = "; ".join(
        f"{condition} without {own[condition]}: {_names(missing)}"
        for condition, missing in lacking.items()
    )
    if pairs_nothing_declared(fovs, None, dict(own)):
        without = {r for missing in lacking.values() for r in missing}
        issue, fix = unpaired_check(len(without), several=True)
        c.warning(issue, f"{detail}.", f"{fix} {DECLARE_UNPAIRED}", code=UNPAIRED)
        return
    c.warning(
        f"{count(len(lacking), 'condition')} {'has' if len(lacking) == 1 else 'have'} repeats "
        "without the control declared for it.",
        f"{detail}.",
        "Each condition is compared with its own control within a repeat; add that control to "
        "those repeats, or leave them out.",
        code="repeats_without_control",
    )


__all__ = ["check_control_repeats", "check_unpaired_design"]
