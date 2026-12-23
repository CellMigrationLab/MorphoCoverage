"""The exploratory screen of an unpaired design (private; ``_report_steps.comparisons``).

When the repeats pair by a valid ``repeat_group`` but no biological repeat holds both a
condition and its control (an unpaired design, as when each condition comes from different
patients: Spec warning ``W_REFERENCE_UNPAIRED``), the paired analyses compare nothing. The
owner decided on 12 December 2026 (#708, question 5) that the exploratory screen then runs as
it does when the repeats cannot be paired at all (decision 68, ``_pairing.screen_inputs``):
each condition against the control over the whole table, labelled exploratory, since it
describes the cells imaged (reproducibility needs biological repeats). Only
the paired t-test across repeats, which this design cannot run, is left out, and the
conditions' section says why with the code (``_pairing.screen_reason``). The tables and the
Setup the rest of the report reads are unchanged.

Shared-private: used by ``_report_steps``, ``retrospective`` and ``_html_tests``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pandas as pd

from .._condition_ids import PairingRefused
from .._statistics_roles import EXPLORATORY_SCREEN, REPRODUCIBILITY_ROLE
from .._too_few import ENOUGH_VALUES
from .._unpaired import UNPAIRED, unpaired_screen_reason
from .._unpaired_declared import DECLARE_UNPAIRED
from .._wording import UNPAIRED_KEY, column_word, unpaired_code
from ..metadata import REPEAT_COLUMN
from ..sampling_unit.reading_text import none_compared
from ._pairing import Paired, compared_inputs, paired_inputs, screen_inputs, screen_reason
from .setup import Setup


def unpaired_design(paired: Paired | None, compared: dict[str, Any]) -> PairingRefused | None:
    """The unpaired design, as the pairing's record the screen reads (its ``code``
    ``W_REFERENCE_UNPAIRED`` and why), when the repeats were paired by their groups but the
    contrast ``compared`` on them holds no condition beside its control in any repeat
    (``reading_text.none_compared``); else ``None``."""
    contrast = compared.get("contrast")
    if paired is None or paired.refused is not None or contrast is None:
        return None
    table = contrast.table
    if not len(table) or not none_compared(table):
        return None
    word = column_word(contrast.settings.get("repeat_col", REPEAT_COLUMN))
    reason = unpaired_screen_reason(contrast.settings.get("feature"), word)
    return PairingRefused(UNPAIRED, reason)


def unpaired_screen(
    paired: Paired,
    design: PairingRefused,
    tables: tuple[pd.DataFrame, pd.DataFrame, Setup],
    reasons: dict[str, str],
) -> tuple[pd.DataFrame, pd.DataFrame, Setup, str] | None:
    """The tables and the Setup of the screen of an unpaired ``design`` (``unpaired_design``),
    from the ``tables`` the report runs, as ``_pairing.screen_inputs`` gives them, with the
    conditions' reason set (``screen_reason``); ``None`` when the Setup given compares no
    condition."""
    screen = screen_inputs(paired._replace(refused=design), *tables)
    if screen is not None:
        reasons["conditions"] = screen_reason(design)
    return screen


def described_only(refused: PairingRefused) -> str:
    """The conditions' reason in place of ``_pairing.screen_reason`` when too few values left
    the screen run for no feature either, as with one animal per row; for an unpaired design,
    how to declare it (owner, 23 December 2026)."""
    declare = f" {DECLARE_UNPAIRED}" if refused.code == UNPAIRED else ""
    return (
        f"Described only ({refused.code}): the {EXPLORATORY_SCREEN} screen was not run, as it "
        f"needs {ENOUGH_VALUES}. The paired t-test on the biological repeat means, which "
        f"{REPRODUCIBILITY_ROLE}, was not run either: the biological repeats could not be "
        f"paired with the control.{declare} The reason: {refused}"
    )


def unpaired_said(results: Mapping[str, Any]) -> dict[str, str]:
    """The report's settings that record its conditions screened as an unpaired design
    (``UNPAIRED_KEY``: ``W_REFERENCE_UNPAIRED``), as ``_pairing.pairing_said`` records a
    pairing refused, so the page says the conditions were compared over the whole table;
    empty otherwise (a pairing refused records its own code)."""
    code = unpaired_code(getattr(results.get("contrast"), "settings", None))
    return {UNPAIRED_KEY: code} if code == UNPAIRED else {}


def report_inputs(
    objects: pd.DataFrame, fovs: pd.DataFrame, setup: Setup, settings: Any = None
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """The tables the report's comparisons read, with their validation arguments, as
    ``_pairing.compared_inputs`` gives them, and the screen's when the report's ``settings``
    say its conditions were screened as an unpaired design (``UNPAIRED_KEY``), so the page
    counts what the screen compared."""
    paired = paired_inputs(objects, fovs, setup)
    if paired.refused is None and unpaired_code(settings) == UNPAIRED:
        design = PairingRefused(UNPAIRED, unpaired_screen_reason(setup.readout))
        tables = (paired.objects, paired.fovs, paired.setup)
        screen = screen_inputs(paired._replace(refused=design), *tables)
        if screen is not None:
            return screen[0], screen[1], screen[2].common
    return compared_inputs(objects, fovs, setup)


__all__ = ["described_only", "report_inputs", "unpaired_design", "unpaired_said", "unpaired_screen"]
