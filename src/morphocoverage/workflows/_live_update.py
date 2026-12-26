"""One update of a live session and its printing (private, split out of ``workflows.live``).

Shared-private: re-exported by ``workflows.live``, where they are imported from.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..online import OnlineSession
from ..order_check import OrderCheck
from ..results import StrategyResult
from ._live_order import _CheckedSession, _order_check
from ._live_repeats import RepeatState
from ._live_text import live_summary


@dataclass(frozen=True)
class LiveUpdate:
    """One field added to the session: its metadata, object count and the rules' results.

    ``order_check`` is the acquisition-order check of the field's group so far
    (``live_session``), or ``None`` when none was run. ``results`` are the rules that decide
    and ``watched`` those only shown. ``_repeats`` holds the biological repeats of the field's
    condition so far and the answer for its whole repeat (``None``: no ``live_session``).
    ``rule_changes`` holds, for each change of the rules that decide in this live folder, the
    number of fields already seen. ``min_fovs`` is the number of fields before a rule may say
    "enough" (``None``: no ``live_session``).
    """

    fov_metadata: dict[str, Any]
    n_objects: int
    results: list[StrategyResult]
    read_seconds: float
    pending_objects: int = 0
    observation_unit: str = "object"
    order_check: OrderCheck | None = None
    watched: list[StrategyResult] = field(default_factory=list)
    _repeats: RepeatState | None = None
    rule_changes: tuple[int, ...] = ()
    min_fovs: int | None = None

    def summary(self, detail: str = "short") -> str:
        """The field's block of the live view: ``"short"`` (the default) or ``"full"``.

        Short: ``✅ field 8 · MOCK · repeat 1A · B6 — enough in this well, repeat 1 of 3: ...``
        (``stop, repeat 3 of 3: ...`` once every planned repeat was seen and is enough;
        ``⏳ continue: ...`` while a target is not yet met, with what it still
        needs), the answer for the whole repeat, the field's counts,
        one table of the rules (each one's verdict, evidence and threshold), and at a stop
        what it rests on (the order check's caution, or the assumption that the fields are
        a random sample of the well's positions), each caveat once. Full: every rule's
        ``StrategyResult.explain`` line and every entry of ``decision_view``,
        one per line with its marker (``workflows._live_text``). A pure function
        of the update.
        """
        return live_summary(self, detail)


def live_update(
    session: OnlineSession,
    fov_metadata: dict[str, Any],
    n_objects: int,
    results: list[StrategyResult],
    read_seconds: float,
    *,
    pending: int = 0,
    rule_changes: tuple[int, ...] = (),
) -> LiveUpdate:
    """The update of the field ``session`` has just added."""
    checked = session if isinstance(session, _CheckedSession) else None
    return LiveUpdate(
        fov_metadata,
        n_objects,
        results,
        read_seconds,
        pending,
        session.observation_unit,
        _order_check(session, results),
        [] if checked is None else checked.watched_results,
        None if checked is None or not results else checked.repeat_state,
        rule_changes,
        None if checked is None else checked.min_fovs,
    )


def print_update(update: LiveUpdate, detail: str = "short") -> None:
    """Print one update's summary (the default ``on_update`` of ``watch``; ``detail`` as
    ``LiveUpdate.summary``)."""
    print(update.summary(detail), flush=True)


__all__ = ["LiveUpdate", "live_update", "print_update"]
