"""The acquisition-order check of a live session (private; ``live_session`` uses it).

``live_session`` returns a ``_CheckedSession``: an ``OnlineSession`` that also
knows the setup's readout, acquisition-order column and stage columns, and
checks the fields of a group added so far (``order_check``) whenever
``LiveFolder`` or ``LiveTables`` builds a ``LiveUpdate``. The check reads only
those fields, so a replay of the same prefix gives the same check.

Shared-private: ``_CheckedSession``, ``_order_check`` and ``embedding_columns`` (what an
embedding-only Setup's session reads, or why it is refused) are used by ``workflows.live``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import pandas as pd

from .._style import rule_label
from ..metadata import CONDITION_COLUMN, REPEAT_COLUMN
from ..online import OnlineSession, _GroupSession
from ..order_check import OrderCheck, _order_ranks, _positions, check_acquisition_order
from ..results import StrategyResult
from ..strategies.base import SamplingStrategy
from ._feature_space import table_columns

if TYPE_CHECKING:
    from .sampling_plan import SamplingPlan
    from .setup import Setup


class _CheckedSession(OnlineSession):
    """An ``OnlineSession`` that can check the acquisition order of a group's fields so far,
    and runs ``watched`` rules beside those that decide. ``declared`` is what it was made from,
    for the record of a live folder."""

    def __init__(
        self,
        *,
        readout: str | None,
        acquisition_order_col: str | None,
        stage_cols: tuple[str, str] | None,
        strategies: Sequence[SamplingStrategy],
        watched: Sequence[SamplingStrategy] = (),
        declared: Setup | SamplingPlan | None = None,
        **session: Any,
    ) -> None:
        if not strategies:
            raise ValueError("a live session needs at least one rule that decides")
        for rule in watched:
            if rule.config_id in {decides.config_id for decides in strategies}:
                raise ValueError(
                    f"the rule {rule_label(rule)!r} already decides here: take it out of the "
                    "watched rules"
                )
        super().__init__(strategies=(*strategies, *watched), **session)
        self.n_deciding = len(strategies)
        self.watched_results: list[StrategyResult] = []
        self.declared = declared
        self.readout = readout
        self.acquisition_order_col = acquisition_order_col
        self.stage_cols = stage_cols

    def add_fov(
        self, observations: pd.DataFrame, fov_metadata: Mapping[str, Any] | pd.DataFrame
    ) -> list[StrategyResult]:
        """``OnlineSession.add_fov``: the results of the rules that decide; those of the watched
        rules are kept apart (``watched_results``), so nothing that reads an answer can take
        one for a decision."""
        results = super().add_fov(observations, fov_metadata)
        self.watched_results = results[self.n_deciding :]
        return results[: self.n_deciding]

    def repeats_seen(self, group: Mapping[str, Any]) -> int | None:
        """The biological repeats of ``group``'s condition with a field so far; ``None``
        when the groups do not name their repeat."""
        columns = self.group_cols or ()
        if REPEAT_COLUMN not in columns:
            return None
        rows = [dict(zip(columns, values, strict=True)) for values in self._groups]
        condition = group.get(CONDITION_COLUMN)
        return len({r[REPEAT_COLUMN] for r in rows if r.get(CONDITION_COLUMN) == condition})

    def order_check(self, group: Mapping[str, Any]) -> OrderCheck | None:
        """The check of ``group``'s fields added so far; ``None`` with neither column declared.

        A pure function of those fields, so a replay of the same prefix gives
        the same check (``check_acquisition_order`` on the prefix).
        """
        if not self._checks_order():
            return None
        added = self._groups.get(tuple(group.values()))
        if added is None:
            return None
        visible, _ = added.visible()
        return check_acquisition_order(
            visible,
            self.readout,
            order_col=self.acquisition_order_col,
            stage_cols=self.stage_cols,
        )

    def _checks_order(self) -> bool:
        """Whether there is an order or a stage column to check, and a readout to check it on (an
        embedding-only Setup has none)."""
        declared = self.acquisition_order_col is not None or self.stage_cols is not None
        return declared and self.readout is not None

    def _check_fields(self, group: _GroupSession) -> None:
        """Refuse, before the session keeps it, a field whose stage position or acquisition order
        the order check cannot read (text, a boolean, infinite), so that the corrected field can
        still be added (#464)."""
        if not self._checks_order():
            return
        _order_ranks(group.visible()[0].fovs, self.acquisition_order_col)
        if self.stage_cols is not None:  # its own row: beside numbers, True would read as 1
            _positions(group.newest.fovs, self.stage_cols)


def _order_check(session: OnlineSession, results: list[StrategyResult]) -> OrderCheck | None:
    """The order check of the group the latest field joined, when the session runs one."""
    if not isinstance(session, _CheckedSession) or not results:
        return None
    return session.order_check(results[0].group)


def embedding_columns(setup: Any, rules: tuple[Any, ...] | None) -> list[str] | None:
    """The columns a live session of an embedding-only Setup reads (owner, 2026-10-06): its
    tables' columns, with the rules it is given (``None`` for another Setup: its own
    columns); refused, with what to do, without rules (neither given nor the Setup's: no
    readout, or ``tolerances=()``) or the tables' columns. With the fingerprint and the rare
    phenotype the default objective is those two (``Setup.objective``, audit 8)."""
    if not rules and not setup.stopping_rules():
        why = "without a readout" if setup.readout is None else "with tolerances=()"
        raise ValueError(
            f"live_session needs stopping rules, and a Setup {why} has no default (the "
            "mean-precision rules read the readout's tolerance): pass rules=(...), for example "
            "a FOVBootstrapStrategy on the columns for the fingerprint or a "
            "RareIncidenceStrategy on the labelled phenotype, or declare the mean target"
        )
    if not setup.embedding_only:
        return None
    columns = table_columns(setup)
    if not columns:
        raise ValueError(
            "a Setup without a readout reads the other feature tables: declare their columns, "
            "Setup(feature_tables={name: columns}), and send them with each field"
        )
    return columns
