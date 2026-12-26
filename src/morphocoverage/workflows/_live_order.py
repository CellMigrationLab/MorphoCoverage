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

import warnings
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import pandas as pd

from .._input_traps import caller_stacklevel
from .._stopping_settings import MIN_FOVS, counting_problem
from .._style import rule_label
from .._wording import listing
from ..metadata import REPEAT_COLUMN
from ..online import OnlineSession, _GroupSession
from ..order_check import OrderCheck, _order_ranks, _positions, check_acquisition_order
from ..results import StrategyResult
from ..strategies.base import SamplingStrategy
from ._feature_space import table_columns
from ._live_minimum import held
from ._live_repeats import Repeats, RepeatState, pooled_words
from ._watched_rules import WatchedRules

if TYPE_CHECKING:
    from .sampling_plan import SamplingPlan
    from .setup import Setup


class _CheckedSession(OnlineSession):
    """An ``OnlineSession`` that can check the acquisition order of a group's fields so far,
    and runs ``watched`` rules beside those that decide. ``planned_repeats`` is the number of
    biological repeats the user plans (``_live_repeats``), ``min_fovs`` the fields of a group
    before a rule may say "enough" (``_live_minimum``); ``declared`` is what the session was
    made from, for the record of a live folder."""

    def __init__(
        self,
        *,
        readout: str | None,
        acquisition_order_col: str | None,
        stage_cols: tuple[str, str] | None,
        strategies: Sequence[SamplingStrategy],
        watched: Sequence[SamplingStrategy] = (),
        planned_repeats: int | None = None,
        min_fovs: int = MIN_FOVS,
        declared: Setup | SamplingPlan | None = None,
        **session: Any,
    ) -> None:
        if not strategies:
            raise ValueError("a live session needs at least one rule that decides")
        problem = counting_problem(strategies)
        if problem is not None:
            raise ValueError(
                f"the rule {problem}. Give it as Setup(watched_rules=(...)): it is then shown and "
                "recorded; a replay (optimise, benchmark) compares every rule"
            )
        for rule in watched:
            if rule.config_id in {decides.config_id for decides in strategies}:
                raise ValueError(
                    f"the rule {rule_label(rule)!r} already decides here: take it out of the "
                    "watched rules"
                )
        super().__init__(strategies=strategies, **session)
        _refuse_unread_features(self.strategies, self.feature_cols)
        self.watched = WatchedRules(watched, self.objective)
        self.watched_results: list[StrategyResult] = []
        self.repeats = Repeats(self.strategies, self.objective, planned_repeats, min_fovs)
        self.min_fovs = min_fovs
        self.repeat_state: RepeatState | None = None
        self._pooling_said = False
        self.declared = declared
        self.readout = readout
        self.acquisition_order_col = acquisition_order_col
        self.stage_cols = stage_cols

    def add_fov(
        self, observations: pd.DataFrame, fov_metadata: Mapping[str, Any] | pd.DataFrame
    ) -> list[StrategyResult]:
        """``OnlineSession.add_fov``: the results of the rules that decide, none of them "enough"
        before ``min_fovs`` fields (``_live_minimum``). Once they have the
        field, the watched rules read it (``watched_results``): nothing that reads an answer can
        take one for a decision, and none can refuse the field. ``repeat_state`` then holds the
        biological repeats of its condition; a second one in one group is warned of, once."""
        metadata = self._metadata_frame(fov_metadata)
        if not self._groups:
            objects = self._as_observations(observations)
            _refuse_missing_columns(self.strategies, objects, metadata)
            named = REPEAT_COLUMN in metadata.columns or REPEAT_COLUMN in objects.columns
            if self.repeats.planned is not None and not named:
                raise ValueError(
                    f"planned_repeats counts biological repeats, and the first field has no "
                    f"{REPEAT_COLUMN} column: add it to every field, or leave planned_repeats out"
                )
        results = held(super().add_fov(observations, fov_metadata), self.min_fovs)
        group = self._groups[tuple(results[0].group.values())]
        self.watched_results = held(self.watched.judge(group, results[0]), self.min_fovs)
        state = self.repeats.add(group, results, metadata.iloc[0].to_dict())
        self.repeat_state = state
        if state.pooled and state.seen > 1 and not self._pooling_said:
            self._pooling_said = True
            warnings.warn(pooled_words(state), UserWarning, stacklevel=caller_stacklevel())
        return results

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


def _refuse_unread_features(rules: Sequence[SamplingStrategy], feature_cols: Sequence[str]) -> None:
    """Refuse, before any field, a deciding rule on a feature the session does not read."""
    for rule in rules:
        named = getattr(rule, "features", None) or [getattr(rule, "feature", None)]
        unread = [name for name in named if name is not None and name not in feature_cols]
        if unread:
            raise ValueError(
                f"the rule {rule_label(rule)!r} needs the feature {unread[0]!r}, and this session "
                f"reads only {listing(list(feature_cols), 6)}: name one of these, or declare the "
                "feature in Setup(features=(...))"
            )


def _refuse_missing_columns(
    rules: Sequence[SamplingStrategy], objects: pd.DataFrame, fov: pd.DataFrame
) -> None:
    """Refuse, at the first field (the columns are not known before it), a deciding rule whose
    column the tables do not have. The label is looked for in a field with observations."""
    tables = [(fov, "the fields' metadata", ("area_col", "order_col", "block_col"))]
    if len(objects):
        tables.append((objects, "the observations", ("label_col",)))
    for rule in rules:
        for table, where, settings in tables:
            for setting in settings:
                column = getattr(rule, setting, None)
                if column is not None and column not in table.columns:
                    raise ValueError(
                        f"the rule {rule_label(rule)!r} needs the column {column!r} "
                        f"({setting}) in {where}, and the first field does not have it: add it "
                        "to every field, or start a new session with another rule"
                    )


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
