"""The rule families a frontier scores: replayed decisions grouped by rule and setting, each
tied to the replay's own runs (re-exported by ``frontier``)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import pandas as pd

from ..policies import ThresholdPolicy, redecide
from ._run_identity import RUN_FINGERPRINT
from .replay import ReplayResult

_RUN = ["split", "order_id"]
FAMILY_COLUMNS = ("family", "setting")


def _run_keys(replay: ReplayResult) -> list[str]:
    return [*replay.group_cols, *_RUN]


def _with_streams(replay: ReplayResult, decisions: pd.DataFrame) -> pd.DataFrame:
    """Attach each run's stream and reservoir sizes and its fingerprint, for matching."""
    keys = _run_keys(replay)
    streams = replay.streams[[*keys, "order", "stream_fovs", "reservoir_fovs", RUN_FINGERPRINT]]
    columns = [*keys, "fovs", "decision", *FAMILY_COLUMNS]
    decided = decisions[columns].merge(streams, on=keys, how="left", validate="many_to_one")
    # A stream shorter than min_fovs holds no decision: the rule never stopped there, and all
    # of it was imaged. Its row says so, or the family would be scored on fewer runs than the
    # fixed rule it is compared with (#230).
    runs = pd.MultiIndex.from_frame(streams[keys])
    silent = streams[~runs.isin(pd.MultiIndex.from_frame(decisions[keys]))]
    if not len(silent):
        return decided
    settings = decided[list(FAMILY_COLUMNS)].drop_duplicates()
    never = silent.merge(settings, how="cross").assign(decision=None)
    never["fovs"] = never["stream_fovs"]
    return pd.concat([decided, never[decided.columns]], ignore_index=True)


def _check_runs(
    decisions: pd.DataFrame, keys: list[str], fingerprints: Mapping[tuple, str]
) -> None:
    """Every run a family was decided on must be the replay's run: same typed fields, same order."""
    if RUN_FINGERPRINT not in decisions.columns:
        raise ValueError(
            "this family carries no run fingerprint; build it with family() or sweep() "
            "from the replay being scored"
        )
    runs = decisions[[*keys, RUN_FINGERPRINT]].drop_duplicates()
    for _, row in runs.iterrows():
        run = tuple(row[k] for k in keys)
        if fingerprints.get(run) != row[RUN_FINGERPRINT]:
            raise ValueError(
                f"family {sorted(decisions['family'].unique())} was decided on another "
                f"acquisition than the scored replay's at run {run} (its stream, held-back "
                "fields or order differ, whatever the seeds and sizes)"
            )


def _check_every_run(rows: Sequence[Mapping[str, Any]], n_runs: int) -> None:
    """Every setting of a family is scored on every run of the replay, as the fixed rule is:
    a family with runs taken out would be compared with it on other fields (#230)."""
    scored = pd.DataFrame(rows).groupby(list(FAMILY_COLUMNS), sort=False).size()
    short = scored[scored < n_runs]
    if len(short):
        name, setting = short.index[0]
        raise ValueError(
            f"family {name!r} at setting {setting} covers {short.iloc[0]} of the replay's "
            f"{n_runs} runs; score the whole family that family() or sweep() returned"
        )


def family(replay: ReplayResult, name: str, settings: Mapping[str, Any]) -> pd.DataFrame:
    """Decisions of replayed strategies as one family: ``settings`` maps config_id to setting."""
    if not isinstance(replay, ReplayResult):
        raise TypeError("replay must be a ReplayResult")
    if not settings:
        raise ValueError("a family needs at least one configuration")
    missing = set(settings) - set(replay.decisions["config_id"])
    if missing:
        raise ValueError(f"configurations not in the replay: {sorted(missing)}")
    # Two rules at one setting would merge into one that stops at the earlier stop.
    shared = pd.Series(list(settings.values()), dtype=object)
    if shared.duplicated().any():
        raise ValueError(f"settings must differ between configurations: {settings}")
    rows = replay.decisions[replay.decisions["config_id"].isin(list(settings))].copy()
    rows["family"] = name
    rows["setting"] = rows["config_id"].map(dict(settings))
    return _with_streams(replay, rows)


def sweep(
    replay: ReplayResult,
    *,
    config_id: str,
    quantity: str,
    thresholds: Sequence[float],
    name: str,
) -> pd.DataFrame:
    """One configuration's stored evidence re-decided at each threshold, as one family.

    Each stored ``StrategyResult`` is re-decided with ``ThresholdPolicy(quantity,
    threshold)``; ``redecide`` equals running the same estimators with that
    policy, so no estimator is run again.
    """
    if not isinstance(replay, ReplayResult):
        raise TypeError("replay must be a ReplayResult")
    if "result" not in replay.decisions.columns:
        raise ValueError("the replay kept no results; run it with keep_results=True")
    thresholds = list(thresholds)
    if not thresholds:
        raise ValueError("give at least one threshold")
    rows = replay.decisions[replay.decisions["config_id"] == config_id]
    if rows.empty:
        raise ValueError(f"configuration {config_id!r} is not in the replay")
    parts = []
    for threshold in thresholds:
        policy = ThresholdPolicy(quantity, threshold)
        decided = rows.drop(columns=["result"]).copy()
        decisions = []
        for result in rows["result"]:
            outcome = redecide(result, [policy], name=name).rule_decision
            decisions.append(None if outcome is None else outcome.value)
        decided["decision"] = decisions
        decided["family"] = name
        decided["setting"] = float(threshold)
        parts.append(decided)
    return _with_streams(replay, pd.concat(parts, ignore_index=True))
