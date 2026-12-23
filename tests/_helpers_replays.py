"""Replays and reliability curves shared by the retrospective tests: constructed acquisitions
replayed against held-back fields, and curves made by hand."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from _helpers_retrospective import POPULATION
from scenarios import FEATURE_COLS, ORDER_COL, SCENARIOS

from morphocoverage import FixedFOVStrategy, ObjectiveConfig
from morphocoverage.benchmark import AcquisitionOrder
from morphocoverage.outcomes import RareStateDetected, RelativeMeanError
from morphocoverage.retrospective import (
    OutcomeCriterion,
    ReliabilityResult,
    replay_acquisitions,
    sampling_reliability,
)
from morphocoverage.retrospective.reliability import _curve_row


def _curve(preserved, stream=12, criterion="mean"):
    """A reliability result from {(plate, well): {k: preserved}}."""
    rows = []
    for (plate, well), by_k in preserved.items():
        for k, value in by_k.items():
            rows.append(
                {
                    "condition": "ctrl",
                    "plate": plate,
                    "well": well,
                    "criterion": criterion,
                    "fovs": k,
                    "preserved": value,
                    "stream_fovs": stream,
                }
            )
    curve = pd.DataFrame(rows)
    return ReliabilityResult(
        curve, pd.DataFrame(), ("condition", "plate", "well"), {"labels": {criterion: "the mean"}}
    )


def _make(n_fovs=20, per_fov=8, empty=(), seed=0, groups=(("A", "r1"),)):
    """Objects and FOVs, one analysis group per (condition, repeat), FOVs on a 5-wide grid."""
    rng = np.random.default_rng(seed)
    objects, fovs = [], []
    for condition, repeat in groups:
        for i in range(n_fovs):
            position = f"p{i:02d}"
            fovs.append(
                {
                    "condition": condition,
                    "biological_repeat": repeat,
                    "repeat_group": repeat,
                    "position_id": position,
                    "x": float(i % 5) * 100.0,
                    "y": float(i // 5) * 100.0,
                }
            )
            if i in empty:
                continue
            shift = rng.normal(0, 1)
            objects += [
                {
                    "condition": condition,
                    "biological_repeat": repeat,
                    "repeat_group": repeat,
                    "position_id": position,
                    "f": 10 + shift + rng.normal(0, 1),
                }
                for _ in range(per_fov)
            ]
    return pd.DataFrame(objects), pd.DataFrame(fovs)


def _plate_curve(preserved, stream=12, unit="plate"):
    """A reliability result from {(plate, well): {k: preserved}}, one criterion."""
    rows = [
        {
            "condition": "ctrl",
            unit: plate,
            "well": well,
            "criterion": "mean",
            "fovs": k,
            "preserved": value,
            "stream_fovs": stream,
        }
        for (plate, well), by_k in preserved.items()
        for k, value in by_k.items()
    ]
    return ReliabilityResult(pd.DataFrame(rows), pd.DataFrame(), ("condition", unit, "well"))


OBJECTIVE = ObjectiveConfig()


MEAN_OF_F = OutcomeCriterion(RelativeMeanError("f"), 0.02, "lower_is_better", "the mean within 2%")


RARE = OutcomeCriterion(RareStateDetected("rare", 1), 1.0, "higher_is_better", "the rare state")


FIX3 = FixedFOVStrategy(target_fovs=3)


GROUPS = ("condition", "biological_repeat", "technical_repeat")


def _tables(
    n_fovs=12,
    objs=5,
    seed=0,
    wells=("A1",),
    repeats=("R1",),
    rare_fovs=(),
    scale=1.0,
):
    """Objects and FOVs of one condition: repeats x wells x fields on a 4-wide grid."""
    rng = np.random.default_rng(seed)
    fov_rows, object_rows = [], []
    for repeat in repeats:
        for well in wells:
            for i in range(n_fovs):
                fid = f"ctrl_{repeat}_{well}_{i:02d}"
                base = {
                    "condition": "ctrl",
                    "biological_repeat": repeat,
                    "repeat_group": repeat,
                    "technical_repeat": well,
                }
                fov_rows.append(
                    {
                        **base,
                        "position_id": fid,
                        "order": i + 1,
                        "x": (i % 4) * 100.0,
                        "y": (i // 4) * 100.0,
                    }
                )
                object_rows += [
                    {
                        **base,
                        "position_id": fid,
                        "f": float(rng.normal(10.0, scale)),
                        "rare": bool(i in rare_fovs and j == 0),
                    }
                    for j in range(objs)
                ]
    return pd.DataFrame(object_rows), pd.DataFrame(fov_rows)


def _f_replay(objects, fovs, **kwargs):
    settings = {
        "feature_cols": ["f"],
        "strategies": [FIX3],
        "criteria": [MEAN_OF_F],
        "objective": OBJECTIVE,
        "reservoir_fraction": 0.3,
        "orders": [AcquisitionOrder.permuted(0)],
        "n_splits": 2,
        "fov_col": "position_id",
    }
    settings.update(kwargs)
    return replay_acquisitions(objects, fovs, **settings)


def _f_reliability(objects, fovs, **kwargs):
    settings = {
        "feature_cols": ["f"],
        "criteria": [MEAN_OF_F],
        "fov_counts": [2],
        "reservoir_fraction": 0.5,
        "n_splits": 3,
        "draws": 4,
        "fov_col": "position_id",
    }
    settings.update(kwargs)
    return sampling_reliability(objects, fovs, **settings)


def _repeat_curve(preserved, **extra):
    """A reliability result from {(repeat, well): {k: preserved}}, streams of 12 fields."""
    rows = [
        {
            "condition": "c",
            "biological_repeat": repeat,
            "repeat_group": repeat,
            "well": well,
            "criterion": "m",
            "fovs": k,
            "preserved": value,
            "stream_fovs": 12,
            **extra,
        }
        for (repeat, well), by_k in preserved.items()
        for k, value in by_k.items()
    ]
    return ReliabilityResult(
        pd.DataFrame(rows),
        pd.DataFrame(),
        ("condition", "biological_repeat", "well"),
        {"labels": {"m": "m"}},
    )


def _ninety_percent_result():
    """Two wells, each preserved in exactly 9 of 10 draws in each of 9 splits."""
    draws = pd.DataFrame(
        [
            {
                "condition": "c",
                "biological_repeat": "R1",
                "repeat_group": "R1",
                "technical_repeat": well,
                "split": split,
                "fovs": 4,
                "draw": draw,
                "criterion": "m",
                "value": 0.0,
                "status": "preserved" if draw < 9 else "not_preserved",
                "reservoir_fovs": 4,
                "stream_fovs": 8,
                "holdout": f"{well}-{split}",
            }
            for well in ("A1", "A2")
            for split in range(9)
            for draw in range(10)
        ]
    )
    curve = pd.DataFrame(
        [
            {**dict(zip(GROUPS, key, strict=True)), "criterion": "m", "fovs": 4, **_curve_row(runs)}
            for key, runs in draws.groupby(list(GROUPS))
        ]
    )
    return ReliabilityResult(curve, draws, GROUPS, {"labels": {"m": "the mean"}, "n_splits": 9})


def _full(result):
    """The full summary with its line breaks as spaces (the text is wrapped)."""
    return " ".join(result.summary(detail="full").split())


def _curve_with_ceiling(preserved, ceiling, stream=18):
    rows, ceilings = [], []
    for well, by_k in preserved.items():
        for k, value in by_k.items():
            rows.append(
                {
                    "condition": "ctrl",
                    "plate": "P1",
                    "well": well,
                    "criterion": "var",
                    "fovs": k,
                    "preserved": value,
                    "stream_fovs": stream,
                }
            )
        ceilings.append(
            {
                "condition": "ctrl",
                "plate": "P1",
                "well": well,
                "criterion": "var",
                "splits": 10,
                "defined_splits": 10,
                "whole_stream_preserved": ceiling[well],
                "stream_fovs": stream,
            }
        )
    return ReliabilityResult(
        pd.DataFrame(rows),
        pd.DataFrame(),
        ("condition", "plate", "well"),
        {"labels": {"var": "the variance within 10%"}},
        pd.DataFrame(ceilings),
    )


@pytest.fixture(scope="module")
def gradient_replay():
    built = SCENARIOS["neighbour_correlation"]()
    orders = [AcquisitionOrder.recorded(), AcquisitionOrder.permuted(0)] + [
        AcquisitionOrder.dispersed(s) for s in range(2)
    ]
    return replay_acquisitions(
        built.objects,
        built.fovs,
        feature_cols=list(FEATURE_COLS),
        strategies=[FixedFOVStrategy(4)],
        criteria=[
            OutcomeCriterion(
                RelativeMeanError("feature_a"), 0.05, "lower_is_better", "the mean within 5%"
            )
        ],
        objective=POPULATION,
        reservoir_fraction=0.35,
        orders=orders,
        acquisition_order_col=ORDER_COL,
        stage_cols=("stage_x", "stage_y"),
        n_splits=3,
    )


MEAN_OF_FEATURE_A = OutcomeCriterion(
    RelativeMeanError("feature_a"), 0.02, "lower_is_better", "the mean"
)


FIXED = [FixedFOVStrategy(3), FixedFOVStrategy(5)]


def _homogeneous_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    built = SCENARIOS["homogeneous"]()
    return built.objects, built.fovs


def _homogeneous_replay(**kwargs: object):
    objects, fovs = _homogeneous_tables()
    return replay_acquisitions(
        objects,
        fovs,
        feature_cols=list(FEATURE_COLS),
        strategies=FIXED,
        criteria=[MEAN_OF_FEATURE_A],
        objective=POPULATION,
        **kwargs,
    )
