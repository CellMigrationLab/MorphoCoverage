"""The statistics consolidation (ADR 0014 S2) measured against 0.2.0: every value it moves.

Runs a fixed set of seeded synthetic datasets and one frozen lab dataset through the public
tests whose arithmetic the consolidation touched, once with the package of each of two
clean Git worktrees, and lists every output leaf that differs, each with the reviewed reason
for that exact row (``statistics_0_2_0_reasons.json``)::

    git worktree add --detach ../coverage-0.2.0 3173588468f90c3d8289a7e0a57c140d7d8e817a
    git worktree add --detach ../coverage-head <head commit>
    python tools/compare_statistics_0_2_0.py compare \\
        --base ../coverage-0.2.0 --base-commit 3173588468f90c3d8289a7e0a57c140d7d8e817a \\
        --head ../coverage-head --head-commit <head commit>

``compare`` runs each side in its own process (``run``) with ``PYTHONPATH=<worktree>/src``,
one BLAS thread and ``PYTHONHASHSEED=0``, then ``diff``. It refuses unproven provenance: a
run fails unless the imported package lies inside the worktree it was given, the worktree's
``HEAD`` is the expected commit and its tree is clean; ``diff`` fails unless both runs
recorded the same Python, the same version of every installed distribution (MorphoCoverage
aside) and the same thread and BLAS set-up. Each raw record is written to
``data/reference/statistics_0_2_0_{base,head}.json`` with its commit, module path, Python,
dependency versions and thread/BLAS information; the summary,
``statistics_0_2_0_comparison.json``, holds their SHA-256 (and the lab tables' in each record).

It fails loudly on bad input: a requested column that is missing, a duplicate row key, any
exception (recorded in the run, refused by ``diff`` even when both sides raise the same one),
a row or column on one side only, and a change of missingness or of type that no reviewed
reason lists. Values are compared with their Python type (``float64`` is not ``float``,
``bool_`` not ``bool``). A changed leaf passes only when the reasons file lists that leaf
with the same before and after values; a listed leaf that did not change is refused too.

Routes, per dataset (``DATASETS``): ``feature_discovery``, ``feature_ranking``,
``condition_contrast`` (their columns in ``COLUMNS``), ``contrast_cells.cell_randomization``
on every observation of a side (d, p), the balanced permutation test
(``contrast_cells.balanced_draws``, raw and normalised: d, p) and the label check
(``workflows._label_control.label_control``: the separation d). Only names that exist at
0.2.0 are called.

``exact`` writes ``statistics_0_2_0_exact.json`` (``compare`` writes it too): the field-level
p of every ``feature_ranking`` row whose assignments are enumerated, recomputed without the
package in exact rational arithmetic (``EXACT``; ChatGPT review bo, blocker 3), with the
tool's hash, the lab tables' hashes and the Python, NumPy and pandas that drew the datasets.
``diff`` requires the head's field-level p (``feature_ranking`` and ``condition_contrast``) to
equal it, or to be withheld as numerically unresolved (status unresolved, adjusted p and gate
withheld too), and records how the base fared. It refuses a reference that omits a row the
frozen datasets enumerate (``exact_keys``, the rule alone) or a row the head record
enumerated, holds a row beyond them, or was made with another tool, lab tables, rules,
Python, platform, NumPy or pandas than the two records (ChatGPT review bs, blocker 3).

``translated`` (with one package on ``PYTHONPATH``) prints the field-level p of the
near-constant rows that changed, on the values as stored and on the values less their level
(``LEVELS``), the check behind the reasons file's ``field_tie_allowance``; and the cell-level
p of ``CELL_LEVELS`` the same way, the check behind ``cell_observed_sums``.

This measures the selected output leaves of these routes, booleans and status strings
included; it is not every number every public route produces.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "data" / "reference"
REASONS = REFERENCE / "statistics_0_2_0_reasons.json"
LAB = ROOT / "data" / "lab" / "cct8_cdm_morphology"
BASE_COMMIT = "3173588468f90c3d8289a7e0a57c140d7d8e817a"
REPEATS = ("r1", "r2", "r3")
N_PERMUTATIONS = 499
# The thread set-up both runs get (BLAS threads change the order of sums).
THREADS = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "BLIS_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "PYTHONHASHSEED": "0",
}
COLUMNS = {
    "feature_discovery": [
        "d",
        "p_cells",
        "q_cells",
        "passes",
        "normalised",
        "balanced",
        "permutations",
        "p_paired",
        "q_paired",
        "p_paired_raw",
        "q_paired_raw",
        "confirmed",
        "q_screen",
        "d_repeat_mean",
        "d_repeat_min",
        "d_repeat_max",
        "status",
    ],
    "feature_ranking": [
        "d_fields",
        "p_value",
        "p_exact",
        "p_floor",
        "q_value",
        "passes_gate",
        "status",
    ],
    "condition_contrast": [
        "d_objects",
        "d_fields",
        "p_value",
        "p_bonferroni",
        "p_exact",
        "p_floor",
        "status",
    ],
}


class Dataset(NamedTuple):
    objects: pd.DataFrame
    fovs: pd.DataFrame
    features: list[str]
    control: str
    treated: list[str]


def _table(
    seed: int,
    features: dict[str, Callable[[np.random.Generator, str, str, int], np.ndarray]],
    cells: dict[str, int] | None = None,
    fields: int = 6,
) -> Dataset:
    """``fields`` fields per condition (ctrl, drug) and repeat, ``cells[repeat]`` cells a field
    (8), each feature drawn by ``features[name](rng, condition, repeat, n)``; a label ``lab``
    on about one cell in eight."""
    rng = np.random.default_rng(seed)
    rows = []
    for repeat in REPEATS:
        for condition in ("ctrl", "drug"):
            for field in range(fields):
                n = (cells or {}).get(repeat, 8)
                block = pd.DataFrame(
                    {name: draw(rng, condition, repeat, n) for name, draw in features.items()}
                )
                block["condition"] = condition
                block["biological_repeat"] = repeat
                block["repeat_group"] = repeat
                block["position_id"] = f"{condition}-{repeat}-{field}"
                block["lab"] = rng.random(n) < 0.125
                rows.append(block)
    objects = pd.concat(rows, ignore_index=True)
    fovs = objects[["condition", "biological_repeat", "repeat_group", "position_id"]]
    return Dataset(
        objects, fovs.drop_duplicates().reset_index(drop=True), list(features), "ctrl", ["drug"]
    )


def _normal(level: float, effect: float, sd: float = 1.0) -> Callable:
    def draw(rng: np.random.Generator, condition: str, repeat: str, n: int) -> np.ndarray:
        gain = {"r1": 1.0, "r2": 1.1, "r3": 0.95}[repeat]
        return level + gain * rng.normal(effect if condition == "drug" else 0.0, sd, n)

    return draw


def _poisson(rate: float, effect: float) -> Callable:
    def draw(rng: np.random.Generator, condition: str, repeat: str, n: int) -> np.ndarray:
        return rng.poisson(rate + (effect if condition == "drug" else 0.0), n).astype(float)

    return draw


def _constant_with_rare(value: float, rare: float, share: float) -> Callable:
    """``value`` everywhere but about ``share`` of the drug's cells, which hold ``rare``."""

    def draw(rng: np.random.Generator, condition: str, repeat: str, n: int) -> np.ndarray:
        out = np.full(n, value)
        if condition == "drug":
            out[rng.random(n) < share] = rare
        return out

    return draw


def _near_constant(level: float, relative: float, effect: float = 0.0) -> Callable:
    """``level`` with a spread of ``relative`` of it, the drug shifted ``effect`` spreads."""

    def draw(rng: np.random.Generator, condition: str, repeat: str, n: int) -> np.ndarray:
        shift = effect if condition == "drug" else 0.0
        return level * (1 + relative * rng.normal(shift, 1.0, size=n))

    return draw


def _near_constant_with_outliers(relative: float, share: float) -> Callable:
    """Values of 1 with a spread of ``relative``; in the drug's repeat r3 about ``share`` of
    them replaced by 1001 or -999 in turn (their mean stays near 1), which a balanced draw
    from the larger repeat mostly leaves out."""

    def draw(rng: np.random.Generator, condition: str, repeat: str, n: int) -> np.ndarray:
        out = 1 + relative * rng.normal(size=n)
        if condition == "drug" and repeat == "r3":
            where = np.flatnonzero(rng.random(n) < share)
            out[where] = np.resize([1001.0, -999.0], len(where))
        return out

    return draw


def _with_missing(inner: Callable, share: float) -> Callable:
    def draw(rng: np.random.Generator, condition: str, repeat: str, n: int) -> np.ndarray:
        out = inner(rng, condition, repeat, n)
        out[rng.random(n) < share] = np.nan
        return out

    return draw


def _missing_in(inner: Callable, condition: str, repeat: str) -> Callable:
    """``inner``, every value of ``condition`` in ``repeat`` missing (a repeat-scale NaN)."""

    def draw(rng: np.random.Generator, side: str, at: str, n: int) -> np.ndarray:
        out = inner(rng, side, at, n)
        return np.full(n, np.nan) if (side, at) == (condition, repeat) else out

    return draw


def _cancelling(effect: float) -> Callable:
    """In repeat r1 the control's values of both signs whose mean is rounding noise of zero
    (1.9e-17 > 0 over the repeat's 48), ordinary positive values elsewhere."""

    def draw(rng: np.random.Generator, condition: str, repeat: str, n: int) -> np.ndarray:
        if condition == "ctrl" and repeat == "r1":
            return np.resize([0.3, -0.1, -0.2, 0.6, -0.4, -0.2, 0.1, -0.1], n)
        return 1.0 + rng.normal(effect if condition == "drug" else 0.0, 0.3, n)

    return draw


def _ties() -> Dataset:
    """The D4 cases of review bl: the drug's values a copy of the control's, field by field,
    in the same order (an exact zero d) or reversed (tenths: a d of rounding noise, shuffles
    of exactly zero), and near-constant values with an offset."""
    data = _table(
        10,
        {
            "zero_d": _normal(3, 0.0),
            "noise_d_tenths": _poisson(2.0, 0.0),
            "near_1e_12_offset_1e3": _near_constant(1e3, 3e-12),
            "near_1e_12_offset_1e6_effect": _near_constant(1e6, 3e-12, 1.0),
        },
    )
    objects = data.objects
    objects["noise_d_tenths"] *= 0.1
    for repeat in REPEATS:
        for field in range(6):
            ctrl = objects["position_id"] == f"ctrl-{repeat}-{field}"
            drug = objects["position_id"] == f"drug-{repeat}-{field}"
            objects.loc[drug, "zero_d"] = objects.loc[ctrl, "zero_d"].to_numpy()
            tenths = objects.loc[ctrl, "noise_d_tenths"].to_numpy()[::-1]
            objects.loc[drug, "noise_d_tenths"] = tenths
    return data


def _lab() -> Dataset:
    """``data/lab/cct8_cdm_morphology`` (JCS 2026 Fig. 5D-E, CC BY 4.0) as stored: 174 cells,
    one a field, siCCT8#5 and siCCT8#8 against siCTRL in 3 repeats; its card's features; a
    seeded label on about one cell in eight for the label check."""
    objects = pd.read_csv(LAB / "objects.csv.gz")
    fovs = pd.read_csv(LAB / "fovs.csv.gz")
    for table in (objects, fovs):
        table["repeat_group"] = table["biological_repeat"]
    objects["lab"] = np.random.default_rng(12).random(len(objects)) < 0.125
    features = ["Area", "Perim.", "Major", "Minor", "Circ.", "Feret", "MinFeret", "AR"]
    features += ["Round", "Solidity"]
    return Dataset(objects, fovs, features, "siCTRL", ["siCCT8#5", "siCCT8#8"])


DATASETS: dict[str, Callable[[], Dataset]] = {
    "ordinary": lambda: _table(
        1, {"a": _normal(10, 0.4), "b": _normal(5, 0.0), "g": _normal(-2, 0.3)}
    ),
    "offset_1e3": lambda: _table(2, {"a": _normal(1e3, 0.4), "b": _normal(1e3, 0.0)}),
    "offset_1e6": lambda: _table(3, {"a": _normal(1e6, 0.4), "b": _normal(1e6, 0.0)}),
    "poisson_few_valued": lambda: _table(4, {"p1": _poisson(0.3, 0.2), "p2": _poisson(1.5, 0.5)}),
    "near_constant": lambda: _table(
        5,
        {
            "rare_counts": _constant_with_rare(0.0, 3.0, 0.05),
            "constant_0_1": _constant_with_rare(0.1, 0.1, 0.0),
            "near_1e_12": _near_constant(1.0, 3e-12),
            "a": _normal(10, 0.4),
        },
    ),
    "nan_containing": lambda: _table(
        6, {"a": _with_missing(_normal(10, 0.4), 0.1), "b": _with_missing(_poisson(2, 0.4), 0.2)}
    ),
    "unequal_repeats": lambda: _table(
        7,
        {"a": _normal(10, 0.3), "rare_counts": _constant_with_rare(0.0, 5.0, 0.1)},
        cells={"r1": 4, "r2": 8, "r3": 20},
    ),
    "omitted_outliers": lambda: _table(
        9,
        {"near": _near_constant_with_outliers(3e-12, 0.02), "a": _normal(10, 0.3)},
        cells={"r1": 4, "r2": 8, "r3": 20},
    ),
    "control_cancellation": lambda: _table(8, {"x": _cancelling(0.4), "a": _normal(4, 0.3)}),
    "d4_ties": _ties,
    "repeat_nans": lambda: _table(
        11,
        {
            "drug_r2_missing": _missing_in(_normal(10, 0.4), "drug", "r2"),
            "ctrl_r3_missing": _missing_in(_normal(4, 0.3), "ctrl", "r3"),
            "a": _normal(10, 0.4),
        },
    ),
    # effects from 0.05 to 0.3 SD in unequal repeats: p and q on both sides of 0.05
    "gate_crossing": lambda: _table(
        13,
        {f"e{round(100 * e):02d}": _normal(10, e) for e in (0.05, 0.1, 0.15, 0.2, 0.25, 0.3)},
        cells={"r1": 6, "r2": 10, "r3": 14},
    ),
    # few cells (one field a repeat, 1 to 3 cells) at a level of 1e6: the cell-level test's
    # observed |d| now comes from its shuffles' centred sums (review F2 of #679)
    "small_n_offset_1e6": lambda: _table(
        34,
        {"a": _normal(1e6, 1.0), "b": _normal(1e6, 0.0)},
        cells={"r1": 1, "r2": 2, "r3": 3},
        fields=1,
    ),
    "lab_cct8_cdm_morphology": _lab,
}


def _typed(value: Any) -> list[Any]:
    """``[type name, JSON value]``: the float exactly, NaN and infinities as strings; any
    other type is refused rather than written as text."""
    kind = type(value).__name__
    if value is None or value is pd.NA:
        return [kind, None]
    if isinstance(value, (bool, np.bool_)):
        return [kind, bool(value)]
    if isinstance(value, (int, np.integer)):
        return [kind, int(value)]
    if isinstance(value, (float, np.floating)):
        value = float(value)
        return [kind, value if np.isfinite(value) else repr(value)]
    if isinstance(value, str):
        return [kind, value]
    raise TypeError(f"an output of type {kind} is not compared: {value!r}")


def _missing(leaf: list[Any]) -> bool:
    return leaf[1] is None or leaf[1] == "nan"


def _rows(table: pd.DataFrame, keys: list[str], columns: list[str]) -> dict[str, Any]:
    """Each row's ``columns``, by its ``keys`` joined with ``|``: a missing column or a
    duplicate key raises."""
    absent = [c for c in [*keys, *columns] if c not in table.columns]
    if absent:
        raise KeyError(f"required columns missing: {absent}")
    out: dict[str, Any] = {}
    for row in table.to_dict("records"):
        key = "|".join(str(row[k]) for k in keys)
        if key in out:
            raise ValueError(f"duplicate row key {key!r}")
        out[key] = {c: _typed(row[c]) for c in columns}
    return out


def _sides(data: Dataset, feature: str, condition: str) -> tuple[list, list]:
    """Per repeat, ``condition``'s and the control's finite values of ``feature``."""
    objects = data.objects
    repeats = sorted(objects["biological_repeat"].unique(), key=str)
    sides = []
    for side in (condition, data.control):
        sides.append(
            [
                objects.loc[
                    (objects["condition"] == side) & (objects["biological_repeat"] == r), feature
                ]
                .dropna()
                .to_numpy(float)
                for r in repeats
            ]
        )
    return sides[0], sides[1]


def _guarded(compute: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    """``compute()``, or its exception recorded as an ``error`` leaf (which ``diff``
    refuses: no exception is an expected output here)."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return compute()
    except Exception as error:  # noqa: BLE001 - recorded, then refused by run and diff
        return {"error": {"error": ["error", f"{type(error).__name__}: {error}"]}}


def _engines(data: Dataset) -> tuple[dict[str, Any], dict[str, Any]]:
    """The cell-level and balanced tests per feature and treated condition."""
    from morphocoverage.sampling_unit import contrast_cells

    cells: dict[str, Any] = {}
    balanced: dict[str, Any] = {}
    for feature in data.features:
        for condition in data.treated:
            treated, control = _sides(data, feature, condition)

            def randomization(t: list = treated, c: list = control) -> dict[str, Any]:
                d, p = contrast_cells.cell_randomization(
                    np.concatenate(t), np.concatenate(c), N_PERMUTATIONS, np.random.default_rng(0)
                )
                return {"": {"d": _typed(d), "p": _typed(p)}}

            for key, value in _guarded(randomization).items():
                cells[f"{feature}|{condition}{'|' + key if key else ''}"] = value
            for normalise in (False, True):

                def draws(t: list = treated, c: list = control, n: bool = normalise) -> dict:
                    d, p = contrast_cells.balanced_draws(t, c, np.random.default_rng(0), n)[:2]
                    return {"": {"d": _typed(d), "p": _typed(p)}}

                scale = "normalised" if normalise else "raw"
                for key, value in _guarded(draws).items():
                    balanced[f"{feature}|{condition}|{scale}{'|' + key if key else ''}"] = value
    return cells, balanced


def _label(data: Dataset) -> dict[str, Any]:
    from morphocoverage import RareTarget
    from morphocoverage.workflows import Setup
    from morphocoverage.workflows._label_control import label_control

    rare = RareTarget(
        object_prevalence=0.125, detection_probability=0.95, min_fov_occurrences=1, phenotype="p"
    )
    setup = Setup(
        readout=data.features[0],
        features=tuple(data.features),
        rare=rare,
        rare_label="lab",
        observation_unit="cell",
    )
    check = label_control(data.objects, data.fovs, setup)
    return {f: {"d": _typed(check.separation.get(f, np.nan))} for f in data.features}


def run_dataset(name: str) -> dict[str, Any]:
    """Every route's selected outputs on dataset ``name``."""
    from morphocoverage.sampling_unit import (
        condition_contrast,
        feature_discovery,
        feature_ranking,
    )

    data = DATASETS[name]()
    objects, fovs, features = data.objects, data.fovs, data.features
    common = {
        "control": {"condition": data.control},
        "observation_unit": "cell",
        "random_state": 0,
    }
    out: dict[str, Any] = {}
    out["feature_discovery"] = _guarded(
        lambda: _rows(
            feature_discovery(
                objects, fovs, features=features, n_permutations=N_PERMUTATIONS, **common
            ).tests,
            ["feature", "condition"],
            COLUMNS["feature_discovery"],
        )
    )
    out["feature_ranking"] = _guarded(
        lambda: _rows(
            feature_ranking(
                objects,
                fovs,
                features=features,
                n_permutations=N_PERMUTATIONS,
                fields_independent=True,
                **common,
            ).tests,
            ["feature", "biological_repeat", "condition"],
            COLUMNS["feature_ranking"],
        )
    )
    contrast: dict[str, Any] = {}
    for feature in features:
        rows = _guarded(
            lambda feature=feature: _rows(
                condition_contrast(
                    objects,
                    fovs,
                    feature=feature,
                    n_permutations=N_PERMUTATIONS,
                    n_draws=20,
                    object_counts=(10,),
                    fields_independent=True,
                    cell_test=False,
                    **common,
                ).table,
                ["biological_repeat", "condition"],
                COLUMNS["condition_contrast"],
            )
        )
        contrast |= {f"{feature}|{key}": value for key, value in rows.items()}
    out["condition_contrast"] = contrast
    out["cell_randomization"], out["balanced"] = _engines(data)
    out["label_check"] = _guarded(lambda: _label(data))
    return out


# The near-constant features whose field-level p changed, and their level: ``translated``
# gives their p on the values as stored and on the values less the level, which floating
# point computes exactly for these values (Sterbenz), with the package on PYTHONPATH.
LEVELS = {
    ("near_constant", "near_1e_12"): 1.0,
    ("omitted_outliers", "near"): 1.0,
    ("d4_ties", "near_1e_12_offset_1e3"): 1e3,
    ("d4_ties", "near_1e_12_offset_1e6_effect"): 1e6,
}


# The features whose cell-level p (``feature_discovery``'s ``p_cells``) changed: ``translated``
# reruns each ``cell_randomization`` call ``feature_discovery`` makes on them, with the same
# random state, on the values it was given less their level (their median rounded: 1 for the
# normalised values, 1e6 for the raw ones), which floating point computes exactly here.
CELL_LEVELS = [("small_n_offset_1e6", "a")]


def _cells_translated(name: str, feature: str) -> dict[str, Any]:
    """Each ``cell_randomization`` call of ``feature_discovery`` on ``feature``: its p as
    given and less the level, from copies of the same random state."""
    import copy

    from morphocoverage.sampling_unit import contrast_cells, feature_discovery

    data = DATASETS[name]()
    calls: list[dict[str, Any]] = []
    # The function contrast_cells._tests calls: cell_test since review bo, before it
    # cell_randomization (0.2.0).
    called = "cell_test" if hasattr(contrast_cells, "cell_test") else "cell_randomization"
    original = getattr(contrast_cells, called)

    def recorded(treated, control, n_permutations, rng):  # type: ignore[no-untyped-def]
        level = float(np.round(np.median(np.concatenate([treated, control]))))
        less = original(treated - level, control - level, n_permutations, copy.deepcopy(rng))
        result = original(treated, control, n_permutations, rng)
        calls.append({"level": level, "p": _typed(result[1]), "p_less_level": _typed(less[1])})
        return result

    setattr(contrast_cells, called, recorded)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tests = feature_discovery(
                data.objects,
                data.fovs,
                features=[feature],
                n_permutations=N_PERMUTATIONS,
                control={"condition": data.control},
                observation_unit="cell",
                random_state=0,
            ).tests
    finally:
        setattr(contrast_cells, called, original)
    reported = _rows(tests, ["condition"], ["p_cells"])
    return {"calls": calls, "p_cells": {k: v["p_cells"] for k, v in reported.items()}}


def translated() -> dict[str, Any]:
    """``feature_ranking``'s p per repeat for each of ``LEVELS``, as stored and less the
    level: the check the reasons file's ``field_tie_allowance`` cites; and the cell-level p
    of each of ``CELL_LEVELS`` the same way (``cell_observed_sums``)."""
    import morphocoverage
    from morphocoverage.sampling_unit import feature_ranking

    out: dict[str, Any] = {"module": str(Path(morphocoverage.__file__).resolve().parent)}
    for name, feature in CELL_LEVELS:
        out[f"{name}/{feature} cells"] = _cells_translated(name, feature)
    for (name, feature), level in LEVELS.items():
        data = DATASETS[name]()
        for shift in (0.0, level):
            objects = data.objects.copy()
            objects[feature] = objects[feature] - shift
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                tests = feature_ranking(
                    objects,
                    data.fovs,
                    features=[feature],
                    n_permutations=N_PERMUTATIONS,
                    fields_independent=True,
                    control={"condition": data.control},
                    observation_unit="cell",
                    random_state=0,
                ).tests
            rows = _rows(tests, ["biological_repeat"], ["p_value"])
            out[f"{name}/{feature} less {shift:g}"] = {k: v["p_value"] for k, v in rows.items()}
    return out


# The exact reference of the field-level p (ChatGPT review bo, blocker 3): every
# feature_ranking row whose assignments are enumerated, recomputed without the package and
# without floating point. Each field mean is the exact rational mean of its stored values
# (Fraction.from_float), every assignment of the fields to the two sides is enumerated, and
# the package's rules are applied exactly: zero spread when the pooled SD is at most
# RELATIVE_TOLERANCE times the mean absolute field mean (then a perfect separation, inf,
# unless the difference of means is at most that much: undefined, never extreme); an
# assignment counts when its |d| is at least the observed one, ties exact
# (``extreme_exact``), and with the tie allowance of the package applied to the exact values
# (``extreme_allowance``, decided in exact rational arithmetic, ``at_least_within_allowance``;
# the descriptive gaps alone use 60-digit decimals). ``p_exact`` is exact enumeration under
# exact ties, ``p_allowance`` exact enumeration under the declared allowance (decision 49).
# p = max(extreme / total, floor), the floor 2 / total for equal sides, else 1 / total.
EXACT = REFERENCE / "statistics_0_2_0_exact.json"
EXACT_RULES = {"relative_tolerance": 1e-12, "tie_absolute": 1e-12, "tie_relative": 1e-12}
ENUMERATION_BUDGET = 20000


def _exact_field_means(data: Dataset, feature: str, condition: str, repeat: str) -> list:
    """The exact mean of each field of ``condition`` in ``repeat`` holding a finite value."""
    from fractions import Fraction

    objects = data.objects
    mine = objects[(objects["condition"] == condition) & (objects["biological_repeat"] == repeat)]
    means = []
    for _, field in mine.groupby("position_id", sort=True):
        values = [Fraction(float(v)) for v in field[feature] if np.isfinite(v)]
        if values:
            means.append(sum(values) / len(values))
    return means


def _exact_pooled(side: list, other: list) -> Any:
    """The pooled variance of two sides of exact field means."""
    m1, m2 = sum(side) / len(side), sum(other) / len(other)
    within = sum((x - m1) ** 2 for x in side) + sum((x - m2) ** 2 for x in other)
    return within / (len(side) + len(other) - 2)


def _exact_statistic(side: list, other: list, limit: Any) -> tuple[str, Any]:
    """``("finite", d squared)``, ``("inf", None)`` or ``("nan", None)`` of two sides of
    exact field means, by the package's rules (``limit``: the zero-spread SD, exact)."""
    m1, m2 = sum(side) / len(side), sum(other) / len(other)
    pooled = _exact_pooled(side, other)
    if pooled <= limit**2:
        difference = abs(m1 - m2)
        return ("nan", None) if difference <= limit or difference == 0 else ("inf", None)
    return "finite", (m1 - m2) ** 2 / pooled


def at_least_within_allowance(value: Any, observed: Any) -> bool:
    """Whether a |d| counts against an observed |d| under the package's tie allowance, in
    exact rational arithmetic (ChatGPT review bs): ``sqrt(value) >= sqrt(observed) - (a + b
    sqrt(observed))``, ``value`` and ``observed`` the squared |d|, ``a`` and ``b`` the
    allowance's absolute and relative parts as the exact binary doubles the package uses.
    Squared twice, each time only where both sides are non-negative, so the boundary itself
    is decided exactly."""
    from fractions import Fraction

    a = Fraction(EXACT_RULES["tie_absolute"])
    c = 1 - Fraction(EXACT_RULES["tie_relative"])
    if c * c * observed <= a * a:  # the threshold is at most 0
        return True
    rest = c * c * observed + a * a - value
    return rest <= 0 or 4 * a * a * c * c * observed >= rest * rest


def _exact_enumerated(treated: list, control: list) -> tuple[Any, Any, Any] | None:
    """``(limit, kind, observed)`` of a row the package enumerates and tests (both sides of
    at least two fields, at most the budget of assignments, not flat); None otherwise. The
    rule that decides which rows the exact reference must hold (``exact_keys``)."""
    from fractions import Fraction
    from math import comb

    items, n = [*treated, *control], len(treated)
    total = comb(len(items), n)
    if n < 2 or len(control) < 2 or total > max(N_PERMUTATIONS, ENUMERATION_BUDGET):
        return None
    scale = sum(abs(x) for x in items) / len(items)
    limit = Fraction(EXACT_RULES["relative_tolerance"]) * scale
    kind, observed = _exact_statistic(treated, control, limit)
    return None if kind == "nan" else (limit, kind, observed)


def _exact_row(treated: list, control: list) -> dict[str, Any] | None:
    """The exact enumeration of one row; None when it is not enumerated or has no test."""
    from decimal import Decimal, getcontext
    from fractions import Fraction
    from itertools import combinations
    from math import comb

    getcontext().prec = 60
    enumerated = _exact_enumerated(treated, control)
    if enumerated is None:
        return None
    limit, kind, observed = enumerated
    items, n = [*treated, *control], len(treated)
    total = comb(len(items), n)

    def root(value: Any) -> Decimal:
        return (Decimal(value.numerator) / Decimal(value.denominator)).sqrt()

    counts = {"exact": 0, "allowance": 0, "zero_spread": 0}
    gap = margin = None
    for chosen in combinations(range(len(items)), n):
        inside = set(chosen)
        side = [items[i] for i in chosen]
        other = [items[i] for i in range(len(items)) if i not in inside]
        what, value = _exact_statistic(side, other, limit)
        counts["zero_spread"] += what != "finite"
        if limit:
            spread = _exact_pooled(side, other)
            distance = abs(spread / limit**2 - 1)
            margin = distance if margin is None else min(margin, distance)
        if kind == "inf":
            hit = what == "inf"
            counts["exact"] += hit
            counts["allowance"] += hit
            continue
        counts["exact"] += what == "inf" or (what == "finite" and value >= observed)
        counts["allowance"] += what == "inf" or (
            what == "finite" and at_least_within_allowance(value, observed)
        )
        if what == "finite" and value != observed and observed:
            relative = abs(root(value) - root(observed)) / root(observed)
            gap = relative if gap is None else min(gap, relative)
    floor = Fraction(2 if n == len(control) else 1, total)
    return {
        "total": total,
        "observed": "inf" if kind == "inf" else float(root(observed)),
        "extreme_exact": counts["exact"],
        "extreme_allowance": counts["allowance"],
        "zero_spread_assignments": counts["zero_spread"],
        "nearest_other_relative_gap": None if gap is None else float(gap),
        "nearest_zero_spread_margin": None if margin is None else float(margin),
        "p_exact": float(max(Fraction(counts["exact"], total), floor)),
        "p_allowance": float(max(Fraction(counts["allowance"], total), floor)),
    }


def _exact_rows(keep: Callable[[list, list], Any]) -> dict[str, Any]:
    """``keep(treated, control)`` of every ``feature_ranking`` row of every dataset whose
    answer is not None, by key ``dataset|feature|repeat|condition``."""
    rows: dict[str, Any] = {}
    for name, make in DATASETS.items():
        data = make()
        repeats = sorted(data.objects["biological_repeat"].unique(), key=str)
        for feature in data.features:
            for repeat in repeats:
                for condition in data.treated:
                    row = keep(
                        _exact_field_means(data, feature, condition, repeat),
                        _exact_field_means(data, feature, data.control, repeat),
                    )
                    if row is not None:
                        rows[f"{name}|{feature}|{repeat}|{condition}"] = row
    return rows


def exact_keys() -> set[str]:
    """The rows the exact reference must hold, derived from the frozen datasets by the rule
    alone (``_exact_enumerated``), without enumerating any assignment."""
    return set(_exact_rows(_exact_enumerated))


def exact_reference() -> dict[str, Any]:
    """The exact field-level p of every enumerated ``feature_ranking`` row of every dataset
    (see ``EXACT``), with what it was computed with."""
    return {
        "what": (
            "tools/compare_statistics_0_2_0.py exact: the field-level p of every enumerated "
            "feature_ranking row, in exact rational arithmetic, without the package"
        ),
        "tool_sha256": _sha256(Path(__file__)),
        "lab_objects_sha256": _sha256(LAB / "objects.csv.gz"),
        "lab_fovs_sha256": _sha256(LAB / "fovs.csv.gz"),
        "rules": EXACT_RULES,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "dependencies": {name: importlib.metadata.version(name) for name in ("numpy", "pandas")},
        "rows": _exact_rows(_exact_row),
    }


# The status the package gives a numerically unresolved test (its own p, q and gate
# withheld; owner decision 47). Matched by its start, so the tool imports nothing from the
# package.
UNRESOLVED_PREFIX = "numerically unresolved"


def _adjusted(route: str) -> list[str]:
    """The columns a route derives from a test's p: withheld with it, present beside it."""
    return ["q_value", "passes_gate"] if route == "feature_ranking" else ["p_bonferroni"]


# The type tag each checked leaf must carry (ChatGPT review bv, B3).
_TYPES = {"p_value": "float", "status": "str", "q_value": "float", "p_bonferroni": "float"}
_TYPES["passes_gate"] = "bool"


def _type_problems(leaves: dict[str, Any], route: str) -> list[str]:
    """The checked leaves whose type tag is not the one the record writes for them."""
    problems = []
    for column in ["p_value", "status", *_adjusted(route)]:
        leaf = leaves.get(column)
        if leaf is None:
            problems.append(f"no {column}")
        elif leaf[0] != _TYPES[column]:
            problems.append(f"{column} typed {leaf[0]}, not {_TYPES[column]}")
    return problems


def _is_unresolved(leaves: dict[str, Any]) -> bool:
    status = leaves.get("status")
    return bool(status) and str(status[1]).startswith(UNRESOLVED_PREFIX)


def _unresolved_withheld(routed: dict[str, Any], row: str, route: str) -> str | None:
    """Why a missing p is not an accepted withholding, or None when it is: the row's status
    is numerically unresolved and its adjusted p and gate are withheld too."""
    leaves = routed[row]
    status = leaves.get("status")
    if not status or status[0] != "str" or not _is_unresolved(leaves):
        return f"p missing, status {status}: only a numerically unresolved test withholds its p"
    for column in _adjusted(route):
        leaf = leaves.get(column)
        if column == "passes_gate":
            if leaf is None or leaf[1] is not False:
                return f"p withheld but its gate is {leaf}"
        elif leaf is None or not _missing(leaf):
            return f"p withheld but its {column} is {leaf}"
    return None


def _resolved_consistent(leaves: dict[str, Any], route: str) -> str | None:
    """Why a row with a finite p is not consistently resolved, or None when it is: its
    status is not numerically unresolved, and its adjusted p (and gate) are present (owner
    decision 47 in the other direction; ChatGPT review bv, B3)."""
    if _is_unresolved(leaves):
        return f"p {leaves['p_value'][1]} beside the status {leaves['status'][1]!r}"
    for column in _adjusted(route):
        leaf = leaves[column]
        if column == "passes_gate":
            if leaf[1] not in (True, False):
                return f"p {leaves['p_value'][1]} but its gate is {leaf}"
        elif _missing(leaf):
            return f"p {leaves['p_value'][1]} but its {column} is withheld"
    return None


def _coverage_problems(
    exact: dict[str, Any], record: dict[str, Any], expected: set[str] | None
) -> list[str]:
    """Rows the reference omits or holds beyond the rule (``exact_keys``), and enumerated
    rows of the record the reference does not hold."""
    held = set(exact["rows"])
    problems = []
    if expected is not None:
        problems += [
            f"{k}: enumerated by the rule, missing from the reference"
            for k in sorted(expected - held)
        ]
        problems += [
            f"{k}: in the reference, not enumerated by the rule" for k in sorted(held - expected)
        ]
    for name, routes in record["datasets"].items():
        for route in ("feature_ranking", "condition_contrast"):
            for row, leaves in routes.get(route, {}).items():
                if leaves.get("p_exact") == ["bool", True] and f"{name}|{row}" not in held:
                    problems.append(
                        f"{route}/{name}|{row}: enumerated in the record, not in the reference"
                    )
    return problems


def exact_checks(
    exact: dict[str, Any], record: dict[str, Any], expected: set[str] | None = None
) -> tuple[dict, list[str]]:
    """Each exact row against a record's field-level p (``feature_ranking`` and
    ``condition_contrast``): agreeing with the exact p under the tie allowance, withheld as
    numerically unresolved (NaN p, status unresolved, adjusted p and gate withheld), or a
    problem. The reference must hold exactly the ``expected`` rows (``exact_keys``) and every
    row the record enumerated; a row it does not hold is never passed over. Also the rows
    whose exact p depends on the allowance (exact ties and the allowance count differently)."""
    agree, withheld = [], []
    problems = _coverage_problems(exact, record, expected)
    for key, row in exact["rows"].items():
        name, feature, repeat, condition = key.split("|")
        for route in ("feature_ranking", "condition_contrast"):
            routed = record["datasets"].get(name, {}).get(route, {})
            label = f"{route}/{key}"
            leaves = routed.get(f"{feature}|{repeat}|{condition}")
            if leaves is None or "p_value" not in leaves:
                problems.append(f"{label}: in the reference, not in the record")
                continue
            typed = _type_problems(leaves, route)
            if typed:
                problems += [f"{label}: {why}" for why in typed]
                continue
            leaf = leaves["p_value"]
            if _missing(leaf):
                why = _unresolved_withheld(routed, f"{feature}|{repeat}|{condition}", route)
                if why is None:
                    withheld.append(label)
                else:
                    problems.append(f"{label}: {why}")
                continue
            why = _resolved_consistent(leaves, route)
            if why is not None:
                problems.append(f"{label}: {why}")
            elif leaf[1] == row["p_allowance"]:
                agree.append(label)
            else:
                problems.append(f"{label}: p {leaf[1]}, exact reference {row['p_allowance']}")
    allowance = sorted(k for k, r in exact["rows"].items() if r["p_exact"] != r["p_allowance"])
    summary = {
        "rows": len(exact["rows"]),
        "agree": len(agree),
        "withheld": withheld,
        "differ": problems,
        "allowance_changes_p": allowance,
        "allowance_changes_conclusion": tie_sensitive(exact),
    }
    return summary, problems


def tie_sensitive(exact: dict[str, Any], alpha: float = 0.05) -> dict[str, dict[str, Any]]:
    """The tie-sensitivity diagnostic (ChatGPT review bs, FILE; owner decision 49 keeps the
    allowance): the rows whose exact-ties p and allowance p fall on different sides of
    ``alpha`` before any correction, with both p and the assignments the allowance adds.
    The package reports the allowance's p; these rows are where that definition decides the
    raw conclusion."""
    return {
        key: {
            "p_exact": row["p_exact"],
            "p_allowance": row["p_allowance"],
            "extra_assignments": row["extreme_allowance"] - row["extreme_exact"],
        }
        for key, row in sorted(exact["rows"].items())
        if (row["p_exact"] <= alpha) != (row["p_allowance"] <= alpha)
    }


def reference_problems(exact: dict[str, Any], records: dict[str, dict[str, Any]]) -> list[str]:
    """Where the exact reference was not made with what made the records (``records``: side
    to record): the tool, the lab tables, the rules, the Python, platform, NumPy and pandas."""
    problems = []
    if exact.get("rules") != EXACT_RULES:
        problems.append(f"the exact reference's rules {exact.get('rules')} are not {EXACT_RULES}")
    for side, record in records.items():
        for field in ("tool_sha256", "lab_objects_sha256", "lab_fovs_sha256"):
            if exact.get(field) != record.get(field):
                problems.append(f"the exact reference and the {side} run differ in {field}")
        made = record["provenance"]
        for field in ("python", "platform"):
            if exact.get(field) != made[field]:
                problems.append(f"the exact reference and the {side} run differ in {field}")
        for name in ("numpy", "pandas"):
            if exact.get("dependencies", {}).get(name) != made["dependencies"].get(name):
                problems.append(f"the exact reference and the {side} run differ in {name}")
    return problems


def _git(worktree: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(worktree), *args], check=True, capture_output=True, text=True
    ).stdout.strip()


def _threads() -> dict[str, Any]:
    """The thread and BLAS set-up: threadpoolctl's view when installed, else the variables."""
    variables = {name: os.environ.get(name) for name in THREADS}
    blas: Any = None
    try:
        from threadpoolctl import threadpool_info

        blas = threadpool_info()
    except ImportError:  # fallback: the environment variables alone, recorded as such
        blas = "threadpoolctl not installed"
    return {"variables": variables, "threadpools": blas}


def provenance(worktree: Path, commit: str) -> dict[str, Any]:
    """Who computed a run: refused (``SystemExit``) unless the imported package lies in
    ``worktree``, whose ``HEAD`` is ``commit`` and whose tree is clean."""
    import morphocoverage

    worktree = worktree.resolve()
    module = Path(morphocoverage.__file__).resolve().parent
    if not module.is_relative_to(worktree):
        raise SystemExit(f"morphocoverage was imported from {module}, not from {worktree}")
    head = _git(worktree, "rev-parse", "HEAD")
    expected = _git(worktree, "rev-parse", f"{commit}^{{commit}}")
    if head != expected:
        raise SystemExit(f"{worktree} is at {head}, not at the expected {expected}")
    dirty = _git(worktree, "status", "--porcelain", "--untracked-files=all")
    if dirty:
        raise SystemExit(f"{worktree} is not clean:\n{dirty}")
    distributions = {
        d.metadata["Name"].lower(): d.version
        for d in importlib.metadata.distributions()
        if d.metadata["Name"] and d.metadata["Name"].lower() != "morphocoverage"
    }
    return {
        "commit": head,
        "src_tree": _git(worktree, "rev-parse", "HEAD:src"),
        "module": str(module),
        "python": platform.python_version(),
        "executable": sys.executable,
        "platform": platform.platform(),
        "dependencies": dict(sorted(distributions.items())),
        "threads": _threads(),
    }


def run(path: Path, worktree: Path, commit: str) -> int:
    """Write the record of every dataset to ``path``; 1 when any route raised."""
    record = {
        "provenance": provenance(worktree, commit),
        "tool_sha256": _sha256(Path(__file__)),
        "lab_objects_sha256": _sha256(LAB / "objects.csv.gz"),
        "lab_fovs_sha256": _sha256(LAB / "fovs.csv.gz"),
        "n_permutations": N_PERMUTATIONS,
        "datasets": {name: run_dataset(name) for name in DATASETS},
    }
    path.write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")
    errors = [key for key in _leaves(record["datasets"]) if key[-1] == "error"]
    for key in errors:
        print("raised:", "/".join(key), file=sys.stderr)
    return 1 if errors else 0


def _leaves(tree: Any, prefix: tuple[str, ...] = ()) -> dict[tuple[str, ...], Any]:
    """``(dataset, route, row, column)`` to its typed value."""
    if isinstance(tree, dict):
        out = {}
        for key, value in tree.items():
            out |= _leaves(value, (*prefix, key))
        return out
    return {prefix: tree}


def _environment_problems(old: dict[str, Any], new: dict[str, Any]) -> list[str]:
    problems = []
    for field in ("python", "executable", "platform", "dependencies", "threads"):
        if old[field] != new[field]:
            problems.append(f"the two runs differ in {field}: the same environment is required")
    return problems


def _reasons(path: Path) -> tuple[dict[str, str], dict[tuple[str, ...], dict[str, Any]]]:
    data = json.loads(path.read_text())
    rows = {}
    for row in data["rows"]:
        key = (row["dataset"], row["route"], row["row"], row["column"])
        if key in rows:
            raise SystemExit(f"{path}: {key} listed twice")
        if row["reason"] not in data["reasons"]:
            raise SystemExit(f"{path}: {key} names no listed reason ({row['reason']})")
        rows[key] = row
    return data["reasons"], rows


def compare_records(
    old: dict[str, Any], new: dict[str, Any], reasons_path: Path
) -> tuple[list[dict[str, Any]], list[str]]:
    """Every changed leaf with its reviewed reason, and every problem: an exception, a leaf on
    one side only, a change no reason lists or lists with other values, a listed leaf that did
    not change, a different environment."""
    texts, listed = _reasons(reasons_path)
    problems = _environment_problems(old["provenance"], new["provenance"])
    for field in ("tool_sha256", "lab_objects_sha256", "lab_fovs_sha256", "n_permutations"):
        if old.get(field) != new.get(field):
            problems.append(f"the two runs differ in {field}")
    a, b = _leaves(old["datasets"]), _leaves(new["datasets"])
    for key in sorted(set(a) ^ set(b)):
        problems.append(f"{'/'.join(key)}: on one side only (rows or columns differ)")
    for key in sorted(k for k in set(a) | set(b) if k[-1] == "error"):
        problems.append(f"{'/'.join(key)}: raised {(a.get(key) or b.get(key))[1]}")
    changes = []
    for key in sorted(set(a) & set(b)):
        if key[-1] == "error" or a[key] == b[key]:
            continue
        entry = listed.pop(key, None)
        change = {
            "dataset": key[0],
            "route": key[1],
            "row": key[2],
            "column": key[3],
            "before": a[key],
            "after": b[key],
            "missingness_changed": _missing(a[key]) != _missing(b[key]),
            "type_changed": a[key][0] != b[key][0],
            "reason": None if entry is None else entry["reason"],
            "explained_by": None if entry is None else texts[entry["reason"]],
        }
        if entry is None:
            problems.append(f"{'/'.join(key)}: {a[key]} -> {b[key]} is not in the reasons")
        elif [entry["before"], entry["after"]] != [a[key], b[key]]:
            problems.append(
                f"{'/'.join(key)}: {a[key]} -> {b[key]}, but the reasons list "
                f"{entry['before']} -> {entry['after']}"
            )
        changes.append(change)
    for key in listed:
        problems.append(f"{'/'.join(key)}: listed in the reasons, but unchanged or absent")
    return changes, problems


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def diff(
    base: Path,
    head: Path,
    out: Path | None,
    reasons: Path = REASONS,
    exact: Path = EXACT,
    expected: set[str] | None = None,
) -> int:
    """Compare two records (``compare_records``) and the head's field-level p with the exact
    reference (``exact_checks``: the base's agreement is recorded, the head's required; the
    reference made with what made both records, ``reference_problems``, and holding exactly
    the rows of ``exact_keys``, or of ``expected``); write the summary; 1 on any problem."""
    old, new = json.loads(base.read_text()), json.loads(head.read_text())
    changes, problems = compare_records(old, new, reasons)
    reference = json.loads(exact.read_text())
    problems += reference_problems(reference, {"base": old, "head": new})
    expected = exact_keys() if expected is None else expected
    base_exact, _ = exact_checks(reference, old, expected)
    head_exact, exact_problems = exact_checks(reference, new, expected)
    problems += exact_problems
    leaves = _leaves(new["datasets"])
    summary = {
        "what": (
            "tools/compare_statistics_0_2_0.py: every selected output leaf (booleans and "
            "status strings included) that differs between two clean worktrees; not every "
            "number every public route produces"
        ),
        "base": {"record": base.name, "sha256": _sha256(base), **_short(old["provenance"])},
        "head": {"record": head.name, "sha256": _sha256(head), **_short(new["provenance"])},
        "reasons": {"file": reasons.name, "sha256": _sha256(reasons)},
        "exact": {
            "file": exact.name,
            "sha256": _sha256(exact),
            "base": base_exact,
            "head": head_exact,
        },
        "n_permutations": new["n_permutations"],
        "datasets": sorted(new["datasets"]),
        "leaves_compared": len(leaves),
        "leaves_changed": len(changes),
        "changed_by_reason": _count(changes, "reason"),
        "changed_by_route_column": _count(changes, "route", "column"),
        "missingness_changed": sum(c["missingness_changed"] for c in changes),
        "type_changed": sum(c["type_changed"] for c in changes),
        "problems": problems,
        "changes": changes,
    }
    text = json.dumps(summary, indent=1) + "\n"
    if out is None:
        sys.stdout.write(text)
    else:
        out.write_text(text)
    for problem in problems:
        print("problem:", problem, file=sys.stderr)
    print(
        f"{len(leaves)} leaves compared, {len(changes)} changed, {len(problems)} problems",
        file=sys.stderr,
    )
    return 1 if problems else 0


def _short(provenance: dict[str, Any]) -> dict[str, Any]:
    return {k: provenance[k] for k in ("commit", "src_tree", "module", "python")}


def _count(changes: list[dict[str, Any]], *fields: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for change in changes:
        key = "/".join(str(change[f]) for f in fields)
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items()))


def compare(args: argparse.Namespace) -> int:
    """``run`` each worktree in its own process, in this environment, then ``diff``."""
    records = {}
    for side, worktree, commit in (
        ("base", args.base, args.base_commit),
        ("head", args.head, args.head_commit),
    ):
        records[side] = args.out_dir / f"statistics_0_2_0_{side}.json"
        env = os.environ | THREADS | {"PYTHONPATH": str(Path(worktree).resolve() / "src")}
        command = [sys.executable, str(Path(__file__).resolve()), "run", str(records[side])]
        command += ["--worktree", str(worktree), "--commit", commit]
        if subprocess.run(command, env=env, check=False).returncode:
            print(f"the {side} run failed", file=sys.stderr)
            return 1
    exact = args.out_dir / EXACT.name
    write_exact(exact)
    summary = args.out_dir / "statistics_0_2_0_comparison.json"
    return diff(records["base"], records["head"], summary, args.reasons, exact)


def write_exact(path: Path) -> None:
    """Write the exact reference (``exact_reference``) to ``path``."""
    path.write_text(json.dumps(exact_reference(), indent=1, sort_keys=True) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    one = sub.add_parser("run", help="one record, with the package of PYTHONPATH")
    one.add_argument("out", type=Path)
    one.add_argument("--worktree", type=Path, required=True)
    one.add_argument("--commit", required=True)
    two = sub.add_parser("diff", help="list every leaf two records differ in")
    two.add_argument("base", type=Path)
    two.add_argument("head", type=Path)
    two.add_argument("--out", type=Path)
    two.add_argument("--reasons", type=Path, default=REASONS)
    two.add_argument("--exact", type=Path, default=EXACT)
    ref = sub.add_parser("exact", help="the exact field-level reference, without the package")
    ref.add_argument("out", type=Path, nargs="?", default=EXACT)
    sub.add_parser(
        "translated", help="the changed near-constant and cell-level p, as stored and less level"
    )
    both = sub.add_parser("compare", help="run both worktrees, then diff")
    both.add_argument("--base", type=Path, required=True)
    both.add_argument("--base-commit", default=BASE_COMMIT)
    both.add_argument("--head", type=Path, required=True)
    both.add_argument("--head-commit", required=True)
    both.add_argument("--out-dir", type=Path, default=REFERENCE)
    both.add_argument("--reasons", type=Path, default=REASONS)
    args = parser.parse_args(argv)
    if args.command == "run":
        return run(args.out, args.worktree, args.commit)
    if args.command == "diff":
        return diff(args.base, args.head, args.out, args.reasons, args.exact)
    if args.command == "exact":
        write_exact(args.out)
        return 0
    if args.command == "translated":
        print(json.dumps(translated(), indent=1))
        return 0
    return compare(args)


if __name__ == "__main__":
    raise SystemExit(main())
