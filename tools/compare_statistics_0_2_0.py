"""The statistics consolidation (ADR 0014 S2) measured against 0.2.0: every value it moves.

Runs a fixed set of seeded synthetic datasets through the public tests whose arithmetic the
consolidation touched, with the package of the tree under test, and writes one JSON per run;
``diff`` compares two runs value by value and lists every change, each with the CHANGELOG
entry that explains it (``EXPLAINED``), and exits with 1 when a change is not explained::

    git worktree add ../coverage-0.2.0 3173588
    PYTHONPATH=../coverage-0.2.0/src python tools/compare_statistics_0_2_0.py run base.json
    PYTHONPATH=src python tools/compare_statistics_0_2_0.py run head.json
    python tools/compare_statistics_0_2_0.py diff base.json head.json \\
        --out data/reference/statistics_0_2_0_comparison.json

Routes, per dataset (``DATASETS``): ``feature_discovery`` (d, p_cells, q_cells, passes;
p_paired, q_paired, confirmed), ``feature_ranking`` (d_fields, p_value, q_value,
passes_gate), ``condition_contrast`` (d_objects, d_fields, p_value, p_bonferroni),
``contrast_cells.cell_randomization`` on every observation of a side (d, p), the balanced
permutation test (``contrast_cells.balanced_draws``, raw and normalised: d, p) and the label
check (``workflows._label_control.label_control``: the separation d). Only names that exist
at 0.2.0 are called. Values are written exactly (``repr`` of the float); NaN and infinities
as strings.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

CONDITIONS = ("ctrl", "drug")
REPEATS = ("r1", "r2", "r3")
N_PERMUTATIONS = 499

# The CHANGELOG entries (Unreleased) that explain a change, and each reviewed change:
# (dataset, route, column) to its entry, ``*`` for every dataset (the label check: about one
# cell in eight labelled, so the counts differ everywhere); a change not listed is unexplained.
LABEL = "Changed: the label check's separating features are statistics.cohen_d"
TIES = (
    "Changed: the three |d| randomization tests share one rule for zero spread, ties and the "
    "p (the cell-level and balanced tests compare ties with the relative tolerance)"
)
REFUSAL = (
    "Changed: the cell-level test's normalised version refuses the control means normalize refuses"
)
EXPLAINED: dict[tuple[str, str, str], str] = {
    ("*", "label_check", "d"): LABEL,
    ("control_cancellation", "feature_discovery", "d"): REFUSAL,
    ("control_cancellation", "feature_discovery", "normalised"): REFUSAL,
    ("near_constant", "balanced", "p"): TIES,
    ("near_constant", "cell_randomization", "p"): TIES,
    ("near_constant", "feature_discovery", "p_cells"): TIES,
    ("near_constant", "feature_discovery", "q_cells"): TIES,
}


def _table(
    seed: int,
    features: dict[str, Callable[[np.random.Generator, str, str, int], np.ndarray]],
    cells: dict[str, int] | None = None,
    fields: int = 6,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """``fields`` fields per condition and repeat, ``cells[repeat]`` cells a field (8), each
    feature drawn by ``features[name](rng, condition, repeat, n)``; a label ``lab`` on about
    one cell in eight."""
    rng = np.random.default_rng(seed)
    rows = []
    for repeat in REPEATS:
        for condition in CONDITIONS:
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
    fovs = objects[["condition", "biological_repeat", "position_id"]].drop_duplicates()
    return objects, fovs.reset_index(drop=True)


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


def _near_constant(level: float, relative: float) -> Callable:
    def draw(rng: np.random.Generator, condition: str, repeat: str, n: int) -> np.ndarray:
        return level * (1 + relative * rng.normal(size=n))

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


def _cancelling(effect: float) -> Callable:
    """In repeat r1 the control's values of both signs whose mean is rounding noise of zero
    (1.9e-17 > 0 over the repeat's 48), ordinary positive values elsewhere."""

    def draw(rng: np.random.Generator, condition: str, repeat: str, n: int) -> np.ndarray:
        if condition == "ctrl" and repeat == "r1":
            return np.resize([0.3, -0.1, -0.2, 0.6, -0.4, -0.2, 0.1, -0.1], n)
        return 1.0 + rng.normal(effect if condition == "drug" else 0.0, 0.3, n)

    return draw


DATASETS: dict[str, Callable[[], tuple[pd.DataFrame, pd.DataFrame]]] = {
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
}


def _value(value: Any) -> Any:
    """A JSON value, the float exactly: NaN and infinities as strings."""
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        value = float(value)
        return value if np.isfinite(value) else repr(value)
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "nan"
    return str(value)


def _rows(table: pd.DataFrame, keys: list[str], columns: list[str]) -> dict[str, Any]:
    out = {}
    for row in table.to_dict("records"):
        key = "|".join(str(row[k]) for k in keys)
        out[key] = {c: _value(row[c]) for c in columns if c in row}
    return out


def _features(objects: pd.DataFrame) -> list[str]:
    fixed = {"condition", "biological_repeat", "repeat_group", "position_id", "lab"}
    return [c for c in objects.columns if c not in fixed]


def _sides(objects: pd.DataFrame, feature: str) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Per repeat, the drug's and the control's finite values of ``feature``."""
    sides = []
    for condition in ("drug", "ctrl"):
        sides.append(
            [
                objects.loc[
                    (objects["condition"] == condition) & (objects["biological_repeat"] == r),
                    feature,
                ]
                .dropna()
                .to_numpy(float)
                for r in REPEATS
            ]
        )
    return sides[0], sides[1]


def _guarded(compute: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return compute()
    except Exception as error:  # noqa: BLE001 - an error is an output like any other
        return {"error": f"{type(error).__name__}: {error}"}


def run_dataset(name: str) -> dict[str, Any]:
    from morphocoverage import RareTarget
    from morphocoverage.sampling_unit import (
        condition_contrast,
        contrast_cells,
        feature_discovery,
        feature_ranking,
    )
    from morphocoverage.workflows import Setup
    from morphocoverage.workflows._label_control import label_control

    objects, fovs = DATASETS[name]()
    features = _features(objects)
    common = {"control": {"condition": "ctrl"}, "observation_unit": "cell", "random_state": 0}
    out: dict[str, Any] = {}
    out["feature_discovery"] = _guarded(
        lambda: _rows(
            feature_discovery(
                objects, fovs, features=features, n_permutations=N_PERMUTATIONS, **common
            ).tests,
            ["feature", "condition"],
            [
                "d",
                "p_cells",
                "q_cells",
                "passes",
                "normalised",
                "balanced",
                "p_paired",
                "q_paired",
                "confirmed",
                "status",
            ],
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
            ["d_fields", "p_value", "q_value", "passes_gate", "status"],
        )
    )
    contrast = {}
    for feature in features:
        contrast[feature] = _guarded(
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
                ["d_objects", "d_fields", "p_value", "p_bonferroni", "status"],
            )
        )
    out["condition_contrast"] = contrast
    cells, balanced = {}, {}
    for feature in features:
        treated, control = _sides(objects, feature)

        def randomization(treated: list = treated, control: list = control) -> dict[str, Any]:
            d, p = contrast_cells.cell_randomization(
                np.concatenate(treated),
                np.concatenate(control),
                N_PERMUTATIONS,
                np.random.default_rng(0),
            )
            return {"d": _value(d), "p": _value(p)}

        cells[feature] = _guarded(randomization)
        for normalise in (False, True):

            def draws(
                treated: list = treated, control: list = control, normalise: bool = normalise
            ) -> dict[str, Any]:
                d, p = contrast_cells.balanced_draws(
                    treated, control, np.random.default_rng(0), normalise
                )[:2]
                return {"d": _value(d), "p": _value(p)}

            balanced[f"{feature}|{'normalised' if normalise else 'raw'}"] = _guarded(draws)
    out["cell_randomization"] = cells
    out["balanced"] = balanced

    def label() -> dict[str, Any]:
        rare = RareTarget(
            object_prevalence=0.125,
            detection_probability=0.95,
            min_fov_occurrences=1,
            phenotype="p",
        )
        setup = Setup(
            readout=features[0],
            features=tuple(features),
            rare=rare,
            rare_label="lab",
            observation_unit="cell",
        )
        check = label_control(objects, fovs, setup)
        return {f: {"d": _value(check.separation.get(f, np.nan))} for f in features}

    out["label_check"] = _guarded(label)
    return out


def run(path: Path) -> None:
    import scipy

    import morphocoverage

    record = {
        "morphocoverage": str(Path(morphocoverage.__file__).resolve().parent),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "pandas": pd.__version__,
        "n_permutations": N_PERMUTATIONS,
        "datasets": {name: run_dataset(name) for name in DATASETS},
    }
    path.write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")


def _leaves(tree: Any, prefix: tuple[str, ...] = ()) -> dict[tuple[str, ...], Any]:
    if isinstance(tree, dict):
        out = {}
        for key, value in tree.items():
            out |= _leaves(value, (*prefix, key))
        return out
    return {prefix: tree}


def _explained(key: tuple[str, ...]) -> tuple[str, str, str]:
    """``(dataset, route, column)`` of a leaf ``(dataset, route, ..., column)``."""
    return key[0], key[1], key[-1]


def diff(base: Path, head: Path, out: Path | None, labels: tuple[str, str]) -> int:
    old, new = json.loads(base.read_text()), json.loads(head.read_text())
    a, b = _leaves(old["datasets"]), _leaves(new["datasets"])
    changes, unexplained = [], 0
    for key in sorted(set(a) | set(b)):
        before, after = a.get(key, "<absent>"), b.get(key, "<absent>")
        if before == after:
            continue
        dataset, route, column = _explained(key)
        explanation = EXPLAINED.get((dataset, route, column), EXPLAINED.get(("*", route, column)))
        unexplained += explanation is None
        changes.append(
            {
                "dataset": key[0],
                "route": key[1],
                "key": "|".join(key[2:-1]),
                "column": key[-1],
                "before": before,
                "after": after,
                "explained_by": explanation,
            }
        )
    summary = {
        "what": "tools/compare_statistics_0_2_0.py diff: every value that differs",
        "before": labels[0],
        "after": labels[1],
        "environment": {k: new[k] for k in ("python", "numpy", "scipy", "pandas")},
        "n_permutations": new["n_permutations"],
        "datasets": sorted(new["datasets"]),
        "values_compared": len(set(a) | set(b)),
        "values_changed": len(changes),
        "unexplained": unexplained,
        "changes": changes,
    }
    text = json.dumps(summary, indent=1) + "\n"
    if out is None:
        sys.stdout.write(text)
    else:
        out.write_text(text)
    print(
        f"{summary['values_compared']} values compared, {len(changes)} changed, "
        f"{unexplained} unexplained",
        file=sys.stderr,
    )
    return 1 if unexplained else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    one = sub.add_parser("run", help="run every dataset with the package on PYTHONPATH")
    one.add_argument("out", type=Path)
    two = sub.add_parser("diff", help="list every value two runs differ in")
    two.add_argument("base", type=Path)
    two.add_argument("head", type=Path)
    two.add_argument("--out", type=Path)
    two.add_argument("--before", default="0.2.0 (3173588)")
    two.add_argument("--after", default="the working tree")
    args = parser.parse_args(argv)
    if args.command == "run":
        run(args.out)
        return 0
    return diff(args.base, args.head, args.out, (args.before, args.after))


if __name__ == "__main__":
    raise SystemExit(main())
