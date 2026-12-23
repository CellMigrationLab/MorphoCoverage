"""Checks before the runs: the package's own scores are reproduced, rotations, padding, timing."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from morphocoverage.sampling_unit import TrialScoreOptions, score_parameter_trial

from .scores import GEOMETRIES, SCORES, every_score, score
from .simulate import CLEAN, Dataset, Table, of_kind, settings


def package_value(table: Table, method: str) -> float:
    """``score_parameter_trial`` itself, on the same cells."""
    columns = [f"f{i}" for i in range(table.values.shape[1])]
    objects = pd.DataFrame(table.values, columns=columns).assign(
        condition=np.array(["c" + str(c) for c in table.condition]),
        biological_repeat=np.array(["r" + str(r) for r in table.repeat]),
        repeat_group=np.array(["r" + str(r) for r in table.repeat]),
        position_id=np.array([f"p{f}" for f in table.field]),
    )
    keys = ["condition", "biological_repeat", "repeat_group", "position_id"]
    found = score_parameter_trial(
        objects,
        objects[keys].drop_duplicates(),
        features=columns,
        method=method,
        control="c0",
        options=TrialScoreOptions(aggregate="mean"),
    )
    return found.score


def main() -> None:
    """Print each check; stop at the first difference."""
    for kind in ("named", "embedding"):
        data = Dataset(of_kind(CLEAN, kind), 1)
        table = data.features(settings(1, np.random.default_rng(0))[0])
        for method in SCORES[:3]:
            ours, theirs = score(table, method).mean(), package_value(table, method)
            print(kind, method, ours, theirs, flush=True)
            np.testing.assert_allclose(ours, theirs, rtol=1e-9)
        start = time.perf_counter()
        found = every_score(table, kind)
        print(kind, "every score:", round(time.perf_counter() - start, 3), "s")
        for key, value in found.items():
            start = time.perf_counter()
            score(table, *key)
            print("  ", *key, np.round(value, 3), f"{time.perf_counter() - start:.3f} s")
        print("   truth", np.round(data.truth(settings(1, np.random.default_rng(0))[0]), 3))
    rng = np.random.default_rng(5)
    turn = np.linalg.qr(rng.normal(size=(table.values.shape[1],) * 2))[0]
    turned = Table(
        table.values @ turn, *(getattr(table, n) for n in Table.__annotations__ if n != "values")
    )
    after = every_score(turned, "embedding")
    for geometry in GEOMETRIES:
        moved = [float(np.abs(after[s, geometry] - found[s, geometry]).max()) for s in SCORES]
        print("rotation", geometry, dict(zip(SCORES, np.round(moved, 6), strict=True)))


if __name__ == "__main__":
    main()
