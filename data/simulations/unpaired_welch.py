"""The unpaired design's test: false positives and power of Welch's t on the repeat means.

Each condition comes from different biological repeats (patients), as in a tissue microarray
(MorphoBricks-Spec ADR 0017, UD10). A repeat holds ``FIELDS`` fields of ``CELLS`` cells. In
cell-SD units around ``LEVEL``, a cell of repeat r and field f is

    y = LEVEL + delta * treated + repeat_r + field_f + noise,    noise ~ N(0, 1)

with field_f ~ N(0, ``FIELD_SD``) and repeat_r of SD ``s_control`` or ``s_treated`` (the SD
between repeats of each condition). ``shape`` says how the repeats vary: ``normal``, or
``skewed``, where the repeat's level is ``LEVEL * exp(N(0, s))`` (a few patients far above the
others; s is then the SD of the log, and delta multiplies the level by ``exp(delta)``).

Tests, each at alpha = 0.05, the share of ``N_SIMS`` experiments with p <= 0.05 (at delta = 0
the false-positive rate, else the power):

- welch_log: the report's test on a positive feature, ``welch_t`` on the logs of the repeat means;
- welch_raw: the same test on the repeat means (a feature with values that are not positive);
- student_log: Student's t with a pooled variance on the same logs (rejected by the ADR);
- permutation_log: the exact permutation test of the difference of the log means (rejected by the
  ADR: with 3 repeats a side its smallest p is 0.1), for at most 5 repeats a side;
- t_fields, t_cells: an unpaired t-test that counts every field, or every cell, as a replicate.

``coverage_log`` is the share of experiments whose 95% Welch interval holds the true
difference of the log means (``shape`` skewed, where it is ``delta`` up to the cells' noise).
The vectorised arithmetic is scipy's ``ttest_ind``; each setting checks it against the
package's ``welch_t`` on its first ``CHECKED`` experiments. Written to
``results/unpaired_welch.csv``, one row per setting. From the repository root::

    python data/simulations/unpaired_welch.py
"""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from morphocoverage.statistics import welch_t

ALPHA = 0.05
N_SIMS = 10000
CHECKED = 100
LEVEL = 10.0
FIELDS, CELLS = 3, 20
FIELD_SD = 0.2
EXACT_REPEATS = 5
RESULTS = Path(__file__).resolve().parent / "results"


def side(rng, repeats, spread, delta, shape):
    """The cells of one condition: ``(N_SIMS, repeats, FIELDS, CELLS)``."""
    levels = rng.normal(0, spread, (N_SIMS, repeats, 1, 1))
    if shape == "skewed":
        levels = LEVEL * np.exp(levels + delta)
    else:
        levels = LEVEL + delta + levels
    fields = rng.normal(0, FIELD_SD, (N_SIMS, repeats, FIELDS, 1))
    return levels + fields + rng.normal(0, 1, (N_SIMS, repeats, FIELDS, CELLS))


def permutation(treated, control):
    """The exact two-sided permutation p of the difference of means, per experiment."""
    values = np.concatenate([treated, control], axis=1)
    n, total = treated.shape[1], values.shape[1]
    chosen = np.zeros((0, total))
    for picked in itertools.combinations(range(total), n):
        row = np.full(total, -1 / (total - n))
        row[list(picked)] = 1 / n
        chosen = np.vstack([chosen, row])
    null = np.abs(values @ chosen.T)
    observed = np.abs(treated.mean(1) - control.mean(1))[:, None]
    return (null >= observed - 1e-12).mean(axis=1)


def run(shape, n_treated, n_control, s_treated, s_control, delta, seed):
    rng = np.random.default_rng(seed)
    treated = side(rng, n_treated, s_treated, delta, shape)
    control = side(rng, n_control, s_control, 0.0, shape)
    means = [cells.mean(axis=(2, 3)) for cells in (treated, control)]
    logs = [np.log(m) for m in means]
    welch = {
        "welch_log": stats.ttest_ind(*logs, axis=1, equal_var=False),
        "welch_raw": stats.ttest_ind(*means, axis=1, equal_var=False),
    }
    for name, found in welch.items():
        for i in range(CHECKED):
            mine = welch_t(means[0][i], means[1][i], name == "welch_log")
            np.testing.assert_allclose(mine["p"], found.pvalue[i], rtol=1e-9)
    p = {name: found.pvalue for name, found in welch.items()}
    p["student_log"] = stats.ttest_ind(*logs, axis=1).pvalue
    if max(n_treated, n_control) <= EXACT_REPEATS:
        p["permutation_log"] = permutation(*logs)
    flat = [cells.mean(axis=3).reshape(N_SIMS, -1) for cells in (treated, control)]
    p["t_fields"] = stats.ttest_ind(*flat, axis=1).pvalue
    flat = [cells.reshape(N_SIMS, -1) for cells in (treated, control)]
    p["t_cells"] = stats.ttest_ind(*flat, axis=1).pvalue
    interval = welch["welch_log"].confidence_interval(0.95)
    covered = np.mean((interval.low <= delta) & (delta <= interval.high))
    return {
        "shape": shape,
        "n_treated": n_treated,
        "n_control": n_control,
        "s_treated": s_treated,
        "s_control": s_control,
        "delta": delta,
        **{name: round(float(np.mean(values <= ALPHA)), 4) for name, values in p.items()},
        "coverage_log": round(float(covered), 4) if shape == "skewed" else np.nan,
    }


def main():
    sizes = [(n, n) for n in (3, 4, 5, 6, 7, 8)] + [(3, 6), (6, 3), (3, 8), (8, 3)]
    spreads = {
        "normal": [(0.0, 0.0), (0.25, 0.25), (0.5, 0.5), (1.0, 1.0), (1.0, 0.25)],
        "skewed": [(0.25, 0.25), (0.5, 0.5), (0.5, 0.1)],
    }
    deltas = {"normal": (0.0, 1.0, 2.0), "skewed": (0.0, 0.5, 1.0)}
    settings = [
        (shape, *n, *s, delta)
        for shape in spreads
        for delta in deltas[shape]
        for s in spreads[shape]
        for n in sizes
    ]
    rows = []
    for i, setting in enumerate(settings):
        rows.append(run(*setting, seed=2000 + i))
        print(rows[-1], flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(RESULTS / "unpaired_welch.csv", index=False, lineterminator="\n")


if __name__ == "__main__":
    main()
