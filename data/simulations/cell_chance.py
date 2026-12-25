"""How often does the cell-level test give p <= 0.05 without an effect, and can a page say it?

The report prints that share for the experiment it describes ("with no real effect it gives
p <= 0.05 in about X% of experiments like this one"; ``sampling_unit._cell_chance``). The number
counts how much the repeats vary, not how much the fields or the wells do. This benchmark asks
whether an estimate from the experiment's own cells, counting them too, comes close to the real
share (owner, 25 December 2026: benchmark first, then decide).

**Experiments without an effect.** Each has R repeats, W wells a side and repeat, F fields a side
and repeat (F / W in each well). Every one is tested as the report does: each cell divided by its
repeat's control mean, all cells pooled, t-test (the randomization test's p to within its own
scatter). The real share of a setting is that of p <= 0.05 over its ``N`` experiments.

- *simulated*: ``y = LEVEL + batch_r + e_r (treated) + well + field + noise``, noise SD 1,
  ``CELLS`` cells a field, with SDs ``s_repeat`` (e_r), ``s_well`` and ``s_field``;
- *public, one well split* (idr0028, untreated wells; ``--fields-table``: any table of untreated
  cells, here the DMSO wells of JUMP): the fields of one well per repeat, at random, to the two
  sides (with W = 2, to four made-up wells): no biology and no difference between wells;
- *public, different wells* (idr0028): each side its own untreated wells, their fields at random;
- *public, shared wells* (idr0028): W = 2, both sides given half of the fields of the same two
  wells. No experiment is laid out so: it is here because the rough estimate of 25 December was
  tried on it.

**Estimates**, each turned into a share by ``2 P(Z > 1.96 / sqrt(k))``, ``k`` the variance of the
mean difference over what the test assumes (``2 / n`` in cell SDs squared, n cells a side and
repeat). ``between = max(0, variance of d over the repeats - within)``:

- ``now``: k = 1 + n between / 2, with ``within`` the variance of the page's bootstrap (wells,
  then fields within them, both drawn again): the number printed today;
- ``rough``: k = n (between + within) / 2, the same ``within``;
- ``fields``: the same with ``within`` from the fields as clusters inside their wells;
- ``wells``: the same with ``within`` from the wells as clusters where a side has two or more
  (their spread holds that of their fields), else from the fields;
- ``repeats``: k = n V / 2, V the variance of d over the repeats alone.

With one repeat, ``between`` cannot be estimated; the page prints the share at 0.25 and at 0.5.
There every estimate is given the true value of ``s_repeat`` (0 for a split well), so the
benchmark judges the rest of it.

**Close enough**, fixed before any result was looked at. The reader sees one number, from one
experiment. In a setting an estimate is close enough when

1. its mean over the experiments is within 5 points of the real share, or within a quarter of it;
2. in at least 4 experiments of 5 it is within 10 points of the real share, or within half as
   much again (real / 1.5 to 1.5 real).

An estimate may be printed for a design (R repeats, W wells a side) when it is close enough in
every setting of that design, simulated and public ("shared wells" apart). Otherwise the page
keeps "at least 5%".

Results: ``results/cell_chance.csv``, one row per setting and estimate. Usage, from the
repository root (a few minutes, one process)::

    PYTHONPATH=src python data/simulations/cell_chance.py [--fields-table NAME=TABLE.csv ...]

(``TABLE.csv``: ``biological_repeat``, ``technical_repeat``, ``field``, ``value``.)
"""

from __future__ import annotations

import argparse
from functools import cache
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from morphocoverage.sampling_unit._cell_chance import chance_without_effect
from morphocoverage.statistics import ALPHA

ROOT = Path(__file__).resolve().parents[2]
RESULTS = Path(__file__).resolve().parent / "results" / "cell_chance.csv"
N = 4000
SEED = 20261225
LEVEL, BATCH_SD, CELLS = 10.0, 0.5, 20
REPEATS, WELLS, FIELDS = (1, 2, 3), (1, 2), (6, 20)
# (s_repeat, s_well, s_field), in cell SDs.
SPREADS = (
    (0.0, 0.0, 0.0),
    (0.0, 0.0, 0.2),
    (0.0, 0.0, 0.4),
    (0.0, 0.2, 0.2),
    (0.25, 0.0, 0.2),
    (0.25, 0.2, 0.2),
    (0.5, 0.0, 0.2),
)
ESTIMATES = ("now", "rough", "fields", "wells", "repeats")


def simulated(rng, repeats, wells, fields, spread):
    """The count, sum and sum of squares of each field: arrays of the shape (experiments,
    repeats, sides, wells, fields of a well), side 0 the control."""
    s_repeat, s_well, s_field = spread
    shape = (N, repeats, 2, wells, fields // wells)
    centre = LEVEL + rng.normal(0, BATCH_SD, (N, repeats, 1, 1, 1))
    effect = rng.normal(0, s_repeat, (N, repeats, 1, 1, 1)) * np.array([0, 1])[:, None, None]
    centre = centre + effect + rng.normal(0, s_well, (*shape[:4], 1))
    centre = centre + rng.normal(0, s_field, shape)
    # A field's mean and variance of CELLS normal cells, drawn directly.
    means = centre + rng.normal(0, 1 / np.sqrt(CELLS), shape)
    squares = rng.chisquare(CELLS - 1, shape)
    counts = np.full(shape, float(CELLS))
    return counts, counts * means, squares + counts * means**2


def public(rng, plates, repeats, wells, fields, layout):
    """The same arrays from the fields of untreated wells; ``plates``: per repeat, its wells,
    each an array (field, [count, sum, sum of squares])."""
    each = fields // wells
    out = np.empty((N, repeats, 2, wells, each, 3))
    for i in range(N):
        for r, plate in enumerate(rng.permutation(len(plates))[:repeats]):
            pool = plates[plate]
            if layout == "one well split":
                own = pool[rng.integers(len(pool))]
                picked = own[rng.permutation(len(own))[: 2 * fields]]
                out[i, r] = picked.reshape(2, wells, each, 3)
            elif layout == "shared wells":
                for w, j in enumerate(rng.permutation(len(pool))[:wells]):
                    picked = pool[j][rng.permutation(len(pool[j]))[: 2 * each]]
                    out[i, r, :, w] = picked.reshape(2, each, 3)
            else:
                for (side, w), j in zip(
                    product(range(2), range(wells)), rng.permutation(len(pool)), strict=False
                ):
                    out[i, r, side, w] = pool[j][rng.permutation(len(pool[j]))[:each]]
    return out[..., 0], out[..., 1], out[..., 2]


def p_cells(counts, sums, squares):
    """The t-test on every cell, each divided by its repeat's control mean."""
    axes = (3, 4)
    n, s, q = (x.sum(axis=axes) for x in (counts, sums, squares))
    scale = (s[:, :, 0] / n[:, :, 0])[:, :, None]
    n, s, q = n.sum(1), (s / scale).sum(1), (q / scale**2).sum(1)
    spread = np.sqrt((q - s**2 / n) / (n - 1))
    ends = [v for side in (1, 0) for v in (s[:, side] / n[:, side], spread[:, side], n[:, side])]
    return stats.ttest_ind_from_stats(*ends).pvalue


def clusters(counts, sums, centre, axis):
    """The variance of a mean from its clusters along ``axis``, around ``centre``."""
    k = counts.shape[axis]
    residual = (sums - counts * centre) ** 2
    return residual.sum(axis) * k / (k - 1) / counts.sum(axis) ** 2


def spreads(counts, sums, squares):
    """Per experiment and repeat: d, and the variance of d within it by the bootstrap of the
    page, by the fields and by the wells, in cell SDs squared."""
    wells = counts.shape[3]
    n_w, s_w = counts.sum(4), sums.sum(4)
    n, s, q = n_w.sum(3), s_w.sum(3), squares.sum(axis=(3, 4))
    mean_w, mean = s_w / n_w, s / n
    pooled = ((q - s**2 / n).sum(2) / (n.sum(2) - 2))[:, :, None]
    share = (n_w / n[..., None]) ** 2
    by_field = clusters(counts, sums, mean_w[..., None], 4)  # of each well's mean
    fields = (share * by_field).sum(3)
    each = counts.shape[4]
    if wells > 1:
        by_well = clusters(n_w, s_w, mean[..., None], 3)
        # The page's bootstrap draws the wells, then their fields: both with (k - 1) / k of the
        # variance, the fields' twice (within the wells drawn, and in the wells' own spread).
        boot = by_well * (wells - 1) / wells + fields * (each - 1) / each
    else:
        by_well, boot = fields, fields * (each - 1) / each
    d = (mean[:, :, 1] - mean[:, :, 0]) / np.sqrt(pooled[:, :, 0])
    return d, *((v / pooled).sum(2) for v in (boot, fields, by_well))


@cache
def package_share():
    """The package's share on a fine grid of the variation it takes (2 cells a well), to read
    off for every experiment: a call for each takes minutes."""
    grid = np.linspace(0, 30, 3001)
    return grid, np.array([chance_without_effect(2, sd) for sd in grid])


def estimates(counts, sums, squares, s_repeat):
    """Each estimate's share for every experiment."""
    d, boot, fields, wells = spreads(counts, sums, squares)
    sizes = counts.sum(axis=(3, 4))
    per_well = (np.sum(sizes**2, axis=1) / sizes.sum(axis=1)).mean(axis=1)
    alone = d.shape[1] == 1
    total = np.full(len(d), s_repeat**2) if alone else np.var(d, axis=1, ddof=1)
    out = {}
    for name, within in (("now", boot), ("rough", boot), ("fields", fields), ("wells", wells)):
        within = within.mean(axis=1)
        between = total if alone else np.maximum(0, total - within)
        extra = between if name == "now" else between + within - 2 / per_well
        out[name] = extra
    if not alone:
        out["repeats"] = total - 2 / per_well
    grid, share = package_share()
    return {
        name: np.interp(np.sqrt(per_well / 2 * np.maximum(extra, 0)), grid, share)
        for name, extra in out.items()
    }


def judged(setting, arrays, s_repeat):
    """The rows of one setting: the real share, and each estimate against it."""
    real = float(np.mean(p_cells(*arrays) <= ALPHA))
    rows = []
    for name, said in estimates(*arrays, s_repeat).items():
        near = (np.abs(said - real) <= 0.10) | ((said >= real / 1.5) & (said <= real * 1.5))
        mean, share = float(said.mean()), float(near.mean())
        low, median, high = np.quantile(said, [0.1, 0.5, 0.9])
        average = abs(mean - real) <= max(0.05, real / 4)
        rows.append(
            {
                **setting,
                "real": real,
                "estimate": name,
                "mean": mean,
                "median": median,
                "p10": low,
                "p90": high,
                "near": share,
                "close_enough": bool(average and share >= 0.8),
            }
        )
    return rows


def plates_of(table):
    """Per repeat, its wells as arrays (field, [count, sum, sum of squares])."""
    value = table["value"].astype(float)
    table = table.assign(n=1.0, square=value**2)
    keys = ["biological_repeat", "technical_repeat", "field"]
    fields = table.groupby(keys)[["n", "value", "square"]].sum()
    out = {}
    for (repeat, _), well in fields.groupby(level=[0, 1]):
        out.setdefault(repeat, []).append(well.to_numpy())
    return list(out.values())


def idr0028():
    """The untreated wells of the three plates of the public screen idr0028."""
    folder = ROOT / "data" / "crick_idr"
    fovs = pd.read_csv(folder / "idr0028_screenB_plates_fovs.csv.gz")
    fovs = fovs[fovs["condition"] == "MOCK"]
    cells = pd.read_csv(folder / "idr0028_screenB_plates_nuclei.csv.gz").dropna()
    keys = ["biological_repeat", "image_file"]
    cells = cells.merge(fovs[[*keys, "technical_repeat"]], on=keys)
    return cells.rename(columns={"image_file": "field", "YAPTAZ_Ratio": "value"})


def main():
    parser = argparse.ArgumentParser(description="The cell-level test's chance without an effect")
    parser.add_argument("--fields-table", action="append", default=[], metavar="NAME=TABLE.csv")
    asked = parser.parse_args()
    rows = []
    seeds = iter(np.random.SeedSequence(SEED).spawn(500))
    for repeats, wells, fields, spread in product(REPEATS, WELLS, FIELDS, SPREADS):
        setting = {
            "data": "simulated",
            "layout": "different wells",
            "repeats": repeats,
            "wells": wells,
            "fields": fields,
            **dict(zip(("s_repeat", "s_well", "s_field"), spread, strict=True)),
        }
        arrays = simulated(np.random.default_rng(next(seeds)), repeats, wells, fields, spread)
        rows += judged(setting, arrays, spread[0])
    tables = {"idr0028": idr0028()}
    tables |= {k: pd.read_csv(v) for k, v in (t.split("=", 1) for t in asked.fields_table)}
    layouts = ("one well split", "different wells", "shared wells")
    for (name, table), layout, repeats, wells in product(tables.items(), layouts, REPEATS, WELLS):
        if (layout == "shared wells" and wells < 2) or (layout != layouts[0] and name != "idr0028"):
            continue
        if layout == "different wells" and repeats == 1:
            continue  # the true variation between these wells is not known
        plates = plates_of(table)
        for fields in (4, 6, 12):
            # Only the wells with fields enough for both sides.
            deep = [[w for w in plate if len(w) >= 2 * fields] for plate in plates]
            deep = [plate for plate in deep if len(plate) >= (1 if layout == layouts[0] else 4)]
            if len(deep) < repeats or fields // wells < 2:
                continue
            rng = np.random.default_rng(next(seeds))
            setting = {"data": name, "layout": layout, "repeats": repeats, "wells": wells}
            setting["fields"] = fields
            rows += judged(setting, public(rng, deep, repeats, wells, fields, layout), 0.0)
    result = pd.DataFrame(rows)
    result.to_csv(RESULTS, index=False, float_format="%.4g")
    kept = result[result["layout"] != "shared wells"]
    design = kept.groupby(["estimate", "repeats", "wells"])["close_enough"]
    print(design.agg(["sum", "size"]).unstack(["repeats", "wells"]).to_string())


if __name__ == "__main__":
    main()
