"""Shape and tail: does today's evidence notice that a distribution is under-sampled, beyond the
number of fields? (#615; suggested by Pfannenstill, Ko and Fritzsche, Nature Methods 2026,
doi:10.1038/s41592-026-03297-2, whose supplementary parameters are not used: these scenarios are
inspired by the paper, not a reproduction of it.)

Eight distributions (``SHAPES``), each scaled to mean 0 and SD 1, so that only their shape differs.
The same distribution is put into fields in four ways (``FIELDS``): independent cells; cells of a
field that resemble each other (a fifth of the variance, on the normal scale); the same with
neighbouring fields alike, imaged side by side; and the same with uneven cell counts and empty
fields. A normal copula carries the resemblance, so every cell follows exactly the same distribution
in all four: only the organisation of the tissue changes.

At each look of ``LOOKS`` (fields imaged) three targets are scored against the known truth: the
mean, the 10%, 50% and 90% quantiles (the largest error of the three), and the share of cells above
``TAIL`` SD, a threshold fixed beforehand. The last is a different share in every distribution, so
the distributions are not equally hard. Two of the package's rules are read
(``FOVBootstrapEstimator``, whole fields resampled): the mean's and the quantiles' largest standard
error; a rule stops at the first look where 1.96 of them is at most ``TOLERANCE`` SD, and the stop
is false when the realized error of its own target is larger than that.

Two tables, over ``N_REPLICATES`` samples per setting:

- ``results/shapes_by_fields.csv``: per setting and look, the average errors, the share of samples
  whose error is above the tolerance (what a fixed number of fields gives), and Spearman's
  correlation between the evidence and the realized error among samples of the same number of
  fields: above 0, the evidence says something that counting fields does not. ``tail_blind`` is the
  share of samples without a single cell above the threshold although such cells exist.
- ``results/shapes_rules.csv``: per setting, how often each rule stopped, falsely, and after how
  many fields.

One sample per setting: biological repeats, missing values and measurement noise are left out. About
five minutes on four processors, from the repository root::

    PYTHONPATH=src python data/simulations/shapes.py [workers]
"""

from __future__ import annotations

import sys
import zlib
from collections.abc import Callable
from functools import cache
from itertools import product
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from morphocoverage import ObjectiveConfig, SamplingObjective, validate_input_tables
from morphocoverage.strategies.fov_bootstrap import FOVBootstrapEstimator

N_REPLICATES = 400
LOOKS = (6, 10, 15, 20, 30, 45, 60)
CELLS = 40
TOLERANCE = 0.15
TAIL = 2.5
QUANTILES = (0.1, 0.5, 0.9)
SHARE = 0.2  # of the variance that lies between fields, on the normal scale
ALIKE = 0.9  # correlation of one field's level with the next one's, side by side
RESAMPLES = 200
FIELDS = ("independent", "fields differ", "neighbours alike", "uneven counts")
RESULTS = Path(__file__).resolve().parent / "results"


def _bimodal(u: np.ndarray) -> np.ndarray:
    """Quantiles of 85% of cells around 0 and 15% around 5 (SD 1), read off a fine grid."""
    grid = np.linspace(-6, 11, 20001)
    return np.interp(u, 0.85 * stats.norm.cdf(grid) + 0.15 * stats.norm.cdf(grid, 5), grid)


SHAPES: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "uniform": lambda u: u,
    "normal": stats.norm.ppf,
    "poisson": lambda u: stats.poisson.ppf(u, 3),
    "gamma": lambda u: stats.gamma.ppf(u, 2),
    "exponential": stats.expon.ppf,
    "log-normal": lambda u: stats.lognorm.ppf(u, 0.6),
    "bimodal": _bimodal,
    "pareto": lambda u: stats.pareto.ppf(u, 4),
}


@cache
def _moments(shape: str) -> tuple[float, float]:
    """The mean and SD of a shape: known ones where a heavy tail makes a grid imprecise."""
    if shape == "pareto":
        return stats.pareto.mean(4), stats.pareto.std(4)
    values = SHAPES[shape]((np.arange(400_000) + 0.5) / 400_000)
    return float(values.mean()), float(values.std())


@cache
def truth(shape: str) -> dict[str, np.ndarray | float]:
    """The scaled distribution's quantiles and its share above ``TAIL``."""
    mean, sd = _moments(shape)
    grid = (SHAPES[shape]((np.arange(400_000) + 0.5) / 400_000) - mean) / sd
    quantiles = (SHAPES[shape](np.array(QUANTILES)) - mean) / sd
    return {"mean": 0.0, "quantiles": quantiles, "tail": float((grid > TAIL).mean())}


def sample(shape: str, fields: str, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """The field of each cell and its value, for the most fields imaged."""
    n = LOOKS[-1]
    counts = np.full(n, CELLS)
    if fields == "uneven counts":  # as many cells on average, about one field in nine empty
        counts = rng.negative_binomial(1, 1 / (1 + CELLS / 4), n) * 4
        counts[rng.random(n) < 0.03] = 0
    level = rng.normal(size=n)
    if fields == "neighbours alike":
        for i in range(1, n):
            level[i] = ALIKE * level[i - 1] + np.sqrt(1 - ALIKE**2) * level[i]
    share = 0.0 if fields == "independent" else SHARE
    field = np.repeat(np.arange(n), counts)
    z = np.sqrt(share) * level[field] + np.sqrt(1 - share) * rng.normal(size=len(field))
    mean, sd = _moments(shape)
    return field, (SHAPES[shape](stats.norm.cdf(z)) - mean) / sd


def _evidence(field: np.ndarray, values: np.ndarray, k: int, seed: int) -> dict[str, float]:
    """The two rules' evidence after ``k`` fields: 1.96 of their largest standard error."""
    data = validate_input_tables(
        pd.DataFrame({"position_id": field, "x": values}),
        fovs=pd.DataFrame({"position_id": range(k)}),
        feature_cols=["x"],
        observation_unit="cell",
    )
    objective = ObjectiveConfig(SamplingObjective.POPULATION)
    found = {}
    for target, summary, quantiles in (
        ("mean", "centroid", None),
        ("quantiles", "quantiles", QUANTILES),
    ):
        rule = FOVBootstrapEstimator(summary, None, RESAMPLES, seed, 5, quantiles)
        value = rule.estimate(data, objective=objective).quantities[rule.max_quantity].value
        found[target] = np.nan if value is None else 1.96 * value
    return found


def replicate(task: tuple[str, str, int]) -> list[dict[str, object]]:
    """One sample read at every look: its evidence and its realized errors."""
    shape, fields, number = task
    rng = np.random.default_rng([zlib.crc32(f"{shape}/{fields}".encode()), number])
    known = truth(shape)
    field, values = sample(shape, fields, rng)
    rows = []
    for k in LOOKS:
        seen = field < k
        x = values[seen]
        said = _evidence(field[seen], x, k, number)
        errors = {
            "mean": abs(x.mean()),
            "quantiles": np.abs(np.quantile(x, QUANTILES) - known["quantiles"]).max(),
            "tail": abs((x > TAIL).mean() - known["tail"]),
        }
        rows.append(
            {"shape": shape, "fields": fields, "replicate": number, "k": k}
            | {f"error_{name}": value for name, value in errors.items()}
            | {f"said_{name}": value for name, value in said.items()}
            | {"tail_share": known["tail"], "blind": float(known["tail"] > 0 and x.max() <= TAIL)}
        )
    return rows


def by_fields(rows: pd.DataFrame) -> pd.DataFrame:
    """Per setting and look: the errors, how many are too large, what the evidence adds."""
    found = []
    for (shape, fields, k), part in rows.groupby(["shape", "fields", "k"], sort=False):
        row = {"shape": shape, "fields": fields, "k": k, "tail_share": part["tail_share"].iloc[0]}
        for target in ("mean", "quantiles"):
            errors, said = part[f"error_{target}"], part[f"said_{target}"]
            row[f"{target}_error"] = errors.mean()
            row[f"{target}_too_large"] = (errors > TOLERANCE).mean()
            row[f"{target}_added"] = said.corr(errors, method="spearman")
        row["tail_error"] = part["error_tail"].mean()
        row["tail_blind"] = part["blind"].mean()
        found.append(row)
    return pd.DataFrame(found).round(4)


def rules(rows: pd.DataFrame) -> pd.DataFrame:
    """Per setting and rule: stops, false stops (of all samples) and the fields imaged; beside
    them, the tail's relative error at the stop and the quantiles' for a stop on the mean."""
    found = []
    for (shape, fields), part in rows.groupby(["shape", "fields"], sort=False):
        for rule in ("mean", "quantiles"):
            enough = part[part[f"said_{rule}"] <= TOLERANCE].groupby("replicate").head(1)
            n = part["replicate"].nunique()
            found.append(
                {
                    "shape": shape,
                    "fields": fields,
                    "rule": rule,
                    "stopped": len(enough) / n,
                    "false_stop": (enough[f"error_{rule}"] > TOLERANCE).sum() / n,
                    "fields_at_stop": enough["k"].mean(),
                    "quantiles_too_large_at_stop": (enough["error_quantiles"] > TOLERANCE).mean(),
                    "tail_relative_error_at_stop": (
                        enough["error_tail"] / enough["tail_share"].replace(0, np.nan)
                    ).mean(),
                }
            )
    return pd.DataFrame(found).round(4)


def main(workers: int = 4) -> None:
    """Both tables, written to ``results/``."""
    tasks = list(product(SHAPES, FIELDS, range(N_REPLICATES)))
    with Pool(workers) as pool:
        rows = pd.DataFrame(
            row for rows in pool.imap(replicate, tasks, chunksize=10) for row in rows
        )
    by_fields(rows).to_csv(RESULTS / "shapes_by_fields.csv", index=False)
    rules(rows).to_csv(RESULTS / "shapes_rules.csv", index=False)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 4)
