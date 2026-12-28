"""Does the advice hold? "Enough", the fields and repeats advised, and the live stop, against a
known truth (docs/developer/proposals/does-the-advice-hold.md).

Every answer is the program's own (``answers_in_report``, ``precision_now``,
``feature_discovery``, ``live_session``). Where only "reproducible" is asked, it is read from the
program's own tests on the repeat means (``reproducible``), without the slow bootstrap. ``check``
compares both with the full ``report()``. Then what was advised is really added, from the same
truth.

**The truth.** The value of a cell is ``LEVEL exp(s L - s^2 / 2 + s effect)``, the skewed
distribution of ``decisions/scalar.py`` (CV ``CV``, the median of the real data in
``decisions/results/real_parameters.csv``). ``L`` has variance 1, made of a part of the repeat that
the condition and its control share, a part of each well (one well for each condition and repeat:
the difference changes between repeats by it), a part of the field and the cell. ``FIELD_VARIATION``
and ``REPEAT_VARIATION`` hold the shares: little and much, from the real data (the share of the
field is 2% to 12% there, of repeat and well together 1% to 22% in 8 of 10 features). The effect is
in SD of ``L``: 0, 0.2, 0.5, 0.8. So the mean and the variance of each well are known exactly, and
with them the difference that endless fields of these wells would give (``true_difference``).

**Parts** (each experiment has its own seed; a setting is taken in turn from the grid):

- ``one``: one feature. The answers now; with as many other fields of the same wells; with the
  fields advised; with the repeats advised, added to these or as a new experiment; with all of it.
- ``thirty``: thirty correlated features (``RHO``), ten with the effect.
- ``live``: one well after the other, its fields one by one through ``live_session``; every other
  rule watches the same fields.

The randomization test takes 999 shuffles here, not 9999: it only makes "candidate".

About an hour and a half on four processors, from the repository root (a part runs alone; a run
that was interrupted goes on where it stopped)::

    python data/simulations/does_the_advice_hold.py check
    python data/simulations/does_the_advice_hold.py one thirty live --raw build/advice
    python data/simulations/does_the_advice_hold.py table --raw build/advice

``table`` writes ``results/does_the_advice_hold.csv``: one row for each promise and situation, with
the number of experiments, the share and its 95% interval (Wilson; with several features for each
experiment, from the spread between experiments).
"""

from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")  # one processor for each worker

import argparse
import itertools
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from morphocoverage.sampling_unit import condition_contrast, feature_discovery
from morphocoverage.sampling_unit import result_rules as rules
from morphocoverage.sampling_unit.experiment_needs import NOW, REPRODUCIBLE
from morphocoverage.sampling_unit.repeat_plan import repeats_needed
from morphocoverage.sampling_unit.repeats_verdict import CONFIRMED, repeats_verdict
from morphocoverage.statistics import cohen_d, log_scale, paired_t, repeat_values
from morphocoverage.strategies import (
    FixedFOVStrategy,
    FOVBootstrapStrategy,
    ScalarPrecisionStrategy,
)
from morphocoverage.workflows import Setup, live_session, report
from morphocoverage.workflows._answers import answers_in_report
from morphocoverage.workflows._enough_features import enough_by_feature
from morphocoverage.workflows._precision_now import precision_now

RESULTS = Path(__file__).resolve().parent / "results"
SEED = 20261228
LEVEL, CV = 100.0, 0.37
EFFECTS = {"none": 0.0, "small": 0.2, "medium": 0.5, "large": 0.8}
FIELD_VARIATION = {"little": 0.02, "much": 0.12}  # the share of the field
REPEAT_VARIATION = {"little": (0.03, 0.01), "much": (0.12, 0.08)}  # of the repeat, of the well
DISPERSION = 0.3  # of the number of cells between fields (``decisions/design.py``)
SHUFFLES = 999
RHO, FEATURES, CARRIERS = 0.5, 30, 10
FIRST, ADDED, OTHER, FRESH = 0, 1, 2, 3  # which fields are drawn
KEYS = ["effect", "repeats", "fields", "cells", "field_variation", "repeat_variation"]
GRIDS: dict[str, list[Any]] = {
    "one": [EFFECTS, (3, 4, 5, 6), (3, 5, 10, 20), (20, 50, 200), FIELD_VARIATION,
            REPEAT_VARIATION],
    "thirty": [EFFECTS, (3, 4, 6), (5, 10), (50,), FIELD_VARIATION, REPEAT_VARIATION],
    "live": [("none",), (1,), (60,), (20, 50, 200), FIELD_VARIATION, ("much",)],
}  # fmt: skip
EXPERIMENTS = {"one": 768 * 21, "thirty": 96 * 5, "live": 6 * 700}
CHUNK = {"one": 48, "thirty": 4, "live": 20}
LIVE_LIMIT, OFF = 0.05, 0.05  # the rules' own limit, and "too far from the truth"


class Truth:
    """One world: wells and fields drawn when asked for, the same ones each time."""

    def __init__(self, setting: dict[str, Any], seed: tuple[int, ...], features: int = 1) -> None:
        self.setting, self.seed = setting, seed
        self.names = [f"x{i}" for i in range(features)]
        self.s = float(np.sqrt(np.log1p(CV**2)))
        self.field = FIELD_VARIATION[setting["field_variation"]]
        self.repeat, self.well = REPEAT_VARIATION[setting["repeat_variation"]]
        self.inside = 1 - self.repeat - self.well  # the variance of L within a well
        carries = np.arange(features) < (CARRIERS if features > 1 else 1)
        self.effect = EFFECTS[setting["effect"]] * carries

    def _rng(self, *key: int) -> np.random.Generator:
        return np.random.default_rng(np.random.SeedSequence([SEED, *self.seed, *key]))

    def _normal(self, rng: np.random.Generator, n: int) -> np.ndarray:
        """``n`` rows of the features, correlated by ``RHO``."""
        own = rng.standard_normal((n, len(self.names)))
        if len(self.names) == 1:
            return own
        return np.sqrt(RHO) * rng.standard_normal((n, 1)) + np.sqrt(1 - RHO) * own

    def well_level(self, repeat: int, treated: int) -> np.ndarray:
        shared = self._normal(self._rng(repeat, 9), 1)[0] * np.sqrt(self.repeat)
        own = self._normal(self._rng(repeat, 7 + treated), 1)[0] * np.sqrt(self.well)
        return shared + own + treated * self.effect

    def true_mean(self, repeat: int, treated: int) -> np.ndarray:
        """The mean of one well with endless fields."""
        inside = self.s**2 * (self.inside - 1) / 2
        return LEVEL * np.exp(self.s * self.well_level(repeat, treated) + inside)

    def true_difference(self, repeats: range) -> np.ndarray:
        """The difference in SD (as Cohen's d) that endless fields of these wells give."""
        spread = np.expm1(self.s**2 * self.inside)
        found = []
        for r in repeats:
            control, treated = self.true_mean(r, 0), self.true_mean(r, 1)
            found.append((treated - control) / np.sqrt((control**2 + treated**2) / 2 * spread))
        return np.mean(found, axis=0)

    def fields_of(self, repeat: int, treated: int, n: int, block: int) -> tuple[np.ndarray, ...]:
        """``n`` fields of one well: the field of each cell, and the values."""
        rng = self._rng(repeat, treated, block)
        size = 1 / DISPERSION
        cells = rng.negative_binomial(size, size / (size + self.setting["cells"]), n)
        which = np.repeat(np.arange(n), cells)
        latent = (
            self.well_level(repeat, treated) + np.sqrt(self.field) * self._normal(rng, n)[which]
        )
        latent = latent + np.sqrt(self.inside - self.field) * self._normal(rng, len(which))
        return which, LEVEL * np.exp(self.s * latent - self.s**2 / 2)

    def tables(self, repeats: range, blocks: dict[int, int]) -> tuple[pd.DataFrame, pd.DataFrame]:
        """The cells and the fields of ``repeats``, ``blocks`` giving how many fields of each."""
        parts, values, fovs = [], [], []
        for r, treated, (block, n) in itertools.product(repeats, (0, 1), blocks.items()):
            which, found = self.fields_of(r, treated, n, block)
            names = np.array([f"{r}_{treated}_{block}_{k:03d}" for k in range(n)], dtype=object)
            side = ("control", "treated")[treated]
            parts.append(pd.DataFrame({"position_id": names[which], **_group(side, r)}))
            fovs.append(pd.DataFrame({"position_id": names, **_group(side, r)}))
            values.append(found)
        cells = pd.concat(parts, ignore_index=True)
        cells[self.names] = np.concatenate(values)
        return cells, pd.concat(fovs, ignore_index=True)


def _group(condition: str, repeat: int) -> dict[str, str]:
    name = f"R{repeat + 1}"
    return {"condition": condition, "biological_repeat": name, "repeat_group": name}


def _setup(names: list[str], **more: Any) -> Setup:
    return Setup(
        readout=names[0],
        features=tuple(names),
        control={"condition": "control"},
        observation_unit="cell",
        n_jobs=1,
        **more,
    )


def answers(tables: tuple[pd.DataFrame, pd.DataFrame], setup: Setup, candidates: bool) -> Any:
    """The answers of the report on ``tables`` (``results["answers"]``), from the steps of
    ``report`` that they read; ``candidates``: with the randomization test (the report of one
    feature does not use it for its verdict; without it, thirty features have no verdict)."""
    names, passes = setup.columns, None
    results: dict[str, Any] = {
        "contrast": condition_contrast(
            *tables,
            feature=setup.readout,
            random_state=setup.random_state,
            object_counts=(),
            cell_test=False,
            **setup.contrast_arguments,
            **setup.common,
        )
    }
    discovery = _discovery(tables, setup, names) if candidates else None
    if discovery is not None:
        passes = discovery.tests.set_index("feature")["passes"]
    if len(names) > 1:
        results["discovery"] = discovery
        results["enough_features"] = enough_by_feature(*tables, setup, discovery)
    found = answers_in_report(results, *tables, setup)
    table = found.table.set_index("feature").loc[names]
    return table.assign(passes=passes) if passes is not None else table, found.needs


def _discovery(tables: tuple[pd.DataFrame, pd.DataFrame], setup: Setup, names: list[str]) -> Any:
    return feature_discovery(
        *tables,
        features=names,
        random_state=setup.random_state,
        n_permutations=SHUFFLES,
        **setup.contrast_arguments,
        **setup.common,
    )


def reproducible(tables: tuple[pd.DataFrame, pd.DataFrame], setup: Setup) -> np.ndarray:
    """Which features the report calls reproducible: the paired test on the repeat means, the
    same direction in all; with several features also the randomization test."""
    cells, names = tables[0], setup.columns
    means = cells.groupby(["condition", "repeat_group"])[names].mean()
    good = []
    for name in names:
        a, b = (means.loc[side, name].to_numpy() for side in ("treated", "control"))
        p = paired_t(repeat_values(a, b, log_scale(cells[name].to_numpy()))[1])
        good.append(repeats_verdict(p, int((a < b).sum()), int((a > b).sum()), len(a)))
    found = np.array(good) == CONFIRMED
    if len(names) > 1 and found.any():
        kept = [name for name, yes in zip(names, found, strict=True) if yes]
        passes = _discovery(tables, setup, kept).tests.set_index("feature")["passes"]
        found[found] = passes.loc[kept].to_numpy(bool)
    return found


def difference(tables: tuple[pd.DataFrame, pd.DataFrame], name: str) -> float:
    """The difference as the answers give it: the mean of Cohen's d over the repeats."""
    held = tables[0].groupby(["condition", "repeat_group"])[name]
    values = {key: found.to_numpy() for key, found in held}
    repeats = sorted({repeat for _, repeat in values})
    return float(np.mean([cohen_d(values["treated", r], values["control", r]) for r in repeats]))


def one(setting: dict[str, Any], i: int) -> dict[str, Any]:
    """One experiment with one feature, and what following each advice gives."""
    world = Truth(setting, (1, i))
    setup, have = _setup(world.names), range(setting["repeats"])
    n = setting["fields"]

    def again(repeats: range, blocks: dict[int, int]) -> bool:
        return bool(reproducible(world.tables(repeats, blocks), setup)[0])

    tables = world.tables(have, {FIRST: n})
    now = answers(tables, setup, False)[0].iloc[0]
    row = {
        "truth": world.true_difference(have)[0],
        "difference": now.difference,
        "p": now.p,
        "reproducible": now.result == rules.REPRODUCIBLE,
        "result": now.result,
        "imaged": now.imaged,
        "limit": now.stable_limit,
        "moves_by": now.moves_by,
        "fields_needed": now.fields_needed,
        "repeats_needed": now.repeats_needed,
        "advice": now.advice,
        "same_direction": now.same_direction,
        "again": again(range(200, 200 + len(have)), {FIRST: n}),
    }
    if (i // 768) % 3 == 0:  # the slow parts, on every third turn of the grid
        row["candidate"] = bool(_discovery(tables, setup, world.names).tests["passes"].iloc[0])
        row |= _precise(world, setup, n)
    if now.imaged == rules.NOT_JUDGED:
        fields = max(n, rules.MIN_FIELDS)  # "at least 5 fields"
    else:
        other = world.tables(have, {OTHER: n})
        row["other_difference"] = difference(other, world.names[0])
        row["other"] = bool(reproducible(other, setup)[0])
        wanted = rules.MORE_FIELDS in now.advice and np.isfinite(now.fields_needed)
        fields = max(n, int(now.fields_needed)) if wanted else n
    more = rules.MORE_REPEATS in now.advice and np.isfinite(now.repeats_needed)
    repeats = max(len(have) + 1, int(now.repeats_needed)) if more else len(have)
    if np.isfinite(now.fields_needed) and now.fields_needed > n:
        blocks = {FIRST: n, ADDED: int(now.fields_needed) - n}
        wide = answers(world.tables(have, blocks), setup, False)[0].iloc[0]
        row |= {"wide_imaged": wide.imaged, "wide_difference": wide.difference}
        row["wide_limit"] = wide.stable_limit
    if more:
        row["repeats_advised"] = repeats
        row["added"] = again(range(repeats), {FIRST: n})
        row["fresh"] = again(range(100, 100 + repeats), {FIRST: n})
    if more or fields > n:  # all the advice followed, once
        blocks = {FIRST: n, ADDED: fields - n} if fields > n else {FIRST: n}
        row |= {"followed": again(range(repeats), blocks), "followed_fields": fields}
        row["followed_repeats"] = repeats
    return row


def _precise(world: Truth, setup: Setup, n: int) -> dict[str, Any]:
    """The fields advised for a precise mean of one well, and whether its rule is met then."""

    def look(blocks: dict[int, int]) -> Any:
        cells, fovs = world.tables(range(1), blocks)
        mine = [t[t["condition"] == "control"].reset_index(drop=True) for t in (cells, fovs)]
        return mine[0], precision_now(*mine, setup, [setup.readout]).iloc[0]

    _, now = look({FIRST: n})
    row: dict[str, Any] = {"mean_needs": now.needs, "mean_error": now.error}
    if np.isfinite(now.needs):
        cells, then = look({FIRST: n, ADDED: int(now.needs) - n})
        off = cells[setup.readout].mean() / world.true_mean(0, 0)[0] - 1
        row |= {"mean_met": bool(np.isnan(then.needs)), "mean_off": off}
    return row


def thirty(setting: dict[str, Any], i: int) -> dict[str, Any]:
    """One experiment with thirty correlated features, ten with the effect."""
    world = Truth(setting, (2, i), FEATURES)
    setup, have, n = _setup(world.names), range(setting["repeats"]), setting["fields"]
    real = (world.effect != 0).astype(bool)

    def said(good: Any, name: str) -> dict[str, float]:
        return {f"{name}_true": good[real].sum(), f"{name}_false": good[~real].sum()}

    def again(repeats: range, name: str) -> dict[str, float]:
        return said(reproducible(world.tables(repeats, {FIRST: n}), setup), name)

    now, needs = answers(world.tables(have, {FIRST: n}), setup, True)
    true = world.true_difference(have)
    enough = now["imaged"].isin((rules.ENOUGH, rules.WELLS_UNKNOWN)).to_numpy()
    inside = (np.abs(now["difference"] - true) <= now["stable_limit"]).to_numpy()
    passes = now["passes"].to_numpy(bool)
    row: dict[str, Any] = {
        "real": real.sum(),
        "null": (~real).sum(),
        **said(now["result"].eq(rules.REPRODUCIBLE).to_numpy(), "now"),
        **again(range(200, 200 + len(have)), "again"),
        "candidate_true": passes[real].sum(),
        "candidate_false": passes[~real].sum(),
        "enough": enough.sum(),
        "enough_inside": (enough & inside).sum(),
    }
    fields = next(needs[needs["about"].eq(NOW)].itertuples())
    if not fields.reason and fields.now < fields.results and fields.fields_per_well > n:
        blocks = {FIRST: n, ADDED: int(fields.fields_per_well) - n}
        stable = answers(world.tables(have, blocks), setup, False)[0]["stable"]
        row |= {
            "fields_advised": fields.fields_per_well,
            "stable_promised": fields.results,
            "stable_found": int(stable.sum()),
        }
    plans = needs[needs["about"].eq(REPRODUCIBLE) & needs["reason"].eq("")]
    more = [p for p in plans.itertuples() if np.isfinite(p.repeats) and p.results > p.now]
    if more:  # the first is the one the answer names
        repeats = int(more[0].repeats)
        row |= {
            "repeats_advised": repeats,
            "promised": more[0].results,
            "promised_now": more[0].now,
        }
        row |= again(range(repeats), "added") | again(range(100, 100 + repeats), "fresh")
    return row


def live_rules(name: str) -> dict[str, Any]:
    """The rules that are only shown: each on the same fields as the session's own pair."""
    at = LIVE_LIMIT * LEVEL
    return {
        "per field, without the margin": ScalarPrecisionStrategy(name, LIVE_LIMIT, "fov", "point"),
        "counts cells": ScalarPrecisionStrategy(name, LIVE_LIMIT, "object", "upper_95"),
        "bootstrap of fields": FOVBootstrapStrategy(
            "centroid", at, None, 200, 0, 2, features=(name,)
        ),
        **{f"always {k} fields": FixedFOVStrategy(k) for k in (5, 10, 20)},
    }


def live(setting: dict[str, Any], i: int) -> dict[str, Any]:
    """One well, field by field in random order (the fields are drawn independently): where the
    session and each watched rule first say enough, and how far the mean is then."""
    world = Truth(setting, (3, i))
    name, limit = world.names[0], setting["fields"]
    shown = live_rules(name)
    label = {rule.config_id: key for key, rule in shown.items()}
    label |= {
        ScalarPrecisionStrategy(name, LIVE_LIMIT, "fov", "upper_95").config_id: "per field",
        ScalarPrecisionStrategy(name, LIVE_LIMIT, "object", "upper_95").config_id: "counts cells",
    }
    # The pair of a live session decides; the rule that counts cells is in it.
    watched = tuple(r for key, r in shown.items() if key != "counts cells")
    session = live_session(_setup(world.names, watched_rules=watched))
    which, values = world.fields_of(0, 0, limit, FIRST)
    truth = world.true_mean(0, 0)[0]
    held = np.bincount(which, minlength=limit)
    means = np.cumsum(np.bincount(which, values[:, 0], limit)) / np.cumsum(held)
    off, stops = means / truth - 1, {}
    names = {"live session", *label.values()}
    for k in range(limit):
        cells = pd.DataFrame({name: values[which == k, 0], "position_id": k, **_group("a", 0)})
        decides = session.add_fov(cells, {"position_id": k, **_group("a", 0)})
        for result in (*decides, *session.watched_results):
            if _stop(result):
                stops.setdefault(label[result.config_id], k + 1)
        if all(map(_stop, decides)):
            stops.setdefault("live session", k + 1)
        if set(stops) == names:
            break
    row: dict[str, Any] = {f"off_{k + 1}": off[k] for k in range(limit)}
    for key in names:
        row[f"stop: {key}"] = stops.get(key, np.nan)
    return row


def _stop(result: Any) -> bool:
    return result.rule_decision is not None and result.rule_decision.value == "stop"


PARTS = {"one": one, "thirty": thirty, "live": live}


def _setting(part: str, i: int) -> dict[str, Any]:
    grid = list(itertools.product(*GRIDS[part]))
    return dict(zip(KEYS, grid[i % len(grid)], strict=True))


def _chunk(part: str, first: int, last: int, raw: Path) -> None:
    path = raw / part / f"{first:06d}.csv"
    if path.exists():
        return
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i in range(first, last):
            setting = _setting(part, i)
            rows.append({"i": i, **setting, **PARTS[part](setting, i)})
    partial = path.with_suffix(".part")
    pd.DataFrame(rows).to_csv(partial, index=False)
    partial.rename(path)


def run(part: str, raw: Path, experiments: int, workers: int) -> None:
    """The experiments of one part, written to ``raw`` in chunks that a later run skips."""
    (raw / part).mkdir(parents=True, exist_ok=True)
    size = CHUNK[part]
    with ProcessPoolExecutor(workers) as pool:
        jobs = [
            pool.submit(_chunk, part, first, min(first + size, experiments), raw)
            for first in range(0, experiments, size)
        ]
        for job in jobs:
            job.result()
    print(f"{part}: {experiments} experiments", flush=True)


def check() -> None:
    """The answers used here are those of the full report, on a few experiments."""
    columns = ["difference", "p", "moves_by", "imaged", "fields_needed", "result", "advice",
               "repeats_needed"]  # fmt: skip
    for part, i, features in (("one", 170, 1), ("one", 401, 1), ("thirty", 29, FEATURES)):
        world = Truth(_setting(part, i), (0, i), features)
        setup = _setup(world.names, tolerances=(0.05,))
        tables = world.tables(range(3), {FIRST: 5})
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mine, needs = answers(tables, setup, features > 1)
            quick = reproducible(tables, setup)
            full = report(*tables, setup).results["answers"]
        theirs = full.table.set_index("feature").loc[world.names]
        assert list(quick) == list(theirs["result"] == rules.REPRODUCIBLE)
        off = [difference(tables, x) for x in world.names]
        np.testing.assert_allclose(off, theirs["difference"], rtol=1e-9)
        pd.testing.assert_frame_equal(mine[columns], theirs[columns])
        pd.testing.assert_frame_equal(
            needs[needs["about"] != "mean of each well"].reset_index(drop=True),
            full.needs[full.needs["about"] != "mean of each well"].reset_index(drop=True),
        )
        print(f"{features} feature(s), {part} {i}: the same as report()", flush=True)


def _wilson(good: int, n: int) -> tuple[float, float]:
    """The 95% interval of a share."""
    z2, share = 1.96**2, good / n
    middle = (share + z2 / (2 * n)) / (1 + z2 / n)
    half = 1.96 * np.sqrt(share * (1 - share) / n + z2 / (4 * n**2)) / (1 + z2 / n)
    return middle - half, middle + half


class Table:
    """The rows of the result table."""

    def __init__(self) -> None:
        self.rows: list[dict[str, Any]] = []

    def add(self, asked: str, where: str, n: int, value: float, ends: Any, unit: str) -> None:
        """One row: a share with its 95% interval, or a median with its 10% and 90% points."""
        low, high = ends
        numbers = {"experiments": n, "value": value, "low": low, "high": high}
        self.rows.append({"question": asked, "situation": where, "unit": unit, **numbers})

    def share(self, asked: str, yes: pd.Series, by: pd.DataFrame, names: list[str]) -> None:
        """The share of ``yes`` in all, and for each value of each of ``names``; ``a x b``
        crosses two. A missing ``yes`` was not asked."""
        yes = yes.dropna().astype(bool)
        by = by.loc[yes.index]
        for where, mine in _split(yes, by, names):
            if len(mine):
                good = int(mine.sum())
                self.add(asked, where, len(mine), good / len(mine), _wilson(good, len(mine)), "%")

    def median(self, asked: str, x: pd.Series, by: pd.DataFrame, names: list[str]) -> None:
        """The median of ``x`` with its 10% and 90% points, as ``share`` splits it."""
        x = x.dropna()
        for where, mine in _split(x, by.loc[x.index], names):
            if len(mine):
                low, middle, high = np.quantile(mine, (0.1, 0.5, 0.9), method="nearest")
                self.add(asked, where, len(mine), middle, (low, high), "median")

    def ratio(self, asked: str, part: pd.Series, whole: pd.Series, by: Any, names: Any) -> None:
        """``part`` of ``whole``, both counted in each experiment: the interval from the spread
        between experiments, since the features of one are alike."""
        whole = whole[whole > 0].dropna()
        for where, mine in _split(whole, by.loc[whole.index], names):
            if len(mine) > 1:
                value = part[mine.index].sum() / mine.sum()
                left = part[mine.index] - value * mine
                half = 1.96 * np.sqrt(np.square(left).sum()) / mine.sum()
                self.add(asked, where, len(mine), value, (value - half, value + half), "%")


def _split(x: pd.Series, by: pd.DataFrame, names: list[str]) -> Any:
    yield "all", x
    for name in names:
        keys = [by[key] for key in name.split(" x ")]
        for value, mine in x.groupby(keys, sort=False):
            said = zip(name.split(" x "), value, strict=True)
            yield ", ".join(f"{key} {v}" for key, v in said), mine


def _raw(part: str, raw: Path) -> pd.DataFrame:
    found = pd.concat(map(pd.read_csv, sorted((raw / part).glob("*.csv"))), ignore_index=True)
    # Within a name the order of the grid, not of the alphabet.
    order = [{v: k for k, v in enumerate(grid)} for grid in GRIDS[part]]
    places = [found[key].map(o) for key, o in zip(KEYS, order, strict=True)]
    return found.iloc[np.lexsort(places[::-1])].reset_index(drop=True)


def _true_repeats(row: Any) -> float:
    """The repeats that the paired test needs for its planned chance, from the truth."""
    s2 = np.log1p(CV**2)
    field = FIELD_VARIATION[row.field_variation]
    shared, well = REPEAT_VARIATION[row.repeat_variation]
    cells = np.expm1(s2 * (1 - shared - well - field)) / row.cells
    inside = (np.expm1(s2 * field) * (1 + DISPERSION + 1 / row.cells) + cells) / row.fields
    delta = np.sqrt(s2) * EFFECTS[row.effect]
    return (
        repeats_needed(delta, float(np.sqrt(2 * (s2 * well + inside))), 0.05) if delta else np.nan
    )


def _table_one(d: pd.DataFrame, t: Table) -> None:
    null, real = d["effect"].eq("none"), d["effect"].ne("none")
    judged = d["imaged"].ne(rules.NOT_JUDGED)
    enough = d["imaged"].isin((rules.ENOUGH, rules.WELLS_UNKNOWN))
    off, moved = (
        (d["difference"] - d["truth"]).abs(),
        (d["other_difference"] - d["difference"]).abs(),
    )
    wells = ["field_variation", "fields", "cells", "effect", "repeats"]
    t.share("enough: said", enough[judged], d, [*wells, "field_variation x fields"])
    asked = "enough: the result is within its limit of the truth of these wells"
    t.share(asked, (off <= d["limit"])[enough], d, wells)
    asked = "enough: with other fields of the same wells it moves by its limit or less"
    t.share(asked, (moved <= d["limit"])[enough], d, wells)
    asked = "enough: with other fields the verdict (reproducible or not) stays"
    t.share(asked, (d["other"] == d["reproducible"])[enough], d, ["effect", "repeats"])
    t.share("the ± covers the truth of these wells", (off <= d["moves_by"])[judged], d, wells)
    t.share("the ± covers a second set of fields", (moved <= d["moves_by"])[judged], d, wells)

    wide = d["wide_limit"].notna()
    near = (d["wide_difference"] - d["truth"]).abs() <= d["wide_limit"]
    said = d["wide_imaged"].isin((rules.ENOUGH, rules.WELLS_UNKNOWN))
    asked = "fields advised, then imaged: the report says enough"
    t.share(asked, said[wide], d, ["field_variation", "fields", "cells"])
    asked = "fields advised, then imaged: within the limit of the truth"
    t.share(asked, near[wide], d, ["field_variation", "fields", "cells"])
    # What was really needed: the real movement of the experiments of one setting.
    spread = (d["difference"] - d["truth"])[judged].groupby([d[k] for k in KEYS]).std()
    moves = 1.96 * pd.Series(pd.MultiIndex.from_frame(d[KEYS]).map(spread), d.index)
    needed = d["fields"] * (moves / d["limit"]) ** 2
    share = (d["fields_needed"] / needed)[wide]
    t.median("fields advised / fields really needed", share, d, ["field_variation", "fields"])
    t.median("fields advised", d["fields_needed"][wide], d, ["field_variation", "fields"])

    good = d["reproducible"].astype(bool)
    by = ["repeats", "repeat_variation", "field_variation", "fields", "cells"]
    t.share("no difference: called reproducible", good[null], d, by)
    t.share("no difference: the randomization test makes it a candidate",
            d["candidate"][null], d, [*by, "repeats x repeat_variation"])  # fmt: skip
    both = d["candidate"].astype("boolean") & good
    t.share("no difference: candidate and reproducible", both[null], d, ["repeat_variation"])
    t.share("no difference: more repeats advised", d["added"].notna()[null], d, by)
    ever = good | d["followed"].eq(True)
    asked = "no difference: called reproducible now, or once the advice was followed"
    t.share(asked, ever[null], d, by)
    t.share("no difference: reproducible once the advised repeats were added",
            d["added"][null], d, by)  # fmt: skip
    size = ["effect", "effect x repeat_variation", "effect x repeats"]
    t.share("true difference: called reproducible", good[real], d, size)
    t.share("true difference: called reproducible, done again as it was",
            d["again"][real & good], d, size)  # fmt: skip
    t.share("true difference: a candidate", d["candidate"][real], d, size)
    more = d["added"].notna()
    t.share("true difference, not reproducible yet: a number of repeats advised",
            more[real & ~good], d, size)  # fmt: skip
    size += ["repeats", "repeat_variation", "repeats_advised"]
    asked = "true difference: reproducible once the advised repeats were added"
    t.share(asked, d["added"][real], d, size)
    asked = "true difference: reproducible in a new experiment with the advised repeats"
    t.share(asked, d["fresh"][real], d, size)
    asked = "true difference: reproducible now, or once all the advice was followed"
    t.share(asked, ever[real], d, size[:3])
    truly = d[KEYS].drop_duplicates()
    truly = truly.assign(truly=[_true_repeats(row) for row in truly.itertuples()])
    truly = d[KEYS].merge(truly, on=KEYS, how="left")["truly"]
    advised = d["repeats_advised"]
    t.median("repeats advised", advised[real], d, size[:3])
    t.median("repeats really needed, where repeats were advised", truly[real & more], d, size[:3])
    t.share("fewer repeats advised than really needed", (advised < truly)[real & more], d, size)
    ruled = d["advice"].str.contains(rules.RULED_OUT, regex=False)
    t.share("a large difference said to be ruled out", ruled, d, ["effect"])
    for words in sorted({w for a in d["advice"] for w in a.split("; ")}):
        has = d["advice"].str.split("; ").map(lambda given, w=words: w in given)
        t.share(f"advice given: {words}", has, d, ["effect"])

    t.share("precise mean: its rule is met with the fields advised", d["mean_met"], d, wells[:3])
    asked = "precise mean: within 5% of the truth with the fields advised"
    t.share(asked, (d["mean_off"].abs() <= OFF)[d["mean_off"].notna()], d, wells[:3])


def _table_thirty(d: pd.DataFrame, t: Table) -> None:
    by, more = ["repeats", "repeat_variation", "effect"], d["repeats_advised"].notna()
    d["one"], both = 1, d["effect"].ne("none")
    total = d["real"] + d["null"]
    # Without an effect all thirty are null; ``null`` counts them.
    t.ratio("feature without a difference: called reproducible", d["now_false"], d["null"], d, by)
    t.share("one or more features without a difference called reproducible",
            d["now_false"] > 0, d, by)  # fmt: skip
    t.ratio("feature without a difference: a candidate", d["candidate_false"], d["null"], d, by)
    t.ratio("feature with a difference: called reproducible",
            d["now_true"][both], d["real"][both], d, [*by, "effect x repeats"])  # fmt: skip
    t.ratio("feature called reproducible that has no difference", d["now_false"],
            d["now_false"] + d["now_true"], d[both], ["effect"])  # fmt: skip
    t.ratio("enough: within its limit of the truth", d["enough_inside"], d["enough"], d, by)
    given = d["stable_promised"].notna()
    t.ratio("fields advised for all: stable features found / promised",
            d["stable_found"][given], d["stable_promised"][given], d, by[1:2])  # fmt: skip
    for kind, said in (("added", "added"), ("fresh", "in a new experiment")):
        found = d[f"{kind}_true"] + d[f"{kind}_false"]
        t.ratio(f"repeats advised for all, {said}: reproducible features found / promised",
                found[more], d["promised"][more], d, by)  # fmt: skip
        t.ratio(f"repeats advised for all, {said}: feature with a difference found",
                d[f"{kind}_true"][more & both], d["real"][more & both], d, by)  # fmt: skip
        t.ratio(f"repeats advised for all, {said}: feature without a difference found",
                d[f"{kind}_false"][more], d["null"][more], d, by)  # fmt: skip
    t.ratio("features promised with the repeats advised", d["promised"][more], total[more], d, by)


def _table_live(d: pd.DataFrame, t: Table) -> None:
    off = d[[f"off_{k + 1}" for k in range(60)]].to_numpy()
    wells = ["field_variation x cells", "field_variation", "cells"]
    # The fields really needed: from here on, the usual error of the mean is 5% or less.
    keys = [d["field_variation"], d["cells"]]
    usual = np.sqrt(pd.DataFrame(np.square(off), d.index).groupby(keys, sort=False).mean())
    first = usual.apply(lambda row: 60 - int((row.to_numpy()[::-1] <= OFF).argmin()), axis=1) + 1
    needed = pd.Series(pd.MultiIndex.from_arrays(keys).map(first), d.index)
    t.median("fields really needed (usual error of the mean 5% or less)", needed, d, wells)
    for column in [c for c in d if c.startswith("stop: ")]:
        rule, stop = column.removeprefix("stop: "), d[column]
        done = stop.notna()
        t.share(f"{rule}: enough within 60 fields", done, d, wells)
        t.median(f"{rule}: fields asked for", stop, d, wells)
        at = pd.Series(np.nan, d.index)
        at[done] = off[np.flatnonzero(done), stop[done].astype(int) - 1]
        t.median(f"{rule}: distance from the truth in %", 100 * at.abs(), d, wells)
        t.share(f"{rule}: more than 5% off at the stop", (at.abs() > OFF)[done], d, wells)
        t.share(f"{rule}: stopped before the fields really needed", (stop < needed)[done], d, wells)


def write_table(raw: Path) -> None:
    """``results/does_the_advice_hold.csv`` from the experiments in ``raw``."""
    parts = []
    for part, rows in (("one", _table_one), ("thirty", _table_thirty), ("live", _table_live)):
        table = Table()
        rows(_raw(part, raw), table)
        parts.append(pd.DataFrame(table.rows).assign(part=part))
    found = pd.concat(parts, ignore_index=True)
    share = found["unit"].eq("%")
    found.loc[share, ["value", "low", "high"]] *= 100
    found = found[["part", "question", "situation", "experiments", "value", "low", "high", "unit"]]
    found.round(1).to_csv(RESULTS / "does_the_advice_hold.csv", index=False, lineterminator="\n")
    print(f"{len(found)} rows", flush=True)


def main() -> None:
    """Run the parts named, or ``check``, or ``table``."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("what", nargs="+", choices=[*PARTS, "check", "table"])
    parser.add_argument("--raw", type=Path, default=Path("build/advice"))
    parser.add_argument("--experiments", type=int)
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    given = parser.parse_args()
    for what in given.what:
        if what == "check":
            check()
        elif what == "table":
            write_table(given.raw)
        else:
            run(what, given.raw, given.experiments or EXPERIMENTS[what], given.workers)


if __name__ == "__main__":
    main()
