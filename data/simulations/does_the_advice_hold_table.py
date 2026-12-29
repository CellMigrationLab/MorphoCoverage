"""The result table of ``does_the_advice_hold.py``: how often each promise held.

A share has its 95% interval: Wilson's; for the features of ``thirty``, which are alike within an
experiment, from the spread between experiments. A median has its 10% and 90% points instead.
"""

from __future__ import annotations

import itertools
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from does_the_advice_hold import (
    CV,
    DISPERSION,
    EFFECTS,
    FIELD_VARIATION,
    GRIDS,
    KEYS,
    OFF,
    REPEAT_VARIATION,
    SEED,
)
from scipy import stats

from morphocoverage.sampling_unit import result_rules as rules
from morphocoverage.sampling_unit.repeat_plan import ALPHA, paired_power, repeats_needed


def _wilson(good: int, n: int) -> tuple[float, tuple[float, float]]:
    """A share and its 95% interval."""
    z2, share = 1.96**2, good / n
    middle = (share + z2 / (2 * n)) / (1 + z2 / n)
    half = 1.96 * np.sqrt(share * (1 - share) / n + z2 / (4 * n**2)) / (1 + z2 / n)
    return share, (middle - half, middle + half)


class Table:
    """The rows of the result table from the experiments ``d`` of one part."""

    def __init__(self, d: pd.DataFrame) -> None:
        self.d, self.rows = d, []

    def _split(self, x: pd.Series, names: list[str]) -> Any:
        """``x`` in all, then for each value of each of ``names``; ``a x b`` crosses two."""
        yield "all", x
        for name in names:
            keys = name.split(" x ")
            for value, mine in x.groupby([self.d.loc[x.index, k] for k in keys], sort=False):
                yield ", ".join(f"{k} {v}" for k, v in zip(keys, value, strict=True)), mine

    def _add(self, unit: str, asked: str, x: pd.Series, names: list[str], read: Any) -> None:
        for where, mine in self._split(x.dropna(), names):
            if len(mine) > 1:
                value, (low, high) = read(mine)
                row = {"question": asked, "situation": where, "experiments": len(mine)}
                self.rows.append({**row, "value": value, "low": low, "high": high, "unit": unit})

    def share(self, asked: str, yes: pd.Series, names: list[str]) -> None:
        """The share of ``yes``, with its 95% interval; a missing one was not asked."""
        self._add("%", asked, yes, names, lambda x: _wilson(int(x.sum()), len(x)))

    def median(self, asked: str, x: pd.Series, names: list[str]) -> None:
        """The median, and as low and high the 10% and 90% points."""

        def read(mine: pd.Series) -> Any:
            low, middle, high = np.quantile(mine, (0.1, 0.5, 0.9), method="nearest")
            return middle, (low, high)

        self._add("median", asked, x, names, read)

    def ratio(self, asked: str, part: pd.Series, whole: pd.Series, names: list[str]) -> None:
        """``part`` of ``whole``, both counted in each experiment: the interval from the spread
        between experiments, since the features of one are alike."""

        def read(mine: pd.Series) -> Any:
            value = part[mine.index].sum() / mine.sum()
            left = part[mine.index] - value * mine
            half = 1.96 * np.sqrt(np.square(left).sum()) / mine.sum()
            return value, (value - half, value + half)

        self._add("%", asked, whole[whole > 0], names, read)


def _raw(part: str, raw: Path) -> pd.DataFrame:
    """The experiments of one part, in the order of the grid."""
    found = pd.concat(map(pd.read_csv, sorted((raw / part).glob("*.csv"))), ignore_index=True)
    order = [found[k].map({v: n for n, v in enumerate(g)}) for k, g in zip(KEYS, GRIDS[part])]
    return found.iloc[np.lexsort(order[::-1])].reset_index(drop=True)


def _planned(row: Any) -> dict[str, float]:
    """What the paired test really needs, from the truth of one setting: the difference and the
    SD between repeats that it reads, and the repeats for its planned chance."""
    s2, field = np.log1p(CV**2), FIELD_VARIATION[row.field_variation]
    shared, well = REPEAT_VARIATION[row.repeat_variation]
    cells = np.expm1(s2 * (1 - shared - well - field)) / row.cells
    inside = (np.expm1(s2 * field) * (1 + DISPERSION + 1 / row.cells) + cells) / row.fields
    sd, delta = float(np.sqrt(2 * (s2 * well + inside))), float(np.sqrt(s2) * EFFECTS[row.effect])
    return {"sd": sd, "delta": delta, "truly": repeats_needed(delta, sd, ALPHA)}


def _enough(t: Table) -> None:
    """ "Did I image enough?" and the fields advised."""
    d = t.d
    judged = d["imaged"].ne(rules.NOT_JUDGED)
    enough = d["imaged"].isin((rules.ENOUGH, rules.WELLS_UNKNOWN))
    off = (d["difference"] - d["truth"]).abs()
    moved = (d["other_difference"] - d["difference"]).abs()
    by = ["field_variation", "fields", "cells", "effect", "repeats"]
    t.share("enough: said", enough[judged], by)
    t.share("enough: within its limit of the truth of these wells", (off <= d["limit"])[enough], by)
    asked = "enough: with other fields of these wells it moves by its limit or less"
    t.share(asked, (moved <= d["limit"])[enough], by)
    asked = "enough: with other fields the verdict (reproducible or not) stays"
    t.share(asked, (d["other"] == d["reproducible"])[enough], ["effect", "repeats"])
    t.share("the +/- covers the truth of these wells", (off <= d["moves_by"])[judged], by)
    t.share("the +/- covers a second set of fields", (moved <= d["moves_by"])[judged], by)
    wide = d["wide_limit"].notna()
    near = (d["wide_difference"] - d["truth"]).abs() <= d["wide_limit"]
    said = d["wide_imaged"].isin((rules.ENOUGH, rules.WELLS_UNKNOWN))
    t.share("fields advised, then imaged: the report says enough", said[wide], by[:3])
    t.share("fields advised, then imaged: within the limit of the truth", near[wide], by[:3])
    # What was really needed: the real movement of the experiments of one setting.
    spread = (d["difference"] - d["truth"])[judged].groupby([d[k] for k in KEYS]).std()
    moves = 1.96 * pd.Series(pd.MultiIndex.from_frame(d[KEYS]).map(spread), d.index)
    needed = d["fields"] * (moves / d["limit"]) ** 2
    t.median("fields advised", d["fields_needed"][wide], by[:2])
    t.median("fields advised / really needed", (d["fields_needed"] / needed)[wide], by[:2])
    t.share("precise mean: its rule is met with the fields advised", d["mean_met"], by[:3])
    close = (d["mean_off"].abs() <= OFF)[d["mean_off"].notna()]
    t.share("precise mean: within 5% of the truth with the fields advised", close, by[:3])


def _table_one(t: Table) -> None:
    d = t.d
    _enough(t)
    null, real = d["effect"].eq("none"), d["effect"].ne("none")
    good, more = d["reproducible"].astype(bool), d["repeats_advised"].notna()
    ever = good | d["followed"].eq(True)
    by = ["repeats", "repeat_variation", "field_variation", "fields", "cells"]
    size = ["effect", "effect x repeat_variation", "effect x repeats"]
    t.share("no difference: called reproducible", good[null], by)
    candidate = d["candidate"].dropna().astype(bool)
    t.share("no difference: a candidate", candidate[null], [*by, "repeats x repeat_variation"])
    t.share(
        "no difference: candidate and reproducible", (candidate & good)[candidate.index][null], by
    )
    t.share("no difference: a number of repeats advised", more[null], by)
    t.share("no difference: reproducible once the repeats advised were added", d["added"][null], by)
    t.share("no difference: reproducible now, or once the advice was followed", ever[null], by)
    t.share("difference: called reproducible", good[real], size)
    t.share("difference: a candidate", candidate[real], size)
    t.share("difference, reproducible: again in a new experiment", d["again"][real & good], size)
    t.share("difference, not reproducible: a number of repeats advised", more[real & ~good], size)
    size += ["repeats", "repeat_variation", "repeats_advised"]
    t.share("difference: reproducible once the repeats advised were added", d["added"][real], size)
    t.share("difference: reproducible in a new experiment as advised", d["fresh"][real], size)
    for name, said in (("added", "with the repeats added"), ("fresh", "in a new experiment")):
        passed = (d[f"{name}_p"] <= ALPHA)[more]
        t.share(f"difference: p <= 0.05 {said}, any direction", passed[real], size)
        t.share(f"no difference: p <= 0.05 {said}, any direction", passed[null], by[1:2])
    t.share("no difference: p <= 0.05 now, any direction", (d["p"] <= ALPHA)[null], by)
    either = d[["p", "added_p"]].min(axis=1) <= ALPHA
    asked = "p <= 0.05 now, or once the repeats advised were added, any direction"
    t.share(f"no difference: {asked}", either[null], by)
    t.share(f"difference: {asked}", either[real], size[:3])
    t.share("difference: reproducible now, or once the advice was followed", ever[real], size[:3])
    settings = d[KEYS].drop_duplicates().reset_index(drop=True)
    plans = settings.join(pd.DataFrame([_planned(row) for row in settings.itertuples()]))
    plan = d[KEYS].merge(plans, on=KEYS, how="left")
    truly = plan["truly"]
    for times in (1, 1.5, 2):  # the mean of the chances calculated from the truth
        rows = plan[real & more].assign(n=np.ceil(times * d["repeats_advised"]))
        chance = [paired_power(r.delta, r.sd, int(r.n), ALPHA) for r in rows.itertuples()]
        asked = f"difference: chance of p <= 0.05, calculated, {times:g} times the repeats advised"
        t.ratio(asked, pd.Series(chance, rows.index), rows["n"] * 0 + 1, size[:3])
    t.median("repeats advised", d["repeats_advised"][real], size[:3])
    t.median("repeats really needed, where some were advised", truly[real & more], size[:3])
    t.share("fewer repeats advised than needed", (d["repeats_advised"] < truly)[real & more], size)
    given = d["advice"].str.split("; ")
    for words in sorted(set(given.explode())):
        has = given.map(lambda said, w=words: w in said)
        t.share(f"advice given: {words}", has, ["effect"])


def _table_thirty(t: Table) -> None:
    d, by = t.d, ["repeats", "repeat_variation", "effect"]
    more, false = d["repeats_advised"].notna(), d["now_false"]
    t.ratio("feature without a difference: called reproducible", false, d["null"], by)
    t.share("one or more features without a difference called reproducible", false > 0, by)
    t.ratio("feature without a difference: a candidate", d["candidate_false"], d["null"], by)
    t.ratio("feature with a difference: called reproducible", d["now_true"], d["real"], by)
    t.ratio("feature with a difference: a candidate", d["candidate_true"], d["real"], by)
    called = (false + d["now_true"])[d["real"] > 0]
    t.ratio("called reproducible, but without a difference", false, called, by)
    t.ratio("enough: within its limit of the truth", d["enough_inside"], d["enough"], by)
    found, promised = d["stable_found"], d["stable_promised"].dropna()
    t.ratio("fields advised: stable features, found / promised", found, promised, by[1:2])
    for kind, said in (("added", "repeats added"), ("fresh", "a new experiment as advised")):
        true, wrong = d[f"{kind}_true"], d[f"{kind}_false"]
        asked = f"{said}: reproducible features, found / promised"
        t.ratio(asked, true + wrong, d["promised"][more], by)
        t.ratio(f"{said}: feature with a difference found", true, d["real"][more], by)
        t.ratio(f"{said}: feature without a difference found", wrong, d["null"][more], by)


def verdict_by_repeats() -> pd.DataFrame:
    """The chance of p <= 0.05, and of the verdict "reproducible", which also asks for the same
    direction in every repeat, for more and more repeats: no tables, only the difference of each
    repeat, normal, its mean a multiple of its SD between repeats."""
    rng, rows, n = np.random.default_rng(SEED), [], 20000
    for size, repeats in itertools.product((0, 0.8, 1.2, 1.6), (3, 4, 5, 6, 8, 10, 12, 16, 24)):
        x = rng.normal(size, 1, (n, repeats))
        passed = stats.ttest_1samp(x, 0, axis=1).pvalue <= ALPHA
        same = (x > 0).all(axis=1) | (x < 0).all(axis=1)
        for asked, yes in (("p <= 0.05", passed), ("p <= 0.05 and one direction", passed & same)):
            value, (low, high) = _wilson(int(yes.sum()), n)
            where = f"difference / SD between repeats {size:g}, repeats {repeats}"
            row = {"question": asked, "situation": where, "experiments": n, "value": value}
            rows.append({**row, "low": low, "high": high, "unit": "%"})
    return pd.DataFrame(rows)


def _table_live(t: Table) -> None:
    d, off = t.d, t.d[[f"off_{k + 1}" for k in range(60)]].to_numpy()
    wells = ["field_variation x cells", "field_variation", "cells"]
    # The fields really needed: from here on, the usual error of the mean is 5% or less.
    keys = [d["field_variation"], d["cells"]]
    usual = np.sqrt(pd.DataFrame(np.square(off), d.index).groupby(keys, sort=False).mean())
    first = usual.apply(lambda row: 61 - int((row.to_numpy()[::-1] <= OFF).argmin()), axis=1)
    needed = pd.Series(pd.MultiIndex.from_arrays(keys).map(first), d.index)
    t.median("fields really needed (usual error of the mean 5% or less)", needed, wells)
    for column in [c for c in d if c.startswith("stop: ")]:
        rule, stop, done = column.removeprefix("stop: "), d[column], d[column].notna()
        at = pd.Series(np.nan, d.index)
        at[done] = np.abs(off[np.flatnonzero(done), stop[done].astype(int) - 1])
        t.share(f"{rule}: enough within 60 fields", done, wells)
        t.median(f"{rule}: fields asked for", stop, wells)
        t.median(f"{rule}: distance from the truth in %", 100 * at, wells)
        t.share(f"{rule}: more than 5% off at the stop", (at > OFF)[done], wells)
        t.share(f"{rule}: stopped before the fields needed", (stop < needed)[done], wells)


def write_table(raw: Path, results: Path) -> None:
    """``results/does_the_advice_hold.csv`` from the experiments in ``raw``."""
    parts = [verdict_by_repeats().assign(part="verdict")]
    for part, rows in (("one", _table_one), ("thirty", _table_thirty), ("live", _table_live)):
        table = Table(_raw(part, raw))
        rows(table)
        parts.append(pd.DataFrame(table.rows).assign(part=part))
    found = pd.concat(parts, ignore_index=True)
    share = found["unit"].eq("%")
    found.loc[share, ["value", "low", "high"]] *= 100
    found = found[["part", "question", "situation", "experiments", "value", "low", "high", "unit"]]
    found.round(1).to_csv(results / "does_the_advice_hold.csv", index=False, lineterminator="\n")
    print(f"{len(found)} rows", flush=True)
