"""Runs both modes and writes their tables, with one command (from the repository root)::

    PYTHONPATH=src:data/simulations python -m live_sampling.run --out live_results

Every seed is 250 new experiments a scenario, in ``<out>/seed_<n>`` (the benchmark's runner: chunks,
resume). Stopped at any time, the same command goes on where it was. The tables pool the seeds:
``summary.csv`` (every scenario and method, means and standard errors), ``verdict_one_by_one.csv``
and ``verdict_overview_first.csv`` (the protocol's criteria), and ``summary.md`` (both in short).
"""

from __future__ import annotations

import argparse
import os
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from decisions import runner
from decisions.summary import _markdown, load, point_table

from .one_by_one import ORDERS

A, B = "one_by_one", "overview_first"
NO_DIFFERENCE = ["even", "usual", "strong", "mixed", "niche", "wells_differ"]
SEEN = ["seen", "strong_seen", "niche_seen", "artefact_seen"]
NOT_SEEN = ["not_seen", "niche_not_seen", "artefact_not_seen"]
GROUPS = {"seen": SEEN, "half_seen": ["half_seen"], "not_seen": NOT_SEEN}
COLUMNS = ["images", "mean_error", "bias", "wrong_stop", "off", "wrong_stop_0.2", "off_0.2",
           "never_stopped", "shape_error", "rare_missed", "rare_share", "claimed",
           "claimed_cells"]  # fmt: skip


def _pooled(errors: pd.Series) -> float:
    """The standard error of the mean of independent means."""
    return float(np.sqrt((errors**2).sum()) / max(1, len(errors)))


def averaged(table: pd.DataFrame, scenarios: Sequence[str]) -> pd.DataFrame:
    """Per method, the mean over ``scenarios`` (each the same weight) and its standard error."""
    chosen = table[table["point"].isin(scenarios)]
    by = chosen.groupby("method", sort=False)
    out = by[COLUMNS].mean()
    for column in COLUMNS:
        out[f"{column}_se"] = by[f"{column}_se"].agg(_pooled)
    return out


GOALS = {  # the measure each goal reads, and its limit
    "mean": ("wrong_stop", 0.06),
    "off": ("off", 0.06),  # as "mean", counting also the wells that never stopped
    "mean_0.2": ("wrong_stop_0.2", 0.06),
    "off_0.2": ("off_0.2", 0.06),
    "rare": ("rare_missed", 0.05),
}


def verdict_a(rows: pd.DataFrame, table: pd.DataFrame) -> pd.DataFrame:
    """The criteria of mode A for every goal of ``GOALS``, each rule against the fixed numbers
    of the same order. ``same_risk``: the fixed number of fields (between those run) that is wrong
    as often, at most 60; ``saved``: the fields saved against it. ``difference``: the paired
    difference of the error of the mean from the same rule in random order."""
    out = []
    for order in ORDERS:
        found = averaged(table[table["method"].str.startswith(f"{order}:")], NO_DIFFERENCE)
        fixed = found[found.index.str.contains(":fixed_")].sort_values("images")
        falling = fixed[::-1]
        for goal, (risk, limit) in GOALS.items():
            upper = found[risk] + 1.645 * found[f"{risk}_se"]
            enough = fixed[upper[fixed.index] <= limit]["images"]
            fewest = enough.min() if len(enough) else np.inf
            rising = fixed[risk].cummin()[::-1]
            found[f"{goal}_upper"] = upper
            found[f"{goal}_same_risk"] = np.interp(found[risk], rising, falling["images"])
            found[f"{goal}_saved"] = found[f"{goal}_same_risk"] - found["images"]
            found[f"{goal}_fewest_fixed"] = fewest
            found[f"{goal}_preferred"] = (upper <= limit) & (found["images"] <= fewest - 1)
        out.append(found)
    against = _against(rows[rows["point"].isin(NO_DIFFERENCE)]).groupby("method")
    paired = pd.DataFrame(
        {"difference": against["difference"].mean(),
         "difference_se": against["difference_se"].agg(_pooled)}
    )  # fmt: skip
    return pd.concat(out).join(paired).reset_index()


def _against(rows: pd.DataFrame, other: str = "random") -> pd.DataFrame:
    """Per scenario and method, the paired difference of ``mean_error`` from the same method with
    ``other`` as its order or choice: its mean, standard error and relative size."""
    wide = rows.pivot_table(
        index=["point", "seed", "replicate"], columns="method", values="mean_error"
    )
    out = []
    for method in wide:
        *unit, _, last = method.split(":")
        name = ":".join([*unit, other, last])
        if name not in wide:
            continue
        reference = wide[name]
        by = (wide[method] - reference).groupby("point")
        out.append(
            pd.DataFrame(
                {"method": method, "difference": by.mean(), "difference_se": by.sem(),
                 "relative": by.mean() / reference.groupby("point").mean()}
            )
        )  # fmt: skip
    return pd.concat(out).reset_index()


def verdict_b(rows: pd.DataFrame, table: pd.DataFrame) -> pd.DataFrame:
    """The criteria of mode B, one row per choice and number of images."""
    against, against_even = _against(rows), _against(rows, "even_in_space")
    out = []
    for method, mine in against.groupby("method", sort=False):
        here = table[table["method"] == method].set_index("point")
        unit, choice, k = method.split(":")
        seen, row = mine[mine["point"].isin(SEEN)], {"unit": unit, "choice": choice, "k": int(k)}
        for name, scenarios in GROUPS.items():
            even = against_even[
                (against_even["method"] == method) & against_even["point"].isin(scenarios)
            ]
            row[f"from_even_{name}"] = even["difference"].mean()
            row[f"from_even_{name}_se"] = _pooled(even["difference_se"])
            part, values = mine[mine["point"].isin(scenarios)], here.loc[here.index.isin(scenarios)]
            row[f"relative_{name}"] = part["relative"].mean()
            for column in ("mean_error", "rare_missed", "rare_share", "shape_error"):
                row[f"{column}_{name}"] = values[column].mean()
                row[f"{column}_{name}_se"] = _pooled(values[f"{column}_se"])
        row["difference"] = seen["difference"].mean()
        row["difference_se"] = _pooled(seen["difference_se"])
        row["better"] = row["difference"] < -2 * row["difference_se"]
        worse = (mine["difference"] > 2 * mine["difference_se"]) & (mine["relative"] > 0.1)
        row["worse_in"] = ", ".join(mine.loc[worse, "point"])
        row["largest_bias"] = here["bias"].abs().max()
        row["rare_share"] = here["rare_share"].mean()
        row["preferred"] = (
            row["better"]
            and not row["worse_in"]
            and row["largest_bias"] <= 0.05
            and 0.8 <= row["rare_share"] <= 1.25
        )
        out.append(row)
    return pd.DataFrame(out)


def tables(out: Path, seeds: Sequence[int]) -> None:
    """The four tables of ``out`` from the seeds named (see the module)."""
    rows = {m: pd.concat([load(out / f"seed_{s}", m) for s in seeds]) for m in (A, B)}
    for name, found in rows.items():
        if found["failed"].any():
            print(f"{name}: {found['failed'].sum()} failed: {found['error'].dropna().unique()}")
    points = {m: point_table(r) for m, r in rows.items()}
    kept = ["point", "method", "replicates", *(c for m in COLUMNS for c in (m, f"{m}_se"))]
    everything = pd.concat([points[m][kept].assign(mode=m) for m in (A, B)])
    everything.round(4).to_csv(out / "summary.csv", index=False)
    a, b = verdict_a(rows[A], points[A]), verdict_b(rows[B], points[B])
    a.round(4).to_csv(out / f"verdict_{A}.csv", index=False)
    b.round(4).to_csv(out / f"verdict_{B}.csv", index=False)
    text = [f"# Seeds {', '.join(map(str, seeds))}", "## One field at a time", _markdown(a, [
        "method", "images", "never_stopped", "mean_error", "difference", "difference_se",
        "wrong_stop", "mean_preferred", "off", "off_se", "off_fewest_fixed", "off_saved",
        "off_preferred", "off_0.2", "off_0.2_fewest_fixed", "off_0.2_saved",
        "off_0.2_preferred", "rare_missed", "rare_preferred", "claimed",
        "claimed_cells"])]  # fmt: skip
    text += ["## An overview first", _markdown(b, [
        "unit", "choice", "k", "mean_error_seen", "relative_seen", "difference",
        "difference_se", "from_even_seen", "from_even_seen_se", "from_even_half_seen",
        "from_even_half_seen_se", "from_even_not_seen", "from_even_not_seen_se",
        "relative_not_seen", "worse_in", "largest_bias", "rare_share", "rare_missed_seen",
        "rare_missed_not_seen", "preferred"])]  # fmt: skip
    (out / "summary.md").write_text("\n\n".join(text) + "\n")
    print(f"wrote the tables in {out}")


def main(argv: Sequence[str] | None = None) -> None:
    """The command line (see the module)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("live_results"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0], help="250 experiments each")
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--smoke", action="store_true", help="one experiment: a test of the code")
    args = parser.parse_args(argv)
    for seed in args.seeds:
        for module in (A, B):
            script, size = f"live_sampling.{module}", "smoke" if args.smoke else "full"
            runner.run(script, args.out / f"seed_{seed}", size, args.workers, 10, seed)
    tables(args.out, args.seeds)


if __name__ == "__main__":
    main()
