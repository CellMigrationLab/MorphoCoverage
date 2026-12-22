"""The small tables of ``results/`` from the runs' long ones (PLAN.md, sections 3 and 4).

PYTHONPATH=src:data/simulations python -m settings_search.summarise --runs /where/the/runs/are
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from .real import splits
from .scores import EXTRA, every_score
from .simulate import CLEAN, Dataset, Table, of_kind, settings

RESULTS = Path(__file__).resolve().parent / "results"
KEY = ["kind", "score", "geometry"]
RANKED = ("clean", "brightness", "density", "cell loss", "hard one", "subgroup")
BATCH_SD, LOSS_SD, MISSING, REGRET, REAL_MARGIN = 2.0, 0.5, 0.01, 0.5, 0.1
BOOTSTRAPS = 2000


def regret(truth: np.ndarray, score: np.ndarray) -> float:
    """0 when the best score is the best setting's, 1 for a random pick; NaN without a truth."""
    spread = truth.max() - truth.mean()
    if not spread > 0 or np.isnan(score).all():
        return float("nan")
    return float((truth.max() - truth[int(np.nanargmax(score))]) / spread)


def interval(values: np.ndarray) -> tuple[float, float]:
    """The 95% bootstrap interval of the mean of ``values`` (one a dataset)."""
    rng = np.random.default_rng(0)
    values = values[~np.isnan(values)]
    draws = values[rng.integers(len(values), size=(BOOTSTRAPS, len(values)))].mean(axis=1)
    return tuple(np.percentile(draws, [2.5, 97.5]))


def _by(frame: pd.DataFrame, keys: list[str], one: Callable[[pd.DataFrame], dict]) -> pd.DataFrame:
    rows = [
        {**dict(zip(keys, k, strict=True)), **one(g)} for k, g in frame.groupby(keys, sort=False)
    ]
    return pd.DataFrame(rows)


def chosen(runs: Path) -> pd.DataFrame:
    """Per dataset: the regret when trials are ranked by the mean or the worst condition."""
    frame = pd.read_parquet(runs / "scores.parquet")

    def one(g: pd.DataFrame) -> dict[str, float]:
        truth = g["truth"].to_numpy()
        return {
            "regret": regret(truth, g["mean"].to_numpy()),
            "regret_worst": regret(truth, g["worst"].to_numpy()),
            # The same two choices judged by the worst condition's truth.
            "hard_mean": regret(g["truth_worst"].to_numpy(), g["mean"].to_numpy()),
            "hard_worst": regret(g["truth_worst"].to_numpy(), g["worst"].to_numpy()),
            "best": g["mean"].max(),
            "spread": g["mean"].std(),
            "missing": g["mean"].isna().mean(),
        }

    return _by(frame, [*KEY, "scenario", "dataset"], one)


def rotation_change(kind: str) -> dict[tuple[str, str], float]:
    """The largest relative change of each score when an embedding is rotated."""
    table = Dataset(of_kind(CLEAN, "embedding"), 1).features(
        settings(1, np.random.default_rng(0))[0]
    )
    size = table.values.shape[1]
    turn = np.linalg.qr(np.random.default_rng(5).normal(size=(size, size)))[0]
    kept = {n: getattr(table, n) for n in ("condition", "repeat", "field", "well")}
    before = every_score(table, kind)
    after = every_score(Table(table.values @ turn, **kept), kind)
    return {k: float(np.abs(after[k] / before[k] - 1).max()) for k in before}


def verdicts(per: pd.DataFrame, runs: Path, real: pd.DataFrame | None) -> pd.DataFrame:
    """Each score's gates and its regret beside today's default (PLAN.md, section 4)."""
    loss = pd.read_parquet(runs / "loss.parquet")
    full = loss[(loss["fields"] == 6) & (loss["cells"] == 40)]
    few = loss[(loss["fields"] == 6) & (loss["cells"] == 8)]
    moved = few.merge(full, on=[*KEY, "dataset", "setting"], suffixes=("", "_full"))
    moved = (moved["mean"] - moved["mean_full"]).groupby([moved[k] for k in KEY]).mean()
    turned = rotation_change("embedding")
    rows = []
    for key, g in per.groupby(KEY, sort=False):
        kind, name, geometry = key
        mean = g.groupby("scenario")["regret"].mean()
        best = g.groupby("scenario")["best"]
        spread = g.loc[g["scenario"] == "clean", "spread"].mean()
        row = dict(zip(KEY, key, strict=True))
        row["rotation"] = turned[name, geometry] if kind == "embedding" else 0.0
        row["batch_sd"] = (best.mean()["batch"] - best.mean()["null"]) / best.std()["null"]
        row["loss_sd"] = abs(moved[key]) / spread
        row["missing"] = g["missing"].mean()
        row |= {s: mean[s] for s in RANKED}
        paired = g[g["scenario"].isin(RANKED)].groupby("dataset")["regret"].mean()
        base = per[(per["kind"] == kind) & (per["score"] == "neighbour")]
        base = base[(base["geometry"] == "column") & base["scenario"].isin(RANKED)]
        gain = (paired - base.groupby("dataset")["regret"].mean()).to_numpy()
        row["regret"] = paired.mean()
        row["against_default"] = gain.mean()
        row["low"], row["high"] = interval(gain)
        if real is not None:
            here = real[(real["kind"] == kind) & (real["score"] == name)]
            row["real"] = here.loc[here["geometry"] == geometry, "regret"].mean()
        out = []
        if row["rotation"] > 1e-6:
            out.append("rotation")
        if row["batch_sd"] > BATCH_SD:
            out.append("batch")
        if row["loss_sd"] > LOSS_SD:
            out.append("cell loss")
        if row["missing"] > MISSING:
            out.append("missing")
        if max(row["clean"], row["hard one"]) > REGRET:
            out.append("regret")
        row["ruled_out"] = ", ".join(out)
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["kind", "regret"], ascending=[False, True])


def traps(per: pd.DataFrame) -> pd.DataFrame:
    """Each trap's added regret, and its lift of the best score without any biology."""
    rows = []
    for key, g in per.groupby(KEY, sort=False):
        mean = g.groupby("scenario")["regret"].mean()
        worst = g.groupby("scenario")["regret_worst"].mean()
        best = g.groupby("scenario")["best"]
        row = dict(zip(KEY, key, strict=True))
        row |= {f"{s}, added": mean[s] - mean["clean"] for s in RANKED[1:]}
        for s in ("batch", "split"):
            row[f"{s}, SDs"] = (best.mean()[s] - best.mean()["null"]) / best.std()["null"]
        row["hard one, ranked by worst"] = worst["hard one"]
        row["hard one, ranked by mean"] = mean["hard one"]
        row["all, ranked by worst"] = worst[list(RANKED)].mean()
        row["all, ranked by mean"] = mean[list(RANKED)].mean()
        for how in ("worst", "mean"):
            hard = g.groupby("scenario")[f"hard_{how}"].mean()
            row[f"worst condition, ranked by {how}"] = hard[list(RANKED)].mean()
        rows.append(row)
    return pd.DataFrame(rows)


def sizes(runs: Path) -> pd.DataFrame:
    """The score with fewer cells or fields, and with more dimensions, as shares of the
    difference between a real effect and none."""
    loss = pd.read_parquet(runs / "loss.parquet")
    loss = loss.assign(size=loss["fields"].astype(str) + " fields x " + loss["cells"].astype(str))
    return loss.groupby([*KEY, "size"], sort=False)["mean"].mean().unstack("size").reset_index()


def dims(runs: Path) -> pd.DataFrame:
    """The mean score against the number of dimensions, with and without an effect."""
    frame = pd.read_parquet(runs / "dims.parquet")
    keys = ["score", "geometry", "padding", "effect"]
    return frame.groupby([*keys, "dims"], sort=False)["mean"].mean().unstack("dims").reset_index()


UNITS = ("cell", "cell, field ignored", "field", "field, median", "field, mean and spread")
UNITS += ("field, prepared first",)


def units(runs: Path) -> pd.DataFrame:
    """Per cell or per field: the regret in each scenario, and the best score found when the
    conditions do not differ (0 is chance)."""
    frame = pd.read_parquet(runs / "units.parquet")
    keys = ["kind", "score", "geometry", "unit"]

    def one(g: pd.DataFrame) -> dict[str, float]:
        return {
            "regret": regret(g["truth"].to_numpy(), g["mean"].to_numpy()),
            "best": g["mean"].max(),
        }

    per = _by(frame, [*keys, "scenario", "dataset"], one)
    rows = []
    for key, g in per.groupby(keys, sort=False):
        mean = g.groupby("scenario")["regret"].mean()
        best = g.groupby("scenario")["best"]
        row = dict(zip(keys, key, strict=True)) | {s: mean[s] for s in RANKED}
        row["regret"] = mean[list(RANKED)].mean()
        base = per[(per[keys[:3]] == list(key[:3])).all(axis=1) & (per["unit"] == "cell")]
        both = [
            x[x["scenario"].isin(RANKED)].groupby("dataset")["regret"].mean() for x in (g, base)
        ]
        row["against_cell"] = (both[0] - both[1]).mean()
        row["low"], row["high"] = interval((both[0] - both[1]).to_numpy())
        row["best_null"] = best.mean()["null"]
        rows.append(row)
    return pd.DataFrame(rows)


def mixed(runs: Path) -> pd.DataFrame:
    """Named features and an embedding together: each way's regret, beside scoring them apart."""
    frame = pd.read_parquet(runs / "mixed.parquet")

    def one(g: pd.DataFrame) -> dict[str, float]:
        return {"regret": regret(g["truth"].to_numpy(), g["mean"].to_numpy())}

    per = _by(frame, ["score", "way", "scenario", "dataset"], one)
    per = per.groupby(["score", "way", "dataset"], sort=False)["regret"].mean().unstack("way")
    rows = []
    for name, g in per.groupby(level="score", sort=False):
        for way in g:
            low, high = interval((g[way] - g["apart, averaged"]).to_numpy())
            row = {"score": name, "way": way, "regret": g[way].mean(), "low": low, "high": high}
            rows.append(row)
    return pd.DataFrame(rows)


def simple_regret(runs: Path, question: str, keys: list[str]) -> pd.DataFrame:
    """Mean regret of ``question``'s table, with its interval over the datasets."""
    frame = pd.read_parquet(runs / f"{question}.parquet")

    def one(g: pd.DataFrame) -> dict[str, float]:
        return {"regret": regret(g["truth"].to_numpy(), g["mean"].to_numpy())}

    per = _by(frame, [*keys, "dataset"], one).dropna()

    def spread(g: pd.DataFrame) -> dict[str, float]:
        low, high = interval(g["regret"].to_numpy())
        return {"regret": g["regret"].mean(), "low": low, "high": high}

    return _by(per, keys, spread)


def luck(runs: Path) -> pd.DataFrame:
    """The best of n trials: the score it loses on new fields and repeats, and how often it is
    truly better than the default setting, before and after confirming it on new data."""
    frame = pd.read_parquet(runs / "luck.parquet")
    rng = np.random.default_rng(0)
    rows = []
    grid = ["score", "fields", "conditions", "repeats"]
    for key, g in frame.groupby([*grid, "dataset"], sort=False):
        g = g.sort_values("setting")
        truth, search = g["truth"].to_numpy(), g["search"].to_numpy()
        fresh = {k: g[k].to_numpy() for k in ("new fields", "new repeats")}
        for n in (1, 3, 10, 30, 100):
            for _ in range(20 if n < 100 else 1):
                # The default setting is a trial too: the search can keep it.
                others = rng.permutation(np.arange(1, len(g)))[: n if n < 100 else 99]
                tried = np.append(others, 0)
                best = tried[int(np.argmax(search[tried]))]
                row = dict(zip([*grid, "dataset"], key, strict=True)) | {"trials": n}
                row["regret"] = (truth.max() - truth[best]) / (truth.max() - truth.mean())
                row["better"] = float(truth[best] > truth[0])
                row["search"] = search[best]
                for k, v in fresh.items():
                    row[k] = v[best]
                    row[f"confirmed, {k}"] = float(v[best] > v[0])
                    row[f"better if confirmed, {k}"] = (
                        float(truth[best] > truth[0]) if v[best] > v[0] else np.nan
                    )
                rows.append(row)
    per = pd.DataFrame(rows).groupby([*grid, "trials", "dataset"], sort=False).mean()
    return per.groupby([*grid, "trials"], sort=False).mean().reset_index()


def reference(runs: Path) -> pd.DataFrame:
    """How often ``max_over_trials_reference`` gives p <= 0.05."""
    frame = pd.read_parquet(runs / "reference.parquet")

    def one(g: pd.DataFrame) -> dict[str, float]:
        return {
            "searches": len(g),
            "resolved": g["p"].notna().mean(),
            "share_below_0.05": (g["p"] <= 0.05).mean(),
        }

    return _by(frame, ["scenario", "wells", "shuffled"], one)


def optuna_table(runs: Path) -> pd.DataFrame:
    """Each search's regret and its paired difference from random search of the same cost."""
    frame = pd.read_parquet(runs / "optuna.parquet")
    keys = ["scenario", "dataset", "budget"]
    base = frame[frame["search"] == "random"].set_index(keys)["regret"]
    frame = frame.assign(gain=frame["regret"] - base.loc[frame.set_index(keys).index].to_numpy())

    def one(g: pd.DataFrame) -> dict[str, float]:
        low, high = interval(g["gain"].to_numpy())
        row = {"regret": g["regret"].mean(), "against_random": g["gain"].mean()}
        return row | {"low": low, "high": high, "searches": len(g)}

    return _by(frame, ["search", "budget"], one)


def real_table(
    runs: Path, source: str | None = None, whole: bool = False
) -> tuple[pd.DataFrame, ...] | None:
    """Per split, each score's regret against the reference on the five unseen repeats.
    ``source``: among the settings of this source only; ``whole``: one reference for every score,
    its own family's reading included (both added after the results, see DEVIATIONS.md)."""
    path = runs / "real.parquet"
    if not path.exists():
        return None
    frame = pd.read_parquet(path)
    if source is not None:
        listed = pd.read_json(runs / "real_settings.json", lines=True)
        frame = frame[frame["setting"].isin(listed.index[listed["source"] == source])]
    compounds = frame[frame["conditions"] == "compounds"]
    seen = compounds[compounds["read"] == "search"]
    ways = compounds[compounds["read"].isin(UNITS)]
    unit_rows = []
    read = frame[frame["read"] == "reference"]
    rows = []
    for i, repeats in enumerate(splits()):
        unseen = {str(r) for r in range(8)} - {str(r) for r in repeats}
        inside = np.array([set(w.split("-")) <= unseen for w in read["where"]])
        value = read[inside].groupby(["kind", "score", "geometry", "setting"])["mean"].mean()
        # Each reading's rank, averaged over the geometries it was read in.
        rank = value.groupby(["kind", "score", "geometry"]).rank(pct=True)
        rank = rank.groupby(["kind", "score", "setting"]).mean().unstack("score")
        here = seen[seen["where"] == str(i)]
        for (kind, name, geometry), g in here.groupby(KEY, sort=False):
            family = "map" if name in EXTRA else name
            others = [c for c in rank.columns if whole or c != family]
            truth = rank.loc[kind].loc[g["setting"], others].mean(axis=1).to_numpy()
            rows.append(
                {
                    "kind": kind,
                    "score": name,
                    "geometry": geometry,
                    "split": i,
                    "regret": regret(truth, g["mean"].to_numpy()),
                    "regret_worst": regret(truth, g["worst"].to_numpy()),
                    "agreement": pd.Series(truth).corr(
                        g["mean"].reset_index(drop=True), method="spearman"
                    ),
                    "features_agreement": g["features"].corr(g["mean"], method="spearman"),
                    "chosen": g.loc[g["mean"].idxmax(), "setting"]
                    if g["mean"].notna().any()
                    else -1,
                }
            )
        grouped = ways[ways["where"] == str(i)].groupby([*KEY, "read"], sort=False)
        for (kind, name, geometry, unit), g in grouped:
            others = [c for c in rank.columns if whole or c != name]
            truth = rank.loc[kind].loc[g["setting"], others].mean(axis=1).to_numpy()
            row = dict(zip([*KEY, "unit"], (kind, name, geometry, unit), strict=True))
            unit_rows.append(row | {"regret": regret(truth, g["mean"].to_numpy()), "split": i})
    per = pd.DataFrame(rows)

    def one(g: pd.DataFrame) -> dict[str, float]:
        low, high = interval(g["regret"].to_numpy())
        kept = ["regret", "regret_worst", "agreement", "features_agreement"]
        return {**g[kept].mean().to_dict(), "low": low, "high": high}

    table = _by(per, KEY, one)
    false = frame[(frame["conditions"] == "false") & (frame["read"] == "search")]
    best = false.groupby([*KEY, "where"])["mean"].max().groupby(KEY).mean()
    same = seen[seen["where"].isin(false["where"].unique())]
    true = same.groupby([*KEY, "where"])["mean"].max().groupby(KEY).mean()
    table = table.merge(true.rename("best_compounds").reset_index(), on=KEY)
    by_unit = pd.DataFrame(unit_rows).groupby([*KEY, "unit"], sort=False)["regret"].mean()
    table = table.merge(best.rename("best_false").reset_index(), on=KEY)
    # Do the settings that separate the compounds also separate control wells from control wells?
    both = [
        x.groupby([*KEY, "setting"])["mean"].mean().rename(name)
        for x, name in ((same, "true"), (false, "false"))
    ]
    follow = pd.concat(both, axis=1).groupby(KEY)
    follow = follow.apply(lambda g: g["true"].corr(g["false"], method="spearman"))
    table = table.merge(follow.rename("follows_false").reset_index(), on=KEY)
    return per, table, by_unit.reset_index()


def most_features(runs: Path) -> pd.DataFrame:
    """The regret of a rule that reads no score: take the setting with the most features."""
    frame = pd.read_parquet(runs / "real.parquet")
    listed = pd.read_json(runs / "real_settings.json", lines=True)
    rows = []
    for source in ("named", "efficientnet"):
        mine = listed.index[listed["source"] == source]
        read = frame[(frame["read"] == "reference") & frame["setting"].isin(mine)]
        found = []
        for repeats in splits():
            unseen = {str(r) for r in range(8)} - {str(r) for r in repeats}
            inside = read[[set(w.split("-")) <= unseen for w in read["where"]]]
            value = inside.groupby(["score", "geometry", "setting"])["mean"].mean()
            rank = value.groupby(["score", "geometry"]).rank(pct=True)
            truth = rank.groupby(["score", "setting"]).mean().groupby("setting").mean()
            size = inside.groupby("setting")["features"].first()[truth.index]
            found.append(
                [
                    regret(truth.to_numpy(), size.to_numpy(float)),
                    truth.corr(size, method="spearman"),
                ]
            )
        gone, follow = np.array(found).T
        low, high = interval(gone)
        row = {"settings": source, "regret": gone.mean(), "low": low, "high": high}
        rows.append(row | {"reference_follows_features": follow.mean()})
    return pd.DataFrame(rows)


def main() -> None:
    """Write every table whose run is there."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    runs = parser.parse_args().runs
    RESULTS.mkdir(exist_ok=True)

    def save(name: str, table: pd.DataFrame) -> None:
        table.to_csv(RESULTS / f"{name}.csv", index=False, float_format="%.4g")
        print(name, table.shape)

    real = real_table(runs)
    if real is not None:
        save("real", real[1])
        save("real_units", real[2])
        parts = []
        for name, source, whole in (
            ("named, one reference", "named", True),
            ("EfficientNet", "efficientnet", False),
            ("EfficientNet, one reference", "efficientnet", True),
        ):
            found = real_table(runs, source, whole)
            assert found is not None
            parts += [found[1].assign(settings=name, unit="")]
            parts += [found[2].assign(settings=name)]
        after = pd.concat(parts)[["settings", *KEY, "unit", "regret", "low", "high", "agreement"]]
        save("real_after", after)
        save("most_features", most_features(runs))
    if (runs / "scores.parquet").exists():
        per = chosen(runs)
        save("verdicts", verdicts(per, runs, None if real is None else real[0]))
        save("traps", traps(per))
    later: dict[str, Callable[[], pd.DataFrame]] = {
        "loss": lambda: sizes(runs),
        "dims": lambda: dims(runs),
        "unknown": lambda: simple_regret(runs, "unknown", ["scenario", "kind", "score"]),
        "repeats": lambda: simple_regret(runs, "repeats", [*KEY, "repeats"]),
        "units": lambda: units(runs),
        "mixed": lambda: mixed(runs),
        "luck": lambda: luck(runs),
        "reference": lambda: reference(runs),
        "optuna": lambda: optuna_table(runs),
    }
    for name, make in later.items():
        if (runs / f"{name}.parquet").exists():
            save(name, make())


if __name__ == "__main__":
    main()
