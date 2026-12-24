"""Would other fields have shown the same groups of cells? A test of whether that question adds
anything to what the report already prints about a group (#397).

The report's question 10 finds groups on every cell (``sampling_unit.find_populations``) and
prints in how many fields each lies, its largest field's share, how well its neighbours are inside
it (``purity``) and how well a simple rule picks it out (``rule_recall``). None of these repeats
the discovery. Here it is repeated: the groups are found twice, on two sets of ``k`` whole fields
with no field in common, each set scaled and clustered on its own. Both answers then label the
same ``ANCHOR`` fields that neither has seen: a cell takes the majority label of its
``NEIGHBOURS`` nearest training cells, on the features scaled as in that training set, and none
when it lies further away than ``REACH`` of the training cells lie from their own neighbours. A
group **recurs** when a group of the other set covers the same anchor cells (Jaccard index at
least ``SAME``), and it is **real** when a simulated state does. A group with fewer than ``SEEN``
anchor cells is not assessable.

The tissue is made up, five features, ``CELLS`` cells a field (``SCENARIOS``): three clear states;
a state of 6% of the cells in every field; a state in one field of five; one field shifted as a
whole; two stainings; an even cloud; a bent gradient; and a state that none of the imaged fields
holds.

Two tables, over ``N_REPLICATES`` tissues per scenario and number of fields:

- ``results/group_repeatability.csv``: groups found, how many recur and are real, the agreement of
  the two answers (adjusted Rand index on the anchor cells both label, when both find two
  populations or more), that of the same fields clustered with another seed (the algorithm's own
  instability), the anchor cells labelled, and the simulated states found by both;
- ``results/group_repeatability_scores.csv``: at each number of fields, how often a real group
  scores above one that is not (0.5: no information), for recurrence and for what the report prints.

About fifteen minutes on four processors, from the repository root::

    PYTHONPATH=src python data/simulations/group_repeatability.py [workers]
"""

from __future__ import annotations

import sys
import warnings
import zlib
from itertools import product
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import rankdata
from sklearn.metrics import adjusted_rand_score

from morphocoverage.embedding import robust_scale
from morphocoverage.sampling_unit import find_populations

N_REPLICATES = 30
FIELDS = (5, 10, 20)
ANCHOR = 20
CELLS = 40
APART = 6.0
NEIGHBOURS = 15
REACH = 0.99
SAME = 0.5
SEEN = 5
FEATURES = [f"f{i}" for i in range(5)]
SCENARIOS = (
    "three states",
    "small state",
    "state in a fifth of the fields",
    "one shifted field",
    "two stainings",
    "even cloud",
    "bent gradient",
    "state never imaged",
)
RESULTS = Path(__file__).resolve().parent / "results"


def tissue(scenario: str, k: int, rng: np.random.Generator) -> pd.DataFrame:
    """Fields 0 to ``k - 1`` (the first set), to ``2 k - 1`` (the second) and the anchor's, a row
    per cell with its true ``state`` (0 the main one)."""
    n = 2 * k + ANCHOR
    field = np.repeat(np.arange(n), CELLS)
    x = rng.normal(size=(len(field), len(FEATURES)))
    state = np.zeros(len(field), dtype=int)
    if scenario in ("three states", "state never imaged"):
        state = rng.choice(3, len(field), p=(0.6, 0.3, 0.1))
    elif scenario == "small state":
        state = (rng.random(len(field)) < 0.06).astype(int)
    elif scenario == "state in a fifth of the fields":
        held = rng.random(n) < 0.2
        state = (held[field] & (rng.random(len(field)) < 0.5)).astype(int)
    elif scenario == "one shifted field":  # of the first set, and no state
        x[field == 0, 2] += APART
    elif scenario == "two stainings":  # half the fields brighter: a technical shift, no state
        bright = rng.random(n) < 0.5
        x[bright[field], :2] += APART / np.sqrt(2)
    elif scenario == "bent gradient":
        along = rng.uniform(-1, 1, len(field))
        x[:, 0] += 6 * along
        x[:, 1] += 6 * along**2
    for number in (1, 2):
        x[state == number, number - 1] += APART
    return pd.DataFrame(x, columns=FEATURES).assign(field=field, state=state)


def _found(cells: pd.DataFrame, seed: int) -> tuple[np.ndarray, pd.DataFrame]:
    """Each cell's population (0 unassigned) and the table of the populations."""
    fovs = pd.DataFrame({"position_id": sorted(cells["field"].unique())})
    given = cells.rename(columns={"field": "position_id"})[["position_id", *FEATURES]]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = find_populations(
            given, fovs, features=FEATURES, random_state=seed, observation_unit="cell"
        )
    codes = {name: i for i, name in enumerate(result.names, start=1)}
    return result.labels.map(codes).fillna(0).astype(int).to_numpy(), result.table


def _carried(
    cells: pd.DataFrame, labels: np.ndarray, anchor: pd.DataFrame
) -> tuple[np.ndarray, np.ndarray]:
    """The label of each anchor cell (0 unassigned) and whether it is within reach."""
    centre, scale = robust_scale(cells[FEATURES].to_numpy())
    train, new = ((t[FEATURES].to_numpy() - centre) / scale for t in (cells, anchor))
    tree = cKDTree(train)
    own = tree.query(train, NEIGHBOURS + 1)[0][:, -1]
    distance, nearest = tree.query(new, NEIGHBOURS)
    votes = np.stack([(labels[nearest] == c).sum(axis=1) for c in range(labels.max() + 1)])
    return votes.argmax(axis=0), distance[:, -1] <= np.quantile(own, REACH)


def _jaccard(a: np.ndarray, b: np.ndarray) -> float:
    either = (a | b).sum()
    return float((a & b).sum() / either) if either else 0.0


def _agreement(a: np.ndarray, b: np.ndarray) -> float:
    """The adjusted Rand index on the cells both label; missing without two populations each."""
    both = (a > 0) & (b > 0)
    if min(len(set(a[both])), len(set(b[both]))) < 2:
        return np.nan
    return float(adjusted_rand_score(a[both], b[both]))


def _groups(
    table: pd.DataFrame, k: int, mine: np.ndarray, other: np.ndarray, state: np.ndarray
) -> list[dict[str, float]]:
    """One row per group of one set: what the report prints, whether it recurs and is real."""
    rows = []
    for number, row in enumerate(table.to_dict("records"), start=1):
        if row["kind"] != "group":
            continue
        member = mine == number
        again = max((_jaccard(member, other == c) for c in range(1, other.max() + 1)), default=0.0)
        true = max((_jaccard(member, state == s) for s in range(1, state.max() + 1)), default=0.0)
        rows.append(
            {
                "assessable": float(member.sum() >= SEEN),
                "recurs": again,
                "real": float(true >= SAME),
                "fields_share": row["fields"] / k,
                "largest_field": -row["largest_field"],
                "purity": row["purity"],
                "rule_recall": row["rule_recall"],
            }
        )
    return rows


def replicate(task: tuple[str, int, int]) -> tuple[dict[str, object], list[dict[str, object]]]:
    """One tissue: the row of the two answers, and a row per group."""
    scenario, k, number = task
    rng = np.random.default_rng([zlib.crc32(scenario.encode()), k, number])
    cells = tissue(scenario, k, rng)
    if scenario == "state never imaged":
        cells = cells[cells["state"] != 2]
    first, second = (cells[(cells["field"] // k) == i].reset_index(drop=True) for i in (0, 1))
    anchor = cells[cells["field"] >= 2 * k].reset_index(drop=True)
    state = anchor["state"].to_numpy()
    answers, tables = [], []
    for part, seed in ((first, 0), (second, 0), (first, 1)):
        labels, table = _found(part, seed)
        carried, near = _carried(part, labels, anchor)
        answers.append(np.where(near, carried, 0))
        tables.append(table)
    a, b, again = answers
    groups = [*_groups(tables[0], k, a, b, state), *_groups(tables[1], k, b, a, state)]
    known = 3 if scenario in ("three states", "state never imaged") else 1 + int(state.max() > 0)
    both = [
        s
        for s in range(1, state.max() + 1)
        if all(
            any(_jaccard(state == s, x == c) >= SAME for c in range(1, x.max() + 1)) for x in (a, b)
        )
    ]
    row = {
        "scenario": scenario,
        "fields": k,
        "groups": len(groups) / 2,
        "agreement": _agreement(a, b),
        "agreement_other_seed": _agreement(a, again),
        "anchor_labelled": float(((a > 0) & (b > 0)).mean()),
        "states_missed": known - 1 - len(both),
    }
    return row, [{"scenario": scenario, "fields": k, **g} for g in groups]


def _above(score: pd.Series, real: pd.Series) -> float:
    """The chance that a real group scores above one that is not, ties counted half."""
    yes, no = int(real.sum()), int((1 - real).sum())
    if not yes or not no:
        return np.nan
    ranks = rankdata(score.fillna(score.min() - 1))
    return float((ranks[real.to_numpy() == 1].sum() - yes * (yes + 1) / 2) / (yes * no))


def summaries(rows: pd.DataFrame, groups: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The two tables of the module."""
    keys = ["scenario", "fields"]
    judged = groups[groups["assessable"] == 1]
    judged = judged.assign(recurring=(judged["recurs"] >= SAME).astype(float))
    table = rows.groupby(keys, sort=False).mean()
    table["both_found_two"] = rows.groupby(keys, sort=False)["agreement"].count() / N_REPLICATES
    table["groups_not_assessable"] = 1 - groups.groupby(keys)["assessable"].mean()
    table = table.join(judged.groupby(keys)[["recurring", "real"]].mean())
    scores = []
    for k, part in judged.groupby("fields"):
        row = {"fields": k, "groups": len(part), "real": part["real"].mean()}
        for name in ("recurs", "fields_share", "largest_field", "purity", "rule_recall"):
            row[name] = _above(part[name], part["real"])
        scores.append(row)
    return table.reset_index().round(3), pd.DataFrame(scores).round(3)


def main(workers: int = 4) -> None:
    """Both tables, written to ``results/``."""
    tasks = list(product(SCENARIOS, FIELDS, range(N_REPLICATES)))
    with Pool(workers) as pool:
        found = list(pool.imap(replicate, tasks, chunksize=2))
    rows = pd.DataFrame([row for row, _ in found])
    groups = pd.DataFrame([g for _, many in found for g in many])
    table, scores = summaries(rows, groups)
    table.to_csv(RESULTS / "group_repeatability.csv", index=False)
    scores.to_csv(RESULTS / "group_repeatability_scores.csv", index=False)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 4)
