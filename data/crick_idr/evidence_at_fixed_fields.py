"""Does a rule's own number say more than the number of fields? (#84, tests 1 and 3)

Every well of the three idr0028 screen B plates (1,144 wells, 28 fields each; YAP/TAZ nuclear
ratio) is imaged once: its fields are put in one random order, the first ``k`` are seen and the
last 14 are held back. Two questions, per rule:

- **At the same number of fields**, is the well mean of the seen fields right more often where the
  rule says its uncertainty is low? The wells are cut into four equal parts by the rule's number,
  within each plate, and each part's share of right means is given. If the parts are alike, the
  number adds nothing to knowing ``k``. ``brier_gain`` scores the same thing on a
  plate that was not looked at: the chance of being right is read per part on the other two
  plates, and predicts the third; it is the share of the squared error removed, against
  predicting the plain share of those two plates (0: nothing added).
- **Does a rule spend its fields where they are needed?** Each rule's threshold is chosen on two
  plates as the loosest that is right in 80% of their wells at the stop, and used on the third
  plate, beside a fixed number of fields chosen the same way (``evidence_adaptive.csv``). 80% was
  set after seeing that half a well agrees with its other half within 1% in 84% of wells.

"Right" is the mean of the seen cells within 1% (and 2.5%) of the mean of the held-back ones.
The held-back fields are a sample too: the first table's ``k`` = 14 row says how often even half
of the well agrees with the other half, which is the ceiling. Three plates of one screen and one
readout: a development data set, and no evidence about another assay.

Usage::

    python data/crick_idr/evidence_at_fixed_fields.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from datasets import RESULTS, YAPTAZ_RATIO, load

from morphocoverage import (
    ObjectiveConfig,
    SamplingObjective,
    ScalarPrecisionStrategy,
    run_strategies,
)
from morphocoverage.strategies import (
    DescriptorSpreadStrategy,
    FOVBootstrapStrategy,
    SupportNoveltyStrategy,
)
from morphocoverage.transforms import Standardize

WELL = ["condition", "biological_repeat", "technical_repeat"]
PLATE = "biological_repeat"
HELD_BACK, SHOWN, LOOKS = 14, (4, 6, 8, 12, 14), tuple(range(3, 15))
TOLERANCES = (0.01, 0.025)
ADAPTIVE_TOLERANCE, WANTED = 0.01, 0.8
DRAWS = 200
CELLS = "number of cells"


def rules() -> dict[str, tuple[object, str]]:
    """Each rule, any threshold, and the number it stops on (smaller: surer)."""
    ratio = YAPTAZ_RATIO
    return {
        "mean precision, cells as units (JCB)": (
            ScalarPrecisionStrategy(ratio, 0.05, "object", "upper_95"),
            "averaging_cv",
        ),
        "mean precision, fields as units": (
            ScalarPrecisionStrategy(ratio, 0.05, "fov", "upper_95"),
            "averaging_cv",
        ),
        "descriptor spread, cells (JCS)": (
            DescriptorSpreadStrategy(ratio, 0.05, "object", DRAWS, 0),
            "max_descriptor_spread",
        ),
        "descriptor spread, fields": (
            DescriptorSpreadStrategy(ratio, 0.05, "fov", DRAWS, 0),
            "max_descriptor_spread",
        ),
        "bootstrap of the mean, fields": (
            FOVBootstrapStrategy("centroid", 0.05, None, DRAWS, 0, 2),
            "fov_bootstrap_centroid_max_se",
        ),
        "new states between fields": (
            SupportNoveltyStrategy(1.0, 0.3, 1, Standardize(), 2, 3, "lofo_novel_fov_upper"),
            "lofo_novel_fov_upper",
        ),
    }


def ordered(seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The cells and fields, each field with its place ``at`` in its well's one random order."""
    objects, fovs = load("idr0028_screenB_plates").tables
    objects = objects.dropna(subset=[YAPTAZ_RATIO])
    shuffled = fovs.sample(frac=1, random_state=seed)
    fovs = fovs.assign(at=shuffled.groupby(WELL).cumcount() + 1)
    at = fovs[[*WELL, "image_file", "at"]]
    return objects.merge(at, on=[*WELL, "image_file"], validate="many_to_one"), fovs


def evidence(objects: pd.DataFrame, fovs: pd.DataFrame, k: int) -> pd.DataFrame:
    """One row per well: every rule's number on its first ``k`` fields, and the mean's error."""
    seen, held = objects[objects["at"] <= k], objects[objects["at"] > 28 - HELD_BACK]
    mean = seen.groupby(WELL)[YAPTAZ_RATIO].mean()
    truth = held.groupby(WELL)[YAPTAZ_RATIO].mean()
    table = pd.DataFrame({"error": (mean / truth - 1).abs(), CELLS: -seen.groupby(WELL).size()})
    named = rules()
    results = run_strategies(
        seen,
        fovs=fovs[fovs["at"] <= k],
        feature_cols=[YAPTAZ_RATIO],
        strategies=[rule for rule, _ in named.values()],
        objective=ObjectiveConfig(SamplingObjective.POPULATION),
        group_cols=WELL,
        observation_unit="nucleus",
    )
    of = {rule.config_id: (name, quantity) for name, (rule, quantity) in named.items()}
    for result in results:
        name, quantity = of[result.config_id]
        found = result.evidence.quantities[quantity]
        where = tuple(result.group[c] for c in WELL)
        table.loc[where, name] = np.nan if found.value is None else found.value
    return table.reset_index().assign(k=k)


def parts_of(values: pd.Series, plates: pd.Series) -> pd.Series:
    """The quarter (0: surest) of each well within its plate."""
    return values.groupby(plates).transform(lambda v: pd.qcut(v.rank(method="first"), 4, False))


def at_fixed_fields(table: pd.DataFrame, tolerance: float) -> pd.DataFrame:
    """The share of right means per quarter of each rule's number, at each ``k``."""
    rows = []
    for k, all_wells in table.groupby("k"):
        for name in [CELLS, *rules()]:
            wells = all_wells.dropna(subset=[name, "error"]).reset_index(drop=True)
            if wells.empty:  # The rule has no number yet with so few fields.
                continue
            right = (wells["error"] <= tolerance).astype(float)
            part, plate = parts_of(wells[name], wells[PLATE]), wells[PLATE]
            squared, plain = 0.0, 0.0
            for left_out in plate.unique():
                on, off = plate == left_out, plate != left_out
                learned = right[off].groupby(part[off]).mean()
                squared += float(((right[on] - part[on].map(learned)) ** 2).sum())
                plain += float(((right[on] - right[off].mean()) ** 2).sum())
            shares = right.groupby(part).mean()
            rows.append(
                {
                    "tolerance": tolerance,
                    "fields": k,
                    "rule": name,
                    "wells": len(wells),
                    "right": right.mean(),
                    **{f"quarter_{i + 1}": shares[i] for i in range(4)},
                    "brier_gain": 1 - squared / plain,
                }
            )
    return pd.DataFrame(rows)


def _stops(table: pd.DataFrame, name: str, threshold: float) -> pd.DataFrame:
    """Each well's first look at or below ``threshold`` (its last look when there is none)."""
    order = table.sort_values("k")
    done = order[(order[name] <= threshold) | (order["k"] == LOOKS[-1])]
    return done.groupby(WELL, sort=False).head(1)


def adaptive(table: pd.DataFrame, tolerance: float) -> pd.DataFrame:
    """Each rule's fields and share of right wells on the plate its threshold was not chosen on."""
    table = table.assign(**{"fixed number of fields": -table["k"].astype(float)})
    rows = []
    for name in ["fixed number of fields", CELLS, *rules()]:
        grid = np.unique(
            table[name].replace([np.inf, -np.inf], np.nan).quantile(np.linspace(0, 1, 60))
        )
        for plate in sorted(table[PLATE].unique()):
            others, this = table[table[PLATE] != plate], table[table[PLATE] == plate]
            good = [
                t for t in grid if (_stops(others, name, t)["error"] <= tolerance).mean() >= WANTED
            ]
            if not good:
                continue
            stops = _stops(this, name, max(good))
            rows.append(
                {
                    "tolerance": tolerance,
                    "rule": name,
                    "plate": plate,
                    "fields": stops["k"].mean(),
                    "fields_10": stops["k"].quantile(0.1),
                    "fields_90": stops["k"].quantile(0.9),
                    "right": (stops["error"] <= tolerance).mean(),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    """Run every look, then write both tables."""
    objects, fovs = ordered()
    table = pd.concat([evidence(objects, fovs, k) for k in LOOKS], ignore_index=True)
    shown = table[table["k"].isin(SHOWN)]
    fixed = pd.concat([at_fixed_fields(shown, t) for t in TOLERANCES])
    fixed.to_csv(RESULTS / "evidence_at_fixed_fields.csv", index=False, float_format="%.3f")
    stops = adaptive(table, ADAPTIVE_TOLERANCE)
    stops.to_csv(RESULTS / "evidence_adaptive.csv", index=False, float_format="%.3f")
    print(fixed.to_string(index=False))
    print(stops.to_string(index=False))


if __name__ == "__main__":
    main()
