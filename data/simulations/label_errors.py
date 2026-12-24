"""What wrong labels do to the rules that count fields holding a rare state, and to the counts of
states not yet seen (#195).

A classifier labels each cell. The rules take its labels as certain: a field "holds" the rare
state when one of its cells carries the label. Here the truth is known, so each simulated sample
says how often that goes wrong. Two tables:

- ``results/label_errors_rare.csv``: one rare state. It is ``absent``, or present in 10% of the
  fields (then in 1 + Poisson(1) cells of the field). Up to ``FIELDS`` fields are imaged one by
  one and ``RareIncidenceStrategy``'s own risk (``incidence_risk``; seen in ``OCCURRENCES``
  fields, or below ``TARGET`` of the fields at ``MAX_RISK``) decides when to stop. Columns:
  ``said_seen`` (stopped because the label was in enough fields), ``seen_wrongly`` (it did, and
  fewer fields truly held the state), ``ruled_out`` (stopped because it is rarer than the
  target), ``fields`` at the stop and ``field_called_positive``, the chance that a field without
  the state is counted as holding it.
- ``results/label_errors_states.csv``: eight states, two of them rare (in 5% of the fields), at 30
  fields. A wrong label is any of the eight, or one of ``PHANTOMS`` that do not exist. Columns:
  the states seen, those that exist and were seen, Chao2's number of states, the coverage and the
  expected new states in the next field (``strategies.incidence_coverage``).

``counted`` is how a field is counted: ``one cell`` (the rules today) or ``more than mislabels
give``: at least the count that false positives alone reach in no more than ``FALSE_FIELD`` of
fields with as many cells, which needs the false-positive rate to be known.

Nothing here changes a rule. About three minutes, from the repository root::

    PYTHONPATH=src python data/simulations/label_errors.py
"""

from __future__ import annotations

from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from morphocoverage.strategies.incidence_coverage import (
    chao2,
    expected_new_states,
    incidence_coverage,
)
from morphocoverage.strategies.rare_incidence import incidence_risk

RESULTS = Path(__file__).resolve().parent / "results"
REPLICATES = 2000
SEED = 195
FIELDS, TARGET, OCCURRENCES, MAX_RISK = 100, 0.1, 3, 0.05
CELLS = (10, 40, 200)  # per field, on average
ERRORS = {  # false positives among the other cells, labelled cells missed
    "perfect": (0.0, 0.0),
    "0.1% false": (0.001, 0.0),
    "1% false": (0.01, 0.0),
    "30% missed": (0.0, 0.3),
    "1% false, 30% missed": (0.01, 0.3),
}
COUNTED = ("one cell", "more than mislabels give")
FALSE_FIELD = 0.01
STATE_FIELDS, PHANTOMS = 30, 4
SHARES = (0.4, 0.25, 0.15, 0.1, 0.06, 0.04)  # the six common states, of the cells


def needed(cells: np.ndarray, false: float, counted: str) -> np.ndarray:
    """The labelled cells a field must hold to be counted (see the module)."""
    if counted == "one cell" or not false:
        return np.ones_like(cells)
    return np.maximum(stats.binom.isf(FALSE_FIELD, cells, false).astype(int) + 1, 1)


def _stop(positive: np.ndarray) -> tuple[int, bool]:
    """The fields at which the rule stops, and whether for having seen the state enough."""
    seen = np.cumsum(positive)
    for k in range(1, len(positive) + 1):
        if incidence_risk(int(seen[k - 1]), k, TARGET, OCCURRENCES, 1, 1) <= MAX_RISK:
            return k, bool(seen[k - 1] >= OCCURRENCES)
    return len(positive), False


def rare(rng: np.random.Generator) -> pd.DataFrame:
    """One rare state, a row per setting and way of counting."""
    rows = []
    for present, mean, (name, (false, missed)) in product((False, True), CELLS, ERRORS.items()):
        found: dict[str, list] = {counted: [] for counted in COUNTED}
        for _ in range(REPLICATES):
            cells = np.maximum(rng.poisson(mean, FIELDS), 1)
            holds = present & (rng.random(FIELDS) < 0.1)
            true = np.where(holds, np.minimum(1 + rng.poisson(1, FIELDS), cells), 0)
            called = rng.binomial(true, 1 - missed) + rng.binomial(cells - true, false)
            for counted in COUNTED:
                positive = called >= needed(cells, false, counted)
                k, seen = _stop(positive)
                wrong = seen and holds[:k].sum() < OCCURRENCES
                empty = positive[~holds].mean()
                found[counted].append((seen, wrong, k < FIELDS and not seen, k, empty))
        for counted, runs in found.items():
            values = np.mean(runs, axis=0).round(4)
            rows.append(("present" if present else "absent", mean, name, counted, *values))
    outputs = ("said_seen", "seen_wrongly", "ruled_out", "fields", "field_called_positive")
    return pd.DataFrame(rows, columns=["state", "cells", "errors", "counted", *outputs])


def states(rng: np.random.Generator) -> pd.DataFrame:
    """Eight states with a share ``error`` of the labels wrong, a row per setting."""
    rows = []
    n_states = len(SHARES) + 2
    for mean, error in product(CELLS, (0.0, 0.001, 0.01, 0.05)):
        runs = []
        for _ in range(REPLICATES):
            counts = np.zeros((STATE_FIELDS, n_states + PHANTOMS), dtype=int)
            cells = np.maximum(rng.poisson(mean, STATE_FIELDS), 1)
            for f, n in enumerate(cells):
                counts[f, : len(SHARES)] = rng.multinomial(n, SHARES)
            counts[:, len(SHARES) : n_states] = rng.random((STATE_FIELDS, 2)) < 0.05
            wrong = rng.binomial(counts, error)
            moved = [rng.multinomial(w, np.full(counts.shape[1], 1 / counts.shape[1]))
                     for w in wrong.sum(axis=1)]  # fmt: skip
            incidences = ((counts - wrong + np.array(moved)) > 0).sum(axis=0)
            seen = incidences[incidences > 0]
            runs.append(
                (
                    len(seen),
                    ((incidences > 0) & (counts > 0).any(axis=0)).sum(),
                    chao2(seen, STATE_FIELDS),
                    incidence_coverage(seen, STATE_FIELDS),
                    expected_new_states(seen, STATE_FIELDS),
                )
            )
        rows.append((mean, error, *np.mean(runs, axis=0).round(4)))
    outputs = ("states_seen", "real_states_seen", "chao2", "coverage", "expected_new")
    return pd.DataFrame(rows, columns=["cells", "error", *outputs])


def main() -> None:
    """Write both tables."""
    for name, table in (("rare", rare), ("states", states)):
        found = table(np.random.default_rng(SEED))
        found.to_csv(RESULTS / f"label_errors_{name}.csv", index=False)
        print(found.to_string())


if __name__ == "__main__":
    main()
