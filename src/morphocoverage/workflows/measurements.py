"""Any table of measurements, one row per independent unit, with no field of view.

MorphoCoverage samples microscopy fields. A table without fields (mice weighed, wells read,
samples assayed, or cells whose field was not recorded) can still be plotted and compared,
once the user says what a row is and how the rows were replicated. ``measurement_tables``
takes that declaration and builds the two linked tables the package reads, each row its own
sampling unit; the figures and legends then name the rows, never a field or an image. Nothing
is guessed: the feature columns, the condition column and the design are arguments.

The design says what the replicates are:

- ``"paired"``: ``repeat`` names the experiment (day, donor, batch) in which each row was
  measured, and a repeat holds several conditions. The test is the paired t-test on the repeat
  means; beside it, the exploratory test on the rows, balanced when the repeats are not.
- ``"unpaired"``: ``repeat`` names the replicate a row belongs to, and each replicate has one
  condition. Repeat 1 of one condition is another replicate than repeat 1 of the next one. The
  test is Welch's t-test on the repeat means.
- ``"replicates"``: no ``repeat``; each row is itself one independent replicate. The test is
  Welch's t-test on the rows. Rows that share an animal, a dish or a day are not independent
  replicates: name what they share as ``repeat`` instead. Cells, nuclei and objects never are
  (``OBJECT_LIKE_UNITS``): without repeats they are described, with the exploratory test on the
  rows, and no p is reported.

What a table without fields cannot answer is left out: whether enough fields were imaged, the
stopping rules and the live session need the microscopy tables.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from .._checks import check_seed
from .._frozen import owned
from .._observation_units import OBJECT_LIKE_UNITS, normalize_observation_unit, observation_words
from .._plain_words import MEASUREMENT_COLUMN
from .._seeds import group_rng
from .._wording import count
from ..metadata import (
    CONDITION_COLUMN,
    MORPHOBRICKS_FOV_CANDIDATES,
    MORPHOBRICKS_SHARED_COLUMNS,
    REPEAT_COLUMN,
    REPEAT_GROUP_COLUMN,
    WITHIN_FOV_METADATA_COLUMNS,
    canonical_spelling,
    column_names,
    empty_values,
    sorted_labels,
)
from ..normalize import normalize_to_control
from ..plots import plots_of_data
from ..plots_pairwise import DIFFERENT_REPEATS, add_pairwise, pairwise_contrasts
from ..sampling_unit.contrast_cells import for_correction, refined, trusted_test
from ..sampling_unit.contrast_repeats import MIN_REPEATS
from ..sampling_unit.contrast_unpaired import unpaired_contrast
from ..statistics import (
    benjamini_hochberg,
    cohen_d,
    log_scale,
    paired_t,
    repeat_effect,
    repeat_values,
)

PAIRED, UNPAIRED, REPLICATES = "paired", "unpaired", "replicates"
DESIGNS = (PAIRED, UNPAIRED, REPLICATES)
TESTS = {PAIRED: "paired t-test", UNPAIRED: "Welch's t-test", REPLICATES: "Welch's t-test"}
N_PERMUTATIONS = 1999
RELATIVE = "relative to control"
UNRESOLVED_WORDS = "numerically unresolved"
NO_REPEATS = "not tested: no biological repeats declared"
TEST_COLUMNS = [
    "feature",
    "condition",
    "control",
    "test",
    "replicate",
    "n",
    "control_n",
    "values",
    "effect",
    "ci_low",
    "ci_high",
    "d",
    "p",
    "q",
    "status",
]
ROW_TEST_COLUMNS = [
    "feature",
    "condition",
    "control",
    "rows",
    "control_rows",
    "d",
    "p",
    "q",
    "normalised",
    "balanced",
    "status",
]
# The table's own columns, which no feature may be named after.
_RESERVED = frozenset(
    (
        *MORPHOBRICKS_SHARED_COLUMNS,
        *MORPHOBRICKS_FOV_CANDIDATES,
        *WITHIN_FOV_METADATA_COLUMNS,
        MEASUREMENT_COLUMN,
        "repeat",
    )
)


@owned("objects", "fovs", "renamed")
@dataclass(frozen=True)
class Measurements:
    """A table of measurements as declared (``measurement_tables``).

    ``objects`` and ``fovs`` are the two linked tables every function of the package reads,
    with ``common`` as their keyword arguments: ``embed(m.objects, m.fovs,
    features=m.features, **m.common)``. Their rows are the table's, in its order. ``renamed``
    maps a feature's column in the user's table to its name here, where they differ
    (``"t"``, a time coordinate in microscopy, becomes ``"t (value)"``). ``value_note`` says
    what the values are after ``normalize_measurements``."""

    objects: pd.DataFrame
    fovs: pd.DataFrame
    features: tuple[str, ...]
    design: str
    unit: str
    renamed: dict[str, str] = field(default_factory=dict)
    value_note: str | None = None

    @property
    def common(self) -> dict[str, Any]:
        """The arguments naming the tables' columns, for any function of the package."""
        groups = [c for c in (CONDITION_COLUMN, REPEAT_COLUMN) if c in self.fovs]
        return {
            "fov_col": MEASUREMENT_COLUMN,
            "group_cols": groups,
            "observation_unit": self.unit,
        }

    @property
    def units(self) -> str:
        """What the rows are, in the plural (``mice``)."""
        return observation_words({"observation_unit": self.unit})[1]

    @property
    def objects_without_repeats(self) -> bool:
        """Whether the rows are cells, nuclei or objects with no biological repeat declared:
        what differs between them cannot show that an effect is reproducible."""
        return self.design == REPLICATES and self.unit in OBJECT_LIKE_UNITS

    @property
    def conditions(self) -> list[Any]:
        """The conditions, sorted; empty for a table without them."""
        if CONDITION_COLUMN not in self.fovs:
            return []
        return sorted_labels(self.fovs[CONDITION_COLUMN])


def _feature_names(features: Sequence[str]) -> dict[str, str]:
    """Each feature's column name here: its own, or with `` (value)`` when the package reads
    its own name as a field, a repeat or a plane."""
    return {
        f: f"{f} (value)" if f in _RESERVED or canonical_spelling(f) is not None else f
        for f in features
    }


def _named_column(table: pd.DataFrame, column: str, what: str) -> pd.Series:
    """``column`` of the user's table, refused when absent or partly empty."""
    if column not in table.columns:
        raise ValueError(f"the table has no {what} column {column!r}")
    values = table[column]
    if missing := int(empty_values(values).sum()):
        raise ValueError(
            f"{count(missing, 'row')} of the table hold no {what} in {column!r}: fill them in, "
            "or leave those rows out"
        )
    return values


def _check_design(design: str, condition: str | None, repeat: str | None) -> None:
    """Refuse a design that the columns named do not carry."""
    if design not in DESIGNS:
        raise ValueError(f"design must be one of {DESIGNS}, not {design!r}")
    if design == REPLICATES and repeat is not None:
        raise ValueError(
            "design 'replicates' says each row is its own replicate, so it takes no repeat; "
            f"with the repeats in {repeat!r}, the design is 'paired' or 'unpaired'"
        )
    if design != REPLICATES and repeat is None:
        raise ValueError(f"design {design!r} needs the column that holds the repeats (repeat)")
    if design == UNPAIRED and condition is None:
        raise ValueError("design 'unpaired' compares conditions: name their column (condition)")


def measurement_tables(
    table: pd.DataFrame,
    *,
    features: Sequence[str],
    condition: str | None,
    design: str,
    repeat: str | None = None,
    unit: str = "row",
) -> Measurements:
    """The declared ``table`` as the two linked tables the package reads (see the module).

    ``features`` are the measured columns, ``condition`` the column naming each row's
    condition (``None``: the table has none), ``design`` one of ``DESIGNS`` and ``repeat``
    its repeats' column. ``unit`` is what one row is, for the legends (``"mouse"``). Only
    these columns are read. A row without a condition or a repeat is refused; a missing
    measurement stays missing."""
    names = list(dict.fromkeys(column_names(features, "features") or ()))
    if not names:
        raise ValueError("features must name at least one column")
    _check_design(design, condition, repeat)
    if used := [f for f in names if f in (condition, repeat)]:
        raise ValueError(f"{used[0]!r} cannot be both a feature and the condition or the repeat")
    if absent := [f for f in names if f not in table.columns]:
        raise ValueError(f"the table has no feature columns {absent}")
    if table.empty:
        raise ValueError("the table has no rows")
    if repeated := [c for c in (*names, condition, repeat) if list(table.columns).count(c) > 1]:
        raise ValueError(f"the table has several columns named {repeated[0]!r}; keep one")
    columns: dict[str, Any] = {}
    if condition is not None:
        columns[CONDITION_COLUMN] = _named_column(table, condition, "condition").to_numpy()
    if repeat is not None:
        repeats = _named_column(table, repeat, "repeat")
        columns[REPEAT_COLUMN] = repeats.to_numpy()
        # Unpaired, repeat 1 of two conditions is two replicates: named apart.
        columns[REPEAT_GROUP_COLUMN] = (
            pd.Series(columns[CONDITION_COLUMN]).astype(str) + ": " + repeats.astype(str).to_numpy()
            if design == UNPAIRED
            else repeats
        ).to_numpy()
    columns[MEASUREMENT_COLUMN] = [f"row {i}" for i in range(1, len(table) + 1)]
    fovs = pd.DataFrame(columns)
    renamed = _feature_names(names)
    if len(set(renamed.values())) < len(renamed):
        raise ValueError("two features would share a name; rename one of them in the table")
    values = table[names].set_axis(list(renamed.values()), axis=1).reset_index(drop=True)
    return Measurements(
        objects=pd.concat([fovs, values], axis=1),
        fovs=fovs,
        features=tuple(renamed.values()),
        design=design,
        unit=normalize_observation_unit(unit),
        renamed={old: new for old, new in renamed.items() if old != new},
    )


def _check_control(measured: Measurements, control: Any) -> list[Any]:
    """The other conditions, once ``control`` is one of the table's."""
    held = measured.conditions
    if control not in held:
        raise ValueError(f"the control {control!r} is not a condition of the table: {held}")
    return [c for c in held if c != control]


def normalize_measurements(measured: Measurements, control: Any) -> Measurements:
    """Every value divided by the mean of the ``control`` rows: of its own repeat in a paired
    design, of all of them otherwise, since no repeat then holds both. A repeat without the
    control, or a control mean that is zero or negative, is refused (``normalize``)."""
    _check_control(measured, control)
    objects = normalize_to_control(
        measured.objects,
        measured.fovs,
        feature_cols=list(measured.features),
        control={CONDITION_COLUMN: control},
        repeat_col=REPEAT_GROUP_COLUMN if measured.design == PAIRED else None,
        **measured.common,
    )
    return replace(measured, objects=objects, value_note=RELATIVE)


@owned("tests", "row_tests")
@dataclass(frozen=True)
class MeasurementComparison:
    """Each condition against the control (``compare_measurements``).

    - ``tests``: the result to report, one row per feature and condition (``TEST_COLUMNS``):
      the test on the replicates, how many there are on each side, the ``effect`` (a fold
      change when every value of the feature is positive, else a difference of means) with its
      95% interval, Cohen's ``d`` on the rows (of the shared repeats, when paired), ``p``, and
      ``q`` adjusted over the whole table (Benjamini-Hochberg). ``status`` says
      why a comparison has no p.
    - ``row_tests``: exploratory, for paired designs and for cells, nuclei or objects without
      repeats (``ROW_TEST_COLUMNS``): the randomization test on the rows, balanced when the
      repeats hold different numbers. It counts every row as a replicate, so it finds
      candidates; it does not show that an effect repeats."""

    tests: pd.DataFrame
    row_tests: pd.DataFrame


def _by_repeat(measured: Measurements, feature: str) -> dict[Any, dict[Any, np.ndarray]]:
    """The values of ``feature`` per condition and repeat, missing values out."""
    known = measured.objects[measured.objects[feature].notna()]
    held: dict[Any, dict[Any, np.ndarray]] = {c: {} for c in measured.conditions}
    repeat = REPEAT_GROUP_COLUMN if REPEAT_GROUP_COLUMN in known else MEASUREMENT_COLUMN
    keys = [CONDITION_COLUMN, repeat]
    for (condition, repeat), block in known.groupby(keys, sort=True):
        held[condition][repeat] = block[feature].to_numpy(dtype=float)
    return held


def _paired_test(
    treated: Mapping[Any, np.ndarray], control: Mapping[Any, np.ndarray], log: bool
) -> dict[str, Any]:
    """The paired t-test on the means of the repeats that hold both sides."""
    shared = [r for r in treated if r in control]
    found = dict.fromkeys(("effect", "ci_low", "ci_high", "p"), np.nan)
    found |= {"n": len(shared), "control_n": len(shared), "status": "ok"}
    if not shared:
        return found | {"status": "not tested: no repeat holds both conditions"}
    sides = [np.array([side[r].mean() for r in shared]) for side in (treated, control)]
    values, compared, effect = repeat_values(*sides, log)
    found["effect"] = effect
    if len(shared) < MIN_REPEATS:
        few = f"{count(len(shared), 'repeat')} with both conditions"
        return found | {"status": f"not tested: {few}, at least {MIN_REPEATS} needed"}
    interval = repeat_effect(values, compared)
    p = paired_t(compared)
    status = "ok" if np.isfinite(p) else "not tested: the difference is the same in every repeat"
    return found | {k: interval[k] for k in ("ci_low", "ci_high")} | {"p": p, "status": status}


def _row_d(
    treated: Mapping[Any, np.ndarray], control: Mapping[Any, np.ndarray], design: str
) -> float:
    """Cohen's d on the rows: of the repeats that hold both sides when they are paired."""
    kept = [r for r in treated if r in control]
    sides = [
        [side[r] for r in kept] if design == PAIRED else list(side.values())
        for side in (treated, control)
    ]
    return cohen_d(*(np.concatenate(side) if side else np.empty(0) for side in sides))


def _paired_rows(
    measured: Measurements, control: Any, others: list[Any], logs: dict[str, bool], seed: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Every comparison of a paired design: the tests on the repeat means and on the rows."""
    tests, row_tests = [], []
    for feature in measured.features:
        held = _by_repeat(measured, feature)
        for condition in others:
            named = {"feature": feature, "condition": condition, "control": control}
            tests.append(named | _paired_test(held[condition], held[control], logs[feature]))
            shared = [r for r in held[condition] if r in held[control]]
            if not shared:
                continue
            sides = [{r: held[c][r] for r in shared} for c in (condition, control)]
            # The control of the shared repeats only, so each row meets its own repeat's.
            row_tests.append(_row_test(named, sides, seed))
    return tests, row_tests


def _row_test(
    named: Mapping[str, Any], sides: list[dict[Any, np.ndarray]], seed: int
) -> dict[str, Any]:
    """One exploratory comparison of the rows (``ROW_TEST_COLUMNS`` but its q): the condition
    and the control by repeat, ``named`` its feature and its two sides."""
    rng = group_rng(seed, {**named, "test": "rows"})
    found = trusted_test(*sides, sides[1], N_PERMUTATIONS, rng)
    status = "ok"
    if found["unresolved"]:
        status = UNRESOLVED_WORDS
    elif not np.isfinite(found["p"]):
        status = "not tested: too few rows, or one value everywhere"
    return {
        **named,
        "rows": sum(map(len, sides[0].values())),
        "control_rows": sum(map(len, sides[1].values())),
        "d": found["d"],
        "p": found["p"],
        "normalised": found["normalised"],
        "balanced": found["balanced"],
        "status": status,
        "retest": found["retest"],
        "permutations": found["permutations"],
    }


def _corrected_rows(row_tests: list[dict[str, Any]], seed: int) -> pd.DataFrame:
    """The exploratory tests with their q over the whole table, a small p first rerun with
    the shuffles a table of that size needs (``refined``)."""
    rows = pd.DataFrame(row_tests, columns=[*ROW_TEST_COLUMNS, "retest", "permutations"])
    unresolved = (rows["status"] == UNRESOLVED_WORDS).to_numpy(dtype=bool, copy=True)
    names = ["feature", "condition", "control"]
    p, _ = refined(
        rows["p"].astype(float),
        pd.Series(0, index=rows.index),
        rows["permutations"].astype(float),
        rows["retest"].to_dict(),
        lambda index: group_rng(seed, {**rows.loc[index, names], "test": "rows refined"}),
        unresolved=unresolved,
    )
    rows["p"] = p
    rows.loc[unresolved, "status"] = UNRESOLVED_WORDS
    rows["q"] = np.where(unresolved, np.nan, benjamini_hochberg(for_correction(p, unresolved)))
    return rows[ROW_TEST_COLUMNS]


def _exploratory_rows(
    measured: Measurements, control: Any, others: list[Any], seed: int
) -> list[dict[str, Any]]:
    """The test on the rows of cells, nuclei or objects without repeats, each side pooled."""
    row_tests = []
    for feature in measured.features:
        held = _by_repeat(measured, feature)
        for condition in others:
            if not (held[condition] and held[control]):
                continue
            named = {"feature": feature, "condition": condition, "control": control}
            sides = [{0: np.concatenate(list(held[c].values()))} for c in (condition, control)]
            # One pool a side: there is no repeat to normalise to.
            row_tests.append(_row_test(named, sides, seed) | {"normalised": False})
    return row_tests


# Why an unpaired comparison has no p, in the words of a table without fields.
_UNPAIRED_STATUS = {
    "few_repeats_per_arm": "not tested: at least {least} {many} needed on each side",
    "no_variance": "not tested: the {many} of each side all have the same value",
}


def _unpaired_rows(
    measured: Measurements, control: Any, scales: Mapping[str, str] | None, replicates: str
) -> list[dict[str, Any]]:
    """Every comparison of an unpaired design, or of rows that are the replicates."""
    objects, fovs, common = measured.objects, measured.fovs, measured.common
    if measured.design == REPLICATES:
        # Each row its own repeat, as declared.
        own = {c: fovs[MEASUREMENT_COLUMN] for c in (REPEAT_COLUMN, REPEAT_GROUP_COLUMN)}
        objects, fovs = objects.assign(**own), fovs.assign(**own)
        common |= {"group_cols": [CONDITION_COLUMN, REPEAT_COLUMN]}
    table = unpaired_contrast(
        objects,
        fovs,
        features=measured.features,
        control={CONDITION_COLUMN: control},
        scales=scales,
        **common,
    ).tests
    rows = []
    for row in table.to_dict("records"):
        status = _UNPAIRED_STATUS.get(row["code"], row["status"])
        rows.append(
            {
                **{k: row[k] for k in ("feature", "condition", "effect", "ci_low", "ci_high", "p")},
                "control": control,
                "n": row["n_condition"],
                "control_n": row["n_control"],
                "status": status.format(least=MIN_REPEATS, many=replicates),
            }
        )
    return rows


def compare_measurements(
    measured: Measurements,
    control: Any,
    *,
    scales: Mapping[str, str] | None = None,
    random_state: int = 0,
) -> MeasurementComparison:
    """Each condition against ``control``, feature by feature, by the test the declared design
    allows (see the module). ``scales`` declares a feature ``"ratio"`` or ``"difference"``;
    undeclared, a feature whose every value is positive is compared as a ratio."""
    others = _check_control(measured, control)
    seed = check_seed(random_state)
    logs = {
        f: log_scale(measured.objects[f].to_numpy(float), (scales or {}).get(f), repr(f))
        for f in measured.features
    }
    row_tests: list[dict[str, Any]] = []
    replicate = measured.unit if measured.design == REPLICATES else "repeat"
    if measured.design == PAIRED:
        tests, row_tests = _paired_rows(measured, control, others, logs, seed)
    else:
        many = measured.units if measured.design == REPLICATES else "repeats"
        tests = _unpaired_rows(measured, control, scales, many)
    table = pd.DataFrame(tests).reindex(columns=TEST_COLUMNS)
    table["test"], table["replicate"] = TESTS[measured.design], replicate
    if measured.objects_without_repeats:
        # The rows are not replicates: neither a p nor an interval across them is reported.
        table[["ci_low", "ci_high", "p"]] = np.nan
        table[["n", "control_n"]] = 0
        table["test"], table["replicate"], table["status"] = "none", "none declared", NO_REPEATS
        row_tests = _exploratory_rows(measured, control, others, seed)
    table["values"] = ["fold change" if logs[f] else "difference" for f in table["feature"]]
    held = {feature: _by_repeat(measured, feature) for feature in measured.features}
    table["d"] = [
        _row_d(held[row.feature][row.condition], held[row.feature][control], measured.design)
        for row in table.itertuples()
    ]
    table["q"] = benjamini_hochberg(table["p"].to_numpy(float))
    return MeasurementComparison(table, _corrected_rows(row_tests, seed))


def measurement_figures(
    measured: Measurements,
    *,
    control: Any = None,
    features: Sequence[str] | None = None,
    summary: str = "median",
    pairwise: bool = True,
    random_state: int = 0,
) -> dict[str, list[Figure]]:
    """Every row a point, the repeats side by side, the ``summary`` with its 95% interval
    (``plots.plots_of_data``), one or more figures per feature. With ``pairwise``, the matrix
    of every pair of conditions under it (``plots_pairwise``), its table kept as the figure's
    ``pairwise``; an unpaired design has none, since no repeat holds two conditions."""
    chosen = list(column_names(features, "features") or measured.features)
    figures = plots_of_data(
        measured.objects,
        measured.fovs,
        features=chosen,
        summary=summary,
        control=None if control is None else {CONDITION_COLUMN: control},
        value_note=measured.value_note,
        random_state=random_state,
        **measured.common,
    )
    if not pairwise or measured.design == UNPAIRED or CONDITION_COLUMN not in measured.fovs:
        return figures
    words = observation_words({"observation_unit": measured.unit})
    for feature, parts in figures.items():
        for figure in parts:
            conditions = list(dict.fromkeys(figure.cluster_summaries["condition"]))
            table = pairwise_contrasts(
                measured.objects,
                measured.fovs,
                feature=feature,
                conditions=conditions,
                control=control,
                random_state=random_state,
                **measured.common,
            )
            figure.pairwise = table.replace(
                {"status": {DIFFERENT_REPEATS: DIFFERENT_REPEATS.replace("imaged", "measured")}}
            )
            add_pairwise(
                figure,
                table,
                conditions,
                rows=words,
                replicates=measured.design == REPLICATES,
            )
    return figures


__all__ = [
    "DESIGNS",
    "ROW_TEST_COLUMNS",
    "TEST_COLUMNS",
    "MeasurementComparison",
    "Measurements",
    "compare_measurements",
    "measurement_figures",
    "measurement_tables",
    "normalize_measurements",
]
