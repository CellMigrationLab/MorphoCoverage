"""Any table of measurements, one row per unit, with no field of view.

MorphoCoverage samples microscopy fields. A table without fields (mice weighed, wells read,
samples assayed, or cells whose field was not recorded) can still be plotted and compared,
once the user says what a row is and how the rows were replicated. ``measurement_tables``
takes that declaration and builds the two linked tables the package reads, each row its own
sampling unit; the figures and legends then name the rows, never a field or an image. Nothing
is guessed: the feature columns, the condition column and the design are arguments.

The design says what the replicates are, and the comparison is then the report's own:

- ``"paired"``: ``repeat`` names the experiment (day, donor, batch) in which each row was
  measured, and a repeat holds several conditions. ``feature_discovery`` gives the paired t-test
  on the repeat means and, beside it, the exploratory test on the rows.
- ``"unpaired"``: ``repeat`` names the replicate a row belongs to, and each replicate has one
  condition. Repeat 1 of one condition is another replicate than repeat 1 of the next one. The
  route is that of ``Setup(design="unpaired")``: Welch's t-test on the repeat means and, beside
  it, the exploratory test on the rows.
- ``"independent"``: no ``repeat``; the user declares each row an independent sample (a mouse, a
  well), whatever it is called, and the legend says so. The test is Welch's t-test on the rows.
  Rows that share an animal, a dish or a day are not independent samples: name what they share
  as ``repeat`` instead.
- none (the default): no biological repeat is declared. The table is read as MorphoCoverage reads
  one without a repeat column (``_single_levels``): one biological repeat. The comparison is the
  cell-level one of ``feature_discovery``, whatever the rows are called: it describes the cells
  measured, and whether a difference is reproducible needs biological repeats.

What a table without fields cannot answer is left out: whether enough fields were imaged, the
stopping rules and the live session need the microscopy tables.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import partial
from typing import Any

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from .._checks import check_seed
from .._figure_layout import sentences, set_legend
from .._frozen import owned
from .._observation_units import normalize_observation_unit, observation_words
from .._plain_words import DECLARED_INDEPENDENT, MEASUREMENT_COLUMN, plain
from .._plots_text import RELATIVE
from .._single_levels import with_single_levels
from .._statistics_roles import EVIDENCE_COLUMN, EVIDENCE_NOTE_COLUMN
from .._unpaired_declared import PAIRED, UNPAIRED_DESIGN
from .._wording import count, unpaired_code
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
from ..plots_pairwise import add_pairwise, pairwise_contrasts
from ..sampling_unit.contrast_repeats import MIN_REPEATS
from ..sampling_unit.contrast_unpaired import unpaired_contrast
from ..sampling_unit.discovery import FeatureDiscovery, feature_discovery
from ..schema import feature_dtype_problem
from ..statistics import cohen_d
from ._families import reported
from ._pairing import paired_inputs, screen_inputs, screen_recorded
from ._sampling_unit import rows_screened
from ._scan_fields import row_names
from ._shared import readout_contrast
from ._unpaired_answer import unpaired_in_report, with_unpaired_evidence
from ._unshared_repeats import unshared_in_report
from .figures import paired_only
from .setup import Setup

Tables = tuple[pd.DataFrame, pd.DataFrame, Setup]  # objects, fields and how to read them

INDEPENDENT = "independent"
DESIGNS = (PAIRED, UNPAIRED_DESIGN, INDEPENDENT)
TESTS = {PAIRED: "paired t-test", UNPAIRED_DESIGN: "Welch's t-test", INDEPENDENT: "Welch's t-test"}
# The test and the replicate of a table without a declared repeat (``feature_discovery``).
CELL_LEVEL_TEST, NO_REPEAT = "randomization test on Cohen's d", "no biological repeat declared"
# The replicate of a condition that no repeat holds beside the control.
NO_SHARED_REPEAT = "no repeat shared with the control"
VALUES = {"normalised": "fold change", "raw": "difference"}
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
    "status",
    EVIDENCE_COLUMN,
    EVIDENCE_NOTE_COLUMN,
]
# Where ``TEST_COLUMNS`` come from: ``feature_discovery``'s cell-level test or its paired one,
# and ``unpaired_contrast``.
_CONTROL = {"control_condition": "control"}
_CELL_NAMES = {
    "observations": "n",
    "control_observations": "control_n",
    "p_cells": "p",
}
_REPEAT_NAMES = {"repeats": "n", "p_paired": "p"}
_DISCOVERED = {**_CONTROL, "paired_values": "values", "change": "effect"}
_WELCH = {**_CONTROL, "n_condition": "n", "n_control": "control_n"}
# The table's own columns, which no feature may be named after.
_RESERVED_NAMES = frozenset(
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
    (``"t"``, a time coordinate in microscopy, becomes ``"t (value)"``). ``scales`` are the
    declared scales, read by the comparison and the figures alike. ``value_note`` says what the
    values are after ``normalize_measurements``."""

    objects: pd.DataFrame
    fovs: pd.DataFrame
    features: tuple[str, ...]
    design: str | None
    unit: str
    renamed: dict[str, str] = field(default_factory=dict)
    scales: dict[str, str] = field(default_factory=dict)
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
    def words(self) -> tuple[str, str]:
        """What a row is, in the singular and the plural (``mouse``, ``mice``)."""
        return observation_words({"observation_unit": self.unit})

    @property
    def units(self) -> str:
        """What the rows are, in the plural."""
        return self.words[1]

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
        f: f"{f} (value)" if f in _RESERVED_NAMES or canonical_spelling(f) is not None else f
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


def _check_design(design: str | None, condition: str | None, repeat: str | None) -> None:
    """Refuse a design that the columns named do not carry."""
    if design is None:
        if repeat is not None:
            raise ValueError(f"with the repeats in {repeat!r}, say the design: {DESIGNS[:2]}")
        return
    if design not in DESIGNS:
        raise ValueError(f"design must be one of {DESIGNS}, not {design!r}")
    if design == INDEPENDENT and repeat is not None:
        raise ValueError(
            "design 'independent' says each row is its own sample, so it takes no repeat; "
            f"with the repeats in {repeat!r}, the design is 'paired' or 'unpaired'"
        )
    if design != INDEPENDENT and repeat is None:
        raise ValueError(f"design {design!r} needs the column that holds the repeats (repeat)")
    if design == UNPAIRED_DESIGN and condition is None:
        raise ValueError("design 'unpaired' compares conditions: name their column (condition)")


def _numbers(table: pd.DataFrame, names: list[str]) -> pd.DataFrame:
    """The columns ``names`` of the user's table, refused unless they hold finite numbers."""
    for name in names:
        if problem := feature_dtype_problem(table[name]):
            raise ValueError(f"the column {name!r} is {problem}: a feature holds numbers")
        if np.isinf(table[name].to_numpy(dtype=float, na_value=np.nan)).any():
            raise ValueError(f"the column {name!r} holds infinite values: leave them empty")
    return table[names]


def measurement_tables(
    table: pd.DataFrame,
    *,
    features: Sequence[str],
    condition: str | None,
    design: str | None = None,
    repeat: str | None = None,
    unit: str = "row",
    scales: Mapping[str, str] | None = None,
) -> Measurements:
    """The declared ``table`` as the two linked tables the package reads (see the module).

    ``features`` are the measured columns, ``condition`` the column naming each row's
    condition (``None``: the table has none), ``design`` one of ``DESIGNS``, or ``None`` when
    no biological repeat is declared, and ``repeat`` its repeats' column. ``unit`` is what one
    row is, for the legends (``"mouse"``). ``scales`` declares a feature ``"ratio"`` or
    ``"difference"``; undeclared, one whose every value is positive is compared as a ratio.
    Only these columns are read. A row without a condition or a repeat is refused; a missing
    measurement stays missing."""
    names = list(dict.fromkeys(column_names(features, "features") or ()))
    if not names:
        raise ValueError("features must name at least one column")
    unit = normalize_observation_unit(unit)
    _check_design(design, condition, repeat)
    if used := [f for f in names if f in (condition, repeat)]:
        raise ValueError(f"{used[0]!r} cannot be both a feature and the condition or the repeat")
    if absent := [f for f in names if f not in table.columns]:
        raise ValueError(f"the table has no feature columns {absent}")
    if unknown := [f for f in scales or {} if f not in names]:
        raise ValueError(f"scales names {unknown[0]!r}, which is not one of the features")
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
            if design == UNPAIRED_DESIGN
            else repeats
        ).to_numpy()
    columns[MEASUREMENT_COLUMN] = row_names(len(table))
    fovs = pd.DataFrame(columns)
    renamed = _feature_names(names)
    if len(set(renamed.values())) < len(renamed):
        raise ValueError("two features would share a name; rename one of them in the table")
    values = _numbers(table, names).set_axis(list(renamed.values()), axis=1).reset_index(drop=True)
    return Measurements(
        objects=pd.concat([fovs, values], axis=1),
        fovs=fovs,
        features=tuple(renamed.values()),
        design=design,
        unit=unit,
        renamed={old: new for old, new in renamed.items() if old != new},
        scales={renamed[feature]: scale for feature, scale in (scales or {}).items()},
    )


def _check_control(measured: Measurements, control: Any) -> None:
    """Refuse a ``control`` that is not one of the table's conditions."""
    held = measured.conditions
    if control not in held:
        raise ValueError(f"the control {control!r} is not a condition of the table: {held}")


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


@owned("tests")
@dataclass(frozen=True)
class MeasurementComparison:
    """Each condition against the control (``compare_measurements``).

    - ``tests``: the result to report, one row per feature and condition
      (``TEST_COLUMNS``): the test on the replicates, how many there are on each side, the
      ``effect`` (a fold change when every value of the feature is positive, else a difference
      of means) with its 95% interval, Cohen's ``d``, ``p`` (not corrected for the
      number of tests), ``status`` (why a comparison has no p), and the report's ``evidence_level``
      and ``evidence_note`` (empty for rows declared independent).
    - ``discovery``: the report's comparison of the features that ``tests`` is read from, with
      the exploratory test on the rows and its sentences (``discovery.summary()``); ``None`` for
      rows declared independent.

    With paired repeats, a condition that shares no repeat with the control is compared over
    every repeat, as the report does: its row holds the exploratory test (``test``,
    ``replicate``, ``evidence_level``), and the difference between the repeats is part of it."""

    tests: pd.DataFrame
    discovery: FeatureDiscovery | None = None


def _discovered(read: Tables, features: Sequence[str]) -> FeatureDiscovery:
    """The report's discovery of the tables and the Setup ``read``."""
    objects, fovs, setup = read
    return feature_discovery(
        objects,
        fovs,
        features=features,
        random_state=setup.random_state,
        scales=setup.scales,
        **setup.contrast_arguments,
        **setup.common,
    )


def _shares_no_repeat(discovery: FeatureDiscovery, measured: Measurements, control: Any) -> bool:
    """Whether a condition has no repeat with the control for the first feature, which the
    report reads the design from, while others are paired: when none is, the ``discovery``
    has compared the whole table itself."""
    if unpaired_code(discovery.settings) is not None:
        return False
    tests = discovery.tests
    held = tests[(tests["feature"] == measured.features[0]) & (tests["repeats"] > 0)]
    return bool(set(measured.conditions) - {control} - set(held["condition"]))


def _compared_as_reported(measured: Measurements, control: Any, seed: int) -> dict[str, Any]:
    """The report's comparison of the declared table, by the report's own functions: the
    ``discovery``; for a declared unpaired design Welch's t-test (``unpaired``); and, with
    paired repeats, the conditions that share none with the control (``unshared``)."""
    setup = Setup(
        readout=measured.features[0],
        features=measured.features,
        control={CONDITION_COLUMN: control},
        design=measured.design or PAIRED,
        scales=measured.scales or None,
        random_state=seed,
        fov_col=MEASUREMENT_COLUMN,
        observation_unit=measured.unit,
    )
    # Without a declared repeat, one biological repeat, as the report reads the table.
    paired = paired_inputs(*with_single_levels(measured.objects, measured.fovs), setup)
    tables = paired.objects, paired.fovs, paired.setup
    screen = screen_inputs(paired, *tables)
    results: dict[str, Any] = {
        "discovery": _discovered(tables if screen is None else screen[:3], measured.features),
        "unpaired": unpaired_in_report(paired, *tables),
    }
    if screen is not None:
        known = results["unpaired"] or results["discovery"]
        screen_recorded(results, ["discovery"], known, screen[3])
        with_unpaired_evidence(results)
    # The contrast costs more than the discovery: made only where it changes the answer.
    elif _shares_no_repeat(results["discovery"], measured, control):
        results["unshared"] = unshared_in_report(paired, readout_contrast(*tables), *tables)
    results["discovery"] = rows_screened(results["discovery"])
    return results


def _paired_status(row: Any) -> str:
    """Why a paired comparison has no p, in words; ``ok`` when it has one."""
    if np.isfinite(row.p):
        return "ok"
    if row.n < MIN_REPEATS:
        few = f"{count(int(row.n), 'repeat')} with both conditions"
        return f"not tested: {few}, at least {MIN_REPEATS} needed"
    return "not tested: the difference is the same in every repeat"


def _exploratory(tests: pd.DataFrame, replicate: str) -> pd.DataFrame:
    """The report's cell-level ``tests`` under the names of ``TEST_COLUMNS``."""
    named = tests.rename(columns=_DISCOVERED | _CELL_NAMES)
    return named.assign(test=CELL_LEVEL_TEST, replicate=replicate)


def _discovery_rows(results: Mapping[str, Any], design: str | None) -> pd.DataFrame:
    """The report's tests under the names of ``TEST_COLUMNS``: the paired t-test on the
    repeats; the exploratory one without a declared repeat, and for the conditions that share
    no repeat with the control, all of them or some (``unshared``)."""
    tests, unshared = results["discovery"].tests, results.get("unshared")
    if design is None:
        return _exploratory(tests, NO_REPEAT)
    if unpaired_code(results["discovery"].settings) is not None:
        return _exploratory(tests, NO_SHARED_REPEAT)
    table = tests.rename(columns=_DISCOVERED | _REPEAT_NAMES)
    status = [_paired_status(row) for row in table.itertuples()]
    table = table.assign(control_n=table["n"], status=status, test=TESTS[PAIRED])
    if unshared is None:
        return table
    return pd.concat([table, _exploratory(unshared.tests, NO_SHARED_REPEAT)], ignore_index=True)


def _with_every_row(table: pd.DataFrame, measured: Measurements, control: Any) -> pd.DataFrame:
    """``table`` with a row that says why for each feature and condition the report has no test
    of, in the order of the features, then of the conditions."""
    index = pd.MultiIndex.from_product(
        [measured.features, [c for c in measured.conditions if c != control]],
        names=["feature", "condition"],
    )
    table = table.reindex(columns=TEST_COLUMNS).set_index(["feature", "condition"])
    table = table.reindex(index)
    held = measured.objects.groupby(CONDITION_COLUMN)[list(measured.features)].count()
    for feature, condition in index[table["status"].isna()]:
        empty = [str(c) for c in (condition, control) if not held.loc[c, feature]]
        why = f"no value in {' and '.join(empty)}" if empty else "no repeat holds both conditions"
        said = [control, 0, 0, f"not tested: {why}"]
        table.loc[(feature, condition), ["control", "n", "control_n", "status"]] = said
    # The report counts nothing for a feature with one value everywhere: its n stays empty.
    whole = [column for column in ("n", "control_n") if table[column].notna().all()]
    return table.astype(dict.fromkeys(whole, int)).reset_index()


def _unpaired_rows(results: Mapping[str, Any]) -> pd.DataFrame:
    """Welch's t-test beside the discovery's d and evidence, per feature and condition."""
    keys = ["feature", "condition"]
    beside = results["discovery"].tests[[*keys, "d", EVIDENCE_COLUMN, EVIDENCE_NOTE_COLUMN]]
    return results["unpaired"].tests.rename(columns=_WELCH).merge(beside, how="left", on=keys)


def _independent_rows(measured: Measurements, control: Any) -> pd.DataFrame:
    """Welch's t-test on the rows, each its own repeat as the user declared, with Cohen's d."""
    own = dict.fromkeys(
        (REPEAT_COLUMN, REPEAT_GROUP_COLUMN), measured.fovs[MEASUREMENT_COLUMN].to_numpy()
    )
    table = unpaired_contrast(
        measured.objects.assign(**own),
        measured.fovs.assign(**own),
        features=measured.features,
        control={CONDITION_COLUMN: control},
        scales=measured.scales,
        **{**measured.common, "group_cols": [CONDITION_COLUMN, REPEAT_COLUMN]},
    ).tests.rename(columns=_WELCH)
    held = dict(list(measured.objects.groupby(CONDITION_COLUMN)))
    sides = [
        [held[c][row.feature].dropna().to_numpy(dtype=float) for c in (row.condition, control)]
        for row in table.itertuples()
    ]
    one, many = measured.words
    said = table["status"].str.replace("biological repeats", many, regex=False)
    said = said.str.replace("biological repeat", one, regex=False)
    return table.assign(d=[cohen_d(*side) for side in sides], status=said)


def compare_measurements(
    measured: Measurements, control: Any, *, random_state: int = 0
) -> MeasurementComparison:
    """Each condition against ``control``, feature by feature, by the test the declared design
    allows (see the module)."""
    _check_control(measured, control)
    seed, design = check_seed(random_state), measured.design
    discovery = None
    if design == INDEPENDENT:
        table = _independent_rows(measured, control)
    else:
        results = _compared_as_reported(measured, control, seed)
        discovery = results["discovery"]
        unpaired = design == UNPAIRED_DESIGN
        table = _unpaired_rows(results) if unpaired else _discovery_rows(results, design)
    table = _with_every_row(table, measured, control)
    replicate = measured.words[0] if design == INDEPENDENT else "repeat"
    # Text columns first: an empty one is read as numbers, which pandas 4 does not fill with text.
    table = table.astype({"test": object, "replicate": object})
    table = table.assign(
        test=table["test"].fillna(CELL_LEVEL_TEST if design is None else TESTS[design]),
        replicate=table["replicate"].fillna(NO_REPEAT if design is None else replicate),
        values=table["values"].map(VALUES),
    )
    return MeasurementComparison(table[TEST_COLUMNS], discovery)


def measurement_figures(
    measured: Measurements,
    *,
    control: Any = None,
    features: Sequence[str] | None = None,
    pairwise: bool = True,
    discovery: FeatureDiscovery | None = None,
    random_state: int = 0,
) -> dict[str, list[Figure]]:
    """Every row a point, the repeats side by side, the median and quartiles of each
    (``plots.plots_of_data``), one or more figures per feature. With ``pairwise``, the matrices
    of every pair of conditions under it (``plots_pairwise``), their table kept as the figure's
    ``pairwise``: with paired repeats the test on the repeat means, then the exploratory test on
    the rows. Give ``compare_measurements``' ``discovery`` (of the same ``measured``) to show its d
    and p for the pairs with the control: other shuffles give a slightly different p. An unpaired
    design has no matrix, since no repeat holds two conditions, nor have rows declared
    independent, whose legend says who declared it."""
    if discovery is not None and not isinstance(discovery, FeatureDiscovery):
        raise TypeError("discovery must be compare_measurements(...).discovery")
    chosen = list(column_names(features, "features") or measured.features)
    figures = plots_of_data(
        measured.objects,
        measured.fovs,
        features=chosen,
        control=None if control is None else {CONDITION_COLUMN: control},
        value_note=measured.value_note,
        random_state=random_state,
        **measured.common,
    )
    one, many = measured.words
    if measured.design == INDEPENDENT:
        for figure in (figure for parts in figures.values() for figure in parts):
            figure.caption += f"\n{DECLARED_INDEPENDENT.format(unit=one)}"
            set_legend(figure, [sentences(figure.caption)])
    if (
        not pairwise
        or measured.design in (UNPAIRED_DESIGN, INDEPENDENT)
        or CONDITION_COLUMN not in measured.fovs
    ):
        return figures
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
                scale=measured.scales.get(feature),
                reported=reported(discovery, feature, control),
                **measured.common,
            )
            table = paired_only(table, control, None)  # as under the report's figures
            figure.pairwise = table.assign(status=[plain(s, many) for s in table["status"]])
            across = measured.design == PAIRED
            wording = partial(plain, units=many)
            add_pairwise(figure, table, conditions, across=across, many=many, wording=wording)
    return figures


__all__ = [
    "DESIGNS",
    "TEST_COLUMNS",
    "MeasurementComparison",
    "Measurements",
    "compare_measurements",
    "measurement_figures",
    "measurement_tables",
    "normalize_measurements",
]
