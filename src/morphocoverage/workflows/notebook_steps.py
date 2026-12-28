"""The example notebook's steps that are not one workflow call (ADR 0014 S5: thin notebooks).

``notebooks/MorphoCoverage_Workflows_Example`` reads its settings from widgets and calls these,
so each of its cells sets parameters, calls the package or shows a result. Nothing here makes a
scientific choice: the declaration stays the notebook's ``Setup``, and these only read the text
of its boxes (``comma_separated``, ``whole_numbers``, ``features_by_prefix``), find the columns
the tables record (``recorded_order``, ``recorded_stage``), read the user's CSV files by the
one reader of every entry route (``read_csv_tables``), build the positive control the boxes
ask for (``positive_control``), count the fields as the analyses see them
(``acquisition_overview``), save the results as CSV (``save_results``) and replay one analysis
group as a microscope would (``Replay``, ``first_group``, ``play_into_folder``,
``feed_tables``) for the LIVE step. ``tests/test_notebook_route.py`` runs the notebook and the
same calls from Python and compares their files.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .._acquisition_scope import refuse_result_names, with_scope
from ..retrospective._overview_counts import field_counts
from ..schema import ValidatedInput
from ._guided_tables import TEXT_IDENTITY, read_table
from ._missing_features import TakenByPrefix
from .live import LiveTables, LiveUpdate, write_fov
from .retrospective import Benchmark, Plan, Report
from .setup import PositiveControl, Setup

POSITIVE_FIELDS_SEEN = 10
"""The notebook's positive control: fields seen per repeat (``PositiveControl.fovs_seen``)."""
POSITIVE_PLANTED_OBJECTS = 5
"""The notebook's positive control: objects planted per field (``planted_objects``)."""
PAIR_COLUMN = "repeat_group"
"""Positive and reference fields are paired within a biological repeat by its canonical
``repeat_group``, never by the folder label, which two conditions may share."""


NOTEBOOK_IDENTITY = (*TEXT_IDENTITY, "repeat")
"""The columns the notebook reads as text: every route's identity columns and the former name
of the biological repeat (``repeat``)."""


def read_csv_tables(
    objects_path: str | Path, fovs_path: str | Path, setup: Setup | None = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The object and FOV tables of the user's CSV files (a ``.csv.gz`` too), read by the one
    reader of every entry route (``_guided_tables.read_table``, decision 33): the identity
    columns (``NOTEBOOK_IDENTITY``, and the ``setup``'s declared ``fov_col`` and
    ``group_cols`` once there is one) as text, where only an empty cell is missing, so an
    R-written ``NA`` is a group named "NA" and a ``position_id`` of ``001`` stays ``001``
    (#659); a malformed table is refused (``ValueError``) naming it."""
    declared = () if setup is None else (setup.fov_col, *(setup.group_cols or ()))
    text = tuple(dict.fromkeys([*NOTEBOOK_IDENTITY, *(c for c in declared if c)]))
    objects = read_table(Path(objects_path), "feature table", text)[0]
    fovs = read_table(Path(fovs_path), "FOV table", text)[0]
    return objects, fovs


def comma_separated(text: str) -> tuple[str, ...]:
    """Return the non-empty, stripped items of a comma-separated text, in order."""
    return tuple(item.strip() for item in text.split(",") if item.strip())


def whole_numbers(text: str) -> list[int]:
    """Return the whole numbers of a comma-separated text (``"2, 4, 8"``), in order."""
    return [int(item) for item in text.split(",")]


def features_by_prefix(objects: pd.DataFrame, prefixes: str) -> tuple[str, ...]:
    """Return the columns of ``objects`` that start with one of the comma-separated
    ``prefixes``, in table order: the features are chosen explicitly, never "all numeric
    columns". Only a column typed in full is named: ``Setup`` reads from the result which are
    not, and one of these missing too often is left out of what reads every feature at once
    (``Setup.unnamed_features``)."""
    starts = comma_separated(prefixes)
    columns = [column for column in objects.columns if column.startswith(starts)]
    return TakenByPrefix(columns, unnamed=[c for c in columns if c not in starts])


def recorded_order(fovs: pd.DataFrame) -> str | None:
    """Return ``"acquisition_order"`` when the FOV table records it, else None."""
    return "acquisition_order" if "acquisition_order" in fovs.columns else None


def recorded_stage(fovs: pd.DataFrame) -> tuple[str, str] | None:
    """Return the stage columns ``("stage_x_um", "stage_y_um")`` when the FOV table records
    both, else None."""
    stage = ("stage_x_um", "stage_y_um")
    return stage if set(stage) <= set(fovs.columns) else None


def positive_control(
    fovs: pd.DataFrame, condition: str, *, negative: str, novelty: object
) -> PositiveControl | None:
    """Return the notebook's positive control for ``condition``, or None when it is not given.

    A positive control is judged with the definition of new against the negative control, so
    without either it is left out (printed, and “Did I image enough?” is then "Not assessed").
    Its fields are paired by ``repeat_group``: a FOV table without that column is refused
    (``ValueError``)."""
    use = bool(condition and negative and novelty is not None)
    if condition and not use:
        print(
            "⚠️  The positive control needs a negative control and 'Assess novelty': "
            "it is left out, and “Would I see a known effect?” will be 'Not assessed'."
        )
    if not use:
        return None
    if PAIR_COLUMN not in fovs.columns:
        raise ValueError(
            "The positive control is paired by repeat_group, which the FOV table "
            "lacks: add it (one value per biological repeat), or leave the positive "
            "control box empty."
        )
    return PositiveControl(
        {"condition": condition},
        fovs_seen=POSITIVE_FIELDS_SEEN,
        pair_cols=(PAIR_COLUMN,),
        planted_objects=POSITIVE_PLANTED_OBJECTS,
    )


OVERVIEW_COLUMNS = ("fields", "empty_fields", "objects", "objects_per_field")


def acquisition_overview(validated: ValidatedInput) -> pd.DataFrame:
    """Return the fields, empty fields, objects and objects per field of each analysis group
    (one row ``"all fields"`` without groups), fields without objects counted; on a FOV table
    rebuilt from the observations the empty fields are unknown, ``<NA>``, never 0. The last
    columns, ``fovs_from_observations`` and ``acquisition_scope``, say which FOV table it is.

    Each field's objects are counted once, as the report's overview counts them
    (``retrospective._overview_counts.field_counts``), so ``objects`` is a whole number. A
    missing group label would be listed as its own row, never dropped (``dropna=False``), but cannot reach
    here: a ``ValidatedInput`` refuses missing key values when it is built. A group column
    named as one of the table's columns is refused, never overwritten
    (``refuse_result_names``)."""
    refuse_result_names(validated.group_cols, OVERVIEW_COLUMNS, "acquisition overview")
    acquisition = field_counts(validated)
    by = list(validated.group_cols) or (lambda frame: "all fields")
    table = acquisition.groupby(by, dropna=False, observed=True).agg(  # acquired groups only
        fields=("objects", "size"),
        empty_fields=("empty_fields", "sum"),
        objects=("objects", "sum"),
        objects_per_field=("objects", "mean"),
    )
    table["empty_fields"] = table["empty_fields"].astype(int)
    # review bq B2: unknown, not none; the provenance beside it, as the report's tables say it
    return with_scope(table, validated.fovs_from_observations, "empty_fields")


def save_results(folder: Path, report: Report, plan: Plan, bench: Benchmark) -> list[Path]:
    """Save the notebook's result tables in ``folder`` as CSV; return their paths.

    The design effect per group, the stopping rules' stops, the reliability curve, the
    calibration of the rules, and one table of benchmark scores per criterion
    (``benchmark_<criterion>.csv``, its characters other than letters and digits as ``_``, at
    most 60).
    """
    fields = "variability" in report.results  # none measured when no field was recorded
    tables = {
        **({"fov_variability.csv": report.results["variability"].groups} if fields else {}),
        **({"stopping_rules_stops.csv": report.results["sufficiency"].stops} if fields else {}),
        "sampling_reliability.csv": plan.results["reliability"].curve,
        "stopping_calibration.csv": plan.results["calibration"].table,
    }
    for criterion, frontier in bench.frontiers.items():
        safe = "".join(ch if ch.isalnum() else "_" for ch in criterion)[:60]
        tables[f"benchmark_{safe}.csv"] = frontier.scores
    paths = []
    for name, table in tables.items():
        table.to_csv(Path(folder) / name, index=False, lineterminator="\n")
        paths.append(Path(folder) / name)
    return paths


@dataclass(frozen=True)
class Replay:
    """One analysis group's fields in acquisition order, to feed a live session field by field.

    ``fields`` are its FOV rows, ``observations`` the validated objects (group columns
    attached), ``fov_key`` names a field and ``metadata_cols`` are what a field's manifest line
    carries (the key, and the acquisition order when recorded).
    """

    fields: pd.DataFrame
    observations: pd.DataFrame
    fov_key: tuple[str, ...]
    metadata_cols: tuple[str, ...]
    label: Mapping[str, object] | str

    def objects_of(self, field: pd.Series) -> pd.DataFrame:
        """Return the observations of one field (matched on every column of the FOV key)."""
        mask = np.logical_and.reduce([self.observations[c].eq(field[c]) for c in self.fov_key])
        return self.observations.loc[mask]


def first_group(validated: ValidatedInput, order_col: str | None) -> Replay:
    """Return the first analysis group of the validated tables (every field without groups),
    its fields in ``order_col`` order when recorded."""
    group_cols = list(validated.group_cols)
    fov_key = list(validated.fov_key)
    first = validated.fovs[group_cols].drop_duplicates().iloc[0] if group_cols else None
    fields = (
        validated.fovs.loc[(validated.fovs[group_cols] == first).all(axis=1)]
        if group_cols
        else validated.fovs
    )
    fields = fields.sort_values(order_col) if order_col else fields
    return Replay(
        fields=fields,
        observations=validated.observations,
        fov_key=tuple(fov_key),
        metadata_cols=tuple(fov_key + ([order_col] if order_col else [])),
        label=first.to_dict() if group_cols else "all fields",
    )


def play_into_folder(
    replay: Replay, folder: Path, columns: Sequence[str], delay_s: float
) -> threading.Thread:
    """Start a background thread that writes the replay's fields into ``folder`` with
    ``write_fov`` (their ``columns``), one every ``delay_s`` seconds; return the thread."""

    def microscope() -> None:
        for _, field in replay.fields.iterrows():
            metadata = field[list(replay.metadata_cols)].to_dict()
            write_fov(folder, replay.objects_of(field)[list(columns)], metadata)
            time.sleep(delay_s)

    writer = threading.Thread(target=microscope, daemon=True)
    writer.start()
    return writer


def feed_tables(replay: Replay, tables: LiveTables) -> list[LiveUpdate]:
    """Append the replay's fields to two growing tables, a field's objects with its FOV row,
    and pass each to ``tables.update``; return every update."""
    metadata = list(replay.metadata_cols)
    growing_objects = replay.observations.iloc[:0]
    growing_fovs = replay.fields.iloc[:0][metadata]
    updates: list[LiveUpdate] = []
    for _, field in replay.fields.iterrows():
        growing_objects = pd.concat([growing_objects, replay.objects_of(field)])
        growing_fovs = pd.concat([growing_fovs, field[metadata].to_frame().T])
        updates += tables.update(growing_objects, growing_fovs)
    return updates


def mean_decision_ms(updates: list[LiveUpdate]) -> float:
    """Return the mean time a rule took to decide on one field, in milliseconds."""
    return float(np.mean([r.compute_seconds for u in updates for r in u.results]) * 1000)
