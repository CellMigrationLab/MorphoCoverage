"""Each group of cells, its share per condition: a table, the report's test and a figure.

``population_shares`` finds the groups as “Are there distinct groups of cells?” of the report
does (``_populations``: on every observation pooled, on the declared features), counts them per
condition and biological repeat, and gives the report's enrichment tests unchanged
(``_population_tests``: each condition against its own control, on the log odds of its share in
each repeat, the paired t-test from 3 repeats, Benjamini-Hochberg within each sub-experiment).
The numbers are those of ``report`` on the same tables and ``Setup``. It takes tables without
fields of view too (``fovs=None``), as ``report`` does.

Like the groups, the comparison is exploratory: whether a group is a separate state is for you
to check on the images.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from .._acquisition import ACQUISITION, acquisition_identity
from .._figure_layout import set_legend
from .._frozen import owned
from .._palette import INK, MUTED, condition_palette, style_axes
from .._single_levels import single_levels
from .._style import span
from .._wording import count, listing, p_value
from ..metadata import CONDITION_COLUMN, REPEAT_COLUMN
from ..sampling_unit.contrast_repeats import MIN_REPEATS
from ..schema import observation_words, validate_input_tables
from ._feature_space import analysed_tables, attached
from ._pairing import paired_inputs
from ._populations import (
    PopulationsResult,
    labelled_populations,
    marked_observations,
    populations_in_report,
    populations_text,
    tested_populations,
)
from ._sampling_unit import with_sampling_unit
from ._shared import check_workflow_inputs
from .setup import Setup

SHARE_COLUMNS = ["group", CONDITION_COLUMN, REPEAT_COLUMN, "observations", "in_group", "share"]
PANELS = 3  # panels in a row
PANEL_INCHES = (3.6, 3.4)
# How far the points of one condition spread around its place, as a share of the space it has.
SPREAD = 0.24
LABELS_OWN = "its cells carry the declared label, whose share the report compares"


@owned("table", "tests", "settings")
@dataclass(frozen=True)
class PopulationShares:
    """``table``: per group, condition and biological repeat the observations assessed, those in
    the group and the share (``SHARE_COLUMNS``); ``tests``: the report's enrichment tests, one
    row per group and condition, empty when nothing is compared (``settings["not_tested"]`` says
    why); ``labels``: each observation's group, indexed like the table given; ``settings``."""

    table: pd.DataFrame
    tests: pd.DataFrame
    labels: pd.Series
    settings: dict[str, Any]

    @property
    def groups(self) -> list[str]:
        """The groups found, the largest first (the main population is not one)."""
        return list(self.settings["groups"])

    def summary(self) -> str:
        """What “Are there distinct groups of cells?” of the report says of these groups."""
        return self.settings["said"]

    def figure(self) -> Figure:
        """One panel per group: a point per biological repeat, the share of the condition's
        observations in the group, grey lines joining one repeat's conditions, a bar at the mean
        of the repeats. ``ValueError`` when no group was found."""
        if not self.groups:
            raise ValueError("no group was found, so there is no share to draw")
        groups = self.groups
        across = min(PANELS, len(groups))
        down = -(-len(groups) // across)
        width, height = PANEL_INCHES
        figure = Figure(figsize=(max(6.5, width * across), height * down))
        control = self.settings["control"]
        conditions = list(self.table[CONDITION_COLUMN].drop_duplicates())
        colours = condition_palette(conditions, control)
        for place, group in enumerate(groups, start=1):
            ax = figure.add_subplot(down, across, place)
            _draw(ax, self.table[self.table["group"] == group], conditions, colours)
            ax.set_title(group, fontsize=13, weight="bold", loc="left")
            unit = self.settings["words"][1]
            ax.set_ylabel(f"% of the {unit}" if (place - 1) % across == 0 else "")
        figure.tight_layout()
        figure.colours = colours
        set_legend(figure, [self._legend()])
        return figure

    def _legend(self) -> str:
        """The figure's legend: what is drawn, n, and the test with its adjusted p."""
        units = self.settings["words"][1]
        repeats = self.table[REPEAT_COLUMN].nunique()
        sizes = span(
            list(self.table.groupby([CONDITION_COLUMN, REPEAT_COLUMN])["observations"].max())
        )
        rules = [f"{g}: {rule}" for g, rule in self.settings["rules"].items() if rule]
        said = (
            f"Share of each condition's {units} in each group ({'; '.join(rules)}). "
            if rules
            else f"Share of each condition's {units} in each group. "
        )
        if repeats > 1:
            said += (
                f"Point: one biological repeat ({sizes} {units}); {self._line()}"
                "bar: the mean of the repeats. "
            )
        else:
            said += f"Point: all the {units} of the condition ({sizes}). "
        return said + self._tested()

    def _line(self) -> str:
        """The grey line in the legend's words, where one is drawn."""
        held = self.table.groupby(REPEAT_COLUMN)[CONDITION_COLUMN].nunique()
        return "grey line: the same repeat; " if held.gt(1).any() else ""

    def _tested(self) -> str:
        """The test in the legend's words, or why there is none."""
        tests = self.tests
        if why := self.settings["not_tested"]:
            return f"Not tested: {why}."
        run = tests[tests["p_paired"].notna()]
        if not len(run):
            return self._untested()
        ranked = run.sort_values("q_paired", kind="stable")
        rows = [f"{r.feature}, {r.condition} {p_value(r.q_paired)}" for r in ranked.itertuples()]
        within = " within each sub-experiment" if run["experiment"].nunique() > 1 else ""
        return (
            f"Adjusted p: {listing(rows, 8)} (exploratory: paired t-test on the log odds of the "
            f"share in each repeat, n = {span(list(run['repeats']))} biological repeats, "
            f"Benjamini-Hochberg over {count(len(run), 'test')}{within}). {self._untested()}"
        ).rstrip()

    def _untested(self) -> str:
        """What is drawn and not tested, each with its reason."""
        bare = self.tests[self.tests["p_paired"].isna()]
        few = bare["repeats"] < MIN_REPEATS
        reasons = [
            (self.settings["unpaired"], "no biological repeat holds it and its control"),
            (
                list(dict.fromkeys(bare.loc[few, "condition"])),
                f"fewer than {MIN_REPEATS} biological repeats hold it and its control",
            ),
            (
                [f"{r.feature}, {r.condition}" for r in bare[~few].itertuples()],
                "the change is the same in every repeat",
            ),
            (self.settings["labelled"], LABELS_OWN),
        ]
        said = [
            f"Not tested: {listing(map(str, names), 8)} ({why})." for names, why in reasons if names
        ]
        return " ".join(said)


def _draw(ax: Any, rows: pd.DataFrame, conditions: list[Any], colours: Mapping[Any, str]) -> None:
    """One group's panel."""
    repeats = list(rows[REPEAT_COLUMN].drop_duplicates())
    shifts = np.linspace(-SPREAD, SPREAD, len(repeats)) if len(repeats) > 1 else np.zeros(1)
    place = {c: i for i, c in enumerate(conditions)}
    for repeat, shift in zip(repeats, shifts, strict=True):
        one = rows[rows[REPEAT_COLUMN].eq(repeat)]
        one = one.sort_values(CONDITION_COLUMN, key=lambda c: c.map(place))
        x = one[CONDITION_COLUMN].map(place) + shift
        y = 100 * one["share"]
        ax.plot(x, y, color=MUTED, linewidth=0.8, alpha=0.5, zorder=1)
        ax.scatter(
            x,
            y,
            s=42,
            c=[colours[c] for c in one[CONDITION_COLUMN]],
            edgecolors="white",
            linewidths=0.8,
            zorder=3,
        )
    if len(repeats) > 1:
        for condition, shares in rows.groupby(CONDITION_COLUMN, sort=False)["share"]:
            middle = place[condition]
            mean = 100 * shares.mean()
            ax.plot([middle - 0.34, middle + 0.34], [mean, mean], color=INK, linewidth=2, zorder=2)
    names = [str(c) for c in conditions]
    slanted = len(names) > 4 or max(map(len, names)) > 9
    ax.set_xticks(
        range(len(names)),
        names,
        rotation=35 if slanted else 0,
        ha="right" if slanted else "center",
    )
    ax.set_xlim(-0.6, len(names) - 0.4)
    ax.set_ylim(0, max(1e-9, 100 * rows["share"].max()) * 1.12 or 1)
    style_axes(ax)


def _counted(marked: pd.DataFrame, groups: list[str], control: Any) -> pd.DataFrame:
    """The shares (``SHARE_COLUMNS``) of ``marked``, the control's rows first."""
    keys = [CONDITION_COLUMN, REPEAT_COLUMN]
    rows = []
    for group in groups:
        counts = marked.groupby(keys, sort=False, dropna=False)[group].agg(["count", "sum"])
        counts = counts[counts["count"] > 0]
        for (condition, repeat), n in counts.iterrows():
            inside = int(n["sum"])
            rows.append([group, condition, repeat, int(n["count"]), inside, inside / n["count"]])
    table = pd.DataFrame(rows, columns=SHARE_COLUMNS)
    other = ~table[CONDITION_COLUMN].map(lambda c: c == control).astype(bool)
    order = np.lexsort((other, table["group"].map({g: i for i, g in enumerate(groups)})))
    return table.iloc[order].reset_index(drop=True)


def _why_not(
    result: PopulationsResult, setup: Setup, refused: Any, groups: list[str], conditions: int
) -> str | None:
    """Why no condition was compared, or ``None`` when some were."""
    if not groups:
        return "no group was found"
    if refused is not None:
        return f"the biological repeats could not be paired with the control ({refused.code})"
    if setup.reference_control is None:
        return "no control is declared"
    if conditions < 2:
        return "the table holds one condition only"
    if result.enrichment is None:
        if setup.comparisons is None and CONDITION_COLUMN not in (setup.single_control or {}):
            return "the declared control does not compare single conditions"
        return "conditions or biological repeats are pooled (group_cols)"
    if len(result.enrichment):
        return None
    if set(groups) <= set(labelled_populations(result.label)):
        return LABELS_OWN
    return "no biological repeat holds a condition and its control"


def population_shares(
    objects: pd.DataFrame,
    fovs: pd.DataFrame | None,
    setup: Setup,
    *,
    feature_tables: Mapping[str, Any] | None = None,
    folder: str | Path | None = None,
) -> PopulationShares:
    """The groups of ``setup``'s features and each one's share per condition (see the module).

    ``fovs=None`` reads a table without a list of fields as ``report`` does. With ``folder``, the
    figure (``population_shares.png``), the shares and the tests (``population_shares.csv``,
    ``population_tests.csv``) are saved there. Needs 2 features (``ValueError``)."""
    objects, fovs, *_ = with_sampling_unit(objects, fovs, setup)
    objects, fovs, given, setup, _, refused, *_ = paired_inputs(
        objects, fovs, setup, feature_tables
    )
    check_workflow_inputs(objects, fovs, setup, tables_given=feature_tables, check=False)
    objects, setup, _ = attached(objects, fovs, setup, given)
    objects, fovs, _ = single_levels(objects, fovs, setup)
    analysed = analysed_tables(setup.prepared(objects, fovs), fovs, setup)
    result = populations_in_report(analysed, fovs, setup, objects)
    if result is None:
        raise ValueError("finding groups needs at least 2 declared features")
    populations = result.populations
    groups = tested_populations(populations)
    control = (setup.figure_control or {}).get(CONDITION_COLUMN)
    data = validate_input_tables(
        objects, fovs=fovs, feature_cols=list(setup.columns), **setup.common
    )
    if groups:
        marked = marked_observations(populations, analysed, fovs, setup)
        table = _counted(marked, groups, control)
    else:
        table = pd.DataFrame(columns=SHARE_COLUMNS)
    rules = populations.table.set_index("population")["rule"]
    settings = {
        ACQUISITION: acquisition_identity(data),
        "groups": groups,
        "rules": {g: rules[g] or "" for g in groups},
        "control": control,
        "words": observation_words(populations.settings),
        "not_tested": _why_not(
            result, setup, refused, groups, table[CONDITION_COLUMN].nunique(dropna=False)
        ),
        # Drawn and not compared: the conditions without their control in any repeat, and the
        # groups of the declared label.
        "unpaired": [] if result.enrichment is None else result.enrichment.attrs["unpaired"],
        "labelled": [g for g in groups if g in labelled_populations(result.label)],
        "said": populations_text(result, setup)[2],
    }
    tests = pd.DataFrame() if result.enrichment is None else result.enrichment
    found = PopulationShares(table, tests, populations.labels, settings)
    if folder is not None:
        _save(found, Path(folder))
    return found


def _save(found: PopulationShares, folder: Path) -> None:
    """The figure and both tables in ``folder``."""
    folder.mkdir(parents=True, exist_ok=True)
    found.table.to_csv(folder / "population_shares.csv", index=False, lineterminator="\n")
    found.tests.to_csv(folder / "population_tests.csv", index=False, lineterminator="\n")
    if found.groups:
        found.figure().savefig(folder / "population_shares.png", dpi=150)


__all__ = ["PopulationShares", "population_shares"]
