"""The plots workflow: PlotsOfData-style figures of the declared features, from a ``Setup``."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import pandas as pd
from matplotlib.figure import Figure

from .._palette import COLOURS, GREY
from .._plain_words import held
from .._repeat_groups import pairs_nothing_declared
from .._single_values import rows_are_units
from .._unpaired_declared import UNPAIRED_DESIGN
from .._wording import change
from ..embedding import MIN_FEATURES, embed
from ..metadata import CONDITION_COLUMN
from ..plots import plots_of_data
from ..plots_embedding import embedding_figures
from ..plots_pairwise import DIFFERENT_REPEATS, add_pairwise, pairwise_contrasts
from ..sampling_unit import FeatureDiscovery, FeatureRanking
from ..sampling_unit._text_bank import section
from ..sampling_unit.ranking import TOP_FEATURES
from ._families import reported
from ._file_names import unique_name
from ._missing_features import read_together, with_left_out
from ._pairing import figure_inputs
from ._rare_share import compared_columns, plotted_values, share_column, with_share
from ._report_beside import panel_words, report_result
from ._shared import check_workflow_inputs
from .answers.conditions import largest_first
from .setup import Setup

# What a path separates, or Windows refuses in a file name.
_NOT_IN_A_FILE_NAME = '/\\:*?"<>|'
_COLOURED = section("overall").coloured


def plots(
    objects: pd.DataFrame,
    fovs: pd.DataFrame,
    setup: Setup,
    *,
    features: Sequence[str] | None = None,
    folder: str | Path | None = None,
    ranking: FeatureDiscovery | FeatureRanking | None = None,
    top: int = TOP_FEATURES,
    pairwise: bool | Mapping[str, list[Figure]] = True,
    **settings: Any,
) -> dict[str, list[Figure]]:
    """PlotsOfData-style figures of the readout (or ``features``), on the prepared table.

    Without ``features``, the readout is plotted or, given a ranking from the report
    (``Report.discovery``, the cell-level gate, or ``Report.ranking``, the test over whole
    technical repeats), the ``top`` best-ranked features, those reproducible across
    repeats first, then the other candidates, by |d|; the readout among them only when it
    ranks (and alone when none does).

    Within each condition the biological repeats sit side by side; every
    object is a point in its condition's colour, shaped by technical repeat (a
    well), with each biological repeat's median and quartiles (``plots.plots_of_data``, which
    also takes ``settings`` such as ``max_conditions``). Normalised values
    (``Setup.normalize``) say so on the value axis. With ``pairwise`` (the default) and two or
    more conditions, every pair of the figure's conditions is drawn under it, as Plot&Stats
    does (``plots_pairwise``): Cohen's d, its randomization test and the paired test on the repeat
    means, whatever values are drawn; against the control, d and p are the report's
    (``_families.reported``).
    ``figure.pairwise`` holds the table; figures already drawn of other values, given as
    ``pairwise``, lend theirs. With the report's discovery, its result for the feature is written
    beside them (``figure.report_result``).
    With ``folder`` each figure is also saved there as
    ``<feature>[_<part>].png``, a path separator in the name written ``_`` and a name
    taken twice given a counter (``_file_name``). Returns the figures by feature.
    """
    # Paired by repeat group; without, drawn on the raw values, as the report says (#617).
    objects, fovs, _, setup = figure_inputs(objects, fovs, setup)[:4]
    objects, fovs, _ = check_workflow_inputs(objects, fovs, setup)
    if features is None:
        chosen = [setup.readout]
        if ranking is not None:
            if not isinstance(ranking, (FeatureDiscovery, FeatureRanking)):
                raise TypeError("ranking must be the report's discovery or ranking")
            # The report is neutral (owner, 2026-10-02): the readout is plotted only when it
            # ranks, or when no feature does.
            chosen = list(ranking.top(len(ranking.ranking)))[:top] or chosen
    else:
        chosen = list(features)
    undeclared = sorted(set(chosen) - set(compared_columns(setup)))
    if undeclared:
        raise ValueError(f"features to plot must be declared in the setup: {undeclared}")
    prepared = with_share(with_left_out(objects, setup).prepared(objects, fovs), setup)
    options = {
        "random_state": setup.random_state,
        "value_note": None if setup.normalize is None else "relative to control",
        "units": setup.units,
        "control": setup.figure_control,
        **settings,
    }
    share = share_column(setup)
    # Past 12 conditions in one figure, the hits keep a colour (owner, 2026-10-05).
    options.setdefault("highlight", highlighted(ranking)[0])
    figures = (
        plots_of_data(
            prepared,
            fovs,
            features=[f for f in chosen if f != share],
            **options,
            **setup.common,
        )
        if any(f != share for f in chosen)
        else {}
    )
    if share in chosen:
        # The labelled share, one point per field: the field's share of its cells.
        fields = setup.unit_words != "images"
        figures[share] = plots_of_data(
            plotted_values(prepared, fovs, setup, share),
            fovs,
            features=[share],
            **options,
            **{**setup.common, "observation_unit": "field" if fields else "image"},
        )[share]
        figures = {f: figures[f] for f in chosen}
    if pairwise is not False:
        raw = prepared
        if setup.normalize is not None:
            plain = replace(setup, normalize=None)
            raw = with_share(with_left_out(objects, plain).prepared(objects, fovs), plain)
        known = pairwise if isinstance(pairwise, Mapping) else {}
        _add_pairwise(figures, (raw, fovs), setup, ranking, known)
    if folder is not None:
        _save(figures, Path(folder))
    return figures


def _save(figures: Mapping[str, list[Figure]], target: Path) -> None:
    """Each figure as a PNG file in ``target``, named by ``_file_name``."""
    target.mkdir(parents=True, exist_ok=True)
    taken: set[str] = set()
    for feature, parts in figures.items():
        for index, figure in enumerate(parts, start=1):
            suffix = f"_{index}" if len(parts) > 1 else ""
            name = _file_name(f"{feature}{suffix}", taken)
            figure.savefig(target / f"{name}.png", dpi=150)


def _file_name(name: str, taken: set[str]) -> str:
    """``name`` without the characters a path or Windows refuses in a file name, so the figure
    stays in the folder, made unique among ``taken`` (``_file_names.unique_name``: ``x`` in two
    parts and a feature ``x_1`` are three files)."""
    stem = "".join("_" if c in _NOT_IN_A_FILE_NAME or c < " " else c for c in name) or "feature"
    return unique_name(stem, taken)


def _add_pairwise(
    figures: dict[str, list[Figure]],
    tables: tuple[pd.DataFrame, pd.DataFrame],
    setup: Setup,
    ranking: Any,
    known: Mapping[str, list[Figure]],
) -> None:
    """Every pair of each figure's conditions under it (see ``plots``), tested on that
    figure's conditions alone, so a split figure costs its own pairs only; ``tables``: the raw
    observations and the fields; ``known``: figures that hold the pairs already. Each panel says
    what it uses, and the report's own result is beside them (``_report_beside``)."""
    prepared, fovs = tables
    control = (setup.figure_control or {}).get(CONDITION_COLUMN)
    own = setup.own_references
    # Whether the declared design pairs nothing, read once from every condition: a part of
    # a split figure may show no condition beside its own control (dp B1).
    unpaired = pairs_nothing_declared(fovs, control, own)
    for feature, parts in figures.items():
        for index, figure in enumerate(parts):
            summaries = getattr(figure, "cluster_summaries", None)
            if summaries is None or summaries.empty:
                continue
            conditions = list(dict.fromkeys(summaries["condition"]))
            if feature in known:
                figure.pairwise = known[feature][index].pairwise
            else:
                table = pairwise_contrasts(
                    prepared,
                    fovs,
                    feature=feature,
                    conditions=conditions,
                    control=control,
                    random_state=setup.random_state,
                    scale=setup.scale_of(feature),
                    reported=reported(ranking, feature, control),
                    **setup.common,
                )
                table = paired_only(table, control, own, unpaired)
                if setup.design == UNPAIRED_DESIGN:
                    table = table.iloc[:0]  # no pair of conditions is compared within a repeat
                figure.pairwise = table.reset_index(drop=True)
            add_pairwise(
                figure,
                figure.pairwise,
                conditions,
                several=own is not None,
                many=setup.unit_words,
                uses=panel_words(setup, feature, figure.pairwise),
                wording=held if rows_are_units(prepared) else str,
            )
            figure.report_result = report_result(
                ranking, feature, conditions, tables, setup, len(figure.axes) > 1
            )


def paired_only(
    table: pd.DataFrame, control: Any, own: dict[Any, Any] | None, unpaired: bool = False
) -> pd.DataFrame:
    """The pairs ``table`` without its pairs imaged in different repeats when nothing is
    paired: no condition shares a biological repeat with its control (``own``: each
    condition's own control, else ``control``), the design “Do the features differ between
    conditions?” reads "nothing compared". A d between conditions of different repeats holds the
    difference between the repeats, so it is no comparison and is not shown (owner, 2026-12-12); the
    figure then has no panels under it, and no pairs CSV is written, when no pair is left.
    ``unpaired``: the whole declared design pairs nothing (``pairs_nothing_declared``), so a part of
    a split figure that shows no condition beside its own control drops them too. Unchanged when
    some condition shares a repeat with its control: there such a pair keeps its d, marked †."""
    if unpaired:
        return table[table["status"] != DIFFERENT_REPEATS]
    own = own or {}
    shared = [
        int(pair.shared_repeats)
        for pair in table.itertuples()
        if own.get(pair.first, control) == pair.second
        or own.get(pair.second, control) == pair.first
    ]
    if not shared or any(shared):
        return table
    return table[table["status"] != DIFFERENT_REPEATS]


def highlighted(ranking: Any, most: int = len(COLOURS) - 1) -> tuple[list[Any], str]:
    """The conditions a figure of more than 12 keeps in colour beside the control (owner,
    2026-10-05), at most ``most``, and the words that say which (for ``colour_note``): those
    reproducible across repeats on any feature, else the cell-level screen's candidates, else those
    with the largest effects, in the order of the results (``largest_first``). None without a
    discovery."""
    tests = getattr(ranking, "tests", None)
    if not isinstance(ranking, FeatureDiscovery) or tests is None or not len(tests):
        return [], ""
    sized = tests["d"].notna()
    moved = [change(c, v) for c, v in zip(tests["change"], tests["paired_values"], strict=True)]
    order = largest_first(tests.assign(change=moved, sized=sized | tests["change"].notna()))
    size = _COLOURED["d" if sized.any() else "fold"]
    for column in ("confirmed", "passes", "sized"):
        mask = order[column].fillna(False).astype(bool)
        names = list(dict.fromkeys(order.loc[mask, "condition"]))
        if names:
            kind = "some" if len(names) > most and column != "sized" else "all"
            said = {"which": _COLOURED[column], "of": f"{len(names)}", "size": size}
            return names[:most], _COLOURED[kind].format(shown="{shown}", **said)
    return [], ""


def colour_note(colours: dict[Any, str], words: str) -> str:
    """What a figure past 12 conditions colours, in a sentence; empty when every condition
    has its own colour. ``words``: those of ``highlighted``."""
    greyed = sum(colour == GREY for colour in colours.values())
    if not greyed:
        return ""
    shown = len(colours) - greyed - 1
    which = words.format(shown=shown) if shown else _COLOURED["none"]
    return _COLOURED["note"].format(conditions=len(colours), which=which, grey=greyed)


def embedding_plots(
    objects: pd.DataFrame,
    fovs: pd.DataFrame,
    setup: Setup,
    *,
    discovery: FeatureDiscovery | None = None,
    folder: str | Path | None = None,
    **settings: Any,
) -> dict[str, Figure]:
    """The PCA biplot and the UMAP of the declared features (``embedding.embed``), coloured
    by condition, on the values the plots read (normalised with ``Setup.normalize``).

    The discovery's best-ranked features (``Report.discovery``) are the PCA's arrows.
    ``settings`` go to ``embed`` (``umap=False``, ``max_points``, ``n_neighbors``,
    ``min_dist``). Needs ``embedding.MIN_FEATURES`` features that vary (else
    ``ValueError``). With ``folder``, saved as ``pca.png`` and ``umap.png``
    (``pca_embedding.png`` beside a feature named ``pca``, whose figure ``plots`` saves as
    ``pca.png``). Returns the figures by name.
    """
    # Paired by repeat group; without, drawn on the raw values, as the report says (#617).
    objects, fovs, _, setup = figure_inputs(objects, fovs, setup)[:4]
    objects, fovs, _ = check_workflow_inputs(objects, fovs, setup)
    setup = with_left_out(objects, setup)
    columns = read_together(setup).columns
    if len(columns) < MIN_FEATURES:
        left = len(setup.columns) - len(columns)
        raise ValueError(
            f"an embedding needs at least {MIN_FEATURES} declared features; the setup has "
            f"{len(columns)}" + (f", {left} others being missing too often" if left else "")
        )
    if discovery is not None and not isinstance(discovery, FeatureDiscovery):
        raise TypeError("discovery must be the report's FeatureDiscovery")
    embedding = embed(
        setup.prepared(objects, fovs),
        fovs,
        features=columns,
        top=discovery.top() if discovery is not None else (),
        random_state=settings.pop("random_state", setup.random_state),
        **settings,
        **setup.common,
    )
    figures = embedding_figures(
        embedding, control=setup.figure_control, highlight=highlighted(discovery)[0]
    )
    if folder is not None:
        target = Path(folder)
        target.mkdir(parents=True, exist_ok=True)
        features: set[str] = set()  # the names plots gives the features' figures here
        for feature in compared_columns(setup):
            _file_name(feature, features)
        for name, figure in figures.items():
            # Never a counter: a feature split into several figures has numbered names.
            while unique_name(name, set(features)) != name:
                name = f"{name}_embedding"
            figure.savefig(target / f"{name}.png", dpi=150)
    return figures


__all__ = ["colour_note", "embedding_plots", "highlighted", "plots"]
