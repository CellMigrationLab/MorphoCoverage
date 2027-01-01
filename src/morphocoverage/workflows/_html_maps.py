"""The report page's maps (private; html_report): the interactive PCA and UMAP of every
feature space, as data for the page's script, with the static figures beside.

- embeddings: the PCA and UMAP of every feature, raw and normalised to the control, every
  condition, the control included, in a colour of COLOURS; past 12 conditions the control
  and the hits in colour, the others grey (``figures.highlighted``), with a search to find
  one. With other feature tables (owner, 2026-10-05), one map per table and the weighted
  combined map first (``_feature_space.space_names``), a selector between them; an other
  table is never divided by a control, so its map is the same in both values. Under each
  map, how far the conditions separate in it (``separation``), and a comparison of the
  tables under the maps. The UMAPs, the long step, run beside each other when the report has
  worker processes (``_html_map_spaces``).
"""

from __future__ import annotations

import html
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, NamedTuple

import pandas as pd

from .._palette import GREY, condition_palette
from .._parallel import at_once
from .._style import condition_name
from .._wording import unpaired_code
from ..embedding import Embedding, UmapPoints
from ..metadata import CONDITION_COLUMN, sorted_labels
from ..normalize import control_mean_problem, normalize_to_control
from ..plots_embedding import embedding_figures
from ._acquisition_gap import gap_maps_line
from ._contrasts import normalisation_problem
from ._feature_space import (
    analysed_tables,
    centred_tables,
    centring_line,
    explainable_blocks,
    features_words,
    separation_in_report,
    space_names,
    weight_words,
)
from ._file_names import unique_name
from ._html_data import data_buttons, embedding_data, json_island, write_csv
from ._html_figures import file_stem
from ._html_map_controls import colour_menu, find_box, values_controls
from ._html_map_highlight import HIGHLIGHT_CONTROL, highlight_columns
from ._html_map_pack import merging, packed
from ._html_map_sets import (
    GROUPS_BESIDE,
    GROUPS_FOUND,
    Extras,
    _held,
    _set,
    drawn_loadings,
    named_lines,
    only_features,
    space_words,
)
from ._html_map_spaces import Placed, _maps, _with_umaps, searched_on, started_umaps
from ._html_map_text import (
    METHOD_NAMES,
    METHOD_WORDS,
    NO_NEIGHBOURS,
    VALUE_HELP,
    VIEW_ORDER,
    VIEW_WORDS,
    Neighbours,
    batch_words,
    comparison_table,
    neighbours_part,
    separation_table,
    unmapped_note,
)
from ._html_methods import with_ranking
from ._html_render import legend_box
from ._html_static import legend_text, map_text, printed
from ._method_scores import method_scores
from ._missing_features import constant_features, left_out_line, read_together
from ._pairing import paired_inputs
from ._population_spaces import found_words
from ._populations import population_of
from .answers import overall
from .answers.words import Words
from .figures import colour_note, highlighted
from .retrospective import Report

# The most features a map can be coloured by and a selection described with.
MAP_FEATURES = 60


def _tables(
    setup: Any, objects: pd.DataFrame, fovs: pd.DataFrame
) -> tuple[dict[str, pd.DataFrame], str | None]:
    """The values the maps show (raw, normalised to the control when they can be, with
    ``normalize`` the other tables centred there as the populations read them, audit 8, and
    the tables centred), and why the normalised ones cannot, or ``None``; any other error
    raises."""
    tables = {"raw": objects}
    control = setup.figure_control
    unnormalisable = None
    # The named features only are divided by a control: none in an embedding-only report.
    if control is not None and CONDITION_COLUMN in control and setup.columns:
        if setup.own_references is None:
            aside = constant_features(objects, setup)  # no map reads them
            columns = [c for c in setup.columns if c not in aside]
            arguments = {"feature_cols": columns, "control": control, **setup.common}
            unnormalisable = control_mean_problem(objects, fovs, **arguments)
            if unnormalisable is None:
                tables["normalised"] = normalize_to_control(objects, fovs, **arguments)
        else:  # several controls: each condition to its own
            unnormalisable = normalisation_problem(setup, objects, fovs)
            if unnormalisable is None:
                normalised = replace(setup, normalize="control_mean")
                tables["normalised"] = normalised.prepared(objects, fovs)
    centred = centred_tables(objects, fovs, setup)  # the other tables only (owner, 2026-10-06)
    if centred is not None:
        tables["centred"] = centred
    if "normalised" in tables:  # with normalize, the tables centred, as the populations read
        tables["normalised"] = analysed_tables(tables["normalised"], fovs, setup)
    return tables, unnormalisable


class _Legend(NamedTuple):
    """The conditions of the maps as the page draws them: their names (the control first),
    their order, the hits kept in colour past 12, the colours, the colour note and how many
    points each has."""

    names: list[Any]
    order: dict[Any, int]
    hits: list[Any]
    colours: list[str]
    note: str
    counts: list[int]


@dataclass(frozen=True)
class _Sets:
    """What every map's data shares: the separations by values, the values whose PCs the
    populations counted (``declared``), the first space, the held clause, the extras riding
    on the points, the conditions' order, and the names of the explainable tables, the
    named features that stand beside the axes of each other table (``along``)."""

    separations: dict[str, Any]
    declared: str
    first_space: str
    held: str
    extras: Extras
    order: dict[Any, int]
    explainable: tuple[str, ...]
    along: dict[str, list[str]]


def _with_groups(
    result: Report, objects: pd.DataFrame, fovs: pd.DataFrame
) -> tuple[pd.DataFrame, pd.Series | None, str]:
    """``objects`` with each observation's group of “Are there distinct groups of cells?”
    (``None`` without any), and the
    column that holds it: never one the tables have (a feature named ``population``)."""
    found = population_of(result.results.get("populations"), objects)
    held = {str(c).casefold() for c in (*objects, *fovs)}
    column = unique_name(GROUPS_BESIDE, held) if GROUPS_FOUND in held else GROUPS_FOUND
    return objects if found is None else objects.assign(**{column: found}), found, column


class _Ready(NamedTuple):
    """The maps before their UMAPs, and what the page's section is made from."""

    paired: Any
    found: pd.Series | None
    column: str
    label: str | None
    top: Any
    tables: dict[str, pd.DataFrame]
    unnormalisable: str | None
    maps: dict[str, dict[str, Embedding]]
    placed: dict[tuple[str, str], UmapPoints]


class Maps(NamedTuple):
    """The overall view of the data: the interactive maps with what is under them (empty without
    any), what they leave out, what goes in their Details, and the closest neighbours of each
    condition (``neighbours_part``), and the views the groups were ``searched_on``."""

    markup: str = ""
    left: str = ""
    details: str = ""
    alike: Neighbours = NO_NEIGHBOURS
    searched: dict[str, str] | None = None


NO_MAPS = Maps()


def embeddings(
    result: Report,
    objects: pd.DataFrame,
    fovs: pd.DataFrame,
    folder: Path,
    start: Callable[..., Any] = at_once,
    workers: int = 1,
) -> Callable[[], Maps]:
    """The interactive PCA and UMAP (its data and its markup), and the static figures; none
    (``NO_MAPS``) when no feature space has ``MIN_FEATURES`` features that vary. ``start``
    (``_parallel.work_beside``) runs each step, the UMAPs beside each other in its ``workers``
    (``started_umaps``); they are under way when this returns, and calling what it returns waits for
    them and draws the section."""
    ready = start(_ready, result, objects, fovs)()
    umaps = started_umaps(ready.placed, start, workers)
    searched = searched_on(result.results.get("populations"), ready.placed)
    ready = ready._replace(placed={})  # the points placed are not read again
    return lambda: start(_section, result, ready, umaps(), folder)()._replace(searched=searched)


def _ready(result: Report, objects: pd.DataFrame, fovs: pd.DataFrame) -> _Ready:
    """What the maps show, up to their UMAPs."""
    # The tables and the Setup the report ran (``paired_inputs``, as ``report`` reads them):
    # the conditions by their IDs and the repeats by their repeat groups, so the maps, their
    # legend, their data and the separation under them name and pair what the answers do,
    # never the source folders (ChatGPT reviews bx, B5, and by, B1); without its control when
    # the repeats cannot be paired, so the maps are not normalised to a control the report
    # did not compare against (#617). The working copies keep the rows' order and index.
    paired = paired_inputs(objects, fovs, result.setup)
    objects, fovs, setup = paired.objects, paired.fovs, paired.setup
    top = result.discovery.top() if result.discovery is not None else ()
    objects, found, column = _with_groups(result, objects, fovs)
    label = setup.rare_label if setup.rare_label in objects else None
    carry = [c for c in (column, label) if c]
    tables, unnormalisable = _tables(read_together(setup), objects, fovs)  # only what maps read
    maps, placed = _maps(setup, tables, fovs, top, carry)
    paired = paired._replace(objects=objects)  # with their groups
    return _Ready(paired, found, column, label, top, tables, unnormalisable, maps, placed)


def _section(
    result: Report, ready: _Ready, umaps: dict[tuple[str, str], Placed], folder: Path
) -> Maps:
    """The maps' section, its files written (``embeddings``)."""
    paired, found, column, label, top, tables, unnormalisable, maps, _ = ready
    objects, fovs, setup = paired.objects, paired.fovs, paired.setup
    populations = list(result.results["populations"].populations.names) if found is not None else []
    # The control has its colour and place, as in the feature figures, also when no repeat pairs it.
    control = result.setup.figure_control
    maps = _with_umaps(read_together(setup), maps, umaps)
    if not maps:
        return NO_MAPS
    if "normalised" in tables and "normalised" not in maps:
        unnormalisable = overall.TEXT.batch["too few features"]
    centring = _centring_note(result, setup, (objects, fovs), "centred" in maps)
    centring += unmapped_note(setup, maps["raw"])
    spaces = list(maps["raw"])
    several = len(spaces) > 1
    # How far the conditions separate in each space, under its map (owner, 2026-10-05).
    own = list(setup.feature_tables or {})
    separations = {
        values: separation_in_report(
            table,
            fovs,
            setup,
            [n for n in maps[values] if values != "centred" or n in own],
            raw=objects,
        )
        for values, table in tables.items()
        if values in maps
    }
    neighbours = _neighbours(separations.get("raw"), fovs)
    ranked = list(top) + [f for f in setup.columns if f not in set(top)]
    first = maps["raw"][spaces[0]]
    features = [f for f in ranked if f"z:{f}" in first.points][:MAP_FEATURES]
    legend = _legend(first.points, (control or {}).get(CONDITION_COLUMN), result.discovery)
    declared, along = _declared(setup, maps), {name: list(setup.columns) for name in own}
    extras, tables_named = (features, populations, label, column), tuple(explainable_blocks(setup))
    shared = _Sets(
        separations, declared, spaces[0], _held(result), extras, legend.order, tables_named, along
    )
    sets = {values: _view_sets(maps, shared, values, own) for values in maps}
    only_features(sets, setup.columns)
    data = _page_data(legend, features, _population_rows(result, found), label, sets, spaces, own)
    data["highlight"] = highlight_columns(unpaired_code(result.settings) is None)
    shown, data_files = _files(maps, own, separations[declared], folder, paired)
    comparison = (
        comparison_table(separations[declared]) if several else separation_table(separations)
    )
    static = _static(shown, spaces, control, legend, folder)
    said = _legends(result.said.words, shown, tables_named, [f for f, _ in static.values()])
    under, paper = printed(static, folder), legend_text(*map(html.escape, said))
    shown_views = ("normalised" in maps, "centred" in maps)
    notes = (neighbours, centring, batch_words(setup, fovs, unnormalisable, shown_views))
    data |= {"unit": setup.unit_word, "units": setup.unit_words} | merging(setup)
    markup = _controls(data, spaces, len(setup.columns)) + _body(data, legend.note, paper) + under
    coloured = dict(zip(data["conditions"], data["colours"], strict=True))
    drawn = result.said.words, coloured
    alike = neighbours_part(separations, data["values"][0], spaces, drawn, folder)
    alike = with_ranking(alike, method_scores(objects, fovs, setup), drawn, folder)
    alike = alike._replace(details=f"{comparison}<p>{html.escape(neighbours)}</p>")
    missing = len(objects) - len(first.points)
    left = overall.left_out(result.said.words, missing) if missing else ""
    return Maps(markup, left, _details(data["values"], data_files, notes[1:]), alike)


def _centring_note(
    result: Report, setup: Any, tables: tuple[pd.DataFrame, pd.DataFrame], centred: bool
) -> str:
    """The note under the maps on centring: what the centred view takes out (with it, as a
    paragraph even when empty), else the acquisition gaps' line when there is one. ``setup``
    and ``tables`` are the ones the maps read (the Setup the report ran, the paired tables)."""
    objects, fovs = tables
    ran = "unusual" in result.results
    line = centring_line(objects, fovs, setup, ran) if centred else ""
    contrast = result.results.get("contrast")
    gaps = contrast.settings.get("acquisition_gaps", []) if contrast is not None else []
    with_centred = " ".join(p for p in (line, gap_maps_line(gaps)) if p)
    uncentred = gap_maps_line(gaps, centred=False)
    if centred:
        return f'<p class="note">{html.escape(with_centred)}</p>'
    return f'<p class="note">{html.escape(uncentred)}</p>' if uncentred else ""


def _neighbours(raw_separation: Any, fovs: pd.DataFrame) -> str:
    """The note on the neighbours under the maps, with its line on wells; with one
    condition, that there is nothing to separate."""
    # One well per condition and repeat: a well difference reads as a condition's (audit 8).
    wells = raw_separation.well_line() if raw_separation is not None else ""
    neighbours = f"{overall.TEXT.counted} {wells}".rstrip()
    one = CONDITION_COLUMN not in fovs or fovs[CONDITION_COLUMN].nunique() < 2
    if raw_separation is None and one:
        return overall.TEXT.one_condition  # nothing to separate, said with why (audit 10, C29)
    return neighbours


def _legend(points: pd.DataFrame, control_value: Any, discovery: Any) -> _Legend:
    """The conditions as the maps draw and colour them (``_Legend``)."""
    names = (
        sorted_labels(points[CONDITION_COLUMN], control_value)
        if CONDITION_COLUMN in points
        else ["all"]
    )
    order = {name: i for i, name in enumerate(names)}
    # Past 12 conditions, the control and the hits in colour (owner, 2026-10-05).
    hits, words = highlighted(discovery)
    palette = condition_palette(names, control_value, hits)
    colours = [palette[name] for name in names]
    note = colour_note(palette, words)
    counts = (
        [int((points[CONDITION_COLUMN] == name).sum()) for name in names]
        if CONDITION_COLUMN in points
        else [len(points)]
    )
    return _Legend(names, order, hits, colours, note, counts)


def _declared(setup: Any, maps: dict[str, dict[str, Embedding]]) -> str:
    """The values whose PCs the populations counted, said on their set only. An
    embedding-only report has no normalised set: with normalize, its tables are centred."""
    declared = "raw"
    if setup.normalize is not None:
        declared = next((v for v in ("normalised", "centred") if v in maps), "raw")
    return declared


def _built(maps: dict[str, dict[str, Embedding]], shared: _Sets, values: str, space: str) -> dict:
    """The PCA's and the UMAP's data of one space in one values."""
    scored = shared.separations[values]
    line = scored.notes(space) if scored is not None else ""
    here = shared.held if values == shared.declared and space == shared.first_space else ""
    given = (shared.order, values, shared.extras, here, line, shared.explainable)
    built = {
        method: _set(maps[values][space], short, *given)
        for method, short in (("PCA", "pc"), ("UMAP", "umap"))
    }
    if built["PCA"] and space in shared.along:
        built["PCA"]["along"] = named_lines(maps[values][space].points, shared.along[space])
    return built


def _view_sets(
    maps: dict[str, dict[str, Embedding]], shared: _Sets, values: str, own: list[str]
) -> dict:
    """The maps' data of one values: by space with several, else the one space's."""
    if len(maps["raw"]) <= 1:
        return _built(maps, shared, values, shared.first_space)
    # An other table's normalised map is its raw one: the page draws the raw set for it, not
    # a second copy (``_html_plotly_script``), which keeps room for its centred view.
    return {
        space: _built(maps, shared, values, space)
        for space in maps[values]
        if not (values == "normalised" and space in own)
    }


def _population_rows(result: Report, found: Any) -> list[dict[str, Any]]:
    """The populations as the page's data names them, none without."""
    if found is None:
        return []
    return [
        {
            "name": r.population,
            "share": round(float(r.share), 4),
            "defined": r.defined_by or found_words(r._asdict()),
            "kind": r.kind,
        }
        for r in result.results["populations"].populations.table.itertuples()
    ]


def _page_data(
    legend: _Legend,
    features: list[str],
    populations: list[dict[str, Any]],
    label: str | None,
    sets: dict[str, Any],
    spaces: list[str],
    own: list[str],
) -> dict[str, Any]:
    """The maps' data for the page's script (``own``: the other tables)."""
    return {
        "conditions": [condition_name(n) for n in legend.names],
        "colours": legend.colours,
        "grey": GREY,
        "counts": legend.counts,
        "methods": ["PCA", "UMAP"],
        "features": features,
        "populations": populations,
        "label": label,
        "values": sorted(sets, key=lambda v: VIEW_ORDER.get(v, len(VIEW_ORDER))),
        "view_words": VIEW_WORDS,
        "sets": sets,
        "other_tables": own,
        "drawn_words": overall.TEXT.drawn,
        "along_how": overall.TEXT.axes["named, how"],
        **({"tables": spaces} if len(spaces) > 1 else {}),
    }


def _files(
    maps: dict[str, dict[str, Embedding]],
    own: list[str],
    separation: Any,
    folder: Path,
    paired: Any,
) -> tuple[list[tuple[str, str, Embedding]], list[tuple[str, str]]]:
    """The maps shown in the files and the data behind them, written: each map's points
    (their source folders beside their IDs, ``paired.pairing``) and the separation's table."""
    setup = paired.setup
    several = len(maps["raw"]) > 1
    # Each map once in the files: an other table's is the same in both values; the centred
    # view is in the interactive maps only, which keeps the page within its budget.
    shown = [
        (values, space, embedding)
        for values, view in maps.items()
        for space, embedding in view.items()
        if values == "raw" or (values == "normalised" and space not in own)
    ]
    data_files = embedding_data(
        {f"{values}, {s}" if several else values: e for values, s, e in shown},
        folder,
        setup,
        paired.pairing,
    )
    if separation is not None:
        path = write_csv(separation.table, folder, "separation.csv")
        data_files.append((path, overall.TEXT.neighbours_file))
    return shown, data_files


def _static(
    shown: list[tuple[str, str, Embedding]],
    spaces: list[str],
    control: Any,
    legend: _Legend,
    folder: Path,
) -> dict[str, tuple[Any, str]]:
    """The static PCA and UMAP of each map shown, by file name, each with what it shows."""
    several = len(spaces) > 1
    taken: set[str] = set()
    stems = {space: file_stem(space, taken) for space in spaces}
    static = {}
    for values, space, embedding in shown:
        drawn = embedding_figures(embedding, control=control, highlight=legend.hits)
        key = f"{values}_{stems[space]}" if several else values
        for method, figure in drawn.items():
            caption = f"{method.upper()}, {values}" + (f", {space}" if several else "")
            static[f"{method}_{key}"] = figure, caption
    return static


def _legends(
    words: Words,
    shown: list[tuple[str, str, Embedding]],
    named: Sequence[str],
    figures: Sequence[Any],
) -> list[str]:
    """The text for a figure legend of each map ``shown``, in the order of the static ``figures``;
    ``named``: the tables of named features."""
    said, drawn = [], iter(figures)
    several = len({space for _, space, _ in shown}) > 1
    for values, name, embedding in shown:
        space = space_words(embedding.settings, named)
        values = f"{name}, {values}" if several else values
        said.append(
            map_text(words, values, embedding, space, drawn_loadings(embedding), next(drawn))
        )
        if embedding.points["umap1"].notna().any():
            said.append(map_text(words, values, embedding, space, "", next(drawn)))
    return said


def _controls(data: dict[str, Any], spaces: list[str], n_features: int) -> str:
    """The maps' controls: the feature table, the method, the values, the colour, the
    search and the enlarge button, with how to use the map."""
    buttons = "".join(
        f'<button type="button" data-key="method" data-value="{m}" '
        f'aria-pressed="{str(i == 0).lower()}">{m}</button>'
        for i, m in enumerate(data["methods"])
    )
    values_buttons, method_menu = values_controls(data["values"])
    table_buttons = "".join(
        f'<button type="button" data-key="table" data-value="{html.escape(t)}" '
        f'aria-pressed="{str(i == 0).lower()}">{html.escape(t)}</button>'
        for i, t in enumerate(spaces)
    )
    several = (
        _group("Feature table", "", table_buttons) if len(spaces) > 1 else "",
        _group("Method", "Map ", buttons),
        _group("Values", "Values ", values_buttons) + method_menu
        if len(data["values"]) > 1
        else "",
    )
    return (
        f'<div class="viz" data-viz="embedding"><div class="controls">{"".join(several)}'
        + colour_menu(data, n_features)
        + find_box(data["conditions"], data["colours"])
        + HIGHLIGHT_CONTROL
        + '<button type="button" class="dl full">Enlarge</button></div>'
    )


def _group(name: str, label: str, buttons: str) -> str:
    """A group of buttons of which one is chosen, after its ``label``."""
    return (
        f'<span class="ctl">{label}<span class="seg" role="group" aria-label="{name}">{buttons}'
        "</span></span>"
    )


def _body(data: dict[str, Any], note: str, paper: str) -> str:
    """The map, the panel of the points drawn around beside it, the legend its script writes
    (``note``: how the conditions are coloured when they are many; ``paper``: the text for a
    figure legend) and the data it reads."""
    several = len(data["conditions"]) > 1
    how = overall.TEXT.click if several else ""
    held = packed(data)
    one = "What is a dot?" if "block" in held else f"One dot is one {data['unit']}"
    question = html.escape(one)
    said = f'<p class="note">{html.escape(note)}</p>' if note else ""
    lines = '<div class="map-legend" aria-live="polite"></div>'
    return (
        '<div class="viz-body"><div class="map-side"><div class="pl-embed"></div>'
        '<p class="note map-along"></p><p class="note map-outside" aria-live="polite"></p>'
        f'<p class="note hide-tip">{how}</p></div>'
        '<div class="selection" aria-live="polite"></div></div>'
        + legend_box((question, lines), more=said + paper)
        + '<script type="application/json" id="embedding-data">'
        + json_island(held)
        + "</script></div>"
    )


def _details(values: list[str], data_files: list[tuple[str, str]], notes: Sequence[str]) -> str:
    """What the Details of the maps say: the values, the axes of the map shown (its script writes
    them) and the data (``notes``: the centring paragraph and the batch)."""
    centring, batch = notes
    means = "".join(
        f"<p><strong>{name}:</strong> {html.escape(VALUE_HELP[v])}</p>"
        for v, name in ((v, METHOD_NAMES.get(v, METHOD_WORDS[v])) for v in values)
    )
    return (
        f"{means if len(values) > 1 else ''}"
        f"{centring}<p>{batch}</p>"
        f"<h4>{overall.TEXT.axes_title}</h4>"
        '<p class="map-caption" style="white-space: pre-line"></p>'
        f'<p class="tools">Data behind the maps: {data_buttons(data_files)}</p>'
    )


def maps_notes(setup: Any) -> str:
    """Above the maps: with other feature tables, what each map holds, and what is left out."""
    left = left_out_line(setup)
    setup = read_together(setup)
    intro = ""
    if setup.feature_tables and len(space_names(setup)) > 1:
        tables = ", ".join(setup.feature_tables)
        named = f" ({tables})" if len(setup.feature_tables) > 1 else ""
        intro = overall.TEXT.tables.format(
            features=features_words(setup), tables=named, weight=weight_words(setup)
        )
    return "".join(f'<p class="note">{html.escape(line)}</p>' for line in (intro, left) if line)
