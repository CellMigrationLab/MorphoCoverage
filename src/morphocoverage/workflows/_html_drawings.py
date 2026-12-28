"""The figures and maps of the report page, drawn side by side (private; ``html_report``).

The maps before their UMAPs, the UMAPs, the maps' section (``_html_maps.embeddings``) and each
figure's PNG and PDF are pieces of work; they take worker processes when the report has them
(``Setup.n_jobs``, else those chosen for the report, ``_setup_parts.own_workers``), while this
process draws the figures. The page is the same with one process: a worker draws with this
process's matplotlib settings, fonts and fixed date.
"""

from __future__ import annotations

import html
import os
import warnings
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any, NamedTuple

import matplotlib
import pandas as pd
from matplotlib.font_manager import fontManager

from .._parallel import work_beside
from ..embedding import MIN_FEATURES
from ._feature_space import space
from ._html_figures import feature_figures
from ._html_maps import NO_MAPS, Maps, embeddings
from ._html_similar import NOTHING, Clusters, similar_section
from ._html_tests import figure_legends
from ._missing_features import read_together
from ._setup_parts import own_workers
from ._shared import DataCheckWarning
from .retrospective import Report

# The variable that fixes the date a PDF records, read when it is written.
_DATE = "SOURCE_DATE_EPOCH"


class _Settings(NamedTuple):
    """What a drawing depends on beside its arguments: matplotlib's settings, the fonts it
    knows (the caller may have added some) and the fixed date, if any."""

    parameters: dict[str, Any]
    fonts: list[Any]
    date: str | None


def _settings() -> _Settings:
    parameters = dict(matplotlib.rcParams.copy())
    parameters.pop("backend", None)  # the figures are drawn without one
    return _Settings(parameters, list(fontManager.ttflist), os.environ.get(_DATE))


def _drawn(settings: _Settings, function: Callable[..., Any], *args: Any) -> Any:
    """``function(*args)`` in a worker, under the caller's settings."""
    dict.update(matplotlib.rcParams, settings.parameters)  # checked when they were set
    fontManager.ttflist = settings.fonts
    if settings.date is None:
        os.environ.pop(_DATE, None)
    else:
        os.environ[_DATE] = settings.date
    return function(*args)


class Drawings(NamedTuple):
    """The features' blocks and the specs their script draws, the maps
    (``NO_MAPS`` without any; how similar the conditions are under them), whether there are
    features enough for a map, and the clustered order of the heatmap."""

    blocks: list[str]
    specs: list[dict[str, Any]]
    maps: Maps
    mappable: bool
    clusters: Clusters | None = None


def drawings(
    result: Report,
    objects: pd.DataFrame,
    fovs: pd.DataFrame,
    folder: Path,
    annotate: Callable[[str], str],
) -> Drawings:
    """Every figure and map of the page, saved in ``folder``; ``annotate`` marks the
    glossary's terms in a figure's legend."""
    mappable = len(space(read_together(result.setup))[0]) >= MIN_FEATURES
    with (
        own_workers(result.setup, objects, fovs) as workers,
        work_beside(workers.n_jobs) as start,
        warnings.catch_warnings(),
    ):
        if workers.n_jobs > 1:
            start = partial(start, _drawn, _settings())
        # fallback: the data check is said once, in its own section
        warnings.simplefilter("ignore", DataCheckWarning)
        # This process is one of the report's.
        given = (result, objects, fovs, folder, start, max(1, workers.n_jobs - 1))
        maps = embeddings(*given) if mappable else None
        alike = start(similar_section, *given[:4]) if mappable else None
        legends = figure_legends(result, objects, fovs)
        legends = {f: annotate(html.escape(t)) for f, t in legends.items()}
        blocks, specs = feature_figures(result, objects, fovs, folder, legends, start)
        shown = maps() if maps is not None else NO_MAPS
        similar = alike() if alike is not None else NOTHING
    if shown.markup:
        said = " ".join(part for part in (shown.answer, similar.answer) if part)
        shown = shown._replace(answer=said, similar=similar.markup)
    return Drawings(blocks, specs, shown, mappable, similar.clusters)
