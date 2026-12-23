"""The figures and maps of the report page, drawn side by side (private; ``html_report``).

The maps' section is one piece of work and each figure's PNG and PDF another; both take worker
processes when the report has them (``Setup.n_jobs``, else those chosen for the report,
``_setup_parts.own_workers``), while this process draws the figures. The page is the same with
one process.
"""

from __future__ import annotations

import html
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any, NamedTuple

import pandas as pd

from .._parallel import work_beside
from ..embedding import MIN_FEATURES
from ._feature_space import space
from ._html_figures import feature_figures
from ._html_maps import embeddings
from ._html_tests import figure_legends
from ._missing_features import read_together
from ._setup_parts import own_workers
from ._shared import DataCheckWarning
from .retrospective import Report


class Drawings(NamedTuple):
    """The features' blocks and the specs their script draws, the maps' markup and static
    figures (empty without maps), and whether there are features enough for a map."""

    blocks: list[str]
    specs: list[dict[str, Any]]
    maps: str
    static: list[str]
    mappable: bool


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
        # fallback: the data check is said once, in its own section
        warnings.simplefilter("ignore", DataCheckWarning)
        maps = start(embeddings, result, objects, fovs, folder) if mappable else None
        legends = figure_legends(result, objects, fovs)
        legends = {f: annotate(html.escape(t)) for f, t in legends.items()}
        blocks, specs = feature_figures(result, objects, fovs, folder, legends, start)
        markup, static = maps() if maps is not None else ("", [])
    return Drawings(blocks, specs, markup, static, mappable)
