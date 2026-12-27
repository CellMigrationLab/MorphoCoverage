"""Open the tables behind a report in Python, from the folder or the file that ``run_folder`` read.

The report page gives code to go on with these data (a positive control, other fields, the plan of
the next experiment). That code needs the tables and the setup of the report: ``open_folder`` reads
them again, as ``run_folder`` does, and computes nothing.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import NamedTuple

import pandas as pd

from ._entry_input import open_input
from .entry import prepare, resolve_settings
from .setup import Setup


class Opened(NamedTuple):
    """The observations, the fields of view and the ``Setup`` of a report."""

    objects: pd.DataFrame
    fovs: pd.DataFrame
    setup: Setup


def open_folder(
    path: str | os.PathLike, settings: str | os.PathLike | Mapping | None = None
) -> Opened:
    """The tables and the ``Setup`` that ``run_folder`` reads in ``path`` with ``settings``.

    ``path`` is a feature output or a feature table; ``settings`` those of ``run_folder``: a file
    (the ``settings_used.toml`` beside a report page), a mapping or an earlier entry output::

        from morphocoverage.workflows import report
        from morphocoverage.workflows.open_entry import open_folder

        objects, fovs, setup = open_folder("features", settings="settings_used.toml")
        result = report(objects, fovs, setup, integrity=True)

    Raises what ``run_folder`` raises for the input and the settings.
    """
    source = open_input(Path(path))
    prepared = prepare(source, resolve_settings(source, settings))
    return Opened(prepared.scan.objects, prepared.scan.fovs, prepared.setup)


__all__ = ["Opened", "open_folder"]
