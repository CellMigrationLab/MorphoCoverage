"""A report's folder as one zip (public ``workflows.zip_results``)."""

from __future__ import annotations

import zipfile
from pathlib import Path

from .._brick_settings import write_via_temp


def zip_results(folder: str | Path, *, since: float | None = None) -> Path:
    """Every file of ``folder`` (its subfolders included) in ``folder/<name>.zip``, for
    archiving or sending as one file; that zip, when already there, is replaced, never
    included, and any other zip (an attachment) is included. With
    ``since`` (a ``time.time()``), the figures modified before it are an earlier run's,
    left out as the page leaves them out. Hidden files and folders, those a run is writing
    among them, are left out; the zip is written whole or not at all."""
    folder = Path(folder)
    target = folder / f"{folder.name}.zip"
    return write_via_temp(target, lambda temporary: _zip(folder, target, temporary, since))


def _zip(folder: Path, target: Path, temporary: Path, since: float | None) -> None:
    with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(folder.rglob("*")):
            inside = path.relative_to(folder)
            hidden = any(part.startswith(".") for part in inside.parts)
            if hidden or not path.is_file() or path == target:
                continue
            earlier = since is not None and path.parent == folder / "figures"
            if not (earlier and path.stat().st_mtime < since):
                archive.write(path, Path(folder.name) / inside)
