"""The images and outlines behind a feature output, for the pictures of the report (private;
``_cell_pictures``).

A feature output names the preprocessing run it was measured on and the outlines of each object set
(MorphoFeature's ``run_manifest.json``, its ``inputs``): ``recorded_images`` reads both, and
``with_images`` gives them to the report, as ``with_findings`` does for the findings. The pictures
are only looked at: no value of the report is read from them, and nothing is measured.

``open_run`` reads the run's manifest with preprocessing's own reader, never its histogram table
(large, and not needed), and says in one line why no picture can be made (``NoPictures``: a key of
``why`` in the text bank). Images and outlines are read with preprocessing's ``read_plane`` and
``read_mask_file``. A file that is not the one the run recorded (its size and date, else its
SHA-256) is never shown: its outline numbers may belong to other objects. Preprocessing is imported
only when it is used: importing MorphoCoverage loads no MorphoBricks library.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

IMAGES = "images"  # the report's results key
NONE = "none"  # the setting entry.images that asks for no picture
MICROMETRE = "micrometer"


class NoPictures(ValueError):
    """Why the pictures cannot be made: ``key`` of ``why`` in the text bank, and its values."""

    def __init__(self, key: str, **values: object) -> None:
        super().__init__(key)
        self.key, self.values = key, values


@dataclass(frozen=True)
class CellImages:
    """Where the images are: the preprocessing ``run_folder``, the type of outline (``mask``) the
    observations were measured in, and the SHA-256 of the run's manifest when they were
    (``manifest_sha256``; None: not known, not compared). ``numbered``: the outline files hold the
    numbers of the table."""

    run_folder: Path
    mask: str
    manifest_sha256: str | None = None
    numbered: bool = True


def recorded_images(output: Path, object_set: object, asked: object = None) -> CellImages | None:
    """The images that the feature output at ``output`` names for ``object_set``; ``asked``: the
    setting ``entry.images`` (the run's folder where it is now, or ``none``). None when it names
    none, or none are wanted: the report is then as without this section."""
    if asked == NONE:
        return None
    from morphobricks_preprocessing import MANIFEST_FILENAME

    try:
        held = json.loads((output / MANIFEST_FILENAME).read_text(encoding="utf-8"))
        inputs = held["inputs"]
        run, masks = inputs["preprocessing_run"], inputs["masks"]["masks"]
        mask = next(m for m in masks if object_set in m["object_sets"])
        folder = Path(str(asked or run["folder"]))
        numbered = mask["representation"] == "instances"
        return CellImages(folder, mask["source_type"], _measured_on(output), numbered)
    except (OSError, ValueError, KeyError, TypeError, StopIteration):
        return None  # fallback: an output that names no images has no pictures


def _measured_on(output: Path) -> str | None:
    """The SHA-256 of the run's manifest when the observations of ``output`` were measured, as its
    run record holds it (its ``run_manifest.json`` holds another digest, not of the file)."""
    from morphobricks_preprocessing import ENTRY_FILENAME

    try:
        held = json.loads((output / ENTRY_FILENAME).read_text(encoding="utf-8"))
        return held["run_folder"]["run_manifest_sha256"]
    except (OSError, ValueError, KeyError, TypeError):
        return None  # fallback: not known, so the run is not compared; each file still is


def with_images(result: Any, images: CellImages | None) -> Any:
    """The report ``result`` with its ``images`` (``results["images"]``); unchanged without."""
    if images is None:
        return result
    return replace(result, results={**result.results, IMAGES: images})


@dataclass(frozen=True)
class Field:
    """One image of the run and its outlines, as the run recorded them."""

    image: Path
    mask: Path
    entry: Any  # preprocessing's FileEntry
    outlines: Mapping[str, Any]

    @property
    def channels(self) -> tuple[str, ...]:
        """The names of its channels, by their place in the image."""
        named = self.entry.channel_ids or ()
        return tuple(named) or tuple(str(i + 1) for i in range(self.entry.c_count))

    @property
    def pixel(self) -> tuple[float, float] | None:
        """The height and width of a pixel in µm; None when not known."""
        sizes = {size.role: size for size in self.entry.pixel_sizes}
        found = [sizes.get(role) for role in ("Y", "X")]
        if any(s is None or not s.value or s.unit != MICROMETRE for s in found):
            return None
        return float(found[0].value), float(found[1].value)

    def unchanged(self) -> bool:
        """Whether both files are the ones the run recorded."""
        held = self.outlines
        return _same(
            self.image, self.entry.size, self.entry.mtime_ns, self.entry.content_sha256
        ) and _same(self.mask, held["size"], held["mtime_ns"], held.get("content_sha256"))

    def labels(self) -> np.ndarray:
        """The outline numbers, one for each pixel."""
        from morphobricks_preprocessing import read_mask_file

        return np.asarray(read_mask_file(self.mask))

    def plane(self, channel: str) -> np.ndarray:
        """The pixels of ``channel``."""
        from morphobricks_preprocessing import AxisMapping, read_plane

        held = self.entry
        mapping = AxisMapping(held.axes, tuple(held.roles or ()), held.singleton_roles)
        c = self.channels.index(channel) if mapping.index_of("C") is not None else None
        return np.asarray(read_plane(self.image, mapping, c=c).pixels)


def _same(path: Path, size: int, date: int, sha256: str | None) -> bool:
    """Whether ``path`` is the file recorded: its size and date, else its content (a copy)."""
    if not path.is_file():
        return False
    now = path.stat()
    if (now.st_size, now.st_mtime_ns) == (size, date):
        return True
    if sha256 is None or now.st_size != size:
        return False
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest() == sha256


def _root(recorded: str, run_folder: Path) -> Path:
    """The folder ``recorded``, or the one of its name beside a run folder that was moved."""
    folder = Path(recorded)
    beside = run_folder.parent / folder.name
    return folder if folder.is_dir() or not beside.is_dir() else beside


def open_run(images: CellImages) -> dict[tuple[str, ...], Field]:
    """The fields of the run by ``(condition, biological_repeat, technical_repeat, position_id)``,
    those with outlines of the type asked; ``NoPictures`` when none can be shown."""
    from morphobricks_preprocessing import MANIFEST_FILENAME, read_manifest

    if not images.numbered:
        raise NoPictures("no outlines")
    path = images.run_folder / MANIFEST_FILENAME
    try:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if images.manifest_sha256 not in (None, digest):
            raise NoPictures("other run", folder=images.run_folder)
        run = read_manifest(path)
    except NoPictures:
        raise
    except (OSError, ValueError) as error:
        raise NoPictures("not found", folder=images.run_folder) from error
    held = run.masks or {}
    if not held.get("folder"):
        raise NoPictures("no outlines")
    root, masks = (_root(str(p), images.run_folder) for p in (run.experiment_root, held["folder"]))
    if not root.is_dir() or not masks.is_dir():
        raise NoPictures("not found", folder=masks if root.is_dir() else root)
    files = {f.relative_path: f for f in run.files}
    _refuse_kinds(files.values())
    return {
        (*map(str, files[m["image"]].labels), str(files[m["image"]].position_id)): Field(
            root / m["image"], masks / m["path"], files[m["image"]], m
        )
        for m in held["files"]
        if m["type"] == images.mask and m["image"] in files
    }


def _refuse_kinds(files: Any) -> None:
    """Refuse the images this section does not read (``NoPictures``)."""
    for file in files:
        if file.z_count > 1 or file.t_count > 1:
            raise NoPictures("stack")
        if "S" in (file.roles or ()):
            raise NoPictures("colour")
        if file.inventory_sha256 is not None:
            raise NoPictures("zarr")


__all__ = ["IMAGES", "NONE", "CellImages", "Field", "NoPictures", "open_run", "recorded_images"]
__all__ += ["with_images"]
