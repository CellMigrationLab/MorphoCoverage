"""The pictures of the observations chosen by ``_cell_choice``, cut from the images of
``_cell_images`` (private; ``_html_pictures``).

Each field is opened twice, one field in memory at a time: first its outlines, for the size of the
largest observation shown, then its image, cut around each observation. For one feature:

- **one width** for every picture of a view: the longest side of its largest observation, and a
  margin;
- **one channel**: the one the feature's name holds (``DNA__Nuclei__area``); without one, the
  channel in which the observations shown differ most from the rest of their image;
- **one black and white** for all the conditions of a repeat (for all the pictures when the
  conditions have different repeats): percentiles of the pixels inside the outlines of these
  pictures, so that a bright neighbour does not darken them.

The outline is the border of the pixels that hold the observation's own number, never of a
neighbour. Outside the image there is no pixel, and none is made up. An observation whose files
cannot be shown keeps its place, empty: no other one takes it.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
from PIL import Image

from ._cell_choice import KEY, LABEL, Shown
from ._cell_images import Field, NoPictures

MARGIN = 1.2  # the width of a picture, of the longest side of the largest observation
SIDE = 200  # the most pixels a picture keeps on a side
BLACK, WHITE = 1.0, 99.8  # percentiles of the pixels inside the outlines shown
Edge = tuple[int, int, int, int]


class Box(NamedTuple):
    """The place of an observation in its image: its first and last row and column (excluded)."""

    top: int
    bottom: int
    left: int
    right: int


@dataclass
class Picture:
    """One picture: ``size`` (height, width) in pixels of the image, the part of it inside the
    image (``inside``: top, left, height, width) with its pixels by channel, the outline's
    ``edges`` (x and y of both ends) and the pixels ``within`` it, as measured, by channel."""

    size: tuple[float, float]
    inside: tuple[float, float, float, float]
    pixels: dict[str, np.ndarray]
    edges: list[Edge]
    within: dict[str, np.ndarray] = field(default_factory=dict)


@dataclass
class Pictures:
    """The pictures of one feature: ``shown`` (what was chosen), a picture for each of its rows
    (``None``: it cannot be shown), the ``channel``, whether the feature's name holds it
    (``named``), the ``width`` of each view in µm (or pixels: ``calibrated``) and
    black and white by repeat (``limits``)."""

    shown: Shown
    made: list[Picture | None]
    width: dict[str, float] = field(default_factory=dict)
    calibrated: bool = True
    channel: str = ""
    named: bool = True
    limits: dict[Any, tuple[float, float]] = field(default_factory=dict)


def edges(mask: np.ndarray) -> list[Edge]:
    """The border of ``mask`` along the sides of its pixels, holes and pieces included."""
    padded = np.pad(mask.astype(bool), 1)
    found = []
    for turned in (False, True):
        held = padded.T if turned else padded
        rows, cols = np.nonzero(held[1:] != held[:-1])
        if not len(rows):
            continue
        new = np.r_[True, (np.diff(rows) != 0) | (np.diff(cols) != 1)]
        first, last = np.flatnonzero(new), np.r_[np.flatnonzero(new)[1:], len(rows)] - 1
        for y, x0, x1 in zip(rows[first], cols[first] - 1, cols[last], strict=True):
            line = (int(x0), int(y), int(x1), int(y))
            found.append((line[1], line[0], line[3], line[2]) if turned else line)
    return found


def _box(labels: np.ndarray, label: int) -> Box | None:
    """Where the outline ``label`` is; None when the image has none of that number."""
    held = labels == label
    rows, cols = np.flatnonzero(held.any(axis=1)), np.flatnonzero(held.any(axis=0))
    if not len(rows):
        return None
    return Box(int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1)


def _reduced(pixels: np.ndarray) -> np.ndarray:
    """``pixels`` with at most ``SIDE`` on a side, each the mean of those it stands for."""
    held = pixels.astype(np.float32)
    most = max(held.shape)
    if most <= SIDE:
        return held
    height, width = (max(1, round(n * SIDE / most)) for n in held.shape)
    return np.asarray(Image.fromarray(held).resize((width, height), Image.Resampling.BOX))


def _cut(
    planes: Mapping[str, np.ndarray], labels: np.ndarray, place: tuple[int, Box], size: tuple
) -> Picture:
    """The picture of ``size`` around one observation (its number and ``Box``)."""
    label, box = place
    height, width = (max(1, round(n)) for n in size)
    top = (box.top + box.bottom - height) // 2
    left = (box.left + box.right - width) // 2
    y0, x0 = max(top, 0), max(left, 0)
    y1, x1 = min(top + height, labels.shape[0]), min(left + width, labels.shape[1])
    window = slice(y0, y1), slice(x0, x1)
    own = labels[window] == label
    drawn = [
        (a + x0 - left, b + y0 - top, c + x0 - left, d + y0 - top) for a, b, c, d in edges(own)
    ]
    held = {name: _reduced(plane[window]) for name, plane in planes.items()}
    within = {name: plane[window][own] for name, plane in planes.items()}
    return Picture((height, width), (y0 - top, x0 - left, y1 - y0, x1 - x0), held, drawn, within)


def _rest(plane: np.ndarray, any_outline: np.ndarray) -> tuple[float, float]:
    """The mean of the pixels outside every outline (of the whole image without any), and the SD of
    the image."""
    rest = plane if any_outline.all() else plane[~any_outline]
    return float(rest.mean()), float(plane.std())


class _Reader:
    """The fields of a run, read one at a time for all the features."""

    def __init__(self, fields: Mapping[tuple[str, ...], Field], shown: Sequence[Shown]) -> None:
        cells = [s.cells.assign(feature=i, row=range(len(s.cells))) for i, s in enumerate(shown)]
        self.rows = pd.concat(cells, ignore_index=True)
        self.usable = {}
        for key in self.rows[[*KEY]].drop_duplicates().itertuples(index=False, name=None):
            held = fields.get(key)
            if held is not None and held.unchanged():
                self.usable[key] = held
        self.boxes: dict[tuple[tuple[str, ...], int], Box] = {}

    def each(self) -> Any:
        """Each field that can be read, with its outlines and the rows it holds."""
        for key, rows in self.rows.groupby([*KEY], sort=True):
            if key not in self.usable:
                continue
            try:
                labels = self.usable[key].labels()
            except (OSError, ValueError):  # fallback: its pictures stay empty, and are counted
                del self.usable[key]
                continue
            yield key, self.usable[key], labels, rows

    def measure(self) -> None:
        """Find the place of every observation shown."""
        for key, _held, labels, rows in self.each():
            for label in rows[LABEL].unique():
                if box := _box(labels, label):
                    self.boxes[key, label] = box

    def width(self, feature: int, calibrated: bool) -> dict[str, float]:
        """The width of the pictures of ``feature`` in each view: in µm, in pixels when not
        ``calibrated``."""
        rows = self.rows[self.rows["feature"] == feature]
        most = dict.fromkeys(rows["view"], 0.0)
        for row in rows.itertuples():
            key = tuple(getattr(row, name) for name in KEY)
            if box := self.boxes.get((key, getattr(row, LABEL))):
                high, wide = self.usable[key].pixel if calibrated else (1.0, 1.0)
                sides = (box.bottom - box.top) * high, (box.right - box.left) * wide
                most[row.view] = max(most[row.view], *(side * MARGIN for side in sides))
        return most


def _channel(feature: str, names: Sequence[str]) -> str:
    """The first channel that the name of ``feature`` holds; empty without one."""
    return next((part for part in str(feature).split("__") if part in names), "")


def take_pictures(
    fields: Mapping[tuple[str, ...], Field], shown: Sequence[Shown], paired: bool
) -> list[Pictures]:
    """The pictures of every feature ``shown``; ``paired``: the conditions share their repeats.
    ``NoPictures`` when no picture at all can be made."""
    reader = _Reader(fields, shown)
    reader.measure()
    if not reader.boxes:
        raise NoPictures("unreadable")
    calibrated = all(held.pixel is not None for held in reader.usable.values())
    common = [set(held.channels) for held in reader.usable.values()]
    names = [n for n in next(iter(reader.usable.values())).channels if all(n in c for c in common)]
    if not names:
        raise NoPictures("unreadable")
    found = []
    for i, held in enumerate(shown):
        pictures = Pictures(held, [None] * len(held.cells), reader.width(i, calibrated))
        pictures.calibrated, pictures.channel = calibrated, _channel(held.feature, names)
        pictures.named = bool(pictures.channel)
        found.append(pictures)
    apart: list[dict[str, list[float]]] = [{} for _ in shown]
    for key, held, labels, rows in reader.each():
        _photograph(reader, (key, held, labels), rows, found, (names, apart))
    for pictures, differ in zip(found, apart, strict=True):
        if not pictures.named and differ:
            pictures.channel = max(names, key=lambda n: float(np.median(differ.get(n, [0.0]))))
        _brightness(pictures, paired)
    return found


def _photograph(
    reader: _Reader,
    opened: tuple[tuple[str, ...], Field, np.ndarray],
    rows: pd.DataFrame,
    found: list[Pictures],
    channels: tuple[list[str], list[dict[str, list[float]]]],
) -> None:
    """Cut every picture of one field."""
    (key, held, labels), (names, apart) = opened, channels
    wanted = {found[i].channel for i in rows["feature"].unique()}
    read = names if "" in wanted else [n for n in names if n in wanted]
    try:
        planes = {name: held.plane(name) for name in read}
    except (OSError, ValueError, MemoryError):  # fallback: its pictures stay empty, and are counted
        return
    if any(plane.shape != labels.shape for plane in planes.values()):
        return
    unnamed = any(not found[i].named for i in rows["feature"].unique())
    rest = {name: _rest(plane, labels > 0) for name, plane in planes.items()} if unnamed else {}
    for row in rows.itertuples():
        pictures, label = found[row.feature], getattr(row, LABEL)
        box = reader.boxes.get((key, label))
        if box is None:
            continue
        high, wide = held.pixel if pictures.calibrated else (1.0, 1.0)
        size = pictures.width[row.view] / high, pictures.width[row.view] / wide
        kept = {pictures.channel: planes[pictures.channel]} if pictures.named else planes
        pictures.made[row.row] = made = _cut(kept, labels, (label, box), size)
        if not pictures.named:
            for name, (mean, spread) in rest.items():
                far = abs(float(made.within[name].mean()) - mean) / (spread or 1.0)
                apart[row.feature].setdefault(name, []).append(far)


def _brightness(pictures: Pictures, paired: bool) -> None:
    """Set black and white of each repeat (of all together when not ``paired``), and drop the
    pixels of the channels not shown."""
    groups: dict[Any, list[np.ndarray]] = {}
    for made, repeat in zip(pictures.made, pictures.shown.cells["shown_repeat"], strict=True):
        if made is not None:
            made.pixels = {pictures.channel: made.pixels[pictures.channel]}
            group = repeat if paired else ""
            groups.setdefault(group, []).append(made.within[pictures.channel])
            made.within = {}
    for group, held in groups.items():
        low, high = np.percentile(np.concatenate(held), [BLACK, WHITE])
        limits = float(low), float(high)
        repeats = [group] if paired else pictures.shown.repeats
        pictures.limits |= dict.fromkeys(repeats, limits)


__all__ = ["BLACK", "WHITE", "Picture", "Pictures", "edges", "take_pictures"]
