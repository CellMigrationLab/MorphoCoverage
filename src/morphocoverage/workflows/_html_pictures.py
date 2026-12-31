"""“What do the observations behind a result look like?” on the page (private; ``html_report``):
the pictures of ``_cell_pictures`` for the best-ranked features, one legend, their list as
``PICTURES_CSV`` and their static figures.

``pictures_card`` makes the section only when the report knows of images (``_cell_images``); one
line says why when they cannot be shown. Each picture is a small JPEG inside the page, with its
outline drawn over it, so the page stays one file; the section stops at ``MOST_BYTES``.
"""

from __future__ import annotations

import base64
import html
import io
from collections.abc import Sequence
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from PIL import Image

from .._plots_text import _AXIS_UNITS
from .._unpaired_declared import declared_unpaired
from .._wording import listing, unpaired_code
from ..metadata import TECHNICAL_REPEAT_COLUMN
from ..sampling_unit._text_bank import section
from ._cell_choice import (
    CONDITIONS,
    FEATURES,
    LABEL,
    POSITION,
    RANGE,
    REPEATS,
    TYPICAL,
    choose,
)
from ._cell_images import IMAGES, CellImages, Field, NoPictures, open_run
from ._cell_pictures import BLACK, WHITE, Picture, Pictures, take_pictures
from ._html_card import card, say
from ._html_choice import choice
from ._html_data import download, write_csv
from ._html_render import legend_box, legend_line
from ._html_static import legend_text, printed

TEXT = section("pictures")
PICTURES_CSV = "pictures.csv"
MOST_BYTES = 12 * 1024 * 1024  # the most the section adds to the page, with its files
QUALITY = 85  # of the JPEG pictures
LINE, OUTSIDE = "#ffd60a", "#26344f"
VIEWS = ("typical", "range")
_BARS = (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000)
# In the section, as a page without pictures has none of it.
_STYLE = f"""<style>
.pictures {{ display: grid; gap: 14px 22px; margin: 10px 0; align-items: start;
  grid-template-columns: repeat(auto-fit, minmax(min(100%, 250px), 1fr)); }}
.pictures h4 {{ margin: 0 0 4px; font-size: 14px; }}
.pictures p {{ margin: 8px 0 3px; font-size: 13px; }}
.pictures p span {{ color: var(--text-2); }}
.pictures .strip {{ display: grid; grid-template-columns: repeat({TYPICAL}, 1fr); gap: 5px; }}
.pictures .shot {{ font-size: 12.5px; text-align: center; font-variant-numeric: tabular-nums; }}
.pictures .shot svg {{ display: block; width: 100%; height: auto; background: {OUTSIDE}; }}
.pictures .shot path {{ fill: none; stroke: {LINE}; stroke-width: 1.5px;
  stroke-linecap: square; vector-effect: non-scaling-stroke; }}
.pictures .none {{ border: 1px dashed var(--border); aspect-ratio: 1; display: grid;
  place-items: center; color: var(--text-3); }}
</style>"""


def pictures_card(built: Any) -> tuple[str, None] | None:
    """The section for the report ``built`` (``html_report._Built``); None without images."""
    images = built.results.get(IMAGES)
    if images is None:
        return None
    try:
        view, legend = _section(built, images)
    except NoPictures as why:  # fallback: the section says why
        said = built.words(TEXT.why[why.key], **{"folder": images.run_folder, **why.values})
        return card("pictures", said, about=" ", assumes=""), None
    return card("pictures", view=_STYLE + view, details=legend), None


def _section(built: Any, images: CellImages) -> tuple[str, str]:
    """The features with their pictures and the Details."""
    objects = built.objects
    numbers = pd.to_numeric(objects.get(LABEL, pd.Series(dtype=float)), errors="coerce")
    if POSITION not in objects or not len(numbers) or numbers.isna().any():
        raise NoPictures("no number")
    shown, skipped = choose(built.result, objects, built.named[0])
    if not shown:
        raise NoPictures("nothing")
    fields = open_run(images)
    paired = not declared_unpaired(unpaired_code(built.result.settings))
    taken = take_pictures(fields, shown, paired)
    blocks: list[str] = []
    size = 0
    for pictures in taken:
        before = set(built.figures.glob("*"))
        block = _feature(built, pictures, paired)
        made = set(built.figures.glob("*")) - before
        # The page also holds the files to download, in base64 (4 characters for 3 bytes).
        size += len(block) + sum(path.stat().st_size for path in made) * 4 // 3
        if blocks and size > MOST_BYTES:
            for path in made:
                path.unlink()
            break
        blocks.append(block)
    taken = taken[: len(blocks)]
    rows = pd.concat([_listed(p, fields) for p in taken], ignore_index=True)
    saved = write_csv(rows, built.figures, PICTURES_CSV)
    left = dict.fromkeys(name for p in taken for name in p.shown.left_out)
    left |= dict.fromkeys(s.feature for s in shown[len(blocks) :])
    kept = {p.shown.feature for p in taken}
    left |= dict.fromkeys(name for name, first in skipped.items() if first not in kept)
    alike = [f"{name} (like {first})" for name, first in skipped.items() if first in kept]
    empty = int((~rows["picture"]).sum())
    view = "".join(blocks)
    if alike:
        view += f'<p class="note">{say(TEXT.alike, names=listing(alike))}</p>'
    view += _legend(built, taken, paired)
    if empty:
        view = f'<p class="note">⚠️ {say(TEXT.missing, n=empty, of=len(rows))}</p>{view}'
    view += f'<p class="tools">{download(saved, "Data (CSV)")}</p>'
    limits = {"features": FEATURES, "conditions": CONDITIONS, "repeats": REPEATS}
    said = [say(TEXT.shown, file=PICTURES_CSV)]
    if left:
        most = MOST_BYTES // 1024**2
        said.append(say(TEXT.more, names=listing(list(left)), size=most, **limits))
    return view, "".join(f"<p>{line}</p>" for line in said)


def _listed(pictures: Pictures, fields: dict[tuple[str, ...], Field]) -> pd.DataFrame:
    """The rows of ``PICTURES_CSV`` of one feature: what is shown, why and from where."""
    cells = pictures.shown.cells
    keys = cells[["condition", "biological_repeat", TECHNICAL_REPEAT_COLUMN, POSITION]]
    held = [fields.get(key) for key in keys.itertuples(index=False, name=None)]
    limits = [pictures.limits.get(r, (np.nan, np.nan)) for r in cells["shown_repeat"]]
    named = {"shown_condition": "condition", "shown_repeat": "biological_repeat"}
    found = cells.drop(columns=["condition", "biological_repeat", "order"]).rename(columns=named)
    found = found.assign(
        feature=pictures.shown.feature,
        place=cells["order"] + 1,
        channel=pictures.channel,
        black=[low for low, _ in limits],
        white=[high for _, high in limits],
        image=[None if f is None else f.entry.relative_path for f in held],
        outline_file=[None if f is None else f.outlines["path"] for f in held],
        picture=[made is not None for made in pictures.made],
    )
    first = ["feature", "condition", "biological_repeat", TECHNICAL_REPEAT_COLUMN, POSITION, LABEL]
    first += ["view", "chosen_as", "place", "value", "aimed_at", "in_group", "picture"]
    return found[[*first, *(c for c in found if c not in first)]]


def written(value: float) -> str:
    """A value under its picture: three digits, or the whole number when it is larger."""
    return f"{value:,.0f}" if abs(value) >= 100 else f"{value:.3g}"


def _bar(width: float) -> float:
    """The length of the scale bar: a round number of at most a third of ``width``."""
    return max((bar for bar in _BARS if bar <= width / 3), default=width / 4)


def _shades(made: Picture, channel: str, limits: tuple[float, float]) -> np.ndarray:
    """The pixels between black and white, as 0 to 255."""
    low, high = limits
    scaled = (made.pixels[channel] - low) / ((high - low) or 1.0)
    return (np.clip(scaled, 0, 1) * 255).round().astype(np.uint8)


def _value(row: Any, between: str) -> str:
    """The value under a picture; low, middle or high ``between`` them in that view."""
    named = f"{TEXT.views[row.chosen_as]}{between}" if row.view == "range" else ""
    return named + written(row.value)


def _shot(pictures: Pictures, row: Any, first: bool) -> str:
    """One picture with its value; ``first`` of its line: with the scale bar."""
    made, name = pictures.made[row.Index], html.escape(str(row.shown_condition))
    value = _value(row, ": ")
    if made is None:
        return f'<div class="shot"><div class="none">{TEXT.views["empty"]}</div>{value}</div>'
    held = io.BytesIO()
    shades = _shades(made, pictures.channel, pictures.limits[row.shown_repeat])
    Image.fromarray(shades).save(held, "JPEG", quality=QUALITY)
    data = base64.b64encode(held.getvalue()).decode()
    (height, width), (y, x, high, wide) = made.size, made.inside
    line = "".join(
        f"M{a} {b}h{c - a}" if b == d else f"M{a} {b}v{d - b}" for a, b, c, d in made.edges
    )
    bar = ""
    if first:
        long = width * _bar(pictures.width[row.view]) / pictures.width[row.view]
        bar = (
            f'<rect x="{0.95 * width - long:.1f}" y="{0.91 * height:.1f}" width="{long:.1f}" '
            f'height="{0.03 * height:.1f}" fill="#fff" stroke="#000" stroke-width="0.3"/>'
        )
    where = html.escape(f"{row.shown_repeat}, {row.position_id}")
    return (
        f'<div class="shot"><svg viewBox="0 0 {width:g} {height:g}" role="img">'
        f"<title>{name}, {where}, {LABEL} {getattr(row, LABEL)}: {value}</title>"
        f'<image x="{x}" y="{y}" width="{wide}" height="{high}" preserveAspectRatio="none" '
        f'href="data:image/jpeg;base64,{data}"/><path d="{line}"/>{bar}</svg>{value}</div>'
    )


def _view(pictures: Pictures, view: str, facts: dict[str, str]) -> str:
    """One view of a feature: a block for each repeat, in it a line for each condition; under
    them its ``facts``."""
    shown, blocks = pictures.shown, []
    cells = shown.cells[shown.cells["view"] == view]
    for repeat in shown.repeats:
        lines = []
        for condition, mark in shown.conditions.items():
            mine = (cells["shown_repeat"] == repeat) & (cells["shown_condition"] == condition)
            rows = list(cells[mine].itertuples())
            if not rows:
                continue
            notes = [TEXT.views[mark]] if mark else []
            notes += [TEXT.views["few"].format(n=len(rows))] if rows[0].in_group < TYPICAL else []
            said = f" <span>{html.escape(', '.join(notes))}</span>" if notes else ""
            shots = "".join(_shot(pictures, row, i == 0) for i, row in enumerate(rows))
            lines.append(
                f"<p><strong>{html.escape(str(condition))}</strong>{said}</p>"
                f'<div class="strip">{shots}</div>'
            )
        title = f"Repeat {html.escape(str(repeat))}"
        blocks.append(f"<div><h4>{title}</h4>{''.join(lines)}</div>")
    most = f"max-width: {len(shown.repeats) * 440}px"
    seen = f'<p class="note">{say(TEXT.key, **facts)}</p>' if pictures.width[view] else ""
    return f'<div class="pictures" style="{most}">{"".join(blocks)}</div>{seen}'


def _facts(built: Any, pictures: Pictures, view: str) -> dict[str, str]:
    """What the texts say of one view of a feature: its unit, channel and scale bar."""
    unit = _AXIS_UNITS.get((built.result.setup.units or {}).get(pictures.shown.feature), "")
    return {
        "unit": f" ({unit})" if unit else "",
        "channel": pictures.channel,
        "bar": f"{_bar(pictures.width[view]):g}",
        "unit_bar": "µm" if pictures.calibrated else "pixels",
    }


def _feature(built: Any, pictures: Pictures, paired: bool) -> str:
    """One feature: its two views and the static figures."""
    name = str(pictures.shown.feature)
    panels = [(TEXT.views[v], _view(pictures, v, _facts(built, pictures, v))) for v in VIEWS]
    switch = choice(panels, label=built.words(TEXT.views["label"]))
    stem = "pictures_" + "".join(c if c.isalnum() else "_" for c in name)
    figures = {
        f"{stem}_{view}": (_figure(pictures, view, paired), TEXT.views[view])
        for view in VIEWS
        if pictures.width[view]
    }
    with plt.rc_context({"figure.dpi": 100}):
        saved = printed(figures, built.figures)
    for figure, _ in figures.values():
        plt.close(figure)
    return f"<h3>{html.escape(name)}</h3>{switch}{saved}"


def _legend(built: Any, taken: list[Pictures], paired: bool) -> str:
    """The legend of the section: how the observations were chosen, how to read a picture, and
    the text for a paper of each figure."""
    said, numbers = TEXT.legend, {"n": TYPICAL, **RANGE}
    percentiles = {"black": f"{BLACK:g}", "white": f"{WHITE:g}"}
    chosen = said["rule"], said["typical"], said["range"], said["ties"], TEXT.few
    swatch = '<span class="hm-key" style="background:{}"></span>'
    drawn = legend_line(swatch.format(LINE), say(said["outline"]))
    drawn += legend_line(swatch.format(OUTSIDE), say(said["outside"]))
    read = [said["scale"], *([] if all(p.calibrated for p in taken) else [said["no scale"]])]
    read += [said["channel"], said["paired" if paired else "unpaired"], said["limits"]]
    rules, lines = (
        "".join(f"<p>{say(text, **numbers, **percentiles)}</p>" for text in texts)
        for texts in (chosen, read)
    )
    where, texts = TEXT.paper["within" if paired else "all"], []
    for p, view in [(p, view) for p in taken for view in VIEWS if p.width[view]]:
        given = {**_facts(built, p, view), **percentiles, "where": where, **numbers}
        few = TEXT.few * bool(p.shown.cells["in_group"].min() < TYPICAL)
        parts = [text for text in (TEXT.paper[view], few, TEXT.paper["both"]) if text]
        texts.append(" ".join(say(text, feature=p.shown.feature, **given) for text in parts))
    return legend_box(
        (say(said["question"]), rules), (said["read"], drawn + lines), more=legend_text(*texts)
    )


def _figure(pictures: Pictures, view: str, paired: bool) -> Any:
    """The static figure of one view: a row for each condition, its repeats side by side, named
    once above when the conditions share them (``paired``), else above those of each row."""
    shown = pictures.shown
    cells = shown.cells[shown.cells["view"] == view]
    conditions, repeats = list(shown.conditions), shown.repeats
    held = cells.groupby("shown_condition")["shown_repeat"].agg(set)
    columns = {c: [r for r in repeats if paired or r in held[c]] for c in conditions}
    group, step = TYPICAL + 0.3, (1.28 if paired else 1.55) + 0.28 * (view == "range")
    across, down = max(map(len, columns.values())) * group, len(conditions) * step
    size = min(0.85, 11 / across)
    figure, ax = plt.subplots(figsize=(across * size, down * size))
    ax.set(xlim=(0, across - 0.3), ylim=(down, -0.35), aspect="equal")
    ax.axis("off")
    small = {"fontsize": 7, "va": "top", "ha": "center"}
    for row in cells.itertuples():
        x = columns[row.shown_condition].index(row.shown_repeat) * group + row.order
        y = conditions.index(row.shown_condition) * step
        ax.text(x + 0.48, y + 0.99, _value(row, "\n"), **small)
        if (made := pictures.made[row.Index]) is not None:
            shades = _shades(made, pictures.channel, pictures.limits[row.shown_repeat])
            _placed(ax, made, shades, (x, y))
    long = 0.96 * _bar(pictures.width[view]) / pictures.width[view]
    ax.plot([0.9 - long, 0.9], [0.9, 0.9], color="white", linewidth=2, zorder=4)
    for i, (condition, named) in enumerate(columns.items()):
        ax.text(-0.1, i * step + 0.5, str(condition), fontsize=8, ha="right", va="center")
        for j, repeat in enumerate(named if i == 0 or not paired else []):
            ax.text(j * group, i * step - 0.1, str(repeat), fontsize=8)
    return figure


def _placed(ax: Any, made: Picture, shades: np.ndarray, corner: tuple[float, float]) -> None:
    """Draw one picture in a square of 0.96 at ``corner`` (x, y)."""
    (x, y), (height, width), (top, left, high, wide) = corner, made.size, made.inside
    ax.add_patch(plt.Rectangle((x, y), 0.96, 0.96, color=OUTSIDE, linewidth=0))
    over, up = 0.96 / width, 0.96 / height
    place = (x + left * over, x + (left + wide) * over, y + (top + high) * up, y + top * up)
    shown = {"cmap": "gray", "vmin": 0, "vmax": 255, "interpolation": "nearest", "zorder": 1.5}
    ax.imshow(shades, extent=place, **shown)
    lines: Sequence[Any] = [
        ((x + a * over, y + b * up), (x + c * over, y + d * up)) for a, b, c, d in made.edges
    ]
    ax.add_collection(LineCollection(lines, colors=LINE, linewidths=0.6, zorder=3))


__all__ = ["MOST_BYTES", "PICTURES_CSV", "pictures_card", "written"]
