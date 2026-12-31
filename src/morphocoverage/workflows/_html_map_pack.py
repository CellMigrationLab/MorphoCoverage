"""The maps' data of a large dataset, small enough to carry (private; ``_html_maps``).

Above ``MERGE_ABOVE`` observations a map's columns (one value per observation) are written as
numbers of 1, 2 or 4 bytes, once for the maps that share them, and compressed: ``packed`` replaces
each by its place in one block, which ``PACK_SCRIPT``'s ``mcUnpack`` reads back before the maps are
drawn. Every observation is still in the page; a position and a standardised value keep one part in
65,000 of their range.
"""

from __future__ import annotations

import base64
import gzip
import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from .answers import overall

# Above this many observations a map is packed, and its dots merged (``_html_map_merge``).
MERGE_ABOVE = 5000
TEXT = overall.TEXT.merged
STEPS = 65534  # of a range; the last 2-byte number is a missing value


class _Block:
    """The columns written so far, each once, and where each is."""

    def __init__(self) -> None:
        self.parts: list[bytes] = []
        self.size = 0
        self.held: dict[bytes, int] = {}

    def add(self, values: np.ndarray) -> int:
        """Where ``values`` start, aligned to 4 bytes."""
        written = values.tobytes()
        written += b"\0" * (-len(written) % 4)
        if written not in self.held:
            self.held[written] = self.size
            self.parts.append(written)
            self.size += len(written)
        return self.held[written]


def _whole(values: Sequence[Any]) -> bool:
    return all(isinstance(v, int | np.integer) and v is not None for v in values)


def _column(values: Sequence[Any], block: _Block) -> dict[str, Any]:
    """One column's place: whole numbers less their minimum, texts as numbers in the list of their
    kinds, other numbers in ``STEPS`` steps of their range."""
    n = len(values)
    if any(isinstance(v, str) for v in values):
        kinds = {v: i for i, v in enumerate(dict.fromkeys(values))}
        place = _column([kinds[v] for v in values], block)
        return place | {"kinds": list(kinds)}
    if _whole(values):
        numbers = np.asarray(values, dtype=np.int64)
        low = int(numbers.min())
        size = np.min_scalar_type(int(numbers.max()) - low)
        kept = (numbers - low).astype(size if size.itemsize <= 4 else np.float64)
        return {"at": block.add(kept), "n": n, "type": kept.dtype.str[1:], "low": low}
    numbers = np.array([math.nan if v is None else v for v in values], dtype=float)
    known = numbers[~np.isnan(numbers)]
    low, high = (float(known.min()), float(known.max())) if len(known) else (0.0, 0.0)
    step = (high - low) / STEPS or 1.0
    steps = np.where(np.isnan(numbers), STEPS + 1, np.round((numbers - low) / step))
    return {"at": block.add(steps.astype("<u2")), "n": n, "type": "u2", "low": low, "step": step}


def _packed_map(held: dict[str, Any], block: _Block) -> dict[str, Any]:
    n = len(held["x"])
    out = dict(held)
    for name, values in held.items():
        if isinstance(values, list) and len(values) == n and name not in ("fields", "field_cols"):
            out[name] = {"packed": _column(values, block)}
    if "z" in held:
        out["z"] = {f: {"packed": _column(v, block)} for f, v in held["z"].items()}
    return out


def _over_maps(sets: Any, act: Any) -> Any:
    """``sets`` with ``act`` done to each map in it."""
    if sets is None or "x" in sets:
        return sets and act(sets)
    return {name: _over_maps(held, act) for name, held in sets.items()}


def largest(sets: Any) -> int:
    """The observations of the largest map."""
    counts = [0]
    _over_maps(sets, lambda held: counts.append(len(held["x"])))
    return max(counts)


def packed(data: dict[str, Any]) -> dict[str, Any]:
    """``data`` with its maps' columns in one compressed block; as given when no map has more than
    ``MERGE_ABOVE`` observations."""
    if largest(data["sets"]) <= MERGE_ABOVE:
        return data
    block = _Block()
    sets = _over_maps(data["sets"], lambda held: _packed_map(held, block))
    written = gzip.compress(b"".join(block.parts), 9, mtime=0)
    return data | {"sets": sets, "block": base64.b64encode(written).decode("ascii")}


def merging(setup: Any) -> dict[str, Any]:
    """What the page's script needs to merge near dots: above how many observations, and what the
    map then says; the script gives the numbers (``{n}``, ``{dots}``)."""
    said = {}
    for name, text in TEXT.items():
        words = text.replace("{one}", setup.unit_word)
        said[name] = words.replace("{many}", setup.unit_words)
    return {"merge_above": MERGE_ABOVE, "merged_words": said}


# ``mcUnpack``: puts the columns back in the maps' data.
PACK_SCRIPT = r"""
window.mcUnpack = async function (data) {
  var bytes = Uint8Array.from(atob(data.block), function (c) { return c.charCodeAt(0); });
  var block = await new Response(new Blob([bytes]).stream()
    .pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
  var types = { u1: Uint8Array, u2: Uint16Array, u4: Uint32Array, f8: Float64Array }, read = {};
  function column(p) {
    var key = [p.at, p.type, p.low, p.step, p.kinds ? p.kinds.join('\n') : ''].join('|');
    if (read[key]) return read[key];
    // A copy: an 8-byte number may start at any multiple of 4.
    var size = types[p.type].BYTES_PER_ELEMENT;
    var held = new types[p.type](block.slice(p.at, p.at + p.n * size));
    return (read[key] = Array.from(held, p.step === undefined ? function (v) {
      return p.kinds ? p.kinds[v + p.low] : v + p.low;
    } : function (v) { return v === 65535 ? null : p.low + v * p.step; }));
  }
  (function walk(held) {
    Object.keys(held).forEach(function (name) {
      var one = held[name];
      if (!one || typeof one !== 'object' || Array.isArray(one)) return;
      if (one.packed) held[name] = column(one.packed); else walk(one);
    });
  })(data.sets);
};
"""

__all__ = ["MERGE_ABOVE", "PACK_SCRIPT", "largest", "merging", "packed"]
