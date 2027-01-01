"""The maps' data of a large dataset, small enough to carry (private; ``_html_maps``).

When a map has more than ``MERGE_ABOVE`` observations, the columns that hold one value for each
observation (``COLUMNS`` and ``z``) are written as whole numbers of 1, 2 or 4 bytes, once for the
maps that share them, and compressed: ``packed`` replaces each by its place in one block, which
``PACK_SCRIPT``'s ``mcUnpack`` reads back before the maps are drawn. Nothing is rounded: a position
with 4 decimals is a whole number of ten-thousandths, and a missing value has its own number.
"""

from __future__ import annotations

import base64
import gzip
import math
from collections.abc import Sequence
from numbers import Real
from typing import Any

import numpy as np

from .answers import overall

# Above this many observations a map is packed, and its dots merged (``_html_map_merge``).
MERGE_ABOVE = 5000
TEXT = overall.TEXT.merged
COLUMNS = ("x", "y", "cond", "labels", "obs", "lid", "pop", "lab", "fov")
PARTS = (1, 100, 10_000)  # whole numbers, the values of features, the positions
MOST = 2**32 - 2  # of 4 bytes, less the number of a missing value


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


def _column(values: Sequence[Any], block: _Block) -> dict[str, Any]:
    """One column's place. A number is written as its whole parts (``per`` to one) above the
    lowest, plus 1: 0 is a missing value. A text, or any column that whole parts do not hold
    exactly, as its place in the list of its ``kinds``."""
    found = _parts(values)
    if found is None:
        kinds: dict[Any, int] = {}
        places = [kinds.setdefault((type(v), v), len(kinds)) for v in values]
        return _column(places, block) | {"kinds": [value for _, value in kinds]}
    per, whole = found
    known = [v for v in whole if v is not None]
    low = min(known, default=0)
    most = max(known, default=0) - low + 1
    numbers = np.array([0 if v is None else v - low + 1 for v in whole], dtype=np.int64)
    kept = numbers.astype(np.min_scalar_type(most)).astype(f"<u{np.min_scalar_type(most).itemsize}")
    place = {"at": block.add(kept), "n": len(values), "type": kept.dtype.str[1:], "low": low}
    return place | ({"per": per} if per > 1 else {})


def _parts(values: Sequence[Any]) -> tuple[int, list[int | None]] | None:
    """``values`` as whole parts and how many make one; None when that would change a value."""
    known = [v for v in values if v is not None]
    if any(isinstance(v, bool) or not isinstance(v, Real) for v in known):
        return None
    if not all(math.isfinite(v) for v in known):
        return None
    for per in PARTS:
        whole = [round(v * per) for v in known]
        if all(w / per == v for w, v in zip(whole, known, strict=True)):
            if whole and max(whole) - min(whole) > MOST:
                return None
            each = iter(whole)
            return per, [None if v is None else next(each) for v in values]
    return None


def _packed_map(held: dict[str, Any], block: _Block) -> dict[str, Any]:
    out = {k: {"packed": _column(v, block)} if k in COLUMNS else v for k, v in held.items()}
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


def merged(markup: str) -> bool:
    """Whether the maps of ``markup`` are packed: near dots of a large one are merged."""
    return '"block":"' in markup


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
  var types = { u1: Uint8Array, u2: Uint16Array, u4: Uint32Array }, read = {};
  function column(p) {
    var key = [p.at, p.n, p.type, p.low, p.per, JSON.stringify(p.kinds || 0)].join('|');
    if (read[key]) return read[key];
    var per = p.per || 1;
    return (read[key] = Array.from(new types[p.type](block, p.at, p.n), function (v) {
      var value = v === 0 ? null : (v - 1 + p.low) / per;
      return p.kinds ? p.kinds[value] : value;
    }));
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

__all__ = ["MERGE_ABOVE", "PACK_SCRIPT", "largest", "merged", "merging", "packed"]
