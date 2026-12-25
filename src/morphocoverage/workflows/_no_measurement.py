"""The columns that say which row it is or where it lies, not what was measured (private).

The one list of such names. No table declares it: ``coverage.json`` gives each feature column its
unit only, and a position is in pixels like a length of an uncalibrated image, so the name decides.

- ``describes_row``: a row's identity, metadata, stage position and patch geometry. The scan never
  offers such a column as a feature.
- ``no_biology``: these and the positions in the image, read on the measurement's own name (what
  follows the last ``__`` of ``DNA__Nuclei__center_mass_x``). ``features = "all"`` and the guided
  session leave them out (owner, 2026-12-25); a feature the user names is always tested.
- ``left_out_words``: what both say of the columns left out.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from .._repeat_groups import REPEAT_GROUP_COLUMN
from .._single_values import READINGS_COLUMN
from .._wording import listing
from ..metadata import (
    MORPHOBRICKS_SHARED_COLUMNS,
    TARGET_COLUMN,
    WITHIN_FOV_METADATA_COLUMNS,
)

# Columns that describe a row rather than measure it; never offered as features.
_METADATA = {
    *MORPHOBRICKS_SHARED_COLUMNS,
    *WITHIN_FOV_METADATA_COLUMNS,
    TARGET_COLUMN,
    REPEAT_GROUP_COLUMN,
    READINGS_COLUMN,
    "label_id",
    "fov_id",
    "source_row",
    "acquisition_order",
    "valid",
    "experiment",
    "plate",
    "well",
    "site",
    "field",
    "frame",
    "index",
}
STAGE = re.compile(r"stage", re.IGNORECASE)
# Where a patch sits in its image and how it was cut, not what it shows: CellPatcher's
# coordinates (y0, center_x, output_height) and fiberfeatures' copies of them (patch_y0,
# patch_raw_x1, patch_center_y, patch_was_clipped).
_PATCH_GEOMETRY = re.compile(
    r"^(?:patch_(?:raw_)?)?(?:[yxz][01]|center_[yxz]|output_(?:height|width))$"
    r"|^patch_(?:height|width|coverage|original_coverage|touches_border|(?:original_|measured_)?"
    r"area_px|clipped_fraction|was_clipped)$",
    re.IGNORECASE,
)
# One coordinate of a place in the image: a word for the place, then the axis (center_x,
# center_mass_intensity_y, bounding_box_minimum_y, Location_MaxIntensity_X). An axis alone is not
# enough, since velocity_x and displacement_x are measured, and so is a distance to a place.
_POSITION = re.compile(
    r"^(?!.*(?:distance|displace|offset|shift|velocity|speed|relative|(?:^|_)(?:from|to)_))"
    r"(?:.*_)?(?:(?:weighted_)?cent(?:er|re|roid)(?:_?(?:of_)?mass)?(?:_?intensity)?"
    r"|position|location|peak|coord(?:inate)?|(?:bbox|(?:bounding_?)?box)(?:_?(?:min|max)(?:imum)?)?"
    r"|max(?:imum)?_?intensity)_[xyz]$|^(?:min|max)(?:imum)?_[xyz]$",
    re.IGNORECASE,
)
# An object's label, the size of the image itself. A bare ``number`` may be a count.
_IN_IMAGE = re.compile(
    r"^(?:object_)?label$|^object_number$|^(?:image|fov|field)_(?:area|height|width)$",
    re.IGNORECASE,
)


def describes_row(name: str) -> bool:
    """Whether a column named ``name`` describes the row rather than measures it."""
    lower = name.lower()
    listed = lower in _METADATA or lower.endswith("_id")
    return listed or bool(STAGE.search(name) or _PATCH_GEOMETRY.match(name))


def no_biology(column: str) -> bool:
    """Whether a feature column is a position, an identifier or the image's own size."""
    measured = column.rpartition("__")[2]
    return describes_row(measured) or bool(_POSITION.match(measured) or _IN_IMAGE.match(measured))


def left_out_words(columns: Sequence[str]) -> str:
    """Why the ``columns`` (``no_biology``) are left out, and every one of them."""
    says = "they say" if len(columns) > 1 else "it says"
    return (
        f"as {says} which object it is or where it lies in the image, not what it is like: "
        f"{listing(list(columns), len(columns))}"
    )
