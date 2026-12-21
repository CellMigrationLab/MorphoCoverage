"""MorphoCoverage's copies of the MorphoBricks core constants equal the core's own values.

MorphoCoverage keeps two constants of the core as literals (its core never imports a MorphoBricks
library). Since owner decision D5 of 21 December 2026 it depends on morphobricks-preprocessing
(the pin of ``pyproject.toml``, which brings morphobricks-normalization), so this test binds them
to the installed preprocessing, always: it no longer skips.
"""

from morphobricks_normalization.records import SINGLE
from morphobricks_preprocessing import FOV_KEY

from morphocoverage._style import SINGLE_LEVEL
from morphocoverage.metadata import MORPHOBRICKS_GROUP_COLUMNS


def test_single_level_is_the_core_single():
    """``"single"``, CellPatcher's and the core's word for a level the folders did not have."""
    assert SINGLE_LEVEL == SINGLE


def test_group_columns_and_fov_identity_are_the_core_fov_key():
    """The three group levels, then ``position_id``: preprocessing's ``FOV_KEY``."""
    assert (*MORPHOBRICKS_GROUP_COLUMNS, "position_id") == tuple(FOV_KEY)
