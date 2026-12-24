"""The settings that stood in ``[common]`` and ``[table]`` until 0.3, and their place now.

MorphoBricks-Spec ADR 0013 and its amendment of 16 December 2026: every key of the run on a
feature output or a feature table is an entry key, in ``[entry]`` under the same name: the
object set, the guided session's answers, ``design`` (ADR 0017), ``n_jobs`` and the five keys
that say how to read a feature table. ``[common]`` holds the keys several bricks' entries share
(``channel_ids``, ``device``, ``keep_border_objects``), none of which MorphoCoverage takes, so it
is empty: a key there that never was MorphoCoverage's is left to the settings' own check.
``[objective]``, ``[rare]`` and ``[calibration]`` stay. An old name is refused, and an earlier
output's record read under today's names, by preprocessing's ``MovedSettings``
(:data:`OLD_SETTINGS`); an output of 0.3 or earlier recorded every key its run read, but
``design`` before ADR 0017: its run was paired, the Spec's default the entry fills in.
"""

from __future__ import annotations

from collections.abc import Mapping

from morphobricks_preprocessing import MovedSettings

COMMON, TABLE, ENTRY = "common", "table", "entry"
COMMON_KEYS = (
    "object_set",
    "aim",
    "features",
    "readout",
    "observation_unit",
    "control",
    "control_parents",
    "master_control",
    "positive",
    "fingerprint_tolerance",
    "rare_label",
    "scales",
    "experiment",
    "design",
    "targets",
    "n_jobs",
)
"""The keys of ``[common]`` until 0.3, each in ``[entry]`` now."""
TABLE_KEYS = ("format", "fovs", "columns", "group_cols", "select")
"""The keys of ``[table]`` until 0.3, each in ``[entry]`` now."""
MOVED: Mapping[str, str] = {
    **{f"{COMMON}.{key}": f"{ENTRY}.{key}" for key in COMMON_KEYS},
    **{f"{TABLE}.{key}": f"{ENTRY}.{key}" for key in TABLE_KEYS},
}
"""Each old ``common.<key>`` and ``table.<key>`` and its new place."""
OLD_SETTINGS = MovedSettings(
    MOVED,
    hint="`morphocoverage settings -o FILE --feature-output OUTPUT` writes a new file to fill.",
    kept=(COMMON,),
)
