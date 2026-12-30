"""The entry's declaration inventory (MorphoBricks-Spec ADR 0007 E5; owner decision of 2
December 2026, B7 Q6): every field of ``Setup``, every parameter of ``run_folder`` and every
flag of the command line is declared or refused, none a hidden default.

Each ``Setup`` field the entry builds is one of four kinds:

- ``SETTING``: a declared setting gives it (``settings``, the keys of ``entry_settings.json``);
  a value is recorded and, when it affects values, part of the identity;
- ``FROM_SETTINGS``: made from declared settings by the guided session's rule (``Answers.setup``:
  the aim's targets, the definition of new), so the settings named are its identity;
- ``FROM_EXPORT``: a fact of the feature output (its tables, their tags, its experiment
  description, the identity columns), recorded as the digests of the files read;
- ``FIXED``: always ``Setup``'s own default (``value``), never a setting: a settings file that
  names it is refused (``ENTRY_SETTING_INVALID``, an unknown key), so it is never ignored. The
  code identity covers it.

``RUN_FOLDER_PARAMETERS`` and ``COMMAND_FLAGS`` say the same of the Python entry's parameters and
the command line's flags: each is a path, the check-only switch or the settings, never a value
that changes a result outside the settings.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

SETTING, FROM_SETTINGS, FROM_EXPORT, FIXED = "setting", "from_settings", "from_export", "fixed"
KINDS = (SETTING, FROM_SETTINGS, FROM_EXPORT, FIXED)
_NOT_GIVEN = object()


@dataclass(frozen=True)
class Inventoried:
    """How the entry gives one ``Setup`` field: its ``kind``, the declared ``settings`` it comes
    from (``<section>.<key>``), the fixed ``value`` (``FIXED`` only) and ``why``."""

    kind: str
    settings: tuple[str, ...]
    why: str
    value: Any = _NOT_GIVEN

    @property
    def fixed(self) -> bool:
        """Whether the entry always uses ``value``."""
        return self.kind == FIXED


def _setting(*keys: str, why: str = "") -> Inventoried:
    return Inventoried(SETTING, keys, why or f"given by {', '.join(keys)}")


def _fixed(value: Any, why: str) -> Inventoried:
    return Inventoried(FIXED, (), why, value)


_RARE = tuple(
    f"rare.{k}"
    for k in (
        "detection_probability",
        "min_fov_occurrences",
        "phenotype",
        "object_prevalence",
        "fov_incidence",
    )
)
_CALIBRATION = ("calibration.fov_counts", "calibration.draws", "calibration.random_state")
_NOT_OFFERED = "not offered by the guided session's answers; a later entry setting if needed"

SETUP_FIELDS = MappingProxyType(
    {
        "readout": _setting("entry.readout"),
        "features": _setting("entry.features"),
        "control": _setting(
            "entry.control",
            why="entry.control, else the experiment description's references (the export)",
        ),
        "normalize": _fixed(None, "the guided report keeps the values as given"),
        "positive": _setting(
            "entry.positive", why="entry.positive, with the guided preset of fields to see"
        ),
        "tolerances": Inventoried(
            FROM_SETTINGS,
            ("entry.aim",),
            "the aim: none for the whole distribution, else Setup's 5% and 2.5%",
        ),
        "fingerprint": Inventoried(
            FROM_SETTINGS,
            ("entry.aim", "entry.fingerprint_tolerance", "entry.features"),
            "the aim's fingerprint criteria within entry.fingerprint_tolerance",
        ),
        "rare": Inventoried(
            SETTING,
            (*_RARE, "entry.rare_label"),
            "[rare] as a whole RareTarget, else the guided preset of entry.rare_label",
        ),
        "rare_label": _setting("entry.rare_label"),
        "novelty": Inventoried(
            FROM_SETTINGS,
            ("entry.new_kinds", "entry.features", *_CALIBRATION),
            "default_novelty(features) with entry.new_kinds or [calibration]",
        ),
        "novelty_target": _fixed(0.05, "Setup's default chance of something new to rule out"),
        "few_fovs": _fixed(None, "Setup's default: two more than the definition's min_other_fovs"),
        "hierarchy": _fixed(None, "derived from the technical_repeat column of the FOV table"),
        "effort_strata": _fixed(None, "one stratum per condition, never pooled silently"),
        "acquisition_order_col": _fixed(None, "the export records no acquisition order"),
        "stage_cols": _fixed(None, "the export records no stage coordinates"),
        "fov_col": Inventoried(FROM_EXPORT, (), "the FOV key's position_id, as the scan finds it"),
        "group_cols": Inventoried(
            FROM_EXPORT,
            (),
            "the FOV key's condition and repeat columns, as the scan finds them, with a feature "
            "table's entry.group_cols beside them",
        ),
        "observation_unit": _setting(
            "entry.observation_unit", why="entry.observation_unit, one of the export's units"
        ),
        "rules": _setting(
            "stopping.rules", why="stopping.rules, else Setup's default (the mean-precision rule)"
        ),
        "watched_rules": _setting(
            "stopping.watched", why="stopping.watched: shown by a live session, unused by a report"
        ),
        "planned_repeats": _setting(
            "stopping.planned_repeats",
            why="stopping.planned_repeats: read by a live session, unused by a report",
        ),
        "min_fovs": _setting(
            "stopping.min_fovs",
            why="stopping.min_fovs, else 5: used by a live session, stated in the page's plan",
        ),
        "random_state": _fixed(0, "Setup's default seed of every random procedure"),
        "n_jobs": _setting("entry.n_jobs", why="entry.n_jobs, an execution setting"),
        "minimum_detection": _fixed(0.9, "Setup's provisional preset, printed in the declaration"),
        "fields_independent": _fixed(False, _NOT_OFFERED),
        "master_control": _setting("entry.master_control"),
        "control_parents": _setting("entry.control_parents"),
        "contrasts": _fixed(None, "the contrast table is made from the controls"),
        "feature_tables": Inventoried(
            FROM_EXPORT, (), "the export's non-explainable tables (coverage.json's tags)"
        ),
        "intensity_features": _fixed((), _NOT_OFFERED),
        "explainable_tables": Inventoried(
            FROM_EXPORT, (), "the export's explainable tables (coverage.json's tags)"
        ),
        "table_models": Inventoried(
            FROM_EXPORT, (), "the model of each table of coverage.json that is a version of one"
        ),
        "scales": _setting("entry.scales"),
        "design": _setting("entry.design"),
        "described": Inventoried(
            FROM_EXPORT, (), "the experiment description of coverage.json's experiment block"
        ),
        "targets": _setting("entry.targets"),
        "sampling_objective": _setting("objective.objective"),
        "calibration": _setting(*_CALIBRATION),
        "unnamed_features": Inventoried(
            FROM_EXPORT, (), "entry.features when it holds every feature of a feature output"
        ),
        "left_out_features": Inventoried(
            FROM_EXPORT, (), "read from the tables: the columns with no usable values"
        ),
        "units": Inventoried(FROM_EXPORT, (), "each feature's unit, as coverage.json names it"),
    }
)

# The settings that are no Setup field: the object set chooses the export's tables; the table's
# keys how a feature table is read (Spec ADR 0007 T2-T6), its digests the input's identity.
OTHER_SETTINGS = MappingProxyType(
    {
        "entry.object_set": "the exported object set read",
        "entry.format": "a feature table's format (else its extension)",
        "entry.fovs": "a feature table's FOV table (else rebuilt from the observations)",
        "entry.columns": "a feature table's columns under other names, renamed",
        "entry.group_cols": "a feature table's columns analysed apart (Setup.group_cols)",
        "entry.select": "a feature table's rows of one value",
    }
)

RUN_FOLDER_PARAMETERS = MappingProxyType(
    {
        "feature_output": "the one required path (a feature output or a feature table)",
        "output": "the output folder (default: next to the input)",
        "check": "check and refuse only; nothing computed or written",
        "settings": "the settings: a file, a mapping or an earlier output",
    }
)

COMMAND_FLAGS = MappingProxyType(
    {
        "run": frozenset(RUN_FOLDER_PARAMETERS.keys() - {"check"} | {"set"}),
        "check": frozenset(RUN_FOLDER_PARAMETERS.keys() - {"check"} | {"set"}),
        "settings": frozenset({"output", "feature_output", "run_folder"}),
    }
)
