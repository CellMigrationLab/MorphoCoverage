"""Parts of a ``Setup`` declared on their own (private): the positive control and its
checks, the default definition of new, the objective of the declared targets, the stopping rules
and the outcome criteria.

Shared-private: re-exported by ``workflows.setup``, where they are imported from.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from functools import wraps
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from .._checks import check_seed, is_integer, is_number
from .._control import comparison_label
from .._identity import ambiguous_values
from .._machine import available_cpus, available_memory, workers_start_safely
from .._parallel import (
    ChosenWorkers,
    check_n_jobs,
    choose_workers,
    chosen_workers,
    free_workers,
    start_method,
)
from .._repeat_alias import refuse_repeat_alias
from .._wording import count, rate
from ..calibration import check_calibration
from ..evidence import Component
from ..metadata import CONDITION_COLUMN, REPEAT_COLUMN
from ..objectives import REQUIRED_COMPONENTS, ObjectiveConfig, SamplingObjective
from ..outcomes import RareStateDetected, RelativeMeanError
from ..retrospective.criteria import OutcomeCriterion
from ..schema import OBJECT_LIKE_UNITS, resolve_observation_unit
from ..statistics import SCALES
from ..strategies import ScalarPrecisionStrategy, SupportNoveltyEstimator, SupportNoveltyStrategy
from ..strategies.base import SamplingStrategy
from ..strategies.support_novelty import UPPER_QUANTITY
from ..sufficiency import CalibrationSettings
from ..transforms import RobustStandardize, Standardize

if TYPE_CHECKING:
    from .setup import Setup

# From this many features on, a radius of sqrt(d) links too few objects of a state.
MANY_NOVELTY_FEATURES = 8
# A report on fewer values than this (observations times declared features, a field counting as
# ``FIELD_VALUES`` of them) is done before its workers would have helped, by how they start
# (measured, 3 workers): from one server, or each anew (Windows).
SMALL_TABLE = {"forkserver": 10_000, "spawn": 30_000}
FIELD_VALUES = 100
# What a worker needs of its own, and the copies of the tables it was measured to hold, at most
# (3 on 90,000 observations of 300 features).
WORKER_MEMORY = 200 * 1024**2
COPIES_PER_WORKER = 4


def default_novelty(features: Sequence[str]) -> SupportNoveltyEstimator:
    """The definition of "new" used in ``docs/developer/preliminary_findings.md`` (entries 2, 3, 6).

    Robustly standardized features (``RobustStandardize``: median and MAD, so
    a few extreme objects such as clumps or debris cannot widen the scale and
    hide a new state elsewhere), a radius of ``sqrt(len(features))``, support
    from one other FOV, clusters of at least 3 unsupported objects, 5 FOVs
    before any estimate. It was chosen on idr0028 (development data) with the
    mean and SD, robust since audit 4: call it explicitly, and check it with
    ``representation_control`` on your data.

    A state's observations must be linked by steps of at most ``sqrt(d)``,
    though two of a state varying by one SD per feature sit ``sqrt(2 d)``
    apart: with 8 or more features ``Setup`` warns (reduce the dimension).
    """
    return SupportNoveltyEstimator(float(np.sqrt(len(features))), 1, RobustStandardize(), 5, 3)


@dataclass(frozen=True)
class PositiveControl:
    """A declared positive control, checked against ``Setup.control`` (report question R1).

    ``selector`` picks the positive-control groups by FOV-table values, for
    example ``{"condition": "YAP"}``. ``fovs_seen`` reference FOVs are seen
    before a positive FOV is judged; ``pair_cols`` pairs positive and
    reference FOVs (for example by plate). By default (``None``) they are
    paired within each repeat when the FOV table has a repeat column, so a
    shift between repeats is never read as a detected phenotype;
    ``pair_cols=()`` pools every repeat, as explicitly asked, and the
    declaration and the report say so. ``planted_objects`` also plants that
    many positive objects into reference FOVs.
    """

    selector: Mapping[str, Any]
    fovs_seen: int
    pair_cols: tuple[str, ...] | None = None
    planted_objects: int | None = None
    draws: int = 20

    def __post_init__(self) -> None:
        if self.pair_cols is not None:
            if isinstance(self.pair_cols, str):
                raise TypeError("pair_cols must be a sequence of column names, not a string")
            object.__setattr__(self, "pair_cols", tuple(self.pair_cols))
        refuse_repeat_alias(selector=self.selector, pair_cols=self.pair_cols)

    def resolved_pair_cols(self, fovs: pd.DataFrame) -> tuple[str, ...]:
        """``pair_cols`` as declared; by default the repeat column when the FOV table has one."""
        if self.pair_cols is not None:
            return self.pair_cols
        return (REPEAT_COLUMN,) if REPEAT_COLUMN in fovs.columns else ()


def check_positive(setup: Setup) -> None:
    """A positive control is a ``PositiveControl``, checked against the control with the
    definition of new: refused otherwise, with what to declare."""
    if setup.positive is None:
        return
    if not isinstance(setup.positive, PositiveControl):
        raise TypeError("positive must be a PositiveControl")
    if setup.reference_control is None:
        raise ValueError("a positive control is checked against the control: declare both")
    if setup.novelty is None:
        raise ValueError(
            "a positive control is judged with the definition of new: declare novelty "
            "(and features), or leave the positive control out"
        )
    # Fewer seen fields than the definition of new needs: no field is ever judged (F10).
    novelty, seen = setup.novelty, setup.positive.fovs_seen
    needed = max(novelty.min_fovs, novelty.min_other_fovs)
    if is_integer(seen) and seen < needed:
        name = "min_fovs" if novelty.min_fovs >= novelty.min_other_fovs else "min_other_fovs"
        raise ValueError(
            f"the positive control is judged after fovs_seen={seen} reference fields, but the "
            f"definition of new judges a field only after {needed} (its {name}): declare "
            f"fovs_seen={needed} or more"
        )


def check_scales(setup: Setup) -> None:
    """``scales`` (plan v2, owner, 2026-10-06): a mapping of explainable features to
    ``"ratio"`` (the paired test across repeats on the log ratio to the control) or
    ``"difference"``, stored as a dict; a feature not declared keeps the automatic rule
    (``statistics.log_scale``). A name that is no declared explainable column is refused once
    the columns are known (``features`` declared, or the explainable tables attached);
    a ratio on a value that is not positive is refused where the values are read."""
    if setup.scales is None:
        return
    if not isinstance(setup.scales, Mapping):
        raise TypeError("scales must map feature names to 'ratio' or 'difference'")
    object.__setattr__(setup, "scales", dict(setup.scales))
    for feature, scale in setup.scales.items():
        if not isinstance(feature, str) or scale not in SCALES:
            raise ValueError(
                f"scales must map feature names to 'ratio' or 'difference', not "
                f"{feature!r}: {scale!r}"
            )
    tables = setup.explainable_tables
    if setup.features or tables is not None:
        known = {*setup.columns, *(c for columns in (tables or {}).values() for c in columns)}
        unknown = sorted(set(setup.scales) - known)
        if unknown:
            raise ValueError(
                f"scales names {unknown[:3]}, not declared explainable features: a scale is "
                "declared for the features tested one by one (readout, features)"
            )


def check_presets(setup: Setup) -> None:
    """The novelty target, the detection preset and the computational settings."""
    target = setup.novelty_target
    if target is not None and (not is_number(target) or not 0 < float(target) < 1):
        raise ValueError("novelty_target must be a probability between 0 and 1, or None")
    if target is not None:
        object.__setattr__(setup, "novelty_target", float(target))
    detection = setup.minimum_detection
    if not is_number(detection) or not 0 < float(detection) <= 1:
        raise ValueError("minimum_detection must be a share in (0, 1], such as 0.9")
    object.__setattr__(setup, "minimum_detection", float(detection))
    object.__setattr__(setup, "random_state", check_seed(setup.random_state))
    if not is_integer(setup.n_jobs) or setup.n_jobs != 0:  # 0: chosen where it is used
        check_n_jobs(setup.n_jobs)
    object.__setattr__(setup, "n_jobs", int(setup.n_jobs))


def report_jobs(setup: Setup) -> int:
    """The worker processes of a report's step: ``Setup.n_jobs`` when given, else those chosen
    for the report under way (``own_workers``), one outside a report; less one while a step
    runs beside the others (``_parallel.one_beside``)."""
    if setup.n_jobs != 0:
        return free_workers(check_n_jobs(setup.n_jobs))
    chosen = chosen_workers()
    return 1 if chosen is None else free_workers(chosen.n_jobs)


def workers_for(
    setup: Setup, objects: pd.DataFrame, fovs: pd.DataFrame, *tables: pd.DataFrame
) -> int:
    """The worker processes of a report on ``objects`` and ``fovs`` with other feature
    ``tables``: ``Setup.n_jobs`` when given, else every CPU but one, left for the user's other
    work, and no more than the memory available holds copies of the tables; one process where
    workers cannot start safely, and for a small table."""
    if setup.n_jobs != 0:
        return check_n_jobs(setup.n_jobs)
    values = len(objects) * len(setup.columns) + FIELD_VALUES * len(fovs)
    if values < SMALL_TABLE[start_method()] or not workers_start_safely(setup):
        return 1
    # ``deep`` counts the letters of text columns, often ten times their references' size.
    size = sum(int(table.memory_usage(deep=True).sum()) for table in (objects, fovs, *tables))
    fit = available_memory() // (WORKER_MEMORY + COPIES_PER_WORKER * size)
    return check_n_jobs(max(1, min(available_cpus() - 1, fit)))


@contextmanager
def own_workers(
    setup: Setup, objects: pd.DataFrame, fovs: pd.DataFrame, *tables: pd.DataFrame
) -> Iterator[ChosenWorkers]:
    """A report's worker processes (``workers_for``), chosen once for the whole of it; those of
    the run around it when it chose them already."""
    chosen = chosen_workers()
    if chosen is not None:
        yield chosen
    elif setup.n_jobs != 0:
        yield ChosenWorkers(check_n_jobs(setup.n_jobs))
    else:
        with choose_workers(workers_for(setup, objects, fovs, *tables)) as chosen:
            yield chosen


def with_own_workers(run: Callable[..., Any]) -> Callable[..., Any]:
    """``run(objects, fovs, setup, ...)`` with the report's worker processes chosen first."""

    @wraps(run)
    def chosen(
        objects: pd.DataFrame, fovs: pd.DataFrame, setup: Setup, *args: Any, **kwargs: Any
    ) -> Any:
        others = kwargs.get("feature_tables")
        others = others.values() if isinstance(others, Mapping) else ()
        tables = [part for table in others for part in (table if type(table) is tuple else [table])]
        tables = [table for table in tables if isinstance(table, pd.DataFrame)]
        if not (isinstance(objects, pd.DataFrame) and isinstance(fovs, pd.DataFrame)):
            return run(objects, fovs, setup, *args, **kwargs)  # refused there, in its words
        with own_workers(setup, objects, fovs, *tables):
            return run(objects, fovs, setup, *args, **kwargs)

    return chosen


def planning_jobs(setup: Setup) -> int:
    """The worker processes of ``optimise`` and ``benchmark``: ``Setup.n_jobs`` when given, else
    one, since a benchmark's times are results and its rules may come from a notebook."""
    return check_n_jobs(setup.n_jobs or 1)


class NoveltyDimensionWarning(UserWarning):
    """A standardization alone defines "new" on many features, so states may be missed."""


def many_novelty_features(setup: Setup) -> bool:
    """Whether a standardization alone defines "new" on many features (P6-3)."""
    if setup.novelty is None or len(setup.features) < MANY_NOVELTY_FEATURES:
        return False
    return isinstance(setup.novelty.transform, (Standardize, RobustStandardize))


@contextmanager
def many_features_said() -> Iterator[None]:
    """Without ``NoveltyDimensionWarning``: a Setup made from answers has said it once, and
    the steps of a report make that Setup again."""
    with warnings.catch_warnings():
        # fallback: said by from_answers, in words the answers can act on
        warnings.simplefilter("ignore", NoveltyDimensionWarning)
        yield


def from_answers(make: Callable[..., Setup], *args: Any, **fields: Any) -> Setup:
    """``make(*args, **fields)``, the Setup of a session's answers or an entry's settings,
    which take features and no transform: on many features it says what they can change."""
    with many_features_said():
        setup = make(*args, **fields)
    if many_novelty_features(setup):
        warnings.warn(
            f"With {len(setup.features)} features, small groups of unusual {setup.unit_words} "
            "are often missed; choose fewer features.",
            NoveltyDimensionWarning,
            stacklevel=3,
        )
    return setup


def warn_novelty_dimension(setup: Setup) -> None:
    """Warn when a standardization alone defines "new" on many features (P6-3)."""
    d = len(setup.features)
    novelty = setup.novelty
    if many_novelty_features(setup):
        warnings.warn(
            f"novelty is judged on {d} standardized features at distance "
            f"{novelty.epsilon:g}, but two observations of a state varying by one SD per "
            f"feature sit about {np.sqrt(2 * d):.1f} apart, so small, ordinarily variable "
            "states are often missed: reduce the dimension (Chain([RobustStandardize(), "
            "PCA(k)])) or declare fewer features",
            NoveltyDimensionWarning,
            stacklevel=3,
        )


def check_embedding_only(setup: Setup) -> None:
    """An embedding-only Setup (``readout=None``, owner 2026-10-06) declares no explainable
    feature, nothing to normalise and no intensity: refused otherwise, with what to do."""
    if setup.readout is not None:
        return
    if setup.features:
        raise ValueError(
            "features are explainable features, read one by one: declare the readout among "
            "them (readout=None declares none, for a report on the other feature tables alone)"
        )
    if setup.intensity_features:
        raise ValueError("intensity_features are explainable features: readout=None has none")


def check_few_fovs(setup: Setup) -> None:
    """``few_fovs``: an integer above the definition of new's ``min_other_fovs``."""
    if setup.few_fovs is None:
        return
    if setup.novelty is None:
        raise ValueError("few_fovs counts states under the definition of new: declare novelty")
    if not is_integer(setup.few_fovs):
        raise TypeError("few_fovs must be an integer number of fields")
    object.__setattr__(setup, "few_fovs", int(setup.few_fovs))
    if setup.few_fovs <= setup.novelty.min_other_fovs:
        raise ValueError(
            f"few_fovs ({setup.few_fovs}) must exceed the definition of new's min_other_fovs "
            f"({setup.novelty.min_other_fovs}): a state seen in that many other fields is "
            "already not new"
        )


def check_experiment(setup: Setup) -> None:
    """``experiment`` is ``None``, a column name, or a mapping condition -> experiment (kept
    as a dict); anything else is refused (audit 10, owner, 2026-10-06)."""
    value = setup.experiment
    if value is None or (isinstance(value, str) and value):
        return
    if not isinstance(value, Mapping) or not value:
        raise TypeError(
            "experiment must be a FOV-table column naming each condition's experiment, or a "
            "mapping condition -> experiment, such as {'THBS5': 'untransfected'}"
        )
    _one_type_each(value.values())
    object.__setattr__(setup, "experiment", dict(value))


def _one_type_each(experiments: Iterable[Any]) -> None:
    """Refuse declared experiments that are different values but equal as numbers (``True``
    and ``1``), which would silently share one correction family (#283)."""
    for same in ambiguous_values(list(experiments)):
        shown = " and ".join(f"{v!r} ({type(v).__name__})" for v in same)
        raise ValueError(f"experiment holds {shown}, equal as numbers: write each as text")


def experiment_families(setup: Setup, fovs: pd.DataFrame) -> dict[Any, Any] | None:
    """Each condition's declared experiment (``Setup.experiment``), ``None`` without one: the
    mapping as declared, or the FOV table's column, one experiment per condition (a control
    serving several experiments is left out: a test belongs to its condition's)."""
    value = setup.experiment
    if value is None:
        return None
    if isinstance(value, Mapping):
        return _with_labels(dict(value), setup)
    if value not in fovs.columns:
        raise ValueError(
            f"experiment names {value!r}, which is not a column of the FOV table: name the "
            "column holding each condition's experiment, or pass a mapping condition -> "
            "experiment"
        )
    pairs = fovs[[CONDITION_COLUMN, value]].dropna().drop_duplicates()
    _one_type_each(fovs[value].dropna().tolist())
    counts = pairs[CONDITION_COLUMN].value_counts()
    controls = set((setup.own_references or {}).values())
    controls |= {(setup.single_control or {}).get(CONDITION_COLUMN)}
    several = [c for c in counts.index[counts > 1] if c not in controls]
    if several:
        raise ValueError(
            f"experiment: {several[:3]} hold several values of {value!r}; a condition other "
            "than a control belongs to one experiment"
        )
    multiple = set(counts.index[counts > 1])
    found = dict(zip(pairs[CONDITION_COLUMN], pairs[value], strict=True))
    return _with_labels({c: e for c, e in found.items() if c not in multiple}, setup)


def _with_labels(families: dict[Any, Any], setup: Setup) -> dict[Any, Any]:
    """``families`` with each comparison's label (``THBS5_SiFBN2 vs THBS5_SiNC``) mapped to
    its condition's experiment, as the tests name the rows of several controls."""
    for condition, reference in setup.comparisons or ():
        if condition in families:
            families.setdefault(comparison_label(condition, reference), families[condition])
    return families


def setup_objective(setup: Setup) -> ObjectiveConfig:
    """The objective whose components are the declared targets (``Setup.objective``).

    The population summary whenever the readout's mean is a target; a fingerprint adds
    the distribution component, a rare target the rare component; with none of them, no
    component (``no_target``: nothing decides a stop). The live decision and every replay
    run under it, so a rule that has no evidence about a declared target cannot alone say
    stop, and a target no rule decides stays ``unsupported`` in the decision view rather
    than being assumed adequate. A declared ``sampling_objective`` is the objective in its
    place, its rare component ``rare``.
    """
    if setup.sampling_objective is not None:
        chosen = SamplingObjective(setup.sampling_objective)
        rare = setup.rare if Component.RARE in REQUIRED_COMPONENTS[chosen] else None
        return ObjectiveConfig(chosen, rare=rare)
    if not setup.mean_target:  # no mean: the fingerprint and the rare phenotype only
        if setup.rare is None and not setup.fingerprint:
            # No target at all: no component, nothing decides a stop (audit 10, owner,
            # 2026-10-06; before, a fingerprint was required that nobody declared).
            return ObjectiveConfig(SamplingObjective.NO_TARGET)
        if setup.rare is None:
            return ObjectiveConfig(SamplingObjective.DISTRIBUTION)
        if setup.fingerprint:  # owner, 2026-10-06 (audit 8): no population component
            return ObjectiveConfig(SamplingObjective.DISTRIBUTION_RARE, rare=setup.rare)
        return ObjectiveConfig(SamplingObjective.RARE_DISCOVERY, rare=setup.rare)
    if setup.rare is not None and setup.fingerprint:
        return ObjectiveConfig(SamplingObjective.ALL, rare=setup.rare)
    if setup.rare is not None:
        return ObjectiveConfig(SamplingObjective.BALANCED, rare=setup.rare)
    if setup.fingerprint:
        return ObjectiveConfig(SamplingObjective.PHENOTYPE)
    return ObjectiveConfig(SamplingObjective.POPULATION)


def check_objective_and_calibration(setup: Setup) -> None:
    """Store ``sampling_objective`` as a ``SamplingObjective`` and refuse one that is not, or
    whose rare component has no ``rare`` target; refuse ``calibration`` that is not
    ``CalibrationSettings``, or without ``novelty`` to check."""
    if setup.sampling_objective is not None:
        try:
            chosen = SamplingObjective(setup.sampling_objective)
        except ValueError:
            allowed = [o.value for o in SamplingObjective]
            raise ValueError(
                f"sampling_objective {setup.sampling_objective!r} is not one of {allowed}"
            ) from None
        object.__setattr__(setup, "sampling_objective", chosen)
        if Component.RARE in REQUIRED_COMPONENTS[chosen] and setup.rare is None:
            raise ValueError(
                f"sampling_objective {chosen.value!r} has a rare component: declare rare too"
            )
    if setup.calibration is None:
        return
    if not isinstance(setup.calibration, CalibrationSettings):
        raise TypeError("calibration must be CalibrationSettings")
    if setup.novelty is None:
        raise ValueError(
            "calibration checks the next-field prediction, which needs a definition of new: "
            "declare novelty (or features with a fingerprint or a positive control)"
        )
    check_calibration(setup.novelty, setup.calibration)


def judged_criteria(setup: Setup) -> list[OutcomeCriterion]:
    """``Setup.criteria``, where it is described."""
    criteria = [
        OutcomeCriterion(
            RelativeMeanError(setup.readout),
            tolerance,
            "lower_is_better",
            f"the mean of {setup.readout} within {rate(tolerance)}",
        )
        for tolerance in (setup.tolerances if setup.mean_target else ())
    ]
    criteria += list(setup.fingerprint)
    if setup.rare is not None and setup.rare_label is not None:
        fields = setup.rare.min_fov_occurrences
        criteria.append(
            OutcomeCriterion(
                RareStateDetected(setup.rare_label, fields),
                1.0,
                "higher_is_better",
                f"{setup.rare_label} seen in at least {count(fields, 'field')}",
            )
        )
    return criteria


def novelty_bound_rule(setup: Setup) -> SupportNoveltyStrategy | None:
    """``Setup.novelty_rule``, where it is described."""
    if setup.novelty is None or setup.novelty_target is None:
        return None
    novelty = setup.novelty
    return SupportNoveltyStrategy(
        novelty.epsilon,
        setup.novelty_target,
        novelty.min_other_fovs,
        novelty.transform,
        novelty.min_fovs,
        novelty.min_novel_observations,
        UPPER_QUANTITY,
        novelty.confidence,
    )


def resolved_rules(setup: Setup) -> tuple[SamplingStrategy, ...]:
    """``Setup.stopping_rules``, where it is described."""
    if setup.rules is not None:
        return setup.rules
    if not setup.mean_target:  # the mean-precision rules read the readout's tolerance
        return ()
    target = setup.tolerances[0]
    per_fov = ScalarPrecisionStrategy(setup.readout, target, "fov", "upper_95")
    if resolve_observation_unit(setup.observation_unit)[0] not in OBJECT_LIKE_UNITS:
        return (per_fov,)
    return (ScalarPrecisionStrategy(setup.readout, target, "object", "upper_95"), per_fov)
