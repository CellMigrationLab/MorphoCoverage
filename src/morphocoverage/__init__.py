"""MorphoCoverage: FOV-aware phenotypic sampling analysis.

``run_folder`` is the entry on a feature output or a feature table (MorphoBricks-Spec ADR 0007,
``morphocoverage.workflows.entry``); ``check_table`` and ``load_table`` check and load a feature
table from any brick (``morphocoverage.workflows.table_input``). They are loaded on first use,
so ``import morphocoverage`` stays without the report's plotting libraries.
"""

from typing import Any

from ._style import printable_output
from .data_check import DataCheck, Problem, check_tables, validate_input_tables
from .evidence import Availability, Component, Direction, Evidence, Quantity
from .framework import run_strategies
from .integrity import IntegrityResult, integrity_checks
from .objectives import ObjectiveConfig, RareTarget, SamplingObjective
from .online import OnlineSession
from .planes import planes_as_features
from .policies import DecisionPolicy, Effort, EffortPolicy, ThresholdPolicy, redecide
from .results import Decision, StrategyResult
from .schema import ValidatedInput
from .sequential import SequentialResult, evaluate_acquisition_prefixes
from .strategies import (
    DescriptorPlateauEstimator,
    DescriptorPlateauStrategy,
    DescriptorSpreadEstimator,
    DescriptorSpreadStrategy,
    Estimator,
    FixedFOVStrategy,
    FixedObjectStrategy,
    FixedObservationStrategy,
    ObjectCountPlan,
    PlannedObjectCountEstimator,
    PlannedObjectCountStrategy,
    SamplingStrategy,
    ScalarPrecisionEstimator,
    ScalarPrecisionStrategy,
    plan_objects_to_average,
)

# Here, once: every route to a summary imports the package first.
printable_output()
del printable_output

__all__ = [
    "Availability",
    "Component",
    "DataCheck",
    "Decision",
    "DecisionPolicy",
    "DescriptorPlateauEstimator",
    "DescriptorPlateauStrategy",
    "DescriptorSpreadEstimator",
    "DescriptorSpreadStrategy",
    "Direction",
    "Effort",
    "EffortPolicy",
    "Estimator",
    "Evidence",
    "FixedFOVStrategy",
    "FixedObjectStrategy",
    "FixedObservationStrategy",
    "IntegrityResult",
    "ObjectCountPlan",
    "ObjectiveConfig",
    "OnlineSession",
    "PlannedObjectCountEstimator",
    "PlannedObjectCountStrategy",
    "Problem",
    "Quantity",
    "RareTarget",
    "SamplingObjective",
    "SamplingStrategy",
    "ScalarPrecisionEstimator",
    "ScalarPrecisionStrategy",
    "SequentialResult",
    "StrategyResult",
    "ThresholdPolicy",
    "ValidatedInput",
    "check_table",
    "check_tables",
    "evaluate_acquisition_prefixes",
    "integrity_checks",
    "load_table",
    "plan_objects_to_average",
    "planes_as_features",
    "redecide",
    "run_folder",
    "run_strategies",
    "validate_input_tables",
]


def __getattr__(name: str) -> Any:
    """``run_folder``, ``check_table`` and ``load_table``, imported on first use (see the
    module)."""
    if name == "run_folder":
        from .workflows.entry import run_folder

        return run_folder
    if name in ("check_table", "load_table"):
        from .workflows.entry import check_table, load_table

        return {"check_table": check_table, "load_table": load_table}[name]
    raise AttributeError(f"module 'morphocoverage' has no attribute {name!r}")
