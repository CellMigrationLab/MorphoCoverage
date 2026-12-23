"""Why count fields, and not only objects? Checks of the sampling unit.

A microscope samples fields of view, not individual objects: the FOV is the
sampling unit and every object of a FOV, an observation, enters together.
Object-count rules, including the published JCB and JCS rules this package
reproduces, assume the objects they count are a random sample of the well.
These checks measure, on a completed acquisition, whether that assumption
holds and what it costs when it does not. They are the foundation of the
report, before its questions (``docs/advanced/report/questions.md``):

- ``fov_variability``: how much FOVs differ, the design effect and the FOVs
  that differ more than random objects would (Foundation);
- ``object_rule_check`` and ``descriptor_spread_check``: the mean-precision rule and the
  JCS Fig. 2A procedure, each run with random objects and with whole FOVs
  (Foundation; OPTIMISE, P5);
- ``unusual_objects`` and ``fov_clustering``: out-of-distribution objects
  against declared reference groups, and whether any labelled state, rare
  ones included, is spread over the FOVs or clustered in a few (REPORT, R4);
- ``condition_contrast``: each condition against the declared control, per
  repeat, with Cohen's d and the JCS effect size computed on objects (as the
  lab's Plot&Stats notebook does) and with the field as the unit, and a
  randomization test that shuffles condition labels over whole technical
  repeats (or a nested well column of ``group_cols``), over whole fields only
  when they are declared independent (``fields_independent``) (REPORT, R7);
- ``unpaired_contrast``: each condition against its control when they come from different
  biological repeats, by Welch's t-test on the repeat means (MorphoBricks-Spec ADR 0017);
  the report runs it with ``Setup(design="unpaired")``;
- ``feature_ranking``: the same tests for every declared feature, gated by
  Benjamini-Hochberg q-values and ranked by |d| as fiberfeatures scores a
  feature set, to choose which features the report plots (REPORT, R7).
- ``feature_discovery``: the ranking the report draws its features by, the
  cell-level gate with the paired test beside it. fiberfeatures scores its
  parameter search with it (its coverage screen) and reads it with
  ``smallest_p`` (the gate's floor), ``paired_test_note`` (why no paired test
  ran) and ``EFFECT_CAP``, ``GATE_ALPHA`` and ``N_PERMUTATIONS``.
- ``score_parameter_trial``: one number per trial of a parameter search, how
  well the trial separates the conditions within the biological repeats
  (neighbour, energy-distance or whole-table score; ``TrialScoreOptions``,
  ``TrialScore``; ``docs/advanced/optimise/parameter_search_scores.md``).
- ``max_over_trials_reference``: the best trial of a search against the best
  score of the same search with the conditions shuffled within the repeats
  (``TrialReference``; no p below ``MIN_ASSIGNMENTS`` distinct assignments;
  same page).

All are retrospective (they use every acquired FOV) and group-local: each
analysis group is assessed on its own data, except that ``object_rule_check``
may normalize by declared control groups and ``unusual_objects`` scores each
group against declared reference groups other than itself.
``retrospective.microscopist_report`` places their summaries in the report.
The results on the committed data, in plain language, are in
``docs/advanced/report/objects_or_fields.md``.
"""

from ._discovery_tests import paired_test_note
from ._label_shuffles import MIN_ASSIGNMENTS
from ._units import smallest_p
from .class_contrast import ClassContrast, class_contrast
from .clustering import FOVClustering, UnusualObjects, fov_clustering, unusual_objects
from .contrast import ConditionContrast, condition_contrast
from .contrast_unpaired import UnpairedContrast, unpaired_contrast
from .discovery import N_PERMUTATIONS, FeatureDiscovery, feature_discovery
from .object_rules import (
    DESCRIPTORS,
    RANDOM_OBJECTS,
    WHOLE_FOVS,
    DescriptorSpreadCheck,
    ObjectRuleCheck,
    descriptor_spread_check,
    object_rule_check,
)
from .populations import Populations, find_populations
from .ranking import EFFECT_CAP, GATE_ALPHA, FeatureRanking, feature_ranking
from .trial_reference import TrialReference, max_over_trials_reference
from .trial_score import TrialScore, TrialScoreOptions, score_parameter_trial
from .variability import FOVVariability, fov_variability

__all__ = [
    "DESCRIPTORS",
    "EFFECT_CAP",
    "GATE_ALPHA",
    "MIN_ASSIGNMENTS",
    "N_PERMUTATIONS",
    "RANDOM_OBJECTS",
    "WHOLE_FOVS",
    "ClassContrast",
    "ConditionContrast",
    "DescriptorSpreadCheck",
    "FOVClustering",
    "FOVVariability",
    "FeatureDiscovery",
    "FeatureRanking",
    "ObjectRuleCheck",
    "Populations",
    "TrialReference",
    "TrialScore",
    "TrialScoreOptions",
    "UnpairedContrast",
    "UnusualObjects",
    "class_contrast",
    "condition_contrast",
    "descriptor_spread_check",
    "feature_discovery",
    "feature_ranking",
    "find_populations",
    "fov_clustering",
    "fov_variability",
    "max_over_trials_reference",
    "object_rule_check",
    "paired_test_note",
    "score_parameter_trial",
    "smallest_p",
    "unpaired_contrast",
    "unusual_objects",
]
