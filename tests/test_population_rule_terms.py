"""The rule of a group names each side of a feature once (``_population_rule._fit``)."""

import numpy as np

from morphocoverage.sampling_unit._population_rule import Rule, _fit


def test_two_thresholds_on_one_side_of_a_feature_are_said_once():
    area = np.arange(200.0)[:, None]
    # All far above, every second one between: the tree cuts twice on the same side.
    member = (area[:, 0] > 150) | ((area[:, 0] > 60) & (area[:, 0] % 4 == 0))
    terms = _fit(area, member, ["area"], 0)
    assert terms and len({(feature, side) for feature, side, _ in terms}) == len(terms)
    picked = Rule(terms, 1.0, 1.0).apply(area, ["area"])
    assert picked[151:].all() and not picked[:60].any()
