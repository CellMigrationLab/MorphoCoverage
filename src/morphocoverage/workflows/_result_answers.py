"""The answers for each feature and condition, in one table (private; ``retrospective``, the page
and the text report; owner decisions 53 to 56, 27 December 2026).

One feature and one condition against its own control have one row in ``ResultAnswers.table``:
how large the difference is, how far it would move with other fields of the same wells ("Did I
image enough?"), what the repeats show together, and what to add. The rules are in
``sampling_unit.result_rules`` and the movement in ``contrast_sampling`` (``fields_se``); a page or
a text reads the words here and never decides again.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from .._frozen import owned
from .._statistics_roles import DIFFERS
from ..sampling_unit import result_rules as rules

# The CSV of the page: ``ResultAnswers.table``.
ANSWERS_CSV = "results_and_advice.csv"
# What the CSV calls the mean of the d of each repeat, beside the ``d`` of the page.
CSV_NAMES = {"difference": "mean_of_the_d_of_each_repeat"}
# Its words for a result of different donors, never called reproducible (owner, 16 December 2026).
DONOR_RESULTS = {rules.REPRODUCIBLE: DIFFERS, rules.NOT_REPRODUCIBLE: "not shown to differ"}
# The columns of ``ResultAnswers.table`` and of ``ResultAnswers.repeats``, held also when empty.
TABLE_COLUMNS = [
    "feature", "kind", "condition", "control", "compared", "donors", "control_donors", "repeats",
    "repeats_judged", "difference", "d", "p", "candidate",
    "moves_by", "moves_by_expected", "stable_limit", "stable_now", "stable", "close_to_limit",
    "imaged", "imaged_reason", "fields_per_well", "fields_needed", "wells", "one_well",
    "result", "change", "seen", "higher", "lower", "same_direction", "same_way", "large_ruled_out",
    "advice", "repeats_needed", "more_repeats", "repeats_guide", "follow", "follow_first",
]  # fmt: skip
REPEAT_COLUMNS = [
    "feature", "kind", "condition", "control", "repeat", "difference", "low", "high", "shows",
    "wells_differ", "same_mean", "few_fields", "fields", "control_fields", "wells", "control_wells",
    "fields_per_well", "fields_se", "moves_by",
]  # fmt: skip


@owned("table", "repeats", "needs", "settings")
@dataclass(frozen=True)
class ResultAnswers:
    """What the report says of each result (``report.results["answers"]``). SD: the pooled SD of
    the observations of the condition and of its control in one repeat (Cohen's d).

    ``table``, one row per feature (or whole feature table) and condition:

    - ``feature`` (str), ``kind`` (str: ``"feature"``, ``"image embedding"``), ``condition``,
      ``control``;
    - ``compared`` (str): whether it can be compared with its control (``result_rules.compared``),
      the one rule of every section; ``donors``, ``control_donors`` (int): with different donors
      on each side, how many; else 0;
    - ``repeats`` (int): the repeats that hold both; ``repeats_judged`` (int): those with at
      least 5 fields on both sides, which ``moves_by`` and ``difference`` read;
    - ``difference`` (float, SD): the mean over the repeats, with its sign; for a whole table the
      size of the shift along its own direction;
    - ``d`` (float, SD): Cohen's d over all observations, the one of the page and of the
      exploratory test; NaN when that test was not run and for a whole table;
    - ``p`` (float): of the test across repeats (or for different donors), not corrected; NaN
      when it was not run; ``candidate`` (bool): whether the randomization test makes it one,
      None when it was not run;
    - ``moves_by`` (float, SD): how far it moves with other fields of the same wells (half the
      width of the 95% range), with the repeats of now; ``moves_by_expected``: the same with 3
      repeats like these (equal to ``moves_by`` from 3 repeats on);
    - ``stable_limit`` (float, SD): 0.2, or 20% of the difference when that is more;
      ``stable_now``, ``stable`` (bool): ``moves_by``, ``moves_by_expected`` within it;
      ``close_to_limit`` (bool): less than 10% away from it;
    - ``imaged`` (str): the answer to "Did I image enough?", from ``moves_by_expected``: one of
      ``"enough"``, ``"enough fields, wells unknown"``, ``"exact size uncertain"`` (not stable,
      but reproducible), ``"not enough"``, ``"not judged"``; ``imaged_reason`` (str): why it is
      not judged, else empty;
    - ``fields_per_well`` (float): imaged now, the mean (in all, when no well is named);
      ``fields_needed`` (float): in each well, for a stable result; ``inf`` when more than 4
      times the fields of now;
    - ``wells`` (int): the fewest wells on a side of a repeat; 0 when no well is named;
      ``one_well`` (str): the condition or the control that had only one, else empty;
    - ``result`` (str): ``"reproducible"``, ``"the repeats go in different directions"`` (opposite
      directions), ``"the size differs between repeats"``, ``"seen"`` (in
      ``seen`` of ``repeats_judged`` repeats), ``"not seen"``, ``"not reproducible"`` (tested, no
      repeat can be judged alone), ``"not known"``; ``change`` (str): the condition against its
      control as the test across repeats compares them, ``×1.25`` or a difference;
    - ``seen``, ``higher``, ``lower`` (int): the repeats that show it, and in which direction;
      ``same_direction`` (bool): the repeat means all go the same way, seen or not;
      ``same_way`` (int): the repeats whose mean goes the way of the difference;
    - ``large_ruled_out`` (bool): every repeat's 95% range stays within -0.8 to +0.8 SD;
    - ``advice`` (str): one or more of ``ADVICE`` joined with ``"; "``, the first one first;
    - ``repeats_needed`` (float): in all, every feature tested together (the plan of the
      repeats); NaN when it cannot be calculated, ``inf`` beyond 30; ``more_repeats`` (float):
      to add; both only from 3 repeats on; ``repeats_guide`` (str): after 2 repeats
      ``"3 to 6"`` or ``"more than 6"``, after 1 ``"at least 3"``, else empty;
    - ``follow`` (str): with 1 or 2 repeats ``"follow first"``, ``"follow"``, ``"look again"`` or
      ``"almost no difference so far"``, else empty; ``follow_first`` (bool): the first.

    ``repeats``, one row per feature, condition and repeat: ``feature``, ``kind``, ``condition``,
    ``control``, ``repeat``, ``difference``, ``low``, ``high`` (SD, the 95% range, not rounded),
    ``shows`` (``"higher"``, ``"lower"``, ``"almost no difference"``, ``"not sure"``, ``"not
    judged"``), ``wells_differ`` (bool: more fields would not settle it), ``fields``,
    ``control_fields``, ``wells``, ``control_wells`` (int), ``fields_per_well``, ``fields_se``
    (SD), ``moves_by`` (this repeat alone), ``few_fields`` (bool: images, but too few of them).

    ``needs``, the rows of "If you care about ...": ``about`` (str: ``"differences seen now"``,
    ``"smaller differences"``, ``"mean of each well"``, ``"reproducible differences"``, ``"rare
    cells"``), ``feature`` (str, empty for all), ``limit`` (float: the error allowed for the mean of
    each well, else NaN), ``fields_per_well`` (``inf``: more than 1000), ``fields_per_condition``,
    ``repeats`` (float, what is needed; NaN when the row is not about it), ``have_fields``,
    ``have_repeats``, ``now`` (int: the results, or wells, it holds for already), ``results`` (int:
    with what is needed) of ``of``, ``reason`` (str: why there is no number, else empty). A row
    that cannot be calculated has a reason. "Reproducible differences" has one row for each
    number of repeats planned for.

    ``settings``: ``has_control`` (bool; without one ``table`` is empty and the precision of each
    well's mean, ``report.results["precision_now"]``, is the answer), ``sampled`` (``"fields"``
    or ``"single values"``: the table names no field), and the limits used.
    """

    table: pd.DataFrame
    repeats: pd.DataFrame
    needs: pd.DataFrame
    settings: dict[str, Any] = field(default_factory=dict)

    def curve(self, fields: Any) -> pd.DataFrame:
        """``moves_by`` and ``moves_by_expected`` of each row of ``table`` with each number of
        ``fields`` in each well (``result_rules.movement_with``)."""
        names = ["feature", "kind", "condition"]
        parts = [self.table[names].assign(fields=float(k)) for k in np.atleast_1d(fields)]
        for part in parts:
            have = self.table["fields_per_well"]
            for column in ("moves_by", "moves_by_expected"):
                part[column] = rules.movement_with(part["fields"], self.table[column], have)
        return pd.concat(parts, ignore_index=True)


def as_saved(table: pd.DataFrame) -> pd.DataFrame:
    """``ResultAnswers.table`` with the column names and the words of its CSV."""
    donors, said = table["compared"].isin(rules.DECLARED_DONORS), table["result"]
    return table.assign(result=said.mask(donors, said.replace(DONOR_RESULTS))).rename(
        columns=CSV_NAMES
    )


__all__ = ["ANSWERS_CSV", "REPEAT_COLUMNS", "TABLE_COLUMNS", "ResultAnswers", "as_saved"]
