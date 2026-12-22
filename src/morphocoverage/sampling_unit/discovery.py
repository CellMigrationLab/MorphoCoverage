"""Which features separate the conditions? Discovery by the cell-level test, the paired test
beside it.

With many features the report cannot plot them all, and with one well per condition and
repeat the gated ranking over whole technical repeats (``feature_ranking``) has nothing to
shuffle. ``feature_discovery`` ranks the features the way the lab's Plot&Stats notebook
looks for them, as the owner decided (2026-10-01): every feature, every condition against
the declared control, pooled over the biological repeats:

- **The gate (discovery)**: the cell-level randomization test (``contrast_cells``) in the
  version the readings trust most, on values normalised to each repeat's control when
  every control mean is positive and balanced over the repeats when they are not (one
  permutation test with labels shuffled within each repeat, owner, 2026-10-05); its
  p-values are Benjamini-Hochberg corrected over every feature and condition of a
  sub-experiment (``_experiments``), and a test passes when ``q <= alpha`` (a candidate).
  A feature's score is the largest |d| among its passing contrasts (capped at
  ``EFFECT_CAP``); the plots draw the best-ranked features.
- **The second gate (kept beside it)**: the paired t-test on the repeat means (on the log
  ratios to the control when every observation of the feature is positive, else on the
  differences: one scale per feature, the same for every condition, owner 2026-10-06), corrected
  the same way, within each sub-experiment, over every feature and condition with three or
  more repeats. A passing
  feature that also passes it is *reproducible across repeats*.
- The direction in each repeat (lower or higher than the control), so a feature that
  passes the cell-level gate but changes direction between repeats is seen as such.
- Cohen's d within each repeat (its mean and range) and the fewest and most observations
  on a side of one repeat, which the page's table across repeats and figure legends give.

The cell-level gate treats every observation as independent: it finds candidates,
and when the difference varies between repeats it passes more often than ``alpha`` without
an effect (question 9 gives that chance for the readout). The paired test holds its rate
but needs ``MIN_REPEATS`` repeats and, with three, has little power. A feature with one
value everywhere is not tested. Where the condition or its control holds too few values
(``contrast_cells.too_few_values``: one a repeat, as a western blot gives) the cell-level test
is not run, has no d, p or q and leaves its family, and the paired test alone says whether the
feature is reproducible (owner, 2026-12-22, #788). Such a feature is ranked after the
candidates, by its paired q, then its p, since it has no d.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .._acquisition import ACQUISITION, acquisition_identity
from .._caveats import assumption, caveat_lines
from .._control import compared_name, control_name
from .._frozen import owned
from .._parallel import check_n_jobs
from .._statistics_roles import EVIDENCE_COLUMN, EVIDENCE_NOTE_COLUMN, Q_UNPAIRED, screen_caution
from .._style import check_detail, low_to_high, span, table, wrap
from .._unpaired_declared import declared_unpaired
from .._wording import (
    change,
    column_word,
    contrasts_words,
    count,
    features_counted,
    listing,
    p_value,
    unpaired_code,
)
from ..metadata import (
    MORPHOBRICKS_GROUP_COLUMNS,
    REPEAT_GROUP_COLUMN,
    TECHNICAL_REPEAT_COLUMN,
)
from ..schema import observation_words
from ._discovery_gate import _gated
from ._discovery_tests import (
    control_only_repeats,
    opposite_words,
    paired_test_note,
    resting,
    resting_words,
    tested_rows,
    uncompared_repeats,
)
from ._experiments import control_only, family_noun, left_out, not_compared
from ._null_counts import family_rows
from ._reading_cells import decided_by, too_few_words
from ._screen_opening import ScreenRequest, screen_opening
from ._units import contrasts_of
from .contrast_cells import BALANCED_PERMUTATIONS, TOO_FEW
from .contrast_repeats import MIN_REPEATS
from .ranking import EFFECT_CAP, GATE_ALPHA, MAX_ROWS_LISTED, TOP_FEATURES

N_PERMUTATIONS = 9999
# Why no condition of a feature was tested when their reasons differ (each condition's
# reason is its status, _discovery_tests).
UNTESTED = "no condition could be tested"
TEST_COLUMNS = [
    "feature",
    "condition",
    "control_condition",
    "observations",
    "control_observations",
    "repeats",
    "lower",
    "higher",
    "d",
    "p_cells",
    "normalised",
    "balanced",
    "permutations",
    "q_cells",
    "passes",
    "p_paired",
    "paired_values",
    "change",
    "q_paired",
    "p_paired_raw",
    "q_paired_raw",
    "confirmed",
    "status",
    "experiment",
    "d_repeat_mean",
    "d_repeat_min",
    "d_repeat_max",
    "repeat_observations_min",
    "repeat_observations_max",
    "repeat_contrasts",
    "ci_low",
    "ci_high",
    "repeat_sd",
    "family_sd",
    "near_identical",
    "q_screen",
    # Each test's role label (decision 69): reproducible, exploratory or not a candidate.
    EVIDENCE_COLUMN,
    EVIDENCE_NOTE_COLUMN,
]


# The ranking's columns, also those of an empty ranking when nothing was compared.
RANKING_COLUMNS = [
    "feature",
    "score",
    "d",
    "condition",
    "q_cells",
    "q_paired",
    "change",
    "ci_low",
    "ci_high",
    "repeat_contrasts",
    "repeats",
    "paired_values",
    "confirmed",
    "direction",
    "passing",
    "tests",
]


def ranked(ranking: pd.DataFrame) -> pd.Series:
    """The features a ranking ranks: those with a score (a candidate) and those reproducible
    without the cell-level test, not run for too few values."""
    return ranking["score"].notna() | ranking["confirmed"].astype(bool)


def _direction(best: pd.Series) -> str:
    """``3 of 4 lower``: the repeats on the side of d, or without one of most repeats."""
    lower = best["d"] < 0 if pd.notna(best["d"]) else best["lower"] > best["higher"]
    same = int(best["lower"] if lower else best["higher"])
    return f"{same} of {int(best['repeats'])} {'lower' if lower else 'higher'}"


def rank_features(tests: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """One row per feature, best first: the score and the passing contrast it comes from; then
    the features reproducible without the cell-level test, by the q, then the p, of the test
    across repeats (Welch's under a declared unpaired design)."""
    across_q = Q_UNPAIRED if Q_UNPAIRED in tests else "q_paired"
    rows = []
    for order, feature in enumerate(features):
        mine = tests[tests["feature"] == feature]
        passing = mine[mine["passes"]]
        row = {
            "feature": feature,
            "score": np.nan,
            "d": np.nan,
            "condition": None,
            "q_cells": np.nan,
            "q_paired": np.nan,
            "change": np.nan,
            "ci_low": np.nan,
            "ci_high": np.nan,
            "repeat_contrasts": "",
            "repeats": 0,
            "paired_values": "",
            "confirmed": False,
            "direction": "",
            "passing": len(passing),
            "tests": int(family_rows(mine, "p_cells").sum()),
            "order": order,
            "q": np.nan,
            "p": np.nan,
        }
        alone = mine[mine["confirmed"]]  # without a candidate: the paired test alone (#788)
        best = None
        if len(passing):
            best = passing.loc[passing["d"].abs().idxmax()]
            row["score"] = min(abs(float(best["d"])), EFFECT_CAP)
        elif len(alone):
            best = alone.sort_values([across_q, "p_paired"], kind="stable").iloc[0]
            row.update(q=float(best[across_q]), p=float(best["p_paired"]))
        if best is not None:
            row.update(
                d=float(best["d"]),
                condition=best["condition"],
                q_cells=float(best["q_cells"]),
                q_paired=float(best["q_paired"]),
                change=float(best["change"]),
                ci_low=float(best["ci_low"]),
                ci_high=float(best["ci_high"]),
                repeat_contrasts=best["repeat_contrasts"],
                repeats=int(best["repeats"]),
                paired_values=best["paired_values"],
                confirmed=bool(len(alone)),
                direction=_direction(best),
            )
        rows.append(row)
    ranking = pd.DataFrame(rows, columns=[*RANKING_COLUMNS, "q", "p", "order"])
    ranking = ranking.sort_values(
        ["score", "q", "p", "order"], ascending=[False, True, True, True], na_position="last"
    )
    return ranking.drop(columns=["q", "p", "order"]).reset_index(drop=True)


def declared_scales(scales: Mapping[str, str] | None) -> str:
    """``; declared in the Setup: velocity, the difference``: the scales the Setup declares
    (plan v2, owner, 2026-10-06), which replace the rule; empty without."""
    named = [f"{feature}, the {scale}" for feature, scale in (scales or {}).items()]
    return f"; declared in the Setup: {'; '.join(named[:6])}" if named else ""


def _limited(row: Mapping[str, Any]) -> list[str]:
    """Each repeat's change and the 95% t interval of a ranked row on exactly 3 repeats."""
    values = row["paired_values"]
    if row["repeats"] != MIN_REPEATS or not row["repeat_contrasts"]:
        return ["–", "–"]
    low, high = row["ci_low"], row["ci_high"]
    interval = low_to_high(change(low, values), change(high, values)) if np.isfinite(low) else "–"
    return [contrasts_words(row["repeat_contrasts"], values), interval]


def _screen(row: Any) -> str:
    """`` (screen-wide q 0.054)`` beside a verdict whose control label is shared by several
    families (audit 10, owner, 2026-10-06); empty otherwise."""
    q = getattr(row, "q_screen", np.nan)
    return f" (screen-wide q {p_value(q)})" if pd.notna(q) else ""


def _q(value: float) -> str:
    if not np.isfinite(value):
        return "–"
    return p_value(value)


@owned("tests", "ranking", "settings")
@dataclass(frozen=True)
class FeatureDiscovery:
    """The tests (``tests``: one row per feature and condition, ``TEST_COLUMNS``), the
    ranking (``ranking``: one row per feature, best first; ``score`` is NaN when no contrast
    passes the cell-level gate, or it was not run) and the ``settings``."""

    tests: pd.DataFrame
    ranking: pd.DataFrame
    settings: dict[str, Any]

    def top(self, k: int = TOP_FEATURES) -> list[str]:
        """The ``k`` best-ranked features (``ranked``), best first: the candidates, then those
        reproducible where the cell-level test was not run."""
        return self._ranked()["feature"].head(k).tolist()

    def _ranked(self) -> pd.DataFrame:
        return self.ranking[ranked(self.ranking)]

    def _not_run(self) -> pd.Series:
        """Which tests' cell-level screen was not run, for too few values."""
        return self.tests["status"] == TOO_FEW

    def _confirmed_where(self, features: list[str]) -> str:
        """Each feature reproducible across repeats with the conditions it is significant for,
        so one siRNA's result is not read as the target's."""
        tests = self.tests
        parts = []
        for feature in features[:5]:
            mine = tests[(tests["feature"] == feature) & tests["confirmed"]]
            conditions = listing(
                [
                    f"{r.condition} {change(r.change, r.paired_values)}{_screen(r)}"
                    for r in mine.itertuples()
                ],
                3,
            )
            others = tests[(tests["feature"] == feature) & tests["passes"] & ~tests["confirmed"]]
            tail = (
                f"; not {listing(list(others['condition'].astype(str)), 2)}" if len(others) else ""
            )
            parts.append(f"{feature}, for {conditions}{tail}")
        more = f"; and {len(features) - 5} more" if len(features) > 5 else ""
        return "; ".join(parts) + more

    def confirmed(self) -> list[str]:
        """The ranked features the paired test on the repeat means passes, best first."""
        mine = self._ranked()
        return mine.loc[mine["confirmed"].astype(bool), "feature"].tolist()

    def resting(self) -> pd.DataFrame:
        """The tests reproducible across repeats that rest on near-identical repeats
        (``_discovery_tests.resting``; audit 10, owner, 2026-10-06)."""
        return resting(self.tests, self.settings["alpha"])

    def _unit(self) -> str:
        """The word for one observation (``nucleus``; ``cell`` when none was declared)."""
        return observation_words(self.settings)[0]

    def _head(self) -> str:
        n_tests = int(family_rows(self.tests, "p_cells").sum())
        n = self.settings["n_features"]
        alpha = self.settings["alpha"]
        if not n_tests and self._not_run().any():
            return self._head_not_run()
        if not n_tests:
            return f"Which features separate the conditions? None of the {n} could be tested."
        passing = int(self.ranking["score"].notna().sum())
        whole = self.settings.get("repeat_col") is None
        against = (
            "its own control"
            if self.settings.get("comparisons")
            else f"the control, {compared_name(self.settings)}"
        )
        # The correction family, said as counted: the tests of each sub-experiment.
        tested = self.tests[family_rows(self.tests, "p_cells")]
        sizes = tested.groupby("experiment").size() if "experiment" in tested else []
        noun = family_noun(self.settings, plural=True)
        family = (
            f"{count(int(sizes.iloc[0]), 'test')} in each of {len(sizes)} {noun}"
            if len(sizes) > 1 and sizes.nunique() == 1
            else f"{span(list(sizes))} tests in each of {len(sizes)} {noun}"
            if len(sizes) > 1
            else count(n_tests, "test")
        )
        return (
            f"Which features separate the conditions? {passing} of {self._of(n)} "
            f"{'is a candidate' if passing == 1 else 'are candidates'} in the exploratory "
            f"{self._unit()}-level screen: they differ for at least one condition (each "
            f"condition against {against}: Cohen's d on the observations normalised to "
            + ("the control over the whole table, " if whole else "each repeat's control, ")
            + f"randomization test, q ≤ {alpha:g} after Benjamini-Hochberg within each "
            f"{family_noun(self.settings)}: {family}{self._shuffles()})."
            f"{self._partly()}{self._unpaired()} "
            "Ranked by the "
            "largest difference "
            f"(|d|); change: the condition's mean over the control's, {self._compared_by()} "
            "(the difference of the means for a feature with a value "
            f"that is not positive, the same scale for every condition{self._declared()}); a "
            + self._reproducible_when(alpha)
        )

    def _partly(self) -> str:
        """The tests not run for too few values beside others that were; empty without."""
        left = self.tests[self._not_run()]
        if not len(left):
            return ""
        names = listing([f"{r.feature} ({r.condition})" for r in left.itertuples()], 4)
        said = too_few_words(observation_words(self.settings), f" for {names}")
        repeats = int(left["repeats"].max())
        return f" {said}. {decided_by(repeats, unpaired_code(self.settings))}"

    def _head_not_run(self) -> str:
        """The opening when no cell-level test was run and too few values are why: what is
        missing, and the ranking left."""
        words = observation_words(self.settings)
        ranks = (
            " Ranked by the q of that test; change: the condition's mean over the control's (the "
            "difference of the means for a feature with a value that is not positive):"
            if self.top()
            else ""
        )
        repeats, code = int(self.tests["repeats"].max()), unpaired_code(self.settings)
        return (
            f"Which features separate the conditions? {too_few_words(words)}. "
            f"{decided_by(repeats, code)}{self._unpaired()}{ranks}"
        )

    def _reproducible_when(self, alpha: float) -> str:
        """What makes a candidate reproducible: the paired t-test, or the unpaired one."""
        test = "is reproducible across repeats when the paired t-test on the repeat means"
        unpaired = "differs between these biological repeats when the unpaired test"  # owner
        test = unpaired if self._declared_unpaired() else test
        return f"candidate {test} also gives q ≤ {alpha:g}:"

    def _across_word(self) -> str:
        """What the test across biological repeats shows: the paired t-test, or Welch's."""
        unpaired = self._declared_unpaired()
        return "different between these repeats" if unpaired else "reproducible across repeats"

    def _compared_by(self) -> str:
        """What the change is: the paired t-test's, or over every observation of the table."""
        if self._declared_unpaired():
            return f"over every {self._unit()}, so not the unpaired test's own change"
        return "the fold change the paired t-test compares"

    def _declared_unpaired(self) -> bool:
        return declared_unpaired(unpaired_code(self.settings))

    def _declared(self) -> str:
        """``; declared in the Setup: velocity, the difference``: the scales the Setup
        declares (plan v2, owner, 2026-10-06), which replace the rule; empty without."""
        return declared_scales(self.settings.get("scales"))

    def _of(self, n: int) -> str:
        """``4 features``, or ``4 (3 features and the rare share)`` (audit 10, C20)."""
        counted = self._counted(n)
        return counted if counted == count(n, "feature") else f"{n} ({counted})"

    def _counted(self, features: list[str] | int) -> str:
        """``features`` (names, or a number of all the features), the labelled state's share
        among them counted apart (``_wording.features_counted``)."""
        share = self.settings.get("share")
        if isinstance(features, int) and share not in set(self.ranking["feature"]):
            share = None
        return features_counted(features, share)

    def _shuffles(self) -> str:
        """The shuffles of the p-values rerun so that q can reach alpha (``contrast_cells
        .refined``), said as a fact; empty when none was rerun."""
        tests = self.tests
        if "permutations" not in tests:
            return ""
        first = {self.settings["n_permutations"], BALANCED_PERMUTATIONS}
        rerun = tests.loc[~tests["permutations"].isin(first), "permutations"].dropna()
        if rerun.empty:
            return ""
        alpha = self.settings["alpha"]
        return (
            f"; the p-values at or below {alpha:g} rerun with {span(list(rerun))} shuffles, so "
            f"that q can reach {alpha:g} in a family this large"
        )

    def _unpaired(self) -> str:
        """The conditions never compared: no biological repeat holds them and the control."""
        unpaired = [str(c) for c in self.settings.get("unpaired", [])]
        label = (
            "its own control" if self.settings.get("comparisons") else compared_name(self.settings)
        )
        word = column_word(self.settings["repeat_col"])
        parts = [not_compared(unpaired, label, word)] if unpaired else []
        # A condition imaged in a repeat without the control: that repeat is not compared.
        for item in self.settings.get("uncompared_repeats", []):
            if item["compared"]:  # one in no repeat beside the control is named above
                said = left_out(
                    [str(r) for r in item["compared"]],
                    [str(r) for r in item["not_compared"]],
                    label,
                    word,
                )
                parts.append(f"{item['condition']}: {said}.")
        only = [str(r) for r in self.settings.get("control_only_repeats", [])]
        if only:
            parts.append(control_only(only, label, word))
        return " " + " ".join(parts) if parts else ""

    def _table(self, max_rows: int, indent: int) -> list[str]:
        ranked = self._ranked()
        if ranked.empty:
            return []
        # Exactly 3 repeats: each repeat's change and the 95% t interval (plan v2).
        three = bool((ranked["repeats"] == MIN_REPEATS).any())
        # Over the whole table no repeat is counted: the direction alone.
        whole = self.settings.get("repeat_col") is None
        rows = [
            [
                rank,
                row["feature"],
                f"{row['d']:+.2f}" if pd.notna(row["d"]) else "–",
                f"{row['condition']}",
                change(row["change"], row["paired_values"]),
                *(_limited(row) if three else []),
                _q(row["q_cells"]),
                _q(row.get(Q_UNPAIRED, row["q_paired"])),
                str(row["direction"]).split()[-1] if whole else row["direction"],
            ]
            for rank, row in enumerate(ranked.head(max_rows).to_dict("records"), start=1)
        ]
        columns = [
            "rank",
            "feature",
            "d",
            "condition",
            "change",
            *(["change in each repeat", "95% t interval"] if three else []),
            f"q {self._unit()} level",
            "q repeat means",
            "direction" if whole else "repeats",
        ]
        align = "rlrlr" + ("ll" if three else "") + "rrl"
        lines = [table(rows, columns, indent=indent, align=align)]
        if len(ranked) > max_rows:
            lines.append(" " * indent + f"and {len(ranked) - max_rows} more ranked features")
        if self._declared_unpaired():
            return lines  # the unpaired test says which (``unpaired_text``)
        confirmed = self.confirmed()
        lines.append(
            " " * indent
            + (
                "Reproducible across repeats (paired t-test on the repeat means, q ≤ "
                f"{self.settings['alpha']:g}): "
                f"{self._counted(confirmed)}"
                + (f" ({self._confirmed_where(confirmed)})." if confirmed else ".")
            )
        )
        return lines

    def _unranked(self, limit: int) -> list[str]:
        unranked = self.ranking[~ranked(self.ranking)]
        lines = []
        failing = unranked.loc[unranked["tests"] > 0, "feature"].tolist()
        if failing:
            lines.append(
                f"Not a candidate for any condition ({self._counted(failing)}): "
                f"{listing(failing, limit)}."
            )
        # The features no condition could be tested for, by why (each condition's status).
        why: dict[str, list[str]] = {}
        for feature in unranked.loc[unranked["tests"] == 0, "feature"]:
            reasons = set(self.tests.loc[self.tests["feature"] == feature, "status"])
            why.setdefault(reasons.pop() if len(reasons) == 1 else UNTESTED, []).append(feature)
        for reason, untested in why.items():
            across = self.tests[self.tests["feature"].isin(untested)]
            tested = across[across.columns.intersection([Q_UNPAIRED, "q_paired"])].notna()
            if reason == TOO_FEW and tested.to_numpy().any():  # the test across repeats decided
                lines.append(
                    f"Not {self._across_word()} for any condition ({self._counted(untested)}): "
                    f"{listing(untested, limit)}."
                )
                continue
            lines.append(
                f"Not tested ({self._counted(untested)}, {reason}): {listing(untested, limit)}."
            )
        return lines

    def _cautions(self) -> list[str]:
        code = unpaired_code(self.settings)
        words = (*observation_words(self.settings), MIN_REPEATS)
        role = {"unpaired": declared_unpaired(code), "screened": not self._not_run().all()}
        cautions = [assumption(screen_caution(*words, **role))]
        if note := paired_test_note(self.tests, code):
            cautions.append(note)
        mixed = self.tests[self.tests["passes"] & (self.tests["lower"] > 0)]
        mixed = mixed[mixed["higher"] > 0]
        if len(mixed):
            names = listing([f"{r.feature} ({r.condition})" for r in mixed.itertuples()], 4)
            cautions.append(
                f"Candidates, but lower in some repeats and higher in others: {names}; a shift "
                "between repeats, not a consistent effect."
            )
        return cautions + resting_words(self.resting()) + opposite_words(self.tests, words[0])

    def short_parts(
        self, indent: int = 0, max_rows: int = TOP_FEATURES, limit: int = 3
    ) -> tuple[list[str], list[str]]:
        """The short form under ``indent`` (``max_rows`` ranked features, ``limit`` names per
        list of unranked ones) and its caveats."""
        lines = [wrap(self._head(), indent, hang=indent + 2)]
        if self.tests.empty:
            if self.settings.get("unpaired"):  # named once, "Not compared" (audit 10, C8)
                return lines, []
            reason = self.settings.get("reason", "No condition to compare with the control.")
            return [*lines, wrap(reason, indent, hang=indent + 2)], []
        lines += self._table(max_rows, indent + 2)
        lines += [wrap(line, indent, hang=indent + 2) for line in self._unranked(limit)]
        if self.top():
            lines.append(
                " "
                * indent
                + f"Plotted by default: up to {TOP_FEATURES} best-ranked features (the readout "
                "when none ranks)."
            )
        return lines, self._cautions()

    def summary(self, max_rows: int = MAX_ROWS_LISTED, detail: str = "short") -> str:
        """The ranked features and each caveat once (``"short"``: at most ``TOP_FEATURES``
        rows; ``"full"``: up to ``max_rows`` and every unranked feature)."""
        short = check_detail(detail) == "short"
        rows = min(max_rows, TOP_FEATURES) if short else max_rows
        lines, cautions = self.short_parts(max_rows=rows, limit=3 if short else MAX_ROWS_LISTED)
        return "\n".join([*lines, *caveat_lines(cautions, indent=0, detail=detail)])


def feature_discovery(
    objects: pd.DataFrame,
    fovs: pd.DataFrame,
    *,
    features: Sequence[str],
    control: Mapping[str, Any] | None = None,
    condition_col: str = MORPHOBRICKS_GROUP_COLUMNS[0],
    repeat_col: str | None = REPEAT_GROUP_COLUMN,
    technical_col: str | None = TECHNICAL_REPEAT_COLUMN,
    n_permutations: int = N_PERMUTATIONS,
    alpha: float = GATE_ALPHA,
    random_state: int = 0,
    fov_col: str | None = None,
    group_cols: Sequence[str] | None = None,
    observation_unit: str | None = None,
    comparisons: Sequence[tuple[Any, Any]] | None = None,
    n_jobs: int = 1,
    scales: Mapping[str, str] | None = None,
    families: Mapping[Any, Any] | None = None,
) -> FeatureDiscovery:
    """Rank ``features`` by the cell-level gate, with the paired test beside it (see the
    module). Arguments follow ``condition_contrast``; ``n_jobs`` worker processes test the
    features, with the same results for every value (``_parallel``); ``scales``, each
    feature's declared scale (``Setup.scales``), else the automatic rule; ``families``, each
    condition's declared experiment (``Setup.experiment``), else the sub-experiments."""
    request = ScreenRequest(
        features,
        control,
        condition_col,
        repeat_col,
        technical_col,
        n_permutations,
        alpha,
        random_state,
        fov_col,
        group_cols,
        observation_unit,
        comparisons,
    )
    screen = screen_opening(objects, fovs, request)
    data, features, comparisons, n_permutations, random_state = screen[:5]
    repeat_col, technical_col, all_groups, described = screen[5:]
    settings: dict[str, Any] = {
        ACQUISITION: acquisition_identity(data),
        "features": features,
        "n_features": len(features),
        "control": dict(control or {}),
        "comparisons": list(comparisons or []),
        "condition_col": condition_col,
        "repeat_col": repeat_col,
        "n_permutations": n_permutations,
        "alpha": alpha,
        "random_state": random_state,
        "declared_experiments": bool(families),
        "observation_unit": data.observation_unit,
        "observation_unit_declared": data.observation_unit_declared,
        "scales": dict(scales or {}),
    }
    contrasts = contrasts_of(described)
    workers = check_n_jobs(n_jobs)
    rows, retests, held = tested_rows(
        (all_groups, described, contrasts, technical_col, dict(scales or {})),
        features,
        (n_permutations, random_state, alpha),
        workers,
    )
    # The conditions no biological repeat holds beside the control: never compared, said.
    settings["unpaired"] = [
        c for c in dict.fromkeys(condition for _, condition in contrasts) if c not in held
    ]
    settings["uncompared_repeats"] = uncompared_repeats(contrasts, held, repeat_col)
    settings["control_only_repeats"] = control_only_repeats(described, repeat_col)
    if not rows:
        settings["reason"] = f"No condition to compare with the control, {control_name(control)}."
        empty = pd.DataFrame(columns=RANKING_COLUMNS)  # its columns, for top and the page
        return FeatureDiscovery(pd.DataFrame(columns=TEST_COLUMNS), empty, settings)
    tests = pd.DataFrame(rows).reindex(columns=TEST_COLUMNS)
    tests = _gated(tests, held, retests, families, random_state, alpha, workers)
    return FeatureDiscovery(tests, rank_features(tests, features), settings)


__all__ = ["TOP_FEATURES", "FeatureDiscovery", "feature_discovery", "rank_features", "ranked"]
