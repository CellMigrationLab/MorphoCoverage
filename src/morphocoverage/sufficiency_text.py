"""The sentences of the sufficiency report: how each answer is worded.

``sufficiency`` computes the tables; this module turns their rows into the
plain sentences a microscopist reads, so the wording can be read and changed
without touching the computation. Every sentence names the criterion, its
threshold and the assumptions it rests on, and never calls a sample adequate
for a target it did not measure.

Shared-private: ``_policies`` (``sufficiency_tables``), ``_enough_answer`` and
``_next_fov_answer`` (``sufficiency``).
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from typing import Any

import pandas as pd

from ._caveats import _sentence, is_assumption
from ._repeat_groups import REPEAT_LEVEL_COLUMNS
from ._report_text import section
from ._style import SINGLE_LEVEL, low_to_high, rule_label, span
from ._wording import count, listing, number, percent
from .bounds import EXTRA_TRIALS_LIMIT
from .evidence import Direction
from .metadata import column_names
from .results import StrategyResult
from .strategies.support_novelty import SupportNoveltyEstimator
from .sufficiency_null import is_uninformative, known_count
from .transforms import RobustStandardize, Standardize

TEXT = section("sufficiency").answers


def not_reached(rows: pd.DataFrame) -> str:
    """No order met the rule: said of the fields imaged alone, never "never" (owner, 25 December
    2026)."""
    imaged = span(rows["acquired_fovs"])
    return f"not within the {imaged} {'field' if imaged == '1' else 'fields'} imaged"


# Under the rules when no biological repeat is named (owner, 25 December 2026).
NAME_THE_REPEAT = TEXT["name the repeat"]


def no_repeat_named(report: Any) -> bool:
    """Whether the groups name no biological repeat ("single": a level the data did not have)
    while some group holds several fields."""
    final = report.final
    if final.empty or not (final["n_fovs"] > 1).any():
        return False
    level = [c for c in REPEAT_LEVEL_COLUMNS if c in report.group_cols]
    return all(set(final[c].astype(str)) == {SINGLE_LEVEL} for c in level)


def _policy_text(policy: Mapping[str, Any], result: StrategyResult) -> str:
    """One decision policy as a readable rule, such as ``averaging_cv <= 0.05``."""
    parameters = policy["parameters"]
    quantity = result.evidence.quantities.get(parameters.get("quantity"))
    if quantity is not None and set(parameters) == {"quantity", "threshold"}:
        better = "<=" if quantity.direction is Direction.LOWER_IS_BETTER else ">="
        return f"{parameters['quantity']} {better} {parameters['threshold']:g}"
    if {"effort", "target"} <= set(parameters):
        return f"{parameters['effort']} >= {parameters['target']:g}"
    return f"{policy['name']} {json.dumps(parameters, sort_keys=True)}"


def _policies(result: StrategyResult) -> str:
    """The decision policies and their settings, compactly."""
    policies = result.configuration.get("policies", [])
    return "; ".join(_policy_text(policy, result) for policy in policies)


def _stops_clause(stops: Mapping[str, Any]) -> str:
    """Where one kind of replayed order (recorded or random) first met the criterion.

    The median and its 10-90% range are over the orders that met it, so the
    clause says how many did: "in 2 of 10 random orders, first met after 14.5
    FOVs", never a median that reads as if every order had stopped.
    """
    orders = int(stops["orders"])
    met = orders - int(stops["never_stopped"])
    recorded = stops.get("order_kind") == "recorded"
    kind = "recorded order" if recorded else "random order"
    where = f"the {kind}" if orders == 1 else None
    if not met:
        return TEXT["not met"].format(orders=where or count(orders, kind))
    first = f"first met after {count(stops['stop_fov_median'], 'FOV')}"
    if met > 1:
        se = stops.get("stop_fov_median_mc_se")
        se = "" if se is None or pd.isna(se) else f"; Monte Carlo SE {number(se)}"
        first += (
            f" (median{se}; 10 to 90%: "
            + low_to_high(number(stops["stop_fov_p10"]), number(stops["stop_fov_p90"]))
            + ")"
        )
    share = f"all {count(orders, kind)}" if met == orders else f"{met} of {count(orders, kind)}"
    return f"in {where or share}, {first}"


def _enough_answer(
    final: Mapping[str, Any], stops: Sequence[Mapping[str, Any]], rebuilt: bool = False
) -> str:
    """One criterion's answer to 'did we sample enough?' as a sentence.

    ``stops`` holds one row per kind of replayed order (the recorded order, the
    random orders), each given in its own clause: pooled, a recorded order that
    drifts would hide among the random ones. ``rebuilt``: the FOV table was rebuilt from the
    observations, so the fields counted are those with observations, not those acquired.
    """
    criterion = rule_label(final, detail="full")
    n = final["n_fovs"]
    acquired = f"{n} FOVs with observations" if rebuilt else f"{n} acquired FOVs"
    if pd.isna(final["verdict"]):
        return f"{criterion}: undefined for these data ({final['undefined_reason']})."
    # A fixed amount of effort says its target was reached, not that the sample was
    # enough; read from the rule's structure (sufficiency_tables.is_effort_rule).
    effort_rule = bool(final.get("effort_rule", False))
    if final["verdict"] == "continue":
        head = f"{criterion}: no, not met by the {acquired}"
        reason = final.get("insufficient_reason")
        if isinstance(reason, str) and reason:
            head += f" (it cannot be judged yet: {reason})"
    elif effort_rule:
        head = TEXT["effort reached"].format(criterion=criterion, acquired=acquired)
    else:
        head = TEXT["met"].format(criterion=criterion, acquired=acquired)
    if final.get("assumes_spatial_uniformity"):
        head += TEXT["uniform"]
    # The rule's own caveats (FOV size related to FOV mean, SD above 50% CV) follow its answer;
    # a standing assumption among them is stated, never called a caution (_caveats).
    listed = final["warning_list"]
    warnings = "; ".join(text for text in listed if not is_assumption(text))
    caution = f" Caution: {warnings}." if warnings else ""
    caution += "".join(f" {_sentence(text)}" for text in listed if is_assumption(text))
    ever_met = any(int(row["orders"]) > int(row["never_stopped"]) for row in stops)
    # Beside every stop, what it rests on: the order check, or the random-sample assumption.
    caution += _order_sentence(final) if final["verdict"] == "stop" or ever_met else ""
    if not stops:
        return f"{head}.{caution}"
    clauses = "; ".join(_stops_clause(row) for row in stops)
    lost = TEXT["lost"] if final["verdict"] == "continue" and ever_met else ""
    return f"{head}; {clauses}{lost}.{caution}"


def _order_sentence(final: Mapping[str, Any]) -> str:
    """The order caution of a rule's stop (``sufficiency_tables``) as a sentence, or nothing."""
    text = final.get("order_caution")
    if not isinstance(text, str) or not text:
        return ""
    if text.startswith("treats"):
        return f" The stop {text}."
    return f" {text[0].upper()}{text[1:]}."


def novelty_definition(
    novelty: SupportNoveltyEstimator, feature_cols: Sequence[str] | None = None
) -> str:
    """What counts as a FOV showing something new, in words; with ``feature_cols``,
    also the columns it is judged on (the phenotype geometry's provenance).

    It says how compact a state must be: its observations must be linked by
    steps within the distance, and after a standardization two observations
    of a state that varies by one SD per feature sit about ``sqrt(2 d)`` apart
    for ``d`` features, so a state must be tighter than that to count.
    """
    m = novelty.min_novel_observations
    space = "raw feature units" if novelty.transform is None else novelty.transform.name
    cells = "at least 1 observation" if m == 1 else TEXT["cluster"].format(m=m)
    text = f"{cells} with {_other_fovs(novelty.min_other_fovs)} within distance "
    text += f"{novelty.epsilon:g} ({space})"
    if feature_cols:
        names = list(column_names(feature_cols, "feature_cols"))
        text += f", on {count(len(names), 'feature')} ({listing(names, limit=3)})"
        if m > 1 and isinstance(novelty.transform, (Standardize, RobustStandardize)):
            text += TEXT["apart"].format(distance=math.sqrt(2 * len(names)))
    return text


def _other_fovs(min_other_fovs: int) -> str:
    """``no other FOV`` (for 1), ``fewer than 3 other FOVs``: the support that makes a state new."""
    if min_other_fovs == 1:
        return "no other FOV"
    return f"fewer than {count(min_other_fovs, 'other FOV')}"


def _more_fovs(n: int) -> str:
    """``1 more FOV``, ``3 more FOVs``."""
    return count(n, "more FOV")


def _several_states(row: Mapping[str, Any], fewest: int) -> str:
    """When the FOVs seen in few could hold two or more recurrent states, each one's need."""
    if int(row["fovs_with_state_in_few"]) < 2 * fewest:
        return ""
    return " " + TEXT["several states"].format(fewest=fewest, fields=int(row["fovs_to_see_fewest"]))


def _next_fov_answer(
    row: Mapping[str, Any],
    target: float | None,
    calibrated: Mapping[str, Any] | None,
    min_other_fovs: int = 1,
) -> str:
    """“Did I image enough?” for one group, as lines of text.

    ``min_other_fovs`` is the novelty definition's: a FOV counts as new when a
    state in it is shown by fewer than that many other FOVs (none, for 1).
    Every bound names what it assumes: FOVs that are independent,
    representative draws (neighbouring fields of a raster over patchy states
    are not, and fields of one technical repeat are not independent of each
    other), and a bound that holds at a number of FOVs fixed in advance, not
    at the first FOV where it passes.
    """
    if pd.isna(row["chance_new"]):
        return f"Not estimable: {row['reason']}."
    if is_uninformative(row):
        return f"Not informative: {row['uninformative']}."
    confidence = percent(row["confidence"])
    lines = [
        _chance_line(row, confidence, min_other_fovs),
        _unseen_line(row, confidence),
        *_technical_repeats_line(row, confidence),
    ]
    lines += _few_fovs_lines(row, confidence)
    if target is not None:
        lines += _target_lines(row, target, confidence)
    if calibrated is not None:
        predicted, actual = percent(calibrated["predicted"]), percent(calibrated["actual"])
        held = percent(calibrated["bound_held"])
        lines.append(
            TEXT["check"].format(
                fields=int(calibrated["fovs_imaged"]),
                predicted=predicted,
                actual=actual,
                held=held,
                draws=int(calibrated["draws"]),
            )
        )
    return "\n".join(lines)


def _chance_line(row: Mapping[str, Any], confidence: str, min_other_fovs: int) -> str:
    """The chance of a new state in the next FOV, its bound and what it assumes, and the
    FOVs that showed one."""
    shows = "shows" if min_other_fovs == 1 else "show"
    return TEXT["chance"].format(
        chance=percent(row["chance_new"]),
        confidence=confidence,
        bound=percent(row["chance_new_at_most"]),
        new=row["fovs_with_new"],
        fields=row["fovs_imaged"],
        others=_other_fovs(min_other_fovs),
        shows=shows,
    )


def _unseen_line(row: Mapping[str, Any], confidence: str) -> str:
    """The bound on a state no FOV has shown, with the states never counted (too few
    similar observations) and the FOVs without observations."""
    empty = known_count(row.get("fovs_without_observations"))
    counted = TEXT["empty fields"].format(fields=count(empty, "FOV")) if empty else ""
    m = row.get("min_novel_observations")
    sparse = (
        " " + TEXT["few cells"].format(fewest=int(m))
        if m is not None and not pd.isna(m) and int(m) > 1
        else ""
    )
    # The zero-success bound is about -ln(1 - confidence) / k: 3 / k at 95%.
    successes = -math.log(1 - row["confidence"])
    return TEXT["unseen"].format(
        share=percent(row["unseen_state_max_frequency"]),
        confidence=confidence,
        successes=successes,
        fields=row["fovs_imaged"],
        sparse=sparse,
        counted=counted,
    )


def _few_fovs_lines(row: Mapping[str, Any], confidence: str) -> list[str]:
    """With ``few_fovs``: the FOVs holding a state seen in only a few other FOVs, and how
    many FOVs it takes to see such a state again; none without."""
    few = row.get("few_fovs")
    if few is None or pd.isna(few):
        return []
    seen_in_few = row["fovs_with_state_in_few"]
    if pd.isna(seen_in_few):
        return [TEXT["few fields, not estimable"].format(reason=row["few_reason"])]
    fewest = int(row["fewest_recurrent_fovs"])
    span = f"{fewest} FOVs" if fewest == int(few) else f"{fewest} to {int(few)} FOVs"
    lines = [
        TEXT["few fields"].format(
            held=int(seen_in_few), fields=row["fovs_imaged"], few=int(few), span=span
        )
    ]
    if int(seen_in_few):
        lines.append(
            TEXT["planning"].format(
                share=percent(row["few_state_incidence"]),
                confidence=confidence,
                interval=low_to_high(
                    percent(row["few_state_incidence_low"]),
                    percent(row["few_state_incidence_high"]),
                ),
                fields=int(row["fovs_to_see_again"]),
                most=int(row["fovs_to_see_again_low_end"]),
                more=_several_states(row, fewest),
            )
        )
    return lines


def _target_lines(row: Mapping[str, Any], target: float, confidence: str) -> list[str]:
    """With a target: the FOVs to rule out unseen states above it, the FOVs to bring the
    next FOV's bound below it, and when such a bound holds."""
    extra = row["extra_fovs_to_rule_out_target"]
    rule_out = TEXT["rule out"].format(target=percent(target))
    lines = [
        f"{rule_out}: more than {_more_fovs(EXTRA_TRIALS_LIMIT)} with nothing new."
        if pd.isna(extra)
        else f"{rule_out}: already reached."
        if extra == 0
        else f"{rule_out}: at least {_more_fovs(extra)} with nothing new."
    ]
    goal = TEXT["goal"].format(confidence=confidence, target=percent(target))
    if row["chance_new_at_most"] <= target:
        lines.append(f"{goal}: already reached.")
    else:
        best = row["extra_fovs_if_nothing_new"]
        rate = row["extra_fovs_at_current_rate"]
        at_rate = (
            TEXT["never"] if pd.isna(rate) else TEXT["at this rate"].format(fields=_more_fovs(rate))
        )
        least = (
            f"more than {_more_fovs(EXTRA_TRIALS_LIMIT)}"
            if pd.isna(best)
            else f"at least {_more_fovs(best)}"
        )
        lines.append(f"{goal}: {least} if none shows anything new; {at_rate}.")
    lines.append(TEXT["fixed in advance"].format(share=percent(1 - row["confidence"])))
    return lines


def _technical_repeats_line(row: Mapping[str, Any], confidence: str) -> list[str]:
    """When the group pools technical repeats, the unseen-state bound over them (P3-8).

    Fields of one technical repeat (a well, a dish) share its preparation, so
    a state held by some technical repeats is clustered in their fields: the
    per-FOV bound above then fails far more often than its level, while ``n``
    technical repeats none of which showed the state bound its share of
    technical repeats as ``n`` independent samples.
    """
    n = row.get("technical_repeats")
    share = row.get("unseen_state_max_technical_share")
    if n is None or pd.isna(n) or int(n) < 2 or share is None or pd.isna(share):
        return []
    return [TEXT["technical"].format(n=int(n), share=percent(share), confidence=confidence)]


__all__ = ["novelty_definition"]
