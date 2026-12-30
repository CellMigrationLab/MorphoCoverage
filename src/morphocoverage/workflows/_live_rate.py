"""What the limit of the mean-precision rules means, and how often they stop too early (private;
owner, 30 December 2026).

``EARLY`` is the one place of the measured rate: replace its numbers after a longer run, and those
of ``tests/test_live_rate.py`` with them. The words are in ``report_text/next_time.toml``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any, NamedTuple

from .._wording import rate
from ..sampling_unit._text_bank import section

LIVE = section("next_time").live


class Early(NamedTuple):
    """Of all simulated wells, the share in which the rules said "enough" while the mean of the
    fields was more than ``limit`` from the mean of the whole well: over the ``kinds`` of wells,
    and in the ``lowest`` and the ``highest`` kind."""

    limit: float
    share: float
    lowest: float
    highest: float
    kinds: int
    wells: int  # of each kind
    fields: int  # the most of a well


# The study of live sampling (pull request 956, data/simulations/live_sampling, commit 8d75b5b1):
# ``wrong_stop`` of ``live_default`` in results/summary.csv, short run (seed 0, 250 experiments of
# 6 wells for each kind), fields in random order, at least 5. Kinds: even 5.1%, mixed 11.5%,
# strong 18.5%, niche 18.6%, usual 20.1%, wells_differ 20.3%; their mean, 15.7%.
EARLY = Early(0.05, 0.157, 0.051, 0.203, kinds=6, wells=1500, fields=60)


def about_limit(rules: Iterable[Mapping[str, Any]]) -> list[str]:
    """What the limit of the default ``rules`` (their ``parameters``) means, and how often they
    stop too early when it was measured for them; nothing for other rules."""
    held = [(r.get("target_cv"), r.get("resampling_unit"), r.get("sd_estimate")) for r in rules]
    limits = {limit for limit, _, _ in held}
    if len(limits) != 1 or None in limits or {sd for _, _, sd in held} != {"upper_95"}:
        return []
    said = [LIVE["limit means"].format(limit=rate(limits.pop()))]
    if {(limit, unit) for limit, unit, _ in held} == {(EARLY.limit, u) for u in ("object", "fov")}:
        shares = {k: rate(round(getattr(EARLY, k), 2)) for k in ("share", "lowest", "highest")}
        places = {"limit": rate(EARLY.limit), "wells": f"{EARLY.wells:,}", **shares}
        said.append(LIVE["early"].format(kinds=EARLY.kinds, fields=EARLY.fields, **places))
    return said


__all__ = ["EARLY", "about_limit"]
