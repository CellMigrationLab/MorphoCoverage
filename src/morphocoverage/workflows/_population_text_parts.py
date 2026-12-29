"""Parts of “Are there distinct groups of cells?” text (private; ``_populations``, whose
``PopulationsResult`` they read): how the groups were searched (the method), the answer when none
could be or none was found, the conditions not compared and the assumptions."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .._style import wrap
from .._unpaired_declared import declared_unpaired
from .._wording import count, listing, percent
from ..sampling_unit._text_bank import section
from ._population_context import EXPERIMENTS_DIFFER
from ._population_spaces import no_own_control_words, spaces_method

if TYPE_CHECKING:
    from .setup import Setup

TEXT = section("populations")


def population_method(result: Any, setup: Setup) -> str:
    """How the groups were searched: the observations pooled, the clustering and the check,
    with the observations left out for want of their own control and the normalisation."""
    pops = result.populations
    settings = pops.settings
    units = setup.unit_words
    method = TEXT.method["pooled"].format(
        observations=count(settings["observations"], setup.unit_word),
        features=count(len(settings["features"]), "declared feature"),
        components=settings["map_components"],
        min_cells=settings["min_cells"],
        many=units,
    )
    if settings.get("spaces"):  # other feature tables: each space apart (owner, 2026-10-06)
        method = TEXT.method["spaces"].format(
            spaces=spaces_method(pops, setup), many=units, overlap=settings["same_group"]
        )
    # Observations without their own control, named once, never a missing value (audit 8).
    left = no_own_control_words(settings, setup.unit_word, units)
    method += f" ({left})" if left else ""
    method += f", {EXPERIMENTS_DIFFER}" if result.normalised else ""
    return method


def no_group_answer(method: str, pops: Any, setup: Setup) -> str | None:
    """The text of “Are there distinct groups of cells?” when no group could be searched (a missing
    value in every observation, too few of them) or none passed the check; ``None`` when
    groups were found."""
    settings = pops.settings
    units = setup.unit_words
    if not settings.get("observations") and not settings.get("spaces"):
        return wrap(
            TEXT.none["missing"].format(
                method=method,
                one=setup.unit_word,
                missing=count(settings["incomplete_observations"], setup.unit_word),
            ),
            2,
            hang=4,
        )
    if not settings.get("clustered", True):
        return wrap(
            TEXT.none["few"].format(method=method, many=units, min_cells=settings["min_cells"]),
            2,
            hang=4,
        )
    if not pops.names:
        return wrap(
            TEXT.none["one cloud"].format(method=method, many=units),
            2,
            hang=4,
        )
    return None


def unpaired_lines(result: Any) -> list[str]:
    """The conditions not compared, imaged in no biological repeat of the control."""
    unpaired = result.enrichment.attrs.get("unpaired", []) if result.enrichment is not None else []
    if not unpaired:
        return []
    return [
        wrap(
            TEXT.compared["not compared"].format(conditions=listing([str(c) for c in unpaired], 4)),
            4,
            hang=6,
        )
    ]


def control_unused(code: str) -> str:
    """Why no share is compared although a control is declared (``code``: why the biological
    repeats were not paired with it), never "no control is declared"."""
    why = (
        "the design is declared unpaired"
        if declared_unpaired(code)
        else TEXT.compared["not paired"]
    )
    return TEXT.compared["control unused"].format(why=why)


def population_assumptions(
    setup: Setup, settings: dict[str, Any], unpaired: str | None = None
) -> str:
    """“Are there distinct groups of cells?” assumptions, as a wrapped paragraph; ``unpaired``:
    the code of a declared
    control left unused (``control_unused``)."""
    units = setup.unit_words
    if setup.reference_control is not None:  # else not compared (audit 10, C24)
        compared = TEXT.assumes["compared"].format(many=units)
        tested = TEXT.assumes["tested"]
    else:
        why = control_unused(unpaired) if unpaired else "no control is declared"
        compared, tested = TEXT.assumes["not compared"].format(why=why), ""
    return wrap(
        TEXT.assumes["text"].format(
            many=units,
            compared=compared,
            tested=tested,
            purity=percent(settings["purity"]),
            neighbours=settings["neighbours"],
        ),
        2,
        hang=4,
    )
