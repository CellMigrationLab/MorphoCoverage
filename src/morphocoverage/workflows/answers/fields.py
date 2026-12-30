"""“Any issues with your measurements?” (private; ``answers``)."""

from __future__ import annotations

from ..._integrity_text import COPIES
from ..._style import Status
from ..._unpaired import UNPAIRED
from ..._wording import count, listing
from ...retrospective._feature_relations import NAME as DERIVED
from ...retrospective._value_checks import FEW_VALUES
from ...sampling_unit._text_bank import section
from .words import Words

TEXT = section("fields")

COPIES_HEADS, FIELDS_HEADS = ("field", "same data as"), ("field", "why")
MANY_FEATURES = 10  # a field that differs in so many is counted in the answer
# What each code of the data check (``Problem.code``) and each check of the values found.
CODES = {
    "fields_without_observations": "empty",
    "technical_repeats_without_observations": "empty",
    "repeats_without_control": "unpaired",
    UNPAIRED: "unpaired",
    "feature_values_missing": "missing",
    "several_rows": "readings",
    "no_shared_gel": "gels",
    "several_proteins": "proteins",
    "bands_saturated": "saturated",
}
CHECKS = {FEW_VALUES: "few values", DERIVED: "computed"}


def _kind(features: bool, found: bool, compared: bool) -> str:
    """Which of ``ANSWERS`` is given first."""
    if not features:
        return "no features"
    if found:
        return "to check"
    return "nothing" if compared else "too few"


def _things(copies: int, listed: int, fields: int, most: int) -> str:
    """The copies and the other fields to check, counted apart; ``most``: the fields that differ
    in ``MANY_FEATURES`` features or more, said when they are not all."""
    things = [count(copies, *COPIES)] if copies else []
    if listed:
        many = TEXT.answers["many"].format(n=most, features=MANY_FEATURES)
        many = many if 0 < most < listed else ""
        things.append(f"{listed} of {count(fields, 'field')}{many}")
    return listing(things)


def answer(
    words: Words,
    listed: int,
    fields: int,
    *,
    features: bool = True,
    checked: str = "all",
    tables: int = 0,
    copies: int = 0,
    most: int = 0,
) -> tuple[Status, str]:
    """The answer: how many ``copies`` there are, and how many other fields are ``listed``, of
    ``fields``; ``checked``: ``"all"``,
    ``"some"`` or ``"none"`` of the repeats have enough fields to compare; ``tables``: how many
    things there are to check in the tables."""
    kind = _kind(features, bool(listed or copies), checked != "none" or not words.fields)
    said = [words(TEXT.answers[kind], things=_things(copies, listed, fields, most))]
    if features and checked == "some":
        said.append(TEXT.answers["some"])
    if features and checked == "none" and not words.fields:
        said.append(words(TEXT.answers["alone"]))
    if tables:
        said.append(words(TEXT.answers["tables"], things=count(tables, "thing")))
        said = said[1:] if kind == "nothing" else said
    known = kind in ("nothing", "to check")
    status = Status.OK if known else Status.NOT_ASSESSED
    status = Status.CAUTION if listed or tables else status
    return Status.PROBLEM if copies else status, " ".join(said)


def with_per_field(words: Words, said: tuple[Status, str], conditions: int) -> tuple[Status, str]:
    """The answer ``said`` with the ``conditions`` whose number of observations per field is far
    from the control's."""
    text = TEXT.answers["per field"], count(conditions, "condition")
    first = said[1].removeprefix(TEXT.answers["nothing"])
    status = said[0] if said[0] is Status.PROBLEM else Status.CAUTION
    return status, f"{first} {words(text[0], conditions=text[1])}".strip()


def unusual(feature: str, spread: float, difference: str, features: int = 1) -> str:
    """Why a field is listed: how far it is from the others (``spread``, in SD of the fields) on
    one feature, and on how many other ones."""
    side = "above" if spread > 0 else "below"
    values = {"feature": feature, "side": side, "difference": difference}
    others = count(features - 1, "other feature")
    more = TEXT.reasons["more"].format(n=others) if features > 1 else ""
    return TEXT.reasons["unusual"].format(n=f"{abs(spread):.1f}", **values) + more
