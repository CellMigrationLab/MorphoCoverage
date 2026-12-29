"""“Any issues with your measurements?” (private; ``answers``)."""

from __future__ import annotations

from ..._integrity_text import COPIES
from ..._style import Status
from ..._unpaired import UNPAIRED
from ..._wording import count, listing
from ...retrospective._feature_relations import NAME as DERIVED
from ...retrospective._value_checks import FEW_VALUES
from .words import Words

TITLE = "Any issues with your measurements?"
GENERAL = (
    "Each field is compared with the other fields of the same condition and repeat. Your tables "
    "are checked for errors."
)
ASSUMES = "The other fields are good. Focus and outlines are not checked here."
VALUES_GENERAL = "Your tables are checked for errors. Single {many} are not compared."
# Above the table of the copies: every answer counts them.
COPIES_TABLE = (
    "These fields hold the same data as another field, all of it or a part. Their {many} are "
    "counted twice in every answer. Look for the reason, for example a file read twice, and keep "
    "one of them."
)
COPIES_HEADS, FIELDS_HEADS = ("field", "same data as"), ("field", "why")
TWICE = "the same field, twice"
MANY_FEATURES = 10  # a field that differs in so many is counted in the answer
MORE_ROWS = "{n} more in report_full.txt."
# Above the table of the fields and above what is to check in the tables.
FIELDS_TABLE = (
    "These fields differ from the other fields of the same condition and repeat. Such a field can "
    "be an artefact or real biology: look at its image, then decide. Nothing was removed. You can "
    "also run the report without it: the code is below. The more features you measure, the "
    "more fields are listed: start at the top, with those that differ in most features. A feature "
    "that is 0 in most {many} lists a field easily. A whole repeat that differs is not listed: "
    "compare the repeats {compare}."
)
TABLES_TABLE = "Things to check in your files. Some can be normal for your data."
VALUES_ASSUME = "The values are good measurements."
ANSWERS = {
    "no features": "Not known: there are no named features.",
    "to check": "{things} to check.",
    "too few": "Not known: too few fields in each repeat to compare them.",
    "nothing": "Nothing to check.",
    "some": "Not all repeats could be checked.",
    "alone": "With so few {many} for each condition and repeat, no {one} is compared with others.",
    "tables": "{things} to check in the tables.",
    "details": "See Details.",
}
# Why a field is listed.
REASONS = {
    "unusual": "{feature}: {n} times the usual spread between fields, {side} ({difference})",
    "more": "; and {n}",
    "number": "{cells}. The other fields: about {others}",
    "moves": "Without this field, the mean of {feature} changes by {percent}",
}
# What the checks of the tables found: what it may be, and what to do.
TABLES = {
    "empty": "Look at their images. Normal if nothing was there.",
    "unpaired": "Not used for the test across repeats. {Image} both together.",
    "missing": "Check that this is expected.",
    "few values": "Normal for a count. Else check the measurement.",
    "computed": "You can keep one of them.",
    "readings": (
        "If they are readings of the same sample, number them in a column technical_repeat: "
        "their mean is then used."
    ),
    "proteins": (
        "Give each protein its own column of values: the values of one condition and repeat are "
        "averaged now."
    ),
    "saturated": "The values are used as they are. Measure again with a shorter exposure.",
    "gels": "Put the control on each gel. The difference in these repeats can come from the gel.",
    "controls": "Check the staining and the exposure. Use the normalised values.",
    "other": "Look at the table. If it is an error, correct it and run the report again.",
}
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
        many = f" ({most} of them in {MANY_FEATURES} features or more)" if 0 < most < listed else ""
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
    said = [words(ANSWERS[kind], things=_things(copies, listed, fields, most))]
    if features and checked == "some":
        said.append(ANSWERS["some"])
    if features and checked == "none" and not words.fields:
        said.append(words(ANSWERS["alone"]))
    if tables:
        said.append(words(ANSWERS["tables"], things=count(tables, "thing")))
        said = said[1:] if kind == "nothing" else said
    known = kind in ("nothing", "to check")
    status = Status.OK if known else Status.NOT_ASSESSED
    status = Status.CAUTION if listed or tables else status
    return Status.PROBLEM if copies else status, " ".join(said)


def unusual(feature: str, spread: float, difference: str, features: int = 1) -> str:
    """Why a field is listed: how far it is from the others (``spread``, in SD of the fields) on
    one feature, and on how many other ones."""
    side = "above" if spread > 0 else "below"
    values = {"feature": feature, "side": side, "difference": difference}
    others = count(features - 1, "other feature")
    more = REASONS["more"].format(n=others) if features > 1 else ""
    return REASONS["unusual"].format(n=f"{abs(spread):.1f}", **values) + more
