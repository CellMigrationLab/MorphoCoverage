"""The glossary of the report: its tests, rules and terms in plain words, and their papers.

``GLOSSARY`` is a tuple of ``Term`` (``name``, ``meaning``, ``where`` in the report, the
``references``), grouped by ``section``; its text is in ``report_text/glossary.toml``. The HTML
report prints it as its last section, and ``glossary_markdown()`` is
``docs/advanced/common/glossary.md`` (a test keeps the two the same). A reference links to its DOI
only where there is one."""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from typing import Any

from ._report_text import section
from ._statistics_roles import (
    REPRODUCIBILITY_ROLE,
    UNPAIRED_ROLE,
    comparing_observations_meaning,
)
from .statistics import ALPHA


@dataclass(frozen=True)
class Reference:
    """A paper or tool: how to cite it, and its link (``None`` when there is none to give)."""

    text: str
    url: str | None = None


@dataclass(frozen=True)
class Term:
    """One glossary entry."""

    section: str
    name: str
    meaning: str
    where: str
    references: tuple[Reference, ...] = ()


# What the meanings take from the rules and from the roles of the tests.
_PLACES = {
    "ALPHA": f"{ALPHA:g}",
    "COMPARING": comparing_observations_meaning(),
    "REPRODUCIBILITY_ROLE": REPRODUCIBILITY_ROLE,
    "UNPAIRED_ROLE": UNPAIRED_ROLE,
}
_BANK = vars(section("glossary", _PLACES))


def _said(held: dict[str, Any]) -> dict[str, str]:
    """The texts of an entry of the bank, without its list of references."""
    return {key: text for key, text in held.items() if isinstance(text, str)}


_REFERENCES = {name: Reference(**_said(held)) for name, held in _BANK["references"].items()}
GLOSSARY: tuple[Term, ...] = tuple(
    Term(
        group,
        name,
        **_said(held),
        references=tuple(_REFERENCES[r] for r in held.get("references", ())),
    )
    for group, terms in _BANK["terms"].items()
    for name, held in terms.items()
)
# The words the report uses for each term, for its inline tooltips (``html_report``): a term
# not listed here is in the glossary only. Matched whole, ignoring case.
PHRASES: dict[str, tuple[str, ...]] = {k: tuple(v) for k, v in _BANK["phrases"].items()}


def glossary_terms(unpaired: bool = False, in_fields: bool = True) -> tuple[Term, ...]:
    """The glossary a page reads: with ``unpaired`` (a declared unpaired design), the terms
    defined by the paired t-test defined by Welch's, without the term the design replaces (a
    paired run whose data pair nothing); ``in_fields`` as for
    ``comparing_observations_meaning``."""
    terms = GLOSSARY
    if unpaired:
        other = _BANK["unpaired"]
        kept = (t for t in terms if t.name != "Unpaired design")
        terms = tuple(replace(t, **_said(other.get(t.name, {}))) for t in kept)
    if in_fields:
        return terms
    said = comparing_observations_meaning(), comparing_observations_meaning(in_fields=False)
    # No field: no well and no larger unit either (a lane in a lane); the rows' own things.
    asked = "whether these wells differ", "whether these cells differ"
    larger = r": the unit a microscopist .*", ". Most answers count these."
    meant = [re.sub(*larger, t.meaning.replace(*said).replace(*asked)) for t in terms]
    return tuple(replace(t, meaning=m) for t, m in zip(terms, meant, strict=True))


def without_its_field(text: str) -> str:
    """``text`` without what compares the observations with their field: each is a field."""
    for said in _BANK["in_a_field"]:
        text = text.replace(said, "")
    return text


def of_whole_wells(text: str) -> str:
    """``text``, written of cells, for observations that are wells: none is in a well or a field."""
    for said, instead in _BANK["whole_wells"].items():
        text = text.replace(said, instead)
    return text


def slug(term: Term) -> str:
    """The anchor of ``term``'s entry in the HTML report (``g-mean-precision-rule``)."""
    return "g-" + "-".join("".join(c if c.isalnum() else " " for c in term.name.lower()).split())


def _reference_markdown(reference: Reference) -> str:
    return f"[{reference.text}]({reference.url})" if reference.url else reference.text


def glossary_markdown() -> str:
    """``docs/advanced/common/glossary.md``: the glossary by section."""
    lines = [
        "# Glossary",
        "",
        _BANK["intro"],
    ]
    section = None
    for term in GLOSSARY:
        if term.section != section:
            section = term.section
            lines += ["", f"## {section}"]
        lines += ["", f"**{term.name}.** {term.meaning}", "", f"*Where:* {term.where}."]
        if term.references:
            refs = "; ".join(_reference_markdown(r) for r in term.references)
            lines.append(f"*See:* {refs}")
    return "\n".join(lines) + "\n"


__all__ = ["GLOSSARY", "PHRASES", "Reference", "Term", "glossary_markdown", "slug"]
