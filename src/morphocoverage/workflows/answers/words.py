"""The words of a report, from what was registered (private; ``answers``)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from ..._wording import count, listing
from ...sampling_unit._text_bank import section

TEXT = section("words")

# Names written out before "and N more".
NAMED = 3


@dataclass(frozen=True)
class Words:
    """What the report calls its observations (``one``, ``many``: nucleus, nuclei), whether
    ``fields`` of view were recorded (else a blot, a table of values: nothing was imaged as far as
    the report knows), whether ``wells`` were, whether each field holds one observation
    (``alone``), and whether each feature is ``plotted`` (not an image embedding alone)."""

    one: str = "cell"
    many: str = "cells"
    fields: bool = True
    wells: bool = True
    alone: bool = False
    plotted: bool = True

    def __call__(self, text: str, **values: Any) -> str:
        """``text`` with its places filled: ``{one}``, ``{many}``, ``{image}`` (measure, without
        fields), ``{place}`` (in each well, when wells were recorded),
        ``{number}`` (of what the next experiment images), ``{compare}`` (where to
        compare the repeats) and the ``values``."""
        one, many = (word.replace("_", " ") for word in (self.one, self.many))
        image = "image" if self.fields else "measure"
        named = {"one": one, "many": many, "Many": capital(many), "a": _article(one)}
        named |= {"image": image, "Image": capital(image), "imaged": f"{image}d"}
        named["Imaged"] = f"{capital(image)}d"
        named["place"] = TEXT.place["wells" if self.wells else "no wells"]
        named["number"] = TEXT.number["fields" if self.fields else "no fields"]
        named["compare"] = TEXT.compare["plotted" if self.plotted else "not plotted"]
        return text.format(**{**named, **values})


def _article(word: str) -> str:
    return "an" if word[:1] in "aeio" else "a"


def capital(text: str) -> str:
    """``text`` with its first letter in upper case."""
    return text[:1].upper() + text[1:]


def about(text: str, condition: Any) -> str:
    """``text`` of the rules with "the condition" named: ``no repeat holds both drugA and its
    control``."""
    return text.replace("the condition", str(condition).split(" vs ")[0], 1)


def held(have: float, needed: float) -> str:
    """The fields that are there, beside those ``needed``: never the same number for both."""
    close = have < needed and f"{have:.0f}" == f"{needed:.0f}"
    return f"{have:.1f} on average" if close else f"{have:.0f}"


def names(found: Sequence[Any]) -> str:
    """``X, Y, Z and 6 more``."""
    return listing([str(name) for name in found], NAMED)


def of(n: int, total: int, word: str) -> dict[str, Any]:
    """The values of an answer that counts: ``{n} of {of}`` and ``{are}``."""
    return {"n": f"{n:,}", "of": count(total, word), "are": "is" if 1 in (n, total) else "are"}
