"""The words of a report, from what was registered (private; ``answers``)."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ..._wording import count, listing

# Names written out before "and N more".
NAMED = 3


@dataclass(frozen=True)
class Words:
    """What the report calls its observations (``one``, ``many``: nucleus, nuclei), whether
    ``fields`` of view were recorded (else a blot, a table of values: nothing was imaged as far as
    the report knows), whether ``wells`` were, and whether each field holds one observation
    (``alone``)."""

    one: str = "cell"
    many: str = "cells"
    fields: bool = True
    wells: bool = True
    alone: bool = False

    def __call__(self, text: str, **values: Any) -> str:
        """``text`` with its places filled: ``{one}``, ``{many}``, ``{image}`` (measure, without
        fields), ``{place}`` (in each well, when wells were recorded) and the ``values``."""
        one, many = (word.replace("_", " ") for word in (self.one, self.many))
        image = "image" if self.fields else "measure"
        place = "in each well" if self.wells else "for each condition in each repeat"
        named = {"one": one, "many": many, "Many": capital(many), "a": _article(one)}
        named |= {"image": image, "Image": capital(image), "imaged": f"{image}d"}
        named |= {"Imaged": f"{capital(image)}d", "place": place}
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


def names(found: Sequence[Any]) -> str:
    """``X, Y, Z and 6 more``."""
    return listing([str(name) for name in found], NAMED)


def of(n: int, total: int, word: str) -> dict[str, Any]:
    """The values of an answer that counts: ``{n} of {of}`` and ``{are}``."""
    return {"n": f"{n:,}", "of": count(total, word), "are": "is" if n == 1 else "are"}


def pattern(answers: Mapping[str, str]) -> re.Pattern[str]:
    """What the ``answers`` can look like once filled (for the tests)."""
    parts = [re.sub(r"\\\{\w+\\\}", ".+?", re.escape(text)) for text in answers.values()]
    return re.compile("|".join(f"(?:{part})" for part in parts), re.DOTALL)
