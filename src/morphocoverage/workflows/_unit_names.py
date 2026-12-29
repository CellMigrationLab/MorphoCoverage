"""The report's words for a sampling unit that is not a field of view (private).

The answers are written of fields. When the table's sampling unit is a column the user chose (a
well, an animal, a lane), or each row, the finished text and page say that instead: "How many
wells", never "read well where this says field". Only words change, in one place, after every
answer is written; no number does. The answers also call a technical repeat a well: here that is
"technical repeat", so the unit and the level above it are never one word. The text keeps "field"
when the column's name makes no plain word, or when a label of the table itself holds one of the
words replaced ("well 3" is a label, kept as written).
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

import pandas as pd

from .._wording import plural
from ..sampling_unit._text_bank import section

UNIT_NAMES = "sampling_unit_words"  # the setting that holds them: the singular, the plural

# An identifier's ending, and names that are a field's own or name nothing.
_ID = re.compile(r"[ _-]*(id|identifier|name|label|number|no|nr|index)$", re.IGNORECASE)
_NO_WORD = frozenset({"fov", "field", "image", "position", "site", "unit", "sample", "file", "id"})
# Kept as written: a quoted name, a field of view named as such, and the sentences that say
# there is none. A phrase may run over a line's end.
_KEPT = (
    r"(?<!\w)(?:'|&#x27;)[\w.]+(?:'|&#x27;)",
    r"fields?\s+of\s+view",
    r"no\s+field\s+recorded",
    r"no\s+fields\s+are\s+recorded",
    r"counts\s+as\s+one\s+field",
    r"names\s+the\s+field",
    r"a\s+field,\s+a\s+well\s+or\s+an\s+animal",  # the units a column can name
    r"·\s+\w+",  # a column in the key of a unit
    r"A\s+well,\s+dish\s+or\s+coverslip",
    r"\bwell\s+[A-P]?\d+\b",  # a label
    r"\b(?:as|how)\s+well\b",
    r"\bwell\s+(?:enough|within|above|below|known)\b",
)
# The glossary's entry on the field, for another unit.
_OWN_UNIT = section("declared").unit["glossary"]
# Longer phrases first; a phrase that runs over a line's end keeps the line's end before it.
# ``{one}`` and ``{many}``: the unit's words.
_REWRITTEN = (
    (r"\bField \(FOV\)", "{one} (sampling unit)"),
    (r"\bOne imaged position of the stage: the unit a microscopist acquires\b", _OWN_UNIT),
    (r"\bOne imaged position of the stage\b", "One {one}"),
    (r"(?<=fields to )image\b", "sample"),
    (r"\bimage(?=\s+fields\s+in\b)", "take"),
    (r"(?<=should I )image\b", "sample"),
    (r"\bwells(?=,\s+technical\s+repeats\s+or\b)", "dishes"),
    (r"\bfields(?=\s+of\s+one\s+repeat\b)", "units"),  # after "wells, technical repeats or"
    (r"\bWell \(technical repeat\)", "technical repeat"),
    (r"\bculture,\s+staining\s+and\s+imaging\b", "conditions"),
    (r"\bwells\s+or\s+dishes\b", "technical repeats"),
    (r"\bdish\s+or\s+well\b", "technical repeat"),
    (r"(?<=of one )well\s+or\s+repeat\b", "repeat"),
    (r"\bwells\s+or\s+repeats\b", "technical or biological repeats"),
    (r"\bwells\b", "technical repeats"),
    (r"\bwell\b", "technical repeat"),
    (r"\bfields(?:'|&#x27;)", "{of_many}"),
    (r"\bfields\b", "{many}"),
    (r"\bfield\b", "{one}"),
    (r"\brepeats\s+that\s+imaged\s+both\b", "repeats that hold both"),
    (r"\brepeats\s+imaged\s+both\b", "repeats hold both"),
    (r"\brepeat\s+(?:that\s+)?imaged\s+both\b", "repeat that holds both"),
    (r"\bimaged\b", "measured"),
)
_REPLACED = re.compile(r"\b(fields?|imaged|wells?(?!\s+[A-P]?\d))\b", re.IGNORECASE)
_ALTERNATIVES = [f"(?P<p{i}>{pattern})" for i, (pattern, _) in enumerate(_REWRITTEN)]
_WORDS = re.compile("|".join([f"(?P<kept>{'|'.join(_KEPT)})", *_ALTERNATIVES]), re.IGNORECASE)
# Where each row is the unit, the unit has the name of what was measured: "8 bands in 8 bands".
_TWICE = re.compile(r"(?<=\d )(\w+)( in \d+ )\1\b|(?<=count )(\w+)(, and not only )\3\b")
_GAP = re.compile(r"( {2,})")
_UNREAD = re.compile(r"(<(script|style|code|pre)\b.*?</\2>)", re.DOTALL)
_TEXT = re.compile(r">([^<]+)<")


def row_names_for(objects: pd.DataFrame, setup: Any) -> tuple[str, str] | None:
    """The words of tables whose rows are the units, those of the observations (lane, lanes), or
    ``None`` as in ``unit_names``."""
    names = (setup.unit_word.replace("_", " "), setup.unit_words.replace("_", " "))
    return None if _has_replaced_words(objects) else names


def unit_names(column: str, objects: pd.DataFrame) -> tuple[str, str] | None:
    """The unit ``column`` names in words, singular and plural (``mouse_id``: ``mouse``,
    ``mice``), or ``None`` when its name makes no plain word, or a label of ``objects`` holds a
    word that would be replaced."""
    word = re.sub(r"[ _-]+", " ", _ID.sub("", str(column))).strip().lower()
    if not re.fullmatch(r"[a-z]{3,}( [a-z]+)*", word) or _NO_WORD & set(word.split()):
        return None
    return None if _has_replaced_words(objects) else (word, plural(word))


def _has_replaced_words(objects: pd.DataFrame) -> bool:
    """Whether a column's name, or a text value of ``objects``, holds a word replaced here."""
    texts = [str(c) for c in objects.columns if str(c).lower() not in ("well", "wells")]
    for column in objects.select_dtypes(exclude="number"):
        texts += [str(value) for value in objects[column].drop_duplicates()]
    return any(_REPLACED.search(text) for text in texts)


def _said(text: str, names: Sequence[str]) -> str:
    """``text`` with its fields in the unit's words, capitals kept."""

    def word(match: re.Match) -> str:
        found = match.group(0)
        if match.group("kept") is not None:
            return found
        i = int(match.lastgroup[1:])
        one, many = names
        of_many = f"{many}'" if many.endswith("s") else f"{many}'s"
        written = _REWRITTEN[i][1].format(one=one, many=many, of_many=of_many)
        written = written[:1].upper() + written[1:] if found[:1].isupper() else written
        return "".join(re.findall(r"\n *", found)) + written  # the line's end, kept

    def once(match: re.Match) -> str:
        measured, between, counted, only = match.groups()
        return f"{measured}{between}rows" if measured else f"rows{only}{counted}"

    return _TWICE.sub(once, re.sub(r" +\n", "\n", _WORDS.sub(word, text)))


def in_unit_names(text: str, names: Sequence[str] | None) -> str:
    """The report's plain ``text`` in the unit's words (``names``; unchanged without). A table's
    cell gives up, or takes, the spaces after it, so the columns stay in line."""
    if names is None:
        return text
    pairs = zip(text.split("\n"), _said(text, names).split("\n"), strict=True)
    return "\n".join(_aligned(was, line) for was, line in pairs)


def _aligned(was: str, line: str) -> str:
    """``line``, which was ``was``, with the gaps between a table's cells kept in line."""
    before, after = _GAP.split(was), _GAP.split(line)
    if was == line or len(before) != len(after):
        return line
    for i in range(1, len(after), 2):
        if before[i - 1]:
            after[i] = " " * max(2, len(after[i]) + len(before[i - 1]) - len(after[i - 1]))
    return "".join(after)


def markup_in_unit_names(markup: str, names: Sequence[str] | None) -> str:
    """The page's ``markup`` in the unit's words: its text only, never its tags, code, styles or
    scripts."""
    if names is None:
        return markup
    out, last = [], 0
    for held in _UNREAD.finditer(markup):
        out += [_text_nodes(markup[last : held.start()], names), held.group(0)]
        last = held.end()
    return "".join([*out, _text_nodes(markup[last:], names)])


def _text_nodes(markup: str, names: Sequence[str]) -> str:
    return _TEXT.sub(lambda m: f">{_said(m.group(1), names)}<", markup)


def names_of(settings: Any) -> Sequence[str] | None:
    """The unit's words a report's ``settings`` hold, or ``None``: it samples fields."""
    return (settings or {}).get(UNIT_NAMES)
