"""The guided session's answers as JSON, each label with the type the tables give it (#357).

JSON knows text, numbers and true/false, and only text as a key: a condition ``1`` used as a
key came back as ``"1"``, and a date as its text, so answers read again named conditions the
table does not hold. Labels JSON cannot hold are written as a small object that says what
they are; an answers file whose labels are text reads as it always did."""

from __future__ import annotations

import json
from collections.abc import Mapping
from datetime import date, datetime
from typing import Any

import pandas as pd

from .._seeds import plain

_PAIRS, _TIME, _DAY = "__pairs__", "__timestamp__", "__date__"


def dumps(answers: Any) -> str:
    """``answers`` as the text of an answers file."""
    return json.dumps(to_json(answers), indent=2) + "\n"


def loads(text: str) -> Any:
    """What ``dumps`` wrote; ``ValueError`` for text that is not JSON."""
    return json.loads(text, object_hook=from_json)


def to_json(value: Any) -> Any:
    """``value`` as JSON can hold it: a mapping with a key that is not text as its pairs, a
    timestamp or date as its ISO text under its type. ``TypeError`` for any other object,
    whose label could not be read back."""
    value = plain(value)
    if isinstance(value, Mapping):
        if all(isinstance(key, str) for key in value):
            return {key: to_json(held) for key, held in value.items()}
        return {_PAIRS: [[to_json(key), to_json(held)] for key, held in value.items()]}
    if isinstance(value, list | tuple):
        return [to_json(held) for held in value]
    if isinstance(value, datetime):
        return {_TIME: pd.Timestamp(value).isoformat()}
    if isinstance(value, date):
        return {_DAY: value.isoformat()}
    if value is None or isinstance(value, str | bool | int | float):
        return value
    raise TypeError(
        f"the label {value!r} ({type(value).__name__}) cannot be saved with the answers: "
        "write that column as text"
    )


def from_json(held: dict[str, Any]) -> Any:
    """``json.loads``'s ``object_hook`` for what ``to_json`` wrote."""
    if set(held) == {_PAIRS}:
        return {tuple(key) if isinstance(key, list) else key: value for key, value in held[_PAIRS]}
    if set(held) == {_TIME}:
        return pd.Timestamp(held[_TIME])
    if set(held) == {_DAY}:
        return date.fromisoformat(held[_DAY])
    return held
