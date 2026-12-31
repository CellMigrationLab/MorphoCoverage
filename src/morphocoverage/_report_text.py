"""The reader of the text bank (private): the texts of ``report_text/<section>.toml``.

The modules below ``sampling_unit/_text_bank`` (the core, and what that module imports to fill
the places of the rules) read their texts here and fill every place themselves; all others use
``_text_bank.section``.
"""

from __future__ import annotations

import re
import tomllib
from collections.abc import Mapping
from functools import cache
from importlib.resources import files
from types import SimpleNamespace
from typing import Any


def _filled(value: Any, rules: Mapping[str, str]) -> Any:
    """``value`` with the places of the ``rules`` filled, tables and lists included."""
    if isinstance(value, dict):
        return {key: _filled(held, rules) for key, held in value.items()}
    if isinstance(value, list):
        return tuple(_filled(held, rules) for held in value)
    if not isinstance(value, str):
        return value
    # A long sentence is on several lines of its file.
    text = value.replace("\n", " ").strip() if "\n" in value else value
    if not rules:
        return text
    return re.sub(r"\{([A-Z_]{2,})\}", lambda place: rules[place[1]], text)


@cache
def _read(name: str) -> dict[str, Any]:
    """The file of the section ``name``, its places as written."""
    file = files("morphocoverage").joinpath("report_text", f"{name}.toml")
    return tomllib.loads(file.read_text("utf-8"))


def section(name: str, rules: Mapping[str, str] | None = None) -> SimpleNamespace:
    """The texts of the section ``name``: each key of its file is an attribute. The places in
    capitals are filled with ``rules``, when given."""
    return SimpleNamespace(**_filled(_read(name), rules or {}))


__all__ = ["section"]
