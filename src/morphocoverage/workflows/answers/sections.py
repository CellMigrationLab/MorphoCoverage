"""The sections of the page, in the order a user acts on them (private; ``answers``)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import NamedTuple

from ..._style import Status
from ...sampling_unit._text_bank import section


class Section(NamedTuple):
    """One card: its question, its general text, what it assumes and the words of its badge."""

    title: str
    general: str = ""
    assumes: str = ""
    badges: Mapping[Status, str] = {}


def _section(name: str, part: str = "", badges: str = "", general: bool = True) -> Section:
    """The card of the file ``name``; ``part``: its texts that start so (``files_title``);
    ``badges``: the file with the words of its badge; not ``general``: it is in Details."""
    text = vars(section(name))
    words = section(badges).words if badges else {}
    said = text.get(f"{part}general", "") if general else ""
    assumes = "" if part else text.get("assumes", "")
    return Section(
        text[f"{part}title"],
        said,
        assumes,
        {Status[key.upper()]: word for key, word in words.items()},
    )


SECTIONS = {
    "overview": _section("overview"),
    "glance": _section("short"),
    "input-notes": _section("limits", "input_"),
    "before-compare": _section("images", badges="images"),
    "inspect": _section("fields", badges="images"),
    "dataset": _section("overall"),
    "populations": _section("groups", general=False),
    "new-states": _section("groups", "new_", badges="enough"),
    "conditions": _section("conditions", badges="conditions", general=False),
    "pictures": _section("pictures"),
    "enough": _section("enough", badges="enough"),
    "plan": _section("plan"),
    "next": _section("next_time"),
    "controls": _section("known", badges="known"),
    "limits": _section("limits"),
    "files": _section("limits", "files_"),
}
