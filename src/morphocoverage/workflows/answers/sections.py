"""The sections of the page, in the order a user acts on them (private; ``answers``)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import NamedTuple

from ..._style import Status
from . import (
    conditions,
    enough,
    fields,
    groups,
    images,
    known,
    limits,
    next_time,
    overall,
    overview,
    plan,
    short,
)


class Section(NamedTuple):
    """One card: its question, its general text, what it assumes and the words of its badge."""

    title: str
    general: str = ""
    assumes: str = ""
    badges: Mapping[Status, str] = {}


SECTIONS = {
    "overview": Section(overview.TITLE, overview.GENERAL, overview.ASSUMES),
    "glance": Section(short.TITLE, short.GENERAL),
    "input-notes": Section(limits.INPUT_TITLE, limits.INPUT_GENERAL),
    "before-compare": Section(images.TITLE, images.GENERAL, images.ASSUMES, images.WORDS),
    "inspect": Section(fields.TITLE, fields.GENERAL, fields.ASSUMES, images.WORDS),
    "dataset": Section(overall.TITLE, overall.GENERAL, overall.ASSUMES),
    "populations": Section(groups.TITLE, groups.GENERAL, groups.ASSUMES),
    "new-states": Section(groups.NEW_TITLE, groups.NEW_GENERAL),
    "conditions": Section(
        conditions.TITLE,
        "",
        conditions.ASSUMES,
        conditions.WORDS,  # GENERAL: in Details
    ),
    "enough": Section(enough.TITLE, enough.GENERAL, enough.ASSUMES, enough.WORDS),
    "plan": Section(plan.TITLE, plan.GENERAL, plan.ASSUMES),
    "next": Section(next_time.TITLE, next_time.GENERAL, next_time.ASSUMES),
    "controls": Section(known.TITLE, known.GENERAL, known.ASSUMES),
    "limits": Section(limits.TITLE, limits.GENERAL),
    "files": Section(limits.FILES_TITLE),
}
