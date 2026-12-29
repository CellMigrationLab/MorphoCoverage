"""Every answer of a page against the tables of ``workflows.answers``: one module per section, whose
templates are the only sentences the page may say."""

from __future__ import annotations

import html
import re
from collections.abc import Iterator
from types import ModuleType
from typing import Any

from morphocoverage.workflows.answers import (
    compared,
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

MODULES = (
    *(compared, conditions, enough, fields, groups, images, known, limits),
    *(next_time, overall, overview, plan, short),
)
NOT_COMPARED = compared.TEXT.answers
# The tables each section takes its answers from.
TABLES: dict[str, tuple[Any, ...]] = {
    "overview": (overview.TEXT.answers,),
    "before-compare": (images.TEXT.answers,),
    "inspect": (fields.TEXT.answers,),
    "dataset": (overall.TEXT.answers, groups.TEXT.answers, NOT_COMPARED),
    "new-states": (groups.TEXT.new_answers,),
    "conditions": (conditions.TEXT.answers, NOT_COMPARED),
    "enough": (enough.TEXT.answers, enough.TEXT.lines, enough.TEXT.precise, NOT_COMPARED),
    "plan": (plan.TEXT.lines,),
    "next": (next_time.TEXT.fields, next_time.TEXT.repeats),
    "controls": (known.TEXT.answers, NOT_COMPARED),
    "files": (limits.TEXT.files,),
}

CARD = re.compile(r'<section class="card" id="([\w-]+)">(.*?)</section>', re.DOTALL)
ANSWER = re.compile(r'<p class="answer">(.*?)</p>', re.DOTALL)
LINE = re.compile(r"<tr[^>]*><td><strong>.*?</strong></td><td>(.*?)</td></tr>", re.DOTALL)
TIP = re.compile(r'<span class="tip".*?</span>', re.DOTALL)  # a term's meaning, on hover


def templates(module: ModuleType) -> Iterator[str]:
    """Every sentence of a section's module: its constants, and what its tables hold."""

    def held(value: Any) -> Iterator[str]:
        if isinstance(value, str):
            yield value
        elif isinstance(value, dict):
            for one in value.values():
                yield from held(one)
        elif isinstance(value, tuple):
            for one in value:
                yield from held(one)

    yield from held(vars(module.TEXT))


def _pattern(key: str) -> re.Pattern[str]:
    """What an answer of section ``key`` can look like: its templates, filled, one after another."""
    said = [text for table in TABLES[key] for text in table.values() if text]
    said = [text.replace("the condition", "{condition}") for text in said]  # named (``about``)
    parts = [re.sub(r"\\{\w+\\}", ".*?", re.escape(text.strip())) for text in said]
    one = "|".join(f"(?:{part})" for part in parts)
    return re.compile(f"(?:{one})(?: (?:{one}))*", re.DOTALL)


def _text(markup: str) -> str:
    return " ".join(html.unescape(re.sub(r"<[^>]+>", "", TIP.sub("", markup))).split())


def answers_of(page: str) -> Iterator[tuple[str, str]]:
    """Each section's answer, and the line of each condition: ``(section, its text)``."""
    for key, body in re.findall(
        r'<section class="card" id="([\w-]+)">(.*?)</section>', page, re.DOTALL
    ):
        if key not in TABLES:
            continue
        # Each question of the dataset has its answer, the groups' in the Details of the maps.
        shown = body if key == "dataset" else body.split("<details")[0]
        yield from (
            (key, _text(said))
            for said in re.findall(r'<p class="answer">(.*?)</p>', shown, re.DOTALL)
        )
        if key in ("conditions", "enough", "plan"):
            shown = body if key == "conditions" else shown  # its lines are in Details
            for said in re.findall(
                r"<tr[^>]*><td><strong>.*?</strong></td><td>(.*?)</td></tr>", shown, re.DOTALL
            ):
                yield key, _text(said.replace("<br>", " "))


def unwritten(page: str) -> list[tuple[str, str]]:
    """The answers of ``page`` that no table holds: ``(section, its text)``."""
    return [(key, said) for key, said in answers_of(page) if not _pattern(key).fullmatch(said)]


__all__ = ["MODULES", "answers_of", "templates", "unwritten"]
