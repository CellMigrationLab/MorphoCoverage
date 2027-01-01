"""“Are there distinct groups?” and “Do some fields hold a new kind?” (private; ``answers``)."""

from __future__ import annotations

from collections.abc import Mapping

from ..._wording import count, listing
from ...sampling_unit._text_bank import section
from .words import Words

TEXT = section("groups")


def answer(words: Words, state: str, groups: int = 0) -> str:
    """The answer; ``state``: a key of ``ANSWERS``."""
    return words(TEXT.answers[state], groups=count(groups, "group"))


def about(searched: Mapping[str, str] | None, maps: str) -> str:
    """How the groups were searched, and where on the page's ``maps`` (their markup) the UMAP
    searched is: the view of the values of each feature space (``searched``: ``searched_on``)."""
    views = {space: view for space, view in (searched or {}).items() if view and maps}
    if not views:  # none was searched, or the page has no map of them
        return TEXT.general
    others = [space for space in searched or () if space not in views]
    said = [TEXT.general, "" if others else TEXT.shown]
    if 'data-key="values"' in maps or others:
        by_view: dict[str, list[str]] = {}
        for space, view in views.items():
            by_view.setdefault(view, []).append(space)
        if len(by_view) == 1 and not others:
            said.append(TEXT.found_on.format(view=next(iter(by_view))))
        else:
            each = [TEXT.for_space.format(view=v, spaces=listing(s)) for v, s in by_view.items()]
            said.append(TEXT.found_on_each.format(views="; ".join(each)))
        if others:
            said.append(TEXT.others_not_shown.format(spaces=listing(others)))
    return " ".join(s for s in said if s)


def new_kind(
    words: Words, listed: int, held: int, informative: bool = True, every: bool = True
) -> str:
    """How many fields are listed for a new kind, and how many observations of it they ``held``
    in all; ``every``: no group was too small to look in."""
    if not listed:
        return TEXT.new_answers["few" if not informative else "none" if every else "some"]
    cells = count(held, words("{one}"), words("{many}"))
    return words(TEXT.new_answers["listed"], fields=count(listed, "field"), held=cells)
