"""One rule for names that would overwrite each other in a folder (private): the figures of
``plots``, the page's figures and the CSVs of its maps.

Some file systems (Windows, macOS) read ``Area.png`` and ``area.png`` as one file, so names are
compared without case.
"""

from __future__ import annotations


def unique_name(stem: str, taken: set[str]) -> str:
    """``stem``, with a counter (``area_2``) when ``taken`` holds it, compared without case;
    added to ``taken``."""
    unique, n = stem, 1
    while unique.casefold() in taken:
        n += 1
        unique = f"{stem}_{n}"
    taken.add(unique.casefold())
    return unique


__all__ = ["unique_name"]
