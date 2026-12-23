"""One rule for names that would overwrite each other in a folder (private): the figures of
``plots``, the page's figures and the CSVs of its maps.

Some file systems (Windows, macOS) read ``Area.png`` and ``area.png`` as one file, and an
accent typed as one character or as two, so names are compared without either difference.
"""

from __future__ import annotations

import unicodedata
from pathlib import Path


def _compared(stem: str) -> str:
    return unicodedata.normalize("NFC", unicodedata.normalize("NFC", stem).casefold())


def names_in(folder: Path, suffix: str) -> set[str]:
    """The names ``folder`` holds with ``suffix``, as ``unique_name`` compares them."""
    return {_compared(path.stem) for path in folder.glob(f"*{suffix}")}


def unique_name(stem: str, taken: set[str]) -> str:
    """``stem``, with a counter (``area_2``) when ``taken`` holds it, compared without case
    or accent form; added to ``taken``."""
    unique, n = stem, 1
    while _compared(unique) in taken:
        n += 1
        unique = f"{stem}_{n}"
    taken.add(_compared(unique))
    return unique


__all__ = ["names_in", "unique_name"]
