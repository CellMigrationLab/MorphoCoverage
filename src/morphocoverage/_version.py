"""Which MorphoCoverage computed a result, in words (private; owner, 2026-12-23).

Shared-private: used by ``workflows._results``, which prints it in every report and plan.
"""

from __future__ import annotations

DISTRIBUTION = "morphocoverage"
DEVELOPMENT_COPY = "development copy"


def version_text() -> str:
    """``MorphoCoverage 0.4.0``; with the commit when it was installed from a git address, and
    ``development copy`` for an editable install, whose code may be newer than that version."""
    from morphobricks_preprocessing.entry_identity import EDITABLE_INSTALL, library_identity

    found = library_identity(DISTRIBUTION)
    if "version" not in found:  # a source tree on the path without an install
        return "MorphoCoverage (version unknown: not installed)"
    commit, editable = found["vcs_commit"], found.get("uncertain") == EDITABLE_INSTALL
    detail = f" (commit {commit[:12]})" if commit else f" ({DEVELOPMENT_COPY})" if editable else ""
    return f"MorphoCoverage {found['version']}{detail}"


def made_with(version: str) -> str:
    """The closing line of a text report or plan."""
    return f"Made with {version}."
