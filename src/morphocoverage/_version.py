"""Which MorphoCoverage computed a result, in words (private; owner, 2026-12-23).

Shared-private: used by ``workflows._results``, which prints it in every report and plan.
"""

from __future__ import annotations

import json
from importlib import metadata

DISTRIBUTION = "morphocoverage"
DEVELOPMENT_COPY = "development copy"


def version_text() -> str:
    """``MorphoCoverage 0.4.0``; with the commit when it was installed from a git address, and
    ``development copy`` when it runs from a folder, whose code may be newer than that version."""
    try:
        found = metadata.distribution(DISTRIBUTION)
    # fallback: a source tree on the path without an install has no version to name
    except metadata.PackageNotFoundError:
        return "MorphoCoverage (version unknown: not installed)"
    origin = json.loads(found.read_text("direct_url.json") or "{}")
    commit = origin.get("vcs_info", {}).get("commit_id")
    if commit:
        return f"MorphoCoverage {found.version} (commit {commit[:12]})"
    copy = f" ({DEVELOPMENT_COPY})" if "dir_info" in origin else ""
    return f"MorphoCoverage {found.version}{copy}"


def made_with(version: str) -> str:
    """The closing line of a text report or plan."""
    return f"Made with {version}."


__all__ = ["DEVELOPMENT_COPY", "DISTRIBUTION", "made_with", "version_text"]
