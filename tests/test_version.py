"""The version a report names (owner, 2026-12-23): an old report could not be traced to the
software that made it."""

import json
from importlib import metadata

import pytest

from morphocoverage import _version


class _Installed:
    version = "9.8.7"

    def __init__(self, origin):
        self.origin = origin

    def read_text(self, name):
        if name == "RECORD":
            return "morphocoverage/__init__.py,,"
        return None if self.origin is None else json.dumps(self.origin)


COMMIT = {"vcs_info": {"commit_id": "abcdef0123456789"}}


@pytest.mark.parametrize(
    ("origin", "said"),
    [
        (None, "MorphoCoverage 9.8.7"),
        (
            COMMIT,
            "MorphoCoverage 9.8.7 (commit abcdef012345)",
        ),
        ({"dir_info": {"editable": True}}, "MorphoCoverage 9.8.7 (development copy)"),
    ],
)
def test_the_version_names_what_was_installed(monkeypatch, origin, said):
    monkeypatch.setattr(metadata, "distribution", lambda name: _Installed(origin))
    assert _version.version_text() == said


def test_a_source_tree_without_an_install_says_so(monkeypatch):
    def absent(name):
        raise metadata.PackageNotFoundError(name)

    monkeypatch.setattr(metadata, "distribution", absent)
    assert "version unknown" in _version.version_text()


def test_every_report_and_page_names_the_version():
    """The text closes with it, and the page says it under its title."""
    from morphocoverage.workflows._results import Plan, Report

    class _Document:
        def summary(self, questions, detail):
            return "the answers"

    for made in (Report, Plan):
        result = made({}, _Document(), None)
        for detail in ("short", "full"):
            assert result.summary(detail).endswith(f"\n\nMade with {_version.version_text()}.")
