"""The reports the test files share (``_helpers_reports``) are the ones ``report`` gives."""

import warnings

import _helpers_reports
import pandas as pd
import pytest
from _helpers_html import _tables
from _helpers_reports import FOLDER, shared_report

from morphocoverage.workflows import Setup, report

SETUP = Setup(readout="area", control={"condition": "ctrl"}, observation_unit="cell")


@pytest.fixture
def folder(tmp_path, monkeypatch):
    monkeypatch.setenv(FOLDER, str(tmp_path))
    return tmp_path


def test_a_shared_report_is_the_report_and_is_built_once(folder, monkeypatch):
    objects, fovs = _tables()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plain = report(objects, fovs, SETUP)
    first = shared_report(objects, fovs, SETUP)
    assert first.summary("full") == plain.summary("full")
    monkeypatch.setattr(_helpers_reports, "report", None)  # building again would fail
    # The tables made again, as another test file makes them.
    second = shared_report(*_tables(), SETUP)
    assert second.summary("full") == plain.summary("full")
    assert second is not first and second.results["contrast"] is not first.results["contrast"]
    assert [path.suffix for path in folder.iterdir()] == [".pickle"]


def test_other_inputs_are_another_report(folder, monkeypatch):
    built = []
    monkeypatch.setattr(
        _helpers_reports, "report", lambda *a, **k: built.append((a, k)) or len(built)
    )
    objects, fovs = _tables()
    changed = objects.assign(area=objects["area"] + 1e-12 * objects["area"])
    other = Setup(readout="speed", control={"condition": "ctrl"}, observation_unit="cell")
    one, two = pd.DataFrame({"a": [1.0]}), pd.DataFrame({"b": [1.0]})
    asked = [
        shared_report(objects, fovs, SETUP),
        shared_report(changed, fovs, SETUP),
        shared_report(objects, fovs, other),
        shared_report(objects, fovs, SETUP, feature_tables={"one": one, "two": two}),
        # The order of the tables is an input too (the matrix's order_free scenarios).
        shared_report(objects, fovs, SETUP, feature_tables={"two": two, "one": one}),
    ]
    assert asked == [1, 2, 3, 4, 5]


def test_a_report_that_fails_is_not_kept_and_blocks_nobody(folder, monkeypatch):
    def fails(*_, **__):
        raise ValueError("refused")

    objects, fovs = _tables()
    with monkeypatch.context() as patched, pytest.raises(ValueError, match="refused"):
        patched.setattr(_helpers_reports, "report", fails)
        shared_report(objects, fovs, SETUP)
    assert not list(folder.iterdir())
