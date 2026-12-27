"""A settings file may leave out what has a default (Spec ADR 0007 A16)."""

from __future__ import annotations

import pytest
from _helpers_entry import certain_identity, feature_output

from morphocoverage.workflows import _entry_settings, entry

CHOICES = {"aim": "population", "features": ["x"], "readout": "x"}


@pytest.fixture(autouse=True)
def _certain(monkeypatch):
    monkeypatch.setattr(entry, "brick_identity", certain_identity)


def test_a_short_and_a_full_file_are_one_run(tmp_path) -> None:
    source = feature_output(tmp_path)
    short = tmp_path / "short.toml"
    short.write_text(
        '[entry]\naim = "population"\nfeatures = ["x"]\nreadout = "x"\n', encoding="utf-8"
    )
    full = {"entry": {**CHOICES, "design": "paired", "n_jobs": 0}}
    first = entry.run_folder(source, settings=short)
    assert "design" in first.defaults_text()
    assert entry.run_folder(source, settings=full, check=True).reused
    used = first.output / entry.SETTINGS_USED
    assert 'design = "paired"  # default' in used.read_text(encoding="utf-8")
    assert entry.run_folder(source, settings=used, check=True).reused


def test_a_required_setting_with_a_default_is_not_asked(monkeypatch) -> None:
    """No setting is both today; one that gets a default is then used and said."""
    declared = dict(_entry_settings.declaration())
    aim = declared["entry.aim"]
    changed = type(aim)(**{**vars(aim), "has_default": True, "default": "population"})
    monkeypatch.setattr(_entry_settings, "declaration", lambda: {**declared, "entry.aim": changed})
    given = {"entry.features": ["x"], "entry.readout": "x", "entry.object_set": "Cells"}
    given["entry.observation_unit"] = "object"
    found = _entry_settings.resolve(given, [], lambda _: None)
    assert found.record()["entry.aim"]["source"] == "brick_default"
