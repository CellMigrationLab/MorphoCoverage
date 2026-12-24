"""MorphoCoverage's settings (MorphoBricks-Spec ADR 0011, migration row 7): load, modify, run.

The brick's part of ADR 0011's conformance: the defaults file equals the configuration
dataclasses (one source), load, save and load again give the same parameters, a refusal names
the setting, and ``objective_config`` / ``calibration_settings`` build the objects the analyses
take.
"""

from __future__ import annotations

import dataclasses
import json

import pytest

from morphocoverage import ObjectiveConfig, RareTarget, SamplingObjective
from morphocoverage import settings as mcs
from morphocoverage.sufficiency import CalibrationSettings
from morphocoverage.workflows._entry_settings import declaration

RARE = {
    "detection_probability": 0.95,
    "min_fov_occurrences": 3,
    "phenotype": "mitotic",
    "object_prevalence": 0.02,
}


def _field_defaults(kind: type) -> dict[str, object]:
    """Each field of a dataclass with a default (None defaults are 'off by default')."""
    return {
        f.name: f.default
        for f in dataclasses.fields(kind)
        if f.default is not dataclasses.MISSING and f.default is not None
    }


def test_the_defaults_file_has_the_sections_of_adr_0011_row_7() -> None:
    assert tuple(mcs.declared()) == mcs.SECTIONS


def test_every_section_but_common_is_the_entrys() -> None:
    """The entry declares keys of every section and of no other; ``common`` holds none."""
    assert {key.split(".", 1)[0] for key in declaration()} == {*mcs.SECTIONS} - {mcs.COMMON}
    assert mcs.declared()[mcs.COMMON] == {}


@pytest.mark.parametrize(
    ("section", "kind"),
    [("rare", RareTarget), ("calibration", CalibrationSettings)],
)
def test_the_defaults_file_equals_the_dataclass_fields(section, kind) -> None:
    declared = mcs.declared()[section]
    assert set(declared) == {f.name for f in dataclasses.fields(kind)}
    defaults = {k: e.default for k, e in declared.items() if e.has_default}
    assert defaults == _field_defaults(kind)


def test_the_objective_is_off_by_default_and_then_objective_configs() -> None:
    declared = mcs.declared()["objective"]
    fields = {f.name for f in dataclasses.fields(ObjectiveConfig)} - {"rare"}
    assert set(declared) == fields
    assert not declared["objective"].has_default  # the entry: the declared targets' objective
    assert mcs.objective_config({}) == ObjectiveConfig()


def test_load_modify_save_load_gives_the_same_parameters(tmp_path) -> None:
    loaded = mcs.load_settings({"objective": {"objective": "balanced"}, "rare": RARE})
    calibration = {"fov_counts": [2, 4], "draws": 5, "random_state": 0}
    changed = mcs.update_settings(loaded, {"calibration": calibration})
    assert loaded.get("calibration", {}) == {}  # the modify step leaves its input
    for suffix in (".toml", ".json"):
        path = mcs.save_settings(changed, tmp_path / f"settings{suffix}")
        again = mcs.load_settings(path)
        assert again == changed
        assert mcs.request_parameters(again, "rare") == {**again["common"], **RARE}
    config = mcs.objective_config(changed)
    assert config.objective is SamplingObjective.BALANCED
    assert config.rare == RareTarget(**RARE)
    assert mcs.calibration_settings(changed) == CalibrationSettings((2, 4), 5, 0)


def test_the_defaults_give_the_default_objective_and_no_calibration() -> None:
    settings = mcs.load_settings()
    # The one Spec default of the declaration (ADR 0017 UD2), and an execution setting.
    assert settings["entry"] == {"design": "paired", "n_jobs": 0}
    assert settings["common"] == {}  # no shared key (Spec ADR 0013): MorphoCoverage takes none
    assert mcs.objective_config(settings) == ObjectiveConfig()
    assert mcs.calibration_settings(settings) is None


@pytest.mark.parametrize(
    ("changes", "named"),
    [
        ({"entry": {"nope": 1}}, "entry.nope"),
        ({"elsewhere": {"x": 1}}, "elsewhere"),
        ({"objective": {"objective": "most"}}, "objective"),
        ({"objective": {"objective": "rare_discovery"}}, "objective"),  # needs [rare]
        ({"rare": {"phenotype": "mitotic"}}, "rare"),
        ({"calibration": {"draws": 3}}, "calibration"),
        ({"calibration": {"fov_counts": [], "draws": 3, "random_state": 0}}, "fov_counts"),
    ],
)
def test_a_refusal_names_the_setting(changes, named) -> None:
    with pytest.raises(mcs.SettingsError, match=named):
        mcs.load_settings(changes)
    with pytest.raises(mcs.SettingsError, match=named):
        mcs.update_settings(mcs.load_settings(), changes)


@pytest.mark.parametrize(
    ("unknown", "named"), [({"entry": {"nope": 1}}, "entry.nope"), ({"elsewhere": {}}, "elsewhere")]
)
def test_an_unknown_name_is_refused_on_saving_as_on_loading(unknown, named, tmp_path) -> None:
    with pytest.raises(mcs.SettingsError, match=named) as loading:
        mcs.load_settings(unknown)
    for suffix in (".toml", ".json"):
        path = tmp_path / f"settings{suffix}"
        with pytest.raises(mcs.SettingsError) as saving:
            mcs.save_settings(unknown, path)
        assert str(saving.value) == str(loading.value)
        assert not path.exists()


def test_another_settings_version_is_refused(tmp_path) -> None:
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({"settings_version": 2, "entry": {}}))
    with pytest.raises(mcs.SettingsError, match="settings_version"):
        mcs.load_settings(path)


def test_a_none_is_refused_in_toml(tmp_path) -> None:
    settings = mcs.load_settings()
    settings["entry"]["readout"] = None
    with pytest.raises(mcs.SettingsError, match="null"):
        mcs.save_settings(settings, tmp_path / "s.toml")
    assert not (tmp_path / "s.toml").exists()


def test_entry_settings_are_read_and_written_with_common_empty(tmp_path) -> None:
    loaded = mcs.load_settings({"entry": {"aim": "both", "fovs": "fovs.csv"}})
    assert loaded["common"] == {} and loaded["entry"]["aim"] == "both"
    path = mcs.save_settings(loaded, tmp_path / "settings.toml")
    assert mcs.load_settings(path) == loaded
