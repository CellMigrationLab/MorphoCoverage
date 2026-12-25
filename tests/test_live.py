"""The live workflow (``workflows.live``) and its folder's manifest (``workflows._manifest``)."""

from __future__ import annotations

import ast
import dataclasses
import inspect
import os
import shutil
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from _helpers_results import _flat, _nucleus_setup, _updates, _well
from _helpers_workflows import AREA_SETUP, READOUT, _setup, _sictrl_tables, _well_acquisition

from morphocoverage import validate_input_tables
from morphocoverage._style import width
from morphocoverage.multivariate_outcomes import CovarianceError
from morphocoverage.results import Decision
from morphocoverage.retrospective import OutcomeCriterion
from morphocoverage.strategies import FixedFOVStrategy
from morphocoverage.workflows import LiveFolder, LiveTables, Setup, live_session, write_fov
from morphocoverage.workflows._manifest import ManifestReader
from morphocoverage.workflows.live import MANIFEST, print_update


def test_i4_livetables_key_is_the_fov_identity_of_the_validator():
    objects, fovs = _well_acquisition()
    # The same image_file names recur in every condition, repeat and well.
    assert fovs.duplicated("image_file").any()
    setup = _setup(rules=(FixedFOVStrategy(4),), group_cols=("condition",))
    ordered = fovs.sort_values(["biological_repeat", "acquisition_order"]).reset_index(drop=True)
    tables = LiveTables(live_session(setup))
    parts = [objects.merge(ordered.iloc[[i]][KEY], on=KEY) for i in range(len(ordered))]
    for i in range(len(ordered)):
        tables.update(pd.concat(parts[: i + 1], ignore_index=True), ordered[: i + 1])
    assert tables.key == ("condition", "biological_repeat", "technical_repeat", "image_file")
    assert [u.n_objects for u in tables.updates] == [len(p) for p in parts]
    # All at once, too.
    at_once = LiveTables(live_session(setup))
    at_once.update(pd.concat(parts, ignore_index=True), ordered)
    assert len(at_once.updates) == len(ordered)


def test_i10_sentences_use_the_observation_unit_and_need_a_control_for_unusual_ones():
    setup = _setup(observation_unit="nucleus")
    assert "over all nuclei" in setup.declaration()[0]
    without = " ".join(_setup(observation_unit="cell", control=None).declaration())
    assert "unusual cells are not assessed without a control" in without
    assert "for unusual" not in without
    objects, fovs = _well_acquisition()
    session = live_session(_setup(observation_unit="nucleus", rules=(FixedFOVStrategy(4),)))
    first = fovs.iloc[[0]]
    waiting = objects.merge(fovs.iloc[[0, 1]][KEY], on=KEY)
    update = LiveTables(session).update(waiting, first)[0]
    assert "nucleus rows wait for their FOV rows" in update.summary()


def test_i11_watch_until_stop_follows_the_objective_and_stop_on_rule_each_verdict(tmp_path):
    objects, fovs = _well_acquisition()
    fingerprint = (
        OutcomeCriterion(CovarianceError(["feature_a", "feature_b"], True), 0.5, "lower_is_better"),
    )
    setup = _setup(rules=(FixedFOVStrategy(2),), fingerprint=fingerprint)
    group = fovs[(fovs["condition"] == "control") & (fovs["biological_repeat"] == "R1")]
    for _, row in group.sort_values("acquisition_order").iterrows():
        write_fov(tmp_path, objects.merge(row.to_frame().T[KEY], on=KEY), row.to_dict())
    seen = LiveFolder(tmp_path, live_session(setup)).watch(
        interval=0.01, timeout=1, until_stop=True, on_update=None
    )
    # The objective stays unsupported (no rule decides the fingerprint), so the watch
    # does not stop (owner, 2026-10-05, #85) and reads every field.
    assert len(seen) == len(group)
    seen = LiveFolder(tmp_path, live_session(setup)).watch(
        interval=0.01, timeout=5, until_stop=True, on_update=None, stop_on="rule"
    )
    last = seen[-1].results[0]
    # With stop_on="rule", the rule stops at the second field of each well (wells
    # alternate: w0, w1, w0, w1), and watch returns once both wells stop (audit 4, P2-5).
    assert last.decision != Decision.STOP and last.rule_decision == Decision.STOP
    assert len(seen) == 4 < len(group)


KEY = ["condition", "biological_repeat", "technical_repeat", "image_file"]


def test_i2_livetables_waits_for_the_first_fov_row_before_fixing_its_key():
    objects, fovs = _well_acquisition()
    setup = _setup(rules=(FixedFOVStrategy(4),))
    ordered = fovs.sort_values(["condition", "biological_repeat", "acquisition_order"])
    ordered = ordered.reset_index(drop=True)
    parts = [objects.merge(ordered.iloc[[i]][KEY], on=KEY) for i in range(len(ordered))]
    tables = LiveTables(live_session(setup))
    for i in range(len(ordered)):
        grown = pd.concat(parts[: i + 1], ignore_index=True)
        tables.update(grown, ordered[:i])  # the field's objects arrive first ...
        tables.update(grown, ordered[: i + 1])  # ... then its FOV row
    assert tables.key == ("condition", "biological_repeat", "technical_repeat", "image_file")
    assert [u.n_objects for u in tables.updates] == [len(p) for p in parts]


def test_i14_livetables_key_is_built_from_the_validator_resolvers():
    objects, fovs = _well_acquisition()
    one = fovs[(fovs["condition"] == "control") & (fovs["biological_repeat"] == "R1")].copy()
    mine = objects.merge(one[KEY], on=KEY)
    # A producer that writes every column leaves the optional ones empty.
    one["technical_repeat"], mine["technical_repeat"] = None, None
    one["position_id"], mine["position_id"] = None, None
    tables = LiveTables(live_session(_setup(rules=(FixedFOVStrategy(4),), stage_cols=None)))
    assert len(tables.update(mine, one)) == len(one)
    data = validate_input_tables(mine, fovs=one, feature_cols=[READOUT])
    assert tables.key == data.fov_key == ("condition", "biological_repeat", "image_file")


def test_i16_one_observation_reads_in_the_singular():
    fov = pd.DataFrame({"position_id": ["P1"]})
    one = pd.DataFrame({"position_id": ["P1"], READOUT: [1.0]})
    session = live_session(Setup(readout=READOUT, rules=(FixedFOVStrategy(4),)))
    (update,) = LiveTables(session).update(one, fov)
    assert "P1: 1 object (read in" in update.summary()


SETUP = Setup(readout="x", observation_unit="cell")


def _field(well: str, index: int, n: int = 5, shift: float = 0.0):
    """One field's objects and metadata, deterministic."""
    values = 100.0 + shift + np.arange(n, dtype=float) + index
    metadata = {
        "condition": "MOCK",
        "biological_repeat": "R1",
        "technical_repeat": well,
        "image_file": f"{well}_f{index:03d}.tif",
    }
    return pd.DataFrame({"x": values}), metadata


def _folder_session(folder, rule_fovs: int = 2) -> LiveFolder:
    return LiveFolder(folder, live_session(SETUP, rules=(FixedFOVStrategy(rule_fovs),)))


def _fields_in(live: LiveFolder) -> int:
    return sum(len(group._parts) for group in live.session._groups.values())


def test_p2_5_watch_until_stop_waits_for_every_group(tmp_path):
    # Two wells acquired in turn; the rule stops each well at its second field.
    for index in range(3):
        for well in ("A01", "B01"):
            write_fov(tmp_path, *_field(well, index))
    seen = _folder_session(tmp_path).watch(
        interval=0.01, timeout=5, until_stop=True, on_update=None
    )
    # A01 stops at update 3, B01 still continues there; both stop at update 4.
    assert len(seen) == 4
    assert seen[-1].fov_metadata["technical_repeat"] == "B01"
    latest = _folder_session(tmp_path).watch(
        interval=0.01, timeout=5, until_stop="latest_group", on_update=None
    )
    assert len(latest) == 3 and latest[-1].fov_metadata["technical_repeat"] == "A01"
    with pytest.raises(ValueError, match="until_stop"):
        _folder_session(tmp_path).watch(interval=0.01, until_stop="first_group")


def test_p2_6_a_rewritten_or_truncated_manifest_raises(tmp_path):
    for index in range(5):
        write_fov(tmp_path, *_field("A01", index, shift=0.0))
    live = _folder_session(tmp_path, rule_fovs=50)
    assert len(live.poll()) == 5
    # The acquisition restarted in the same folder: same header, new fields, and
    # soon more bytes than were read.
    shutil.rmtree(tmp_path)
    tmp_path.mkdir()
    for index in range(3):
        write_fov(tmp_path, *_field("A01", 100 + index))
    with pytest.raises(ValueError, match="shorter than the part already read"):
        live.poll()
    for index in range(3, 12):
        write_fov(tmp_path, *_field("A01", 100 + index))
    with pytest.raises(ValueError, match="rewritten, truncated or replaced after 5 fields"):
        live.poll()
    assert _fields_in(live) == 5
    (tmp_path / MANIFEST).unlink()
    with pytest.raises(ValueError, match="was removed"):
        live.poll()


def test_p2_7_objects_appended_twice_are_warned_about():
    objects, metadata = _field("A01", 0)
    objects = objects.assign(image_file=metadata["image_file"], label_id=np.arange(1, 6))
    fovs = pd.DataFrame([metadata])
    tables = LiveTables(live_session(SETUP))
    # The extractor retried and appended the field's objects twice before its FOV row.
    with pytest.warns(UserWarning, match="exact copy of another row"):
        update = tables.update(pd.concat([objects, objects], ignore_index=True), fovs)
    assert update[0].n_objects == 10  # counted as they are, but no longer silently
    session = live_session(SETUP)
    relabelled = objects.assign(label_id=[1, 1, 2, 3, 4])
    with pytest.warns(UserWarning, match="label_id appears twice in the same field"):
        session.add_fov(relabelled, metadata)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        live_session(SETUP).add_fov(objects, metadata)  # a clean field: no warning


def test_p2_8_reused_file_names_are_refused_before_any_field_is_added():
    rng = np.random.default_rng(0)
    well_a = pd.DataFrame({"image_file": "f001.tif", "x": rng.normal(100, 10, 30)})
    well_b = pd.DataFrame({"image_file": "f001.tif", "x": rng.normal(200, 10, 30)})
    fovs = pd.DataFrame(
        [
            {
                "condition": "MOCK",
                "biological_repeat": "R1",
                "technical_repeat": w,
                "image_file": "f001.tif",
            }
            for w in ("A01", "B01")
        ]
    )
    tables = LiveTables(live_session(SETUP))
    with pytest.raises(ValueError, match="is reused across different metadata values"):
        tables.update(pd.concat([well_a, well_b], ignore_index=True), fovs)
    assert not tables.session._groups and not tables.updates
    # Field by field: the same reason, not "append a field's objects before its FOV row".
    by_field = LiveTables(live_session(SETUP))
    by_field.update(well_a, fovs.iloc[:1])
    with pytest.raises(ValueError, match="is reused across different metadata values"):
        by_field.update(pd.concat([well_a, well_b], ignore_index=True), fovs)
    visible, _ = next(iter(by_field.session._groups.values())).visible()
    assert len(visible.objects) == 30  # well A holds only its own objects


def test_p2_10_watch_returns_with_the_session_at_the_stop(tmp_path):
    for index in range(6):
        write_fov(tmp_path, *_field("A01", index))
    live = _folder_session(tmp_path)
    seen = live.watch(interval=0.01, timeout=5, until_stop=True, on_update=None)
    # The backlog is not consumed past the stop: the returned view is the session.
    assert len(seen) == 2 and _fields_in(live) == 2 and len(live.updates) == 2
    assert len(live.poll()) == 4 and _fields_in(live) == 6
    limited = _folder_session(tmp_path, rule_fovs=50)
    assert len(limited.watch(interval=0.01, timeout=5, max_fovs=3, on_update=None)) == 3
    assert _fields_in(limited) == 3


def test_p2_11_a_manifest_line_written_twice_is_skipped(tmp_path):
    for index in range(4):
        write_fov(tmp_path, *_field("A01", index))
    manifest = tmp_path / MANIFEST
    lines = manifest.read_text().splitlines(keepends=True)
    manifest.write_text("".join(lines) + lines[-1])  # the 4th field's line written twice
    for index in range(4, 10):
        write_fov(tmp_path, *_field("A01", index))
    live = _folder_session(tmp_path, rule_fovs=50)
    with pytest.warns(UserWarning, match="line 6 repeats line 5 exactly"):
        assert len(live.poll()) == 10
    assert _fields_in(live) == 10
    write_fov(tmp_path, *_field("A01", 20))
    # The same field again with another object file: raises, naming both lines.
    objects, metadata = _field("A01", 3)
    write_fov(tmp_path, objects, metadata, name="retry")
    with pytest.raises(ValueError, match="line 14 lists the field of line 5"):
        live.poll()
    assert _fields_in(live) == 11


def test_h6_live_identifiers_keep_their_leading_zeros(tmp_path):
    objects = pd.DataFrame({"position_id": ["001"] * 5, "x": np.arange(5.0) + 1})
    write_fov(
        tmp_path, objects, {"condition": "A", "biological_repeat": "01", "position_id": "001"}
    )
    update = LiveFolder(tmp_path, live_session(Setup(readout="x"))).poll()[0]
    assert update.n_objects == 5 and update.fov_metadata["position_id"] == "001"


def test_h11_a_field_written_to_an_empty_manifest_gets_its_header(tmp_path):
    (tmp_path / MANIFEST).write_text("")
    write_fov(tmp_path, pd.DataFrame({"x": [1.0]}), {"image_file": "a.tif"})
    assert (tmp_path / MANIFEST).read_text().splitlines()[0] == "image_file,objects_file"


def test_h14_h16_live_tables_keep_integers_and_say_the_unit():
    fovs = pd.DataFrame({"plate": [1, 2], "image_file": [10, 11]})
    objects = pd.DataFrame({"plate": [1, 1], "image_file": [10, 10], "x": [1.0, 2.0]})
    session = live_session(Setup(readout="x", observation_unit="nucleus", group_cols=("plate",)))
    update = LiveTables(session).update(objects, fovs)[0]
    assert isinstance(update.fov_metadata["plate"], int)
    assert "2 nuclei" in update.summary()


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"interval": 0}, "interval must be a finite number of seconds above 0, not 0"),
        ({"until_stop": "x"}, "until_stop must be False, True, 'all_groups' or 'latest_group'"),
        ({"stop_on": "x"}, "stop_on must be 'decision' or 'rule', not 'x'"),
    ],
)
def test_watch_refuses_its_arguments(tmp_path, arguments, message):
    with pytest.raises(ValueError) as raised:
        LiveFolder(tmp_path, live_session(AREA_SETUP)).watch(on_update=None, **arguments)
    assert str(raised.value) == message


def test_live_tables_refuse_tables_that_shrink_or_late_objects():
    objects, fovs = _sictrl_tables()
    with pytest.raises(TypeError) as raised:
        LiveTables(live_session(AREA_SETUP)).update(objects.to_dict(), fovs)
    assert str(raised.value) == "objects and fovs must be pandas DataFrames"
    tables = LiveTables(live_session(AREA_SETUP))
    tables.update(objects.iloc[:6], fovs.iloc[:2])
    with pytest.raises(ValueError) as raised:
        tables.update(objects.iloc[:3], fovs.iloc[:2])
    assert str(raised.value) == "the tables only grow: rows already read were removed"
    with pytest.raises(ValueError) as raised:
        tables.update(pd.concat([objects.iloc[:6], objects.iloc[:1]]), fovs.iloc[:2])
    assert str(raised.value) == (
        "objects appended for field(s) already added [('siCTRL', '2026_01_01', "
        "'siCTRL_0.tif')]; append a field's objects before its FOV row"
    )


def test_live_tables_hold_objects_until_their_field():
    objects, fovs = _sictrl_tables()
    tables = LiveTables(live_session(AREA_SETUP))
    assert tables.update(objects.iloc[:3], fovs.iloc[:0]) == []
    assert tables.pending_objects == 3
    updates = tables.update(objects.iloc[:6], fovs.iloc[:1])
    assert [u.fov_metadata["image_file"] for u in updates] == ["siCTRL_0.tif"]
    assert [(u.n_objects, u.pending_objects) for u in updates] == [(3, 3)]
    assert tables.pending_objects == 3 and len(tables.updates) == 1


def _live_folder(folder):
    objects, fovs = _sictrl_tables()
    for _, field in fovs.iterrows():
        mine = objects.loc[objects["image_file"] == field["image_file"], ["label_id", "area"]]
        write_fov(folder, mine, dict(field))
    return LiveFolder(folder, live_session(AREA_SETUP))


def test_watch_hands_each_update_over_and_stops_on_ctrl_c(tmp_path):
    seen = []
    updates = _live_folder(tmp_path / "a").watch(interval=0.01, timeout=0.05, on_update=seen.append)
    names = ["siCTRL_0.tif", "siCTRL_1.tif", "A_0.tif", "A_1.tif"]
    assert [u.fov_metadata["image_file"] for u in seen] == names
    assert [u.fov_metadata["image_file"] for u in updates] == names

    def interrupt(update):
        raise KeyboardInterrupt

    kept = _live_folder(tmp_path / "b").watch(interval=0.01, on_update=interrupt)
    assert [u.fov_metadata["image_file"] for u in kept] == ["siCTRL_0.tif"]


def test_a_stop_the_order_check_flags_is_marked_to_look_at():
    setup = _nucleus_setup(acquisition_order_col="order", stage_cols=("stage_x", "stage_y"))
    updates = _updates(setup, *_well(drift=0.02))
    flagged = [u for u in updates if u.order_check.flagged and "enough here" in u.summary()]
    assert flagged
    short = _flat(flagged[0].summary())
    assert short.startswith("⚠️ field ") and "but the order check flags these fields" in short
    assert short.count("(a flag, not a veto") == 1
    calm = [u for u in updates if not u.order_check.flagged and "— enough here" in u.summary()]
    assert all(u.summary().startswith("✅") for u in calm)


def test_the_text_is_a_pure_function_of_the_update_and_fits_the_page():
    first = _updates(_nucleus_setup(), *_well())
    second = _updates(_nucleus_setup(), *_well())
    for a, b in zip(first, second, strict=True):
        a, b = (dataclasses.replace(u, read_seconds=0.0) for u in (a, b))
        for detail in ("short", "full"):
            assert a.summary(detail) == b.summary(detail)
        assert all(width(line) <= 100 for line in a.summary().splitlines())


def test_detail_is_checked_and_print_update_passes_it(capsys):
    update = _updates(_nucleus_setup(), *_well(n_fields=2))[-1]
    with pytest.raises(ValueError, match="short"):
        update.summary(detail="long")
    print_update(update, detail="full")
    assert capsys.readouterr().out.strip() == update.summary("full")
    print_update(update)
    assert capsys.readouterr().out.strip() == update.summary()


def _pointed(folder, target: str):
    """One field written by write_fov, its manifest line pointed at ``target`` instead."""
    write_fov(folder, *_field("A01", 0))
    manifest = folder / MANIFEST
    # Only files: iterdir order is filesystem-dependent, and a test may have made a
    # sub-folder of objects/ first (which, picked here, made the replace a silent no-op).
    written = [path for path in (folder / "objects").iterdir() if path.is_file()]
    assert len(written) == 1
    relative = written[0].relative_to(folder).as_posix()
    manifest.write_text(manifest.read_text().replace(relative, target))
    return _folder_session(folder)


@pytest.mark.parametrize("where", ["parent", "absolute", "symlink"])
def test_an_object_file_outside_the_folder_is_refused_before_it_is_read(tmp_path, where):
    """../, an absolute path or a symbolic link out of the folder is not this acquisition's
    field (#360): refused naming the line, nothing added, the line read again next poll."""
    folder, outside = tmp_path / "live", tmp_path / "other_run.csv"
    folder.mkdir()
    pd.DataFrame({"x": [1.0, 2.0]}).to_csv(outside, index=False)
    target = {"parent": "../other_run.csv", "absolute": str(outside)}.get(where, "objects/link.csv")
    live = _pointed(folder, target)
    if where == "symlink":
        (folder / "objects" / "link.csv").symlink_to(outside)
    read = []
    live.reader = lambda path: read.append(path) or pd.read_csv(path)
    for _ in range(2):
        with pytest.raises(ValueError, match="line 2 names the object file .* not inside"):
            live.poll()
    assert read == [] and _fields_in(live) == 0
    opted = LiveFolder(folder, live.session, outside_files=True)
    assert len(opted.poll()) == 1 and _fields_in(opted) == 1


def test_a_missing_object_file_outside_the_folder_is_named_when_opted_in(tmp_path):
    """outside_files=True lifts the folder check only: a missing file is still named."""
    folder = tmp_path / "live"
    folder.mkdir()
    live = _pointed(folder, "../gone.csv")
    opted = LiveFolder(folder, live.session, outside_files=True)
    with pytest.raises(FileNotFoundError, match="gone.csv, which does not exist"):
        opted.poll()
    assert _fields_in(opted) == 0


def test_a_nested_relative_object_file_inside_the_folder_is_read(tmp_path):
    folder = tmp_path / "live"
    (folder / "objects" / "well").mkdir(parents=True)
    nested = folder / "objects/well/f.csv"
    pd.DataFrame({"x": [1.0, 2.0, 3.0]}).to_csv(nested, index=False)
    live = _pointed(folder, "objects/well/f.csv")
    (update,) = live.poll()
    assert update.n_objects == 3  # the nested file was read, not the file write_fov wrote (5)


@pytest.mark.parametrize(
    "controls",
    [
        {"interval": 0},
        {"interval": float("inf")},
        {"interval": float("nan")},
        {"interval": True},
        {"timeout": -1},
        {"timeout": float("nan")},
        {"timeout": False},
        {"max_fovs": -1},
        {"max_fovs": 1.5},
        {"max_fovs": True},
    ],
)
def test_invalid_watch_controls_consume_no_field(tmp_path, controls):
    """Every control is checked before the first poll (#360): no field is added."""
    write_fov(tmp_path, *_field("A01", 0))
    live = _folder_session(tmp_path)
    with pytest.raises(ValueError, match="must be"):
        live.watch(**{"interval": 0.01, "timeout": 1, **controls}, on_update=None)
    assert _fields_in(live) == 0 and live.updates == []


def test_max_fovs_zero_adds_no_field(tmp_path):
    write_fov(tmp_path, *_field("A01", 0))
    live = _folder_session(tmp_path)
    assert live.watch(interval=0.01, timeout=1, max_fovs=0, on_update=None) == []
    assert _fields_in(live) == 0 and len(live.poll()) == 1


@pytest.mark.parametrize("name", ["nan", "None", "NA", "007"])
def test_a_missing_identity_cell_never_matches_a_manifest_name(tmp_path, name):
    """Guards against an empty identity cell read as the name "nan" (``astype(str)``), which
    then matched a manifest field named "nan": a missing cell is refused, naming the column."""
    objects = pd.DataFrame({"position_id": [name, None, name], "x": [1.0, 2.0, 3.0]})
    write_fov(tmp_path, objects, {"condition": "A", "biological_repeat": "r1", "position_id": name})
    folder = LiveFolder(tmp_path, live_session(Setup(readout="x")))
    with pytest.raises(ValueError, match="leaves 'position_id' empty in 1 of its 3 rows"):
        folder.poll()
    assert folder.updates == []  # the field is read again on the next poll, never added


@pytest.mark.parametrize("name", ["nan", "None", "007"])
def test_a_filled_or_absent_identity_column_matches_its_manifest(tmp_path, name):
    """Filled in every row, the column is compared as text (leading zeros kept); left out, the
    manifest's value is used."""
    full = pd.DataFrame({"position_id": [name] * 3, "x": [1.0, 2.0, 3.0]})
    meta = {"condition": "A", "biological_repeat": "r1", "position_id": name}
    write_fov(tmp_path, full, meta)
    write_fov(tmp_path, full[["x"]], {**meta, "position_id": f"{name}b"})
    updates = LiveFolder(tmp_path, live_session(Setup(readout="x"))).poll()
    assert [u.n_objects for u in updates] == [3, 3]
    assert [u.fov_metadata["position_id"] for u in updates] == [name, f"{name}b"]


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="named pipes are POSIX")
def test_a_named_pipe_is_refused_never_an_empty_field(tmp_path):
    """Guards against a path that is not a regular file (a named pipe, whose size is zero)
    counted as an acquired field without objects; a zero-byte regular file still is one."""
    meta = {"condition": "A", "biological_repeat": "r1"}
    empty = write_fov(tmp_path, pd.DataFrame(), {**meta, "position_id": "p1"})
    pipe = write_fov(tmp_path, pd.DataFrame(), {**meta, "position_id": "p2"})
    pipe.unlink()
    os.mkfifo(pipe)
    assert empty.stat().st_size == 0 and pipe.stat().st_size == 0
    folder = LiveFolder(tmp_path, live_session(Setup(readout="x")))
    with pytest.raises(OSError, match="is not a regular file"):
        folder.poll()
    assert [u.n_objects for u in folder.updates] == [0]  # the regular empty file only
    pipe.unlink()  # removed: the field is not there, never an empty one
    with pytest.raises(FileNotFoundError):
        folder.poll()


STAGED = Setup(readout="x", stage_cols=("sx", "sy"), acquisition_order_col="order")


def _staged(index: int, sx=1.0, order=None):
    objects, metadata = _field("A01", index)
    return objects, {**metadata, "sx": sx, "sy": 0.0, "order": index if order is None else order}


@pytest.mark.parametrize("wrong", [{"sx": "bad"}, {"sx": np.inf}, {"sx": True}, {"order": "one"}])
def test_a_field_with_an_unreadable_position_can_be_added_once_corrected_464(wrong):
    """A stage position or acquisition order the order check cannot read refuses the field
    before the session keeps it, so the corrected field is added and counted (#464)."""
    fields = [_staged(i, sx=float(i)) for i in range(3)]
    objects = pd.concat([o.assign(image_file=m["image_file"]) for o, m in fields])
    fovs = pd.DataFrame([m for _, m in fields])
    mistaken = pd.DataFrame([fields[0][1], {**fields[1][1], **wrong}, fields[2][1]])
    rules = (FixedFOVStrategy(5),)
    tables = LiveTables(live_session(STAGED, rules=rules))
    with pytest.raises((TypeError, ValueError)):
        tables.update(objects, mistaken)
    assert len(tables.updates) == 1  # the field before it is kept
    assert len(tables.update(objects, fovs)) == 2
    never_wrong = LiveTables(live_session(STAGED, rules=rules))
    never_wrong.update(objects, fovs)
    for corrected, clean in zip(tables.updates, never_wrong.updates, strict=True):
        assert corrected.results[0].n_fovs == clean.results[0].n_fovs
        assert corrected.order_check == clean.order_check


def test_a_corrected_stage_position_in_the_manifest_is_read_464(tmp_path):
    """The live folder: the manifest line is corrected in place and the next poll adds it."""
    write_fov(tmp_path, *_staged(0, sx="inf"))
    live = LiveFolder(tmp_path, live_session(STAGED, rules=(FixedFOVStrategy(5),)))
    with pytest.raises(ValueError, match="stage coordinates must be finite"):
        live.poll()
    assert _fields_in(live) == 0
    manifest = tmp_path / MANIFEST
    manifest.write_text(manifest.read_text().replace("inf", "1.0"))
    assert len(live.poll()) == 1 and _fields_in(live) == 1


@pytest.mark.parametrize("note", ["area A\nfield note", 'area "A"\r\n\r\nout of focus', "é, µm"])
def test_a_note_of_several_lines_is_read_as_written_466(tmp_path, note):
    """``write_fov`` quotes a value holding a line break; the reader reads the whole record, so
    the live folder goes on instead of failing on every poll (#466)."""
    live = _folder_session(tmp_path, rule_fovs=9)
    for index in range(3):
        objects, metadata = _field("A01", index)
        path = write_fov(tmp_path, objects, {**metadata, "note": note if index < 2 else "x"})
        assert path.stem == f"fov_{index + 1:06d}"  # fields are counted, not lines
        (update,) = live.poll()
        assert update.fov_metadata["note"] == (note if index < 2 else "x")
    with open(tmp_path / MANIFEST, "ab") as handle:  # the acquisition writes the last line again
        handle.write((tmp_path / MANIFEST).read_bytes().split(b"\n")[-2] + b"\n")
    third = 2 + 2 * (1 + note.count("\n"))  # the header, then two notes of these lines
    with pytest.warns(UserWarning, match=f"line {third + 1} repeats line {third} exactly"):
        assert live.poll() == []


def test_a_record_cut_inside_its_quoted_note_waits_466(tmp_path):
    """A record still being written waits, wherever it is cut: inside the note too (#466)."""
    objects, metadata = _field("A01", 0)
    write_fov(tmp_path, objects, {**metadata, "note": "area A\nfield note"})
    manifest = tmp_path / MANIFEST
    whole = manifest.read_bytes()
    header = whole.index(b"\n") + 1
    live = _folder_session(tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for cut in range(header, len(whole)):
            manifest.write_bytes(whole[:cut])
            assert live.poll() == []
    manifest.write_bytes(whole[: whole.index(b"field note")])
    with pytest.warns(UserWarning, match="a quoted value is not closed"):
        live.poll()
    manifest.write_bytes(whole)
    assert len(live.poll()) == 1


def _growing(n: int):
    """The object and FOV tables of ``n`` fields, with a column the session does not read."""
    fields = [_field("A01", index) for index in range(n)]
    objects = [o.assign(image_file=m["image_file"], seen="no") for o, m in fields]
    return pd.concat(objects, ignore_index=True), pd.DataFrame([m for _, m in fields])


@pytest.mark.parametrize("appended", [0, 1])
def test_a_changed_row_of_a_judged_field_is_refused_and_named_465(appended):
    """A value corrected in a field the rules have judged cannot reach the session, so it is
    refused with the field's name, alone or beside new fields, never silently ignored (#465)."""
    tables = LiveTables(live_session(SETUP, rules=(FixedFOVStrategy(9),)))
    tables.update(*_growing(2))
    objects, fovs = _growing(2 + appended)
    changed = objects.assign(x=objects["x"].where(objects.index != 7, 999.0))
    with pytest.raises(ValueError, match=r"'x' was changed in the object table, row 7 .*A01_f001"):
        tables.update(changed, fovs)
    moved = fovs.assign(condition=["DRUG", *["MOCK"] * (1 + appended)])
    with pytest.raises(ValueError, match="'condition' was changed in the FOV table, row 0 "):
        tables.update(objects, moved)
    assert len(tables.update(objects, fovs)) == appended  # put back: the session goes on


def test_a_table_stored_differently_is_not_a_changed_table_465():
    """Growing a table may turn whole numbers into decimals or text into categories, and a
    column the session does not read may change: none of these is an edit (#465)."""
    tables = LiveTables(live_session(SETUP, rules=(FixedFOVStrategy(9),)))
    objects, fovs = _growing(3)
    objects["x"] = objects["x"].astype(int)
    objects.loc[0, "seen"] = None
    tables.update(objects.iloc[:5], fovs.iloc[:1])
    objects["x"], objects["seen"] = objects["x"].astype(float), "yes"
    tables.update(objects.iloc[:10].astype({"image_file": "category"}), fovs.iloc[:2])
    assert len(tables.update(objects.set_index(objects.index + 50), fovs)) == 1


def test_a_waiting_field_can_be_corrected_in_place_465():
    """A field refused for an infinite value is read again as it is now, so its corrected
    objects enter the session as in a table that was never wrong (#465)."""
    objects, fovs = _growing(2)
    wrong = objects.assign(x=objects["x"].where(objects.index != 7, np.inf))
    tables, clean = (LiveTables(live_session(SETUP)) for _ in range(2))
    with pytest.raises(ValueError, match="infinite"):
        tables.update(wrong, fovs)
    tables.update(objects, fovs)
    clean.update(objects, fovs)
    kept, expected = (t.updates[-1].results for t in (tables, clean))
    for one, other in zip(kept, expected, strict=True):
        assert one.evidence == other.evidence and one.decision == other.decision


def test_each_update_compares_a_bounded_number_of_values_465(monkeypatch):
    """An update compares the last rows read only, so its cost does not grow with the
    acquisition (#465)."""
    monkeypatch.setattr(
        "morphocoverage.workflows._read_rows.CHECKED_VALUES", 15
    )  # 5 rows of 3 columns: one field
    tables = LiveTables(live_session(SETUP, rules=(FixedFOVStrategy(9),)))
    objects, fovs = _growing(4)
    for n in range(1, 4):
        tables.update(objects.iloc[: 5 * n], fovs.iloc[:n])
        assert len(tables._read[0]._rows) == 5
    changed = objects.assign(x=objects["x"].where(objects.index != 12, 999.0))
    with pytest.raises(ValueError, match="A01_f002"):
        tables.update(changed, fovs)


@pytest.mark.parametrize(
    "cut", ['A02,"half a no', 'A02,"half a no\n', "A02,ok,objects/b.csv", "A0"]
)
def test_a_field_is_never_written_after_a_record_cut_short(tmp_path, cut):
    """A stopped write left half a line, and the next field was glued to it: lost in the open
    quote, or read as one record of too many values (ChatGPT review ke)."""
    objects = pd.DataFrame({"x": [1.0, 2.0]})
    write_fov(tmp_path, objects, {"image_file": "A01", "note": "two\nlines"})
    manifest = tmp_path / "fovs.csv"
    whole = manifest.read_bytes()
    manifest.write_bytes(whole + cut.encode())
    with pytest.raises(ValueError, match="ends in a record that is not complete"):
        write_fov(tmp_path, objects, {"image_file": "A03", "note": "ok"})
    assert manifest.read_bytes() == whole + cut.encode()
    assert len(list((tmp_path / "objects").iterdir())) == 1
    manifest.write_bytes(whole)  # repaired: the field is written, and read
    assert write_fov(tmp_path, objects, {"image_file": "A03", "note": "ok"}).stem == "fov_000002"
    assert [row["image_file"] for row, _ in ManifestReader(tmp_path).new_rows()] == ["A01", "A03"]


@pytest.mark.parametrize("cut", ["A02,half a no\n", 'A02,"half a no"\n', "A02,a,b,c\n"])
def test_a_record_of_another_length_is_refused_by_name(tmp_path, cut):
    """A cut record whose line was then ended was accepted, and every later read stopped with
    an unclear zip() error; a blank line stays allowed."""
    objects = pd.DataFrame({"x": [1.0, 2.0]})
    write_fov(tmp_path, objects, {"image_file": "A01", "note": "ok"})
    manifest = tmp_path / "fovs.csv"
    whole = manifest.read_bytes()
    manifest.write_bytes(whole + cut.encode())
    with pytest.raises(ValueError, match="under a header of 3 columns"):
        write_fov(tmp_path, objects, {"image_file": "A03", "note": "ok"})
    assert manifest.read_bytes() == whole + cut.encode()
    assert len(list((tmp_path / "objects").iterdir())) == 1
    with pytest.raises(ValueError, match="under a header of 3 columns"):
        ManifestReader(tmp_path).new_rows()
    manifest.write_bytes(whole + b"\n")  # a blank line is no record
    write_fov(tmp_path, objects, {"image_file": "A03", "note": "ok"})
    rows = [row.get("image_file") for row, _ in ManifestReader(tmp_path).new_rows()]
    assert rows == ["A01", None, "A03"]


def test_a_judged_column_that_disappears_is_refused_465():
    """A table without a column its judged fields were read with passed as unchanged, until the
    next field (ChatGPT review ke)."""
    tables = LiveTables(live_session(SETUP, rules=(FixedFOVStrategy(9),)))
    objects, fovs = _growing(2)
    tables.update(objects, fovs)
    with pytest.raises(ValueError, match="the object table no longer has x, read for"):
        tables.update(objects.drop(columns="x"), fovs)
    with pytest.raises(ValueError, match="the FOV table no longer has condition"):
        tables.update(objects, fovs.drop(columns="condition"))
    assert tables.update(objects.drop(columns="seen"), fovs) == []  # never read


def test_every_csv_file_has_the_same_line_ends_on_every_system(tmp_path, monkeypatch):
    # owner, 23 December 2026: "\n" everywhere; pandas takes os.linesep when nothing is said
    monkeypatch.setattr(os, "linesep", "\r\n")
    objects = pd.DataFrame({"area": [1.5, 2.5]})
    written = write_fov(tmp_path, objects, {"image_file": "a.tif"})
    assert written.read_bytes() == b"area\n1.5\n2.5\n"
    source = Path(inspect.getfile(write_fov)).parents[1]
    calls = [
        (path.name, node.lineno, {word.arg for word in node.keywords})
        for path in source.rglob("*.py")
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "to_csv"
    ]
    assert calls and [c for c in calls if "lineterminator" not in c[2]] == []
