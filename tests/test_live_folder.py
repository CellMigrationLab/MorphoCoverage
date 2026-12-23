"""The live session over a folder or tables of fields: every field read once, in order, and a field
that fails kept apart."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from _helpers_workflows import (
    READOUT,
    _acquisition,
    _fingerprint,
    _setup,
)
from scenarios import FEATURE_COLS

from morphocoverage.results import Decision
from morphocoverage.strategies import FixedFOVStrategy
from morphocoverage.workflows import (
    LiveFolder,
    LiveTables,
    Setup,
    live_session,
    write_fov,
)
from morphocoverage.workflows.live import MANIFEST, OBJECTS_FILE


def _fields(objects, fovs):
    for _, row in fovs.sort_values(
        ["condition", "biological_repeat", "acquisition_order"]
    ).iterrows():
        mine = objects[
            objects["condition"].eq(row["condition"])
            & objects["biological_repeat"].eq(row["biological_repeat"])
            & objects["image_file"].eq(row["image_file"])
        ]
        yield (
            mine,
            row[["condition", "biological_repeat", "image_file", "acquisition_order"]].to_dict(),
        )


def _decisions(updates):
    return [[(r.decision, r.n_fovs, r.n_observations) for r in u.results] for u in updates]


def test_live_folder_matches_live_tables_and_add_fov(tmp_path):
    objects, fovs = _acquisition(n_fovs=6)
    setup = _setup()
    folder = LiveFolder(tmp_path, live_session(setup))
    tables = LiveTables(live_session(setup))
    direct = live_session(setup)
    seen_objects, seen_fovs = objects.iloc[:0], fovs.iloc[:0]
    by_folder, by_tables, by_session = [], [], []
    for mine, metadata in _fields(objects, fovs):
        write_fov(tmp_path, mine[setup.columns], metadata)
        by_folder += folder.poll()
        seen_objects = pd.concat([seen_objects, mine])
        seen_fovs = pd.concat([seen_fovs, pd.DataFrame([metadata])])
        by_tables += tables.update(seen_objects, seen_fovs)
        by_session.append(direct.add_fov(mine, metadata))
    assert len(by_folder) == len(by_tables) == len(fovs)
    expected = [[(r.decision, r.n_fovs, r.n_observations) for r in u] for u in by_session]
    assert _decisions(by_folder) == _decisions(by_tables) == expected
    assert folder.poll() == [] and tables.update(seen_objects, seen_fovs) == []


def test_live_updates_end_with_one_view_per_target():
    objects, fovs = _acquisition(n_fovs=4)
    # A fingerprint is declared, so the live objective is phenotype; the default JCB
    # rules decide the population summary only, and the view says so.
    setup = _setup(fingerprint=(_fingerprint(),))
    tables = LiveTables(live_session(setup))
    updates = tables.update(objects, fovs)
    assert updates
    text = " ".join(updates[-1].summary(detail="full").split())
    assert "Population summary:" in text
    assert "Phenotypic fingerprint: no rule decides it" in text
    assert (
        "Overall (phenotype objective): unsupported (no rule decides the phenotypic fingerprint)"
        in text
    )
    # The short block says the same: not decided, and which target no rule decides.
    short = " ".join(updates[-1].summary().split())
    assert short.startswith("➖ field 4 ")
    assert "not decided: no rule decides the phenotypic fingerprint" in short
    assert "phenotypic fingerprint ➖ no rule decides it" in short
    assert all(r.decision.value == "unsupported" for r in updates[-1].results)
    assert all(r.rule_decision is not None for r in updates[-1].results)
    # Without a fingerprint the same rules decide the population objective.
    plain = LiveTables(live_session(_setup())).update(objects, fovs)
    assert "Overall (population objective):" in plain[-1].summary(detail="full")


def test_live_folder_waits_for_an_unterminated_manifest_line(tmp_path):
    objects, fovs = _acquisition(n_fovs=3)
    fields = list(_fields(objects, fovs))
    live = LiveFolder(tmp_path, live_session(_setup()))
    write_fov(tmp_path, fields[0][0][list(FEATURE_COLS)], fields[0][1])
    with open(tmp_path / MANIFEST, "a") as handle:
        handle.write("control,R1,img_001")  # a line still being written
    assert len(live.poll()) == 1
    with open(tmp_path / MANIFEST, "a") as handle:
        handle.write(".tif,2,\n")
    update = live.poll()
    assert len(update) == 1 and update[0].n_objects == 0  # no object file: zero objects


def test_live_folder_counts_a_field_without_objects_and_keeps_text_ids(tmp_path):
    session = live_session(Setup(readout=READOUT, fov_col="position_id", group_cols=()))
    live = LiveFolder(tmp_path, session)
    empty = pd.DataFrame(columns=[READOUT])
    write_fov(tmp_path, empty, {"position_id": "001"})
    write_fov(tmp_path, pd.DataFrame({READOUT: [1.0, 2.0]}), {"position_id": "002"})
    updates = live.poll()
    assert [u.n_objects for u in updates] == [0, 2]
    assert updates[-1].results[0].n_fovs == 2
    assert updates[0].fov_metadata == {"position_id": "001"}


def test_write_fov_refuses_changed_manifest_columns_and_reserved_names(tmp_path):
    write_fov(tmp_path, pd.DataFrame({READOUT: [1.0]}), {"position_id": "a"})
    with pytest.raises(ValueError, match="manifest columns"):
        write_fov(tmp_path, pd.DataFrame({READOUT: [1.0]}), {"position_id": "b", "well": "B2"})
    with pytest.raises(ValueError, match=OBJECTS_FILE):
        write_fov(tmp_path, pd.DataFrame({READOUT: [1.0]}), {OBJECTS_FILE: "x"})
    assert not list((tmp_path / "objects").glob(".*.tmp"))
    # The refused field left no object file, so the corrected retry gets the next name.
    assert [p.name for p in (tmp_path / "objects").iterdir()] == ["fov_000001.csv"]
    retried = write_fov(tmp_path, pd.DataFrame({READOUT: [1.0]}), {"position_id": "b"})
    assert retried.name == "fov_000002.csv"


def test_live_tables_buffers_objects_until_their_fov_row():
    objects, fovs = _acquisition(n_fovs=3)
    fields = list(_fields(objects, fovs))
    live = LiveTables(live_session(_setup()))
    first, second = fields[0][0], fields[1][0]
    both = pd.concat([first, second])
    assert live.update(both, pd.DataFrame([fields[0][1]])) != []
    assert live.pending_objects == len(second)  # waiting for its FOV row
    updates = live.update(both, pd.DataFrame([fields[0][1], fields[1][1]]))
    assert [u.n_objects for u in updates] == [len(second)] and live.pending_objects == 0


def test_live_tables_rejects_late_objects_shrinking_tables_and_repeated_fields():
    objects, fovs = _acquisition(n_fovs=3)
    (first, meta), (second, _) = list(_fields(objects, fovs))[:2]
    live = LiveTables(live_session(_setup()))
    live.update(first.iloc[:5], pd.DataFrame([meta]))
    with pytest.raises(ValueError, match="already added"):
        live.update(first, pd.DataFrame([meta]))
    live = LiveTables(live_session(_setup()))
    live.update(first, pd.DataFrame([meta]))
    with pytest.raises(ValueError, match="only grow"):
        live.update(first.iloc[:0], pd.DataFrame([meta]))
    with pytest.raises(ValueError, match="twice"):
        live.update(pd.concat([first, second]), pd.DataFrame([meta, meta]))


def test_live_until_stop_ends_the_watch(tmp_path):
    rule = FixedFOVStrategy(2)
    live = LiveFolder(tmp_path, live_session(_setup(), rules=(rule,)))
    objects, fovs = _acquisition(n_fovs=4)
    for mine, metadata in list(_fields(objects, fovs))[:4]:
        write_fov(tmp_path, mine[list(FEATURE_COLS)], metadata)
    seen = live.watch(interval=0.01, timeout=1, until_stop=True, on_update=None)
    assert seen[-1].results[0].decision == Decision.STOP and len(seen) == 2


def _simple_session():
    return live_session(Setup(readout=READOUT, fov_col="position_id", group_cols=()))


def test_live_tables_refuses_key_columns_of_different_types():
    # position_id 1 (number) in the objects and "1" (text) in the FOV table never match:
    # the field would be counted as empty and its objects never used.
    live = LiveTables(_simple_session())
    fovs = pd.DataFrame({"position_id": ["1"]})
    objects = pd.DataFrame({"position_id": [1, 1, 1], READOUT: [1.0, 2.0, 3.0]})
    with pytest.raises(TypeError, match="position_id"):
        live.update(objects, fovs)


def test_live_tables_keeps_later_fields_when_one_field_fails():
    live = LiveTables(_simple_session())
    objects = pd.DataFrame(
        {"position_id": ["P1", "P1", "P2", "P3", "P3"], READOUT: [1.0, 2.0, np.inf, 5.0, 6.0]}
    )
    fovs = pd.DataFrame({"position_id": ["P1", "P2", "P3"]})
    with pytest.raises(ValueError):
        live.update(objects, fovs)  # P2 holds an infinite value
    assert [u.fov_metadata["position_id"] for u in live.updates] == ["P1"]
    assert live.pending_objects == 3  # P2 and P3 wait; nothing is lost
    with pytest.raises(ValueError):
        live.update(objects, fovs)  # the broken field is retried, never skipped
    assert len(live.updates) == 1  # P3 was not added past P2


def test_live_folder_keeps_later_fields_when_one_field_fails(tmp_path):
    live = LiveFolder(tmp_path, _simple_session())
    write_fov(tmp_path, pd.DataFrame({READOUT: [1.0, 2.0]}), {"position_id": "P1"})
    write_fov(tmp_path, pd.DataFrame({READOUT: [np.inf]}), {"position_id": "P2"})
    write_fov(tmp_path, pd.DataFrame({READOUT: [5.0]}), {"position_id": "P3"})
    with pytest.raises(ValueError):
        live.poll()
    assert [u.fov_metadata["position_id"] for u in live.updates] == ["P1"]
    with pytest.raises(ValueError):
        live.poll()  # the broken field is retried, never skipped


def test_write_fov_of_a_frame_without_columns_is_a_zero_object_field(tmp_path):
    live = LiveFolder(tmp_path, _simple_session())
    write_fov(tmp_path, pd.DataFrame(), {"position_id": "P1"})
    write_fov(tmp_path, pd.DataFrame({READOUT: [1.0]}), {"position_id": "P2"})
    assert [u.n_objects for u in live.poll()] == [0, 1]


def test_live_folder_refuses_a_missing_object_file(tmp_path):
    live = LiveFolder(tmp_path, _simple_session())
    write_fov(tmp_path, pd.DataFrame({READOUT: [1.0]}), {"position_id": "P1"}, name="f1")
    manifest = tmp_path / MANIFEST
    manifest.write_text(manifest.read_text().replace("objects/f1.csv", "objects/F1.csv"))
    with pytest.raises(FileNotFoundError, match="F1.csv"):
        live.poll()


def test_live_update_shows_objects_still_waiting_for_their_field():
    live = LiveTables(_simple_session())
    objects = pd.DataFrame({"position_id": ["P1", "P9"], READOUT: [1.0, 2.0]})
    (update,) = live.update(objects, pd.DataFrame({"position_id": ["P1"]}))
    assert update.pending_objects == 1 and "1 object row waits" in update.summary()
