"""The benchmark's code at a tiny size (docs/common/validation.md; data/simulations/decisions):
the generators have the properties they claim, the runner is seeded, paired and resumable,
each module script runs end to end with its summary, the real-data summaries and the Colab
notebook's code path work. No result of the benchmark is computed here."""

from __future__ import annotations

import dataclasses
import importlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
DECISIONS = ROOT / "data" / "simulations" / "decisions"
sys.path.insert(0, str(ROOT / "data" / "simulations"))

from decisions import colab, manifest, runner, summary
from decisions.candidates import hd_tests, multiplicity, sequential_rules
from decisions.design import Design, layout
from decisions.embedding import EmbeddingSpec
from decisions.embedding import generate as embed
from decisions.populations import PopulationSpec
from decisions.populations import generate as populate
from decisions.real_parameters import summarise as real_summary
from decisions.scalar import Scalar, generate
from decisions.sequential import schedule, sequence

SCRIPTS = list(colab.MODULES.values())

# --- The generators -------------------------------------------------------------------------


def test_the_layout_holds_the_designed_fields_wells_and_conditions():
    design = Design(
        repeats=3, wells=2, fields=4, presence=(("control", "treated"),) * 2 + (("control",),)
    )
    fields = layout(design, np.random.default_rng(0)).fields
    assert fields.groupby(["biological_repeat", "condition"]).size().to_dict() == {
        ("R1", "control"): 8, ("R1", "treated"): 8, ("R2", "control"): 8,
        ("R2", "treated"): 8, ("R3", "control"): 8,
    }  # fmt: skip
    fixed = layout(Design(cells=1.0, fixed_cells=True), np.random.default_rng(0)).fields
    assert (fixed["n_cells"] == 1).all()


def test_unrecorded_wells_add_their_effect_but_leave_no_column():
    data = generate(
        Design(wells=2, wells_recorded=False), Scalar(icc_well=0.2), np.random.default_rng(1)
    )
    assert "technical_repeat" not in data.objects and "technical_repeat" not in data.fovs
    assert data.layout.fields["well"].nunique() == 16


def test_the_scalar_truth_is_the_declared_fold_change_and_the_simulation_finds_it():
    spec = Scalar(distribution="lognormal", effect=1.0)
    data = generate(Design(repeats=60, fields=10), spec, np.random.default_rng(2))
    truth = data.truth["x0", "treated", "cell", "ratio"]
    assert truth == pytest.approx(np.sqrt(np.log1p(0.3**2)), rel=1e-6)
    means = data.objects.groupby("condition")["x0"].mean()
    assert np.log(means["treated"] / means["control"]) == pytest.approx(truth, abs=0.03)
    assert len(data.conditional) == data.layout.fields["well"].nunique()


def test_informative_cluster_size_separates_the_cell_and_field_weighted_truths():
    spec = Scalar(distribution="normal", scale="difference", effect=1.0, icc_field=0.3)
    data = generate(Design(informative_size=0.8), spec, np.random.default_rng(3))
    cell = data.truth["x0", "treated", "cell", "difference"]
    field = data.truth["x0", "treated", "field", "difference"]
    assert cell == pytest.approx(field)  # an additive effect: the same difference
    # A fold change: the crowded fields' higher values enter the cell-weighted difference.
    spec = Scalar(distribution="lognormal", scale="ratio", effect=1.0, icc_field=0.3)
    data = generate(Design(informative_size=0.8), spec, np.random.default_rng(3))
    assert (
        data.truth["x0", "treated", "cell", "difference"]
        > data.truth["x0", "treated", "field", "difference"]
    )


def test_the_embedding_shift_has_the_declared_length_and_the_rotation_batch_moves_repeats():
    spec = EmbeddingSpec(dims=16, shift=0.5)
    data = embed(Design(), spec, np.random.default_rng(4))
    assert data.truth["shift_norm"] == pytest.approx(0.5 * spec.within_sd)
    assert len(data.columns) == 16 and not data.truth["mean_null"]
    covariance = embed(
        Design(), EmbeddingSpec(shift=1.0, shift_kind="covariance"), np.random.default_rng(4)
    )
    assert covariance.truth["mean_null"] and not covariance.truth["distribution_null"]


def test_the_populations_have_their_prevalence_and_a_batch_only_group_one_repeat():
    data = populate(Design(repeats=3, fields=20, cells=30.0), PopulationSpec(prevalence=0.2),
                    np.random.default_rng(5))  # fmt: skip
    assert 0.1 < data.truth["labels"].mean() < 0.3
    batch = populate(Design(repeats=3), PopulationSpec(structure="batch"), np.random.default_rng(5))
    labelled = batch.objects.loc[batch.truth["labels"] == 1, "biological_repeat"]
    assert set(labelled) <= {"R1"}


def test_a_sequence_interleaves_the_wells_and_its_looks_end_at_the_last_field():
    design = Design(repeats=1, conditions=("control",), wells=2, fields=6)
    found = sequence(design, Scalar(), np.random.default_rng(6))
    assert [w[-2:] for w in found.wells[:4]] == ["w1", "w2", "w1", "w2"]
    assert schedule(12, 5, 5) == [5, 10, 12]
    assert found.truth > 0


# --- The candidates -------------------------------------------------------------------------


def test_the_sign_flip_u_statistic_cannot_go_below_two_in_two_to_the_n():
    deltas = np.ones((4, 5)) + np.random.default_rng(7).normal(scale=0.01, size=(4, 5))
    assert hd_tests.sign_flip_u(deltas) == pytest.approx(2 / 16)


def test_the_multiplicity_procedures_reject_nothing_under_a_flat_null_and_nest():
    p = np.linspace(0.2, 1, 30)
    families = np.repeat(np.arange(3), 10)
    for rejected in (
        multiplicity.bh(p),
        multiplicity.by(p),
        multiplicity.hierarchical(p, families),
    ):
        assert not rejected.any()
    strong = np.r_[np.full(5, 1e-6), p[5:]]
    assert set(np.flatnonzero(multiplicity.by(strong))) <= set(
        np.flatnonzero(multiplicity.bh(strong))
    )


def test_the_spending_levels_spend_at_most_alpha_over_the_looks():
    levels = sequential_rules.spending_levels([5, 10, 15, 20], 20, 0.05)
    assert sum(1 - level for level in levels) == pytest.approx(0.05, abs=1e-9)


# --- The runner, the module scripts and their summaries ------------------------------------


def test_a_replicate_is_a_pure_function_of_its_seed_and_every_method_reads_it():
    module = importlib.import_module("decisions.p5_multiple_testing")
    point = module.MODULE.points[0]
    first = runner.run_replicate(module.MODULE, point, 3, 0, True)
    second = runner.run_replicate(module.MODULE, point, 3, 0, True)
    drop = ["runtime"]
    assert pd.DataFrame(first).drop(columns=drop).equals(pd.DataFrame(second).drop(columns=drop))
    assert {r["method"] for r in first} == {m.name for m in module.MODULE.methods}


@pytest.mark.parametrize("script", SCRIPTS)
def test_each_module_runs_at_smoke_size_resumes_and_summarises(script, tmp_path):
    written = runner.run(script, tmp_path, "smoke", workers=1, progress=None)
    assert written > 0
    assert runner.run(script, tmp_path, "smoke", workers=1, progress=None) == 0  # resumed
    module = importlib.import_module(script).MODULE
    rows = summary.load(tmp_path, module.name)
    assert not rows.empty and set(rows["method"]) == {m.name for m in module.methods}
    files = summary.summarise(script, tmp_path)
    assert all(f.exists() for f in files)
    assert "Winner" in files[1].read_text()
    assert (tmp_path / module.name / "points.csv").exists()


def test_the_workers_give_the_rows_of_a_serial_run(tmp_path):
    script = "decisions.p5_multiple_testing"
    runner.run(script, tmp_path / "serial", "smoke", workers=1, progress=None)
    runner.run(script, tmp_path / "pool", "smoke", workers=2, progress=None)
    serial = summary.load(tmp_path / "serial", "p5").drop(columns="runtime")
    pooled = summary.load(tmp_path / "pool", "p5").drop(columns="runtime")
    keys = ["point", "replicate", "method"]
    pd.testing.assert_frame_equal(
        serial.sort_values(keys).reset_index(drop=True),
        pooled.sort_values(keys).reset_index(drop=True),
    )


def test_the_selection_rule_gates_ranks_and_breaks_ties_by_simplicity():
    rows = []
    for method, rate, power in (
        ("simple", 0.05, 0.80),
        ("complex", 0.05, 0.81),
        ("loose", 0.09, 0.95),
    ):
        for replicate in range(4000):
            rng = np.random.default_rng(replicate)
            rows.append({"point": "null", "kind": "core", "null": True, "alternative": "",
                         "replicate": replicate, "method": method, "question": "main", "failed": 0,
                         "runtime": 0.0, "reject": float(rng.random() < rate)})  # fmt: skip
            rows.append({"point": "alt", "kind": "core", "null": False, "alternative": "a",
                         "replicate": replicate, "method": method, "question": "main", "failed": 0,
                         "runtime": 0.0, "reject": float(rng.random() < power)})  # fmt: skip
    frame = pd.DataFrame(rows)
    methods = tuple(runner.Method(n, lambda d, c: {}, simplicity=s)
                    for n, s in (("simple", 1), ("complex", 3), ("loose", 1)))  # fmt: skip
    module = runner.Module("test", "test", lambda p, r: None, (), methods)
    chosen = summary.select(frame, summary.point_table(frame), module, runner.Rule(coverage=False))
    chosen = chosen.set_index("method")
    assert not chosen.loc["loose", "eligible"]  # 9% false positives
    assert chosen.loc["complex", "tied"] and chosen.loc["simple", "winner"]


def _evidence(method: str, points: dict[str, dict[str, float]]) -> list[dict]:
    """20 replicates of ``method`` at each point, with the outputs given."""
    return [
        {"point": point, "kind": "core", "null": "null" in point, "replicate": replicate,
         "alternative": "" if "null" in point else "a", "method": method, "question": "main",
         "failed": 0, "runtime": 0.0, **outputs}
        for point, outputs in points.items() for replicate in range(20)
    ]  # fmt: skip


def _selected(rows: list[dict], rule: runner.Rule, **method) -> pd.Series:
    """The selection row of the method ``tested``, beside one with every piece of evidence."""
    frame = pd.DataFrame(rows)
    methods = (
        runner.Method("tested", lambda d, c: {}, **method),
        runner.Method("complete", lambda d, c: {}),
    )
    module = runner.Module("test", "test", lambda p, r: None, (), methods)
    chosen = summary.select(frame, summary.point_table(frame), module, rule)
    chosen = chosen.set_index("method")
    assert chosen.loc["complete", "eligible"]
    return chosen.loc["tested"]


ALL = {"reject": 0.0, "covered": 1.0, "ok": 1.0}
POINTS = ("null_1", "null_2", "alt")


@pytest.mark.parametrize(
    ("gate", "lacking", "where"),
    [
        ("hard_gates", "ok", POINTS),
        ("hard_gates", "ok", ("null_2",)),
        ("calibrated", "reject", ("null_2",)),
        ("covers", "covered", POINTS),
        ("covers", "covered", ("alt",)),
    ],
)
def test_missing_evidence_fails_its_gate(gate, lacking, where):
    """A hard output, a gate metric or an interval that is absent used to pass its gate."""
    rule = runner.Rule(hard=("ok",), bound=0.3, coverage_bound=0.5)
    given = {p: {**ALL, **({lacking: np.nan} if p in where else {})} for p in POINTS}
    tested = _selected(
        [*_evidence("tested", given), *_evidence("complete", dict.fromkeys(POINTS, ALL))], rule
    )
    assert not tested[gate] and not tested["eligible"]


def test_a_point_a_method_was_not_run_on_fails_its_gates():
    rule = runner.Rule(hard=("ok",), bound=0.3, coverage_bound=0.5)
    rows = _evidence("tested", dict.fromkeys(("null_1", "alt"), ALL))
    tested = _selected([*rows, *_evidence("complete", dict.fromkeys(POINTS, ALL))], rule)
    assert not tested["calibrated"] and not tested["hard_gates"] and not tested["covers"]


def test_what_is_declared_not_to_apply_is_not_missing():
    """A method without intervals by design, a diagnostic of one point only, and a contrast
    the method says it cannot answer."""
    rule = runner.Rule(hard=("ok",), hard_at={"ok": ("alt",)}, bound=0.3, coverage_bound=0.5)
    only_there = {p: {**ALL, "ok": 1.0 if p == "alt" else np.nan} for p in POINTS}
    complete = _evidence("complete", only_there)
    no_interval = {p: {**v, "covered": np.nan} for p, v in only_there.items()}
    assert _selected([*_evidence("tested", no_interval), *complete], rule, intervals=False)[
        "eligible"
    ]
    silent = {p: {**v, "answered": 1.0} for p, v in only_there.items()}
    silent["alt"] = {**silent["alt"], "answered": 0.0, "covered": np.nan}
    assert _selected([*_evidence("tested", silent), *complete], rule)["eligible"]


def test_a_mean_without_a_standard_error_has_no_upper_bound():
    assert np.isnan(summary.upper_bound(0.0, 1, np.nan, "mean", 0.95))
    assert summary.upper_bound(0.01, 100, 0.0, "mean", 0.95) == pytest.approx(0.01)


@pytest.mark.parametrize(
    ("change", "said"), [({"seed": 7}, "seed"), ({"size": "pilot"}, "size"), ({}, "chunk")]
)
def test_another_run_is_not_mixed_into_a_folder(change, said, tmp_path):
    """Another seed was silently skipped, another chunk width counted replicates twice."""
    script = "decisions.p5_multiple_testing"
    runner.run(script, tmp_path, "smoke", workers=1, progress=None)
    if not change:
        path = tmp_path / "p5" / "run.json"
        path.write_text(path.read_text().replace('"chunk": 1,', '"chunk": 50,'))
    before = sorted((tmp_path / "p5" / "chunks").iterdir())
    with pytest.raises(ValueError, match=f"another run: .*{said}"):
        runner.run(script, tmp_path, **{"size": "smoke", **change}, workers=1, progress=None)
    assert sorted((tmp_path / "p5" / "chunks").iterdir()) == before


def test_a_point_or_the_code_changed_is_another_run(tmp_path, monkeypatch):
    script = "decisions.p5_multiple_testing"
    module = importlib.import_module(script)
    runner.run(script, tmp_path, "smoke", workers=1, progress=None)
    monkeypatch.setattr(manifest, "_code", lambda: "other")
    with pytest.raises(ValueError, match="the code differ"):
        runner.run(script, tmp_path, "smoke", workers=1, progress=None)
    monkeypatch.undo()
    first, *others = module.MODULE.points
    changed = dataclasses.replace(first, params={**first.params, "repeats": 99})
    monkeypatch.setattr(
        module, "MODULE", dataclasses.replace(module.MODULE, points=(changed, *others))
    )
    with pytest.raises(ValueError, match=f"points \\({first.name}\\)"):
        runner.run(script, tmp_path, "smoke", workers=1, progress=None)
    with pytest.raises(ValueError, match="another design"):
        summary.summarise(script, tmp_path)


def test_a_folder_that_does_not_hold_one_whole_run_is_not_summarised(tmp_path):
    script = "decisions.p5_multiple_testing"
    runner.run(script, tmp_path, "smoke", workers=1, progress=None)
    folder = tmp_path / "p5" / "chunks"
    first = min(folder.iterdir())
    kept = first.read_text()
    first.write_text("\n".join(kept.splitlines()[:-1]) + "\n")  # one method lost
    with pytest.raises(ValueError, match="every method on the replicates 0 to 0"):
        summary.summarise(script, tmp_path)
    first.write_text(kept)
    twice = folder / first.name.replace("000000_000001", "000000_000002")
    rows = pd.read_csv(first)
    pd.concat([rows, rows.assign(replicate=1)]).to_csv(twice, index=False)
    with pytest.raises(ValueError, match="there twice"):
        summary.summarise(script, tmp_path)
    twice.unlink()
    summary.summarise(script, tmp_path)
    (tmp_path / "p5" / "run.json").unlink()
    with pytest.raises(ValueError, match="no run.json"):
        summary.summarise(script, tmp_path)


def test_the_benchmark_methods_declare_the_evidence_they_give():
    """P2's ``direct`` said that a contrast is not estimable but never gave the diagnostics
    its rule needs; P1's sign-flip test has no interval."""
    p2 = importlib.import_module("decisions.p2_contrasts").MODULE
    point = next(p for p in p2.points if p.name == "core_disconnected_n6")
    rows = {r["method"]: r for r in runner.run_replicate(p2, point, 0, 0, True)}
    assert all(rows[m]["detected"] == 1 for m in ("direct", "fixed_block", "regime"))
    assert all(rows[m]["estimability_agrees"] == 1 for m in ("direct", "fixed_block", "regime"))
    p1 = importlib.import_module("decisions.p1_repeat_inference").MODULE
    assert [m.name for m in p1.methods if not m.intervals] == ["sign_flip"]


# --- Real-data summaries and the notebook ---------------------------------------------------


def test_the_real_data_summaries_cover_the_committed_datasets_and_never_the_held_out_one():
    table = pd.read_csv(DECISIONS / "results" / "real_parameters.csv")
    datasets = set(table["dataset"])
    assert {"lab/cct8_cdm_morphology", "crick_idr/idr0028_screenB"} <= datasets
    assert not any("idr0139" in d for d in datasets)
    assert {"share_residual", "cv", "observations_per_field_median"} <= set(table["statistic"])


def test_the_real_data_summary_reads_a_given_table_and_an_embedding():
    data = embed(Design(repeats=3), EmbeddingSpec(dims=6), np.random.default_rng(8))
    found = real_summary(
        "given", data.objects, data.fovs, "control", ["e0", "e1"], list(data.columns)
    )
    assert {"effective_rank", "repeat_shift_median", "share_field"} <= set(found["statistic"])


def test_the_real_data_summary_refuses_the_former_repeat_name():
    """A given table naming the biological repeat ``repeat`` is refused, not renamed."""
    data = embed(Design(repeats=3), EmbeddingSpec(dims=6), np.random.default_rng(8))
    former = {"biological_repeat": "repeat"}
    with pytest.raises(ValueError, match="'biological_repeat'"):
        real_summary(
            "given",
            data.objects.rename(columns=former),
            data.fovs.rename(columns=former),
            "control",
            ["e0", "e1"],
        )


def _cells() -> list[str]:
    notebook = json.loads((DECISIONS / "benchmark_colab.ipynb").read_text())
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            assert not cell["outputs"] and cell["execution_count"] is None
    return ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"]


def test_the_notebook_is_thin_guards_colab_and_runs_locally_at_smoke_size(tmp_path, monkeypatch):
    cells = _cells()
    for source in cells:
        assert source.startswith("# @title") and "@param" not in source
        for line in source.splitlines():
            if "/content" in line or "google.colab import" in line:
                assert "google.colab' in sys.modules" in source.replace('"', "'"), line
    namespace: dict[str, object] = {}
    monkeypatch.chdir(ROOT)
    exec(cells[0], namespace)  # noqa: S102 - the notebook's own code, locally
    monkeypatch.chdir(tmp_path)
    for source in cells[1:3]:
        exec(source, namespace)  # noqa: S102
    namespace.update(MODULES=["P0", "P5"], SIZE="smoke", WORKERS=1)
    monkeypatch.setattr(colab, "run_p0", lambda out: 0)  # P0 is this suite's own test file
    for source in cells[3:]:
        exec(source, namespace)  # noqa: S102
    assert (tmp_path / "decisions_results" / "p5" / "summary.md").exists()
    assert (tmp_path / "decisions_results.zip").exists()


def _colab_clone(monkeypatch, tmp_path, clone_code: int) -> tuple[list, list, RuntimeError | None]:
    """Run the notebook's first cell as on Colab with a fake token, ``subprocess.run`` only
    recorded (the clone answering ``clone_code``); the commands, their environments and the
    error raised, if any."""
    import subprocess
    import types

    token = "ghp_FAKE0123456789"
    userdata = types.SimpleNamespace(get=lambda name: token)
    colab_module = types.ModuleType("google.colab")
    colab_module.userdata = userdata
    monkeypatch.setitem(sys.modules, "google", types.ModuleType("google"))
    monkeypatch.setitem(sys.modules, "google.colab", colab_module)
    monkeypatch.setattr(sys, "path", list(sys.path))
    commands, environments = [], []

    def run(command, **kwargs):
        commands.append(list(map(str, command)))
        environments.append(kwargs.get("env") or {})
        if "clone" in command:
            return subprocess.CompletedProcess(command, clone_code, "", "fatal: no access\n")
        url = "https://github.com/CellMigrationLab/MorphoCoverage.git\n"
        return subprocess.CompletedProcess(command, 0, url, "")

    monkeypatch.setattr(subprocess, "run", run)
    error = None
    try:
        exec(_cells()[0], {})  # noqa: S102 - the notebook's own code, its commands recorded
    except RuntimeError as raised:  # fallback: the test inspects the error itself
        error = raised
    for text in [*map(" ".join, commands), str(error or "")]:
        assert token not in text, text
    return commands, environments, error


def test_the_colab_clone_keeps_the_token_out_of_urls_commands_and_errors_591(monkeypatch, tmp_path):
    # The token was in the clone URL: in the command, the clone's .git/config and the
    # CalledProcessError of a failed clone.
    commands, environments, error = _colab_clone(monkeypatch, tmp_path, 0)
    assert error is None
    clone = next(c for c in commands if "clone" in c)
    assert "https://github.com/CellMigrationLab/MorphoCoverage.git" in clone
    assert environments[commands.index(clone)]["GIT_ASKPASS"]
    assert any("remote.origin.url" in c for c in commands)  # the clone's remote is checked
    commands, _, error = _colab_clone(monkeypatch, tmp_path, 128)
    assert isinstance(error, RuntimeError) and "git clone failed" in str(error)
    assert not any("pip" in c for c in commands)


def test_a_failed_p0_stops_the_run_before_any_other_module_520(tmp_path, monkeypatch):
    # run discarded P0's exit code and went on to P1-P5 as if the gate had passed.
    calls = []
    monkeypatch.setattr(colab, "run_p0", lambda out: 1)
    monkeypatch.setattr(runner, "run", lambda *args: calls.append(args))
    with pytest.raises(RuntimeError, match="P0"):
        colab.run(["P0", "P5"], "smoke", tmp_path)
    assert calls == []
    monkeypatch.setattr(colab, "run_p0", lambda out: 0)
    colab.run(["P0", "P5"], "smoke", tmp_path)
    assert len(calls) == 1


def _semi_inputs(fields_per_repeat: int = 4, values: np.ndarray | None = None):
    meta = pd.DataFrame(
        {
            "biological_repeat": np.repeat(["R1", "R2"], fields_per_repeat * 3),
            "position_id": np.repeat(np.arange(2 * fields_per_repeat), 3).astype(str),
        }
    )
    if values is None:
        values = np.random.default_rng(0).normal(size=(len(meta), 3))
    return values, meta


def test_semi_synthetic_splits_every_repeat_and_shifts_by_the_requested_amount_524():
    from decisions.embedding import semi_synthetic

    values, meta = _semi_inputs()
    _, labelled, vector = semi_synthetic(values, meta, 0.5, np.random.default_rng(1))
    centred = values - values.mean(axis=0)
    within = np.sqrt(np.square(centred).sum(axis=1).mean())
    assert np.linalg.norm(vector) == pytest.approx(0.5 * within)
    assert (labelled.groupby("biological_repeat")["condition"].nunique() == 2).all()
    # Two exactly opposite rows: every draw of two different rows cancels, never a zero shift.
    opposite = np.tile([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]], (12, 1))
    _, _, vector = semi_synthetic(opposite, meta, 0.5, np.random.default_rng(1))
    assert np.linalg.norm(vector) == pytest.approx(0.5)


@pytest.mark.parametrize(
    ("inputs", "shift", "match"),
    [
        (_semi_inputs(fields_per_repeat=1), 0.5, "2 fields"),  # no treated field at all
        (_semi_inputs(values=np.ones((24, 3))), 0.5, "vary"),  # a zero shift asked as 0.5
        ((np.ones((5, 3)), _semi_inputs()[1]), 0.5, "rows"),
        ((np.full((24, 3), np.nan), _semi_inputs()[1]), 0.5, "finite"),
    ],
)
def test_semi_synthetic_refuses_what_it_cannot_split_or_shift_524(inputs, shift, match):
    # One field per repeat gave no treated field; constant values a zero shift for 0.5.
    from decisions.embedding import semi_synthetic

    with pytest.raises(ValueError, match=match):
        semi_synthetic(*inputs, shift, np.random.default_rng(1))


def test_the_exact_sign_flip_tests_refuse_more_repeats_than_they_can_enumerate_519():
    # 2**n assignments as one dense array: n=25 needed >800 MB for the signs alone.
    deltas = np.random.default_rng(0).normal(size=(17, 3))
    with pytest.raises(ValueError, match="16"):
        hd_tests.sign_flip_u(deltas)
    with pytest.raises(ValueError, match="16"):
        hd_tests.shrinkage_hotelling(deltas, deltas)
    assert 0 < hd_tests.sign_flip_u(deltas[:16]) <= 1  # up to 16, enumerated as before


@pytest.mark.parametrize(
    ("spec", "values", "match"),
    [
        (Design, {"cells": -5.0}, "cells must be a finite number at least 0"),
        (Design, {"empty_fields": 1.5}, "empty_fields"),
        (Design, {"count_effect": float("nan")}, "count_effect"),
        (Scalar, {"icc_field": -0.1}, "icc_field"),
        (Scalar, {"cv": 0.0}, "cv must be a finite number above 0"),
        (Scalar, {"zero_share": 2.0}, "zero_share"),
        (PopulationSpec, {"icc_repeat": 0.8, "icc_field": 0.4}, "at most 1"),
        (EmbeddingSpec, {"icc_repeat": -0.2}, "icc_repeat"),
    ],
)
def test_a_setting_no_experiment_could_have_is_refused(spec, values, match):
    # They gave NaN, or an error deep in the generator (#515).
    with pytest.raises(ValueError, match=match):
        spec(**values)
    assert Design(cells=0.0).cells == 0.0  # fields without cells are a design


def test_a_feature_that_could_not_be_assessed_is_said_in_the_real_data_summary():
    # A constant feature was skipped without a word (#521).
    from decisions.real_parameters import feature_rows

    objects = pd.DataFrame(
        {
            "condition": "ctrl",
            "biological_repeat": np.repeat(["r1", "r2"], 20),
            "position_id": np.repeat([f"f{i}" for i in range(8)], 5),
            "varies": np.random.default_rng(0).normal(size=40),
            "constant": 1.0,
        }
    )
    rows = pd.DataFrame(feature_rows("d", objects, "ctrl", ["varies", "constant"]))
    said = rows[rows["name"] == "constant"].set_index("statistic")["value"]
    assert dict(said) == {"control_values": 40, "not_assessed": 1}
    assert "not_assessed" not in set(rows.loc[rows["name"] == "varies", "statistic"])


def test_a_mixed_model_that_fails_is_no_test_that_found_nothing(monkeypatch):
    # A failed fit was p = 1, counted as a test without a finding (#526).
    pytest.importorskip("statsmodels")
    choice = importlib.import_module("test_choice")

    def fails(*args, **kwargs):
        raise np.linalg.LinAlgError("singular")

    monkeypatch.setattr(choice.smf, "mixedlm", fails)
    monkeypatch.setattr(choice, "N_SIMS", 2)
    values = np.random.default_rng(0).normal(size=(2, 3, 10))
    assert np.isnan(choice.mixed_model(*values)).all()
    assert choice.run((3, 10, 0.0, 0.0, 1))["lmm_failed"] == 1.0


def test_the_truth_of_a_sequence_does_not_depend_on_the_wells_that_were_imaged():
    """P4 asks for the mean over the wells the sample could have had (owner, 2026-10-13): with
    well effects alone it is one number, the mean of very many wells' own means."""
    spec = Scalar(icc_repeat=0.0, icc_well=0.4, icc_field=0.0, distribution="lognormal")
    few = Design(repeats=1, conditions=("control",), wells=2, fields=2)
    truths = {sequence(few, spec, np.random.default_rng(i)).truth for i in range(5)}
    assert max(truths) == pytest.approx(min(truths))
    many = generate(
        Design(repeats=1, conditions=("control",), wells=4000, fields=1, cells=1.0),
        spec,
        np.random.default_rng(0),
    ).conditional
    assert many["cell"].std() > 5
    assert many["cell"].mean() == pytest.approx(truths.pop(), rel=0.01)


def test_the_few_value_module_lifts_the_limits_and_says_where_they_stand():
    module = importlib.import_module("decisions.p1_few_values")
    context = {"smoke": True, "rng": np.random.default_rng(1)}
    three = {"r1": np.array([5.0, 6.0, 7.0])}, {"r1": np.array([1.0, 2.0, 1.5])}
    found = module.shipped(three, context)
    assert found["allowed"] == 0 and found["no_test"] == 0 and found["p"] < 1
    ten = tuple({"r1": np.arange(10.0) + 1 + shift} for shift in (0, 1))
    assert module.shipped(ten, context)["allowed"] == 1
    params = {**module.VALUES, "repeats": 3, "cells": 5.0, "uneven": True}
    sides = module.simulate(params, np.random.default_rng(2))
    assert {len(x) for side in sides for x in side.values()} - {5}
