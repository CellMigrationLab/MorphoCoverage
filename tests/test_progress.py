"""What a long run says on the error output (``_progress``), and that nothing else changes."""

from __future__ import annotations

import json
import sys

import numpy as np
from _helpers_entry import certain_identity, feature_output

from morphocoverage import _progress
from morphocoverage.statistics import bootstrap_fields, bootstrap_nested
from morphocoverage.workflows import entry
from morphocoverage.workflows.cli import main

SET = ['entry.aim="population"', 'entry.features=["x"]', 'entry.readout="x"']


def test_the_command_says_each_stage_on_the_error_output(tmp_path, capsys, monkeypatch) -> None:
    monkeypatch.setattr(entry, "brick_identity", certain_identity)
    source = feature_output(tmp_path)
    sets = [part for item in SET for part in ("--set", item)]
    assert main(["run", str(source), *sets]) == 0
    out, err = capsys.readouterr()
    assert json.loads(out)["reused"] is False  # the one JSON object, nothing beside it
    said = [line for line in err.splitlines() if line.startswith("MorphoCoverage: ")]
    assert said[0].startswith("MorphoCoverage: checking the data (1 measurement, ")
    assert said[-1] == "MorphoCoverage: drawing the figures and maps, writing the page"
    # An output reused has no stage to say.
    assert main(["run", str(source), *sets]) == 0
    assert "MorphoCoverage: " not in capsys.readouterr().err


def test_steps_are_said_now_and_then_and_only_when_asked(capsys, monkeypatch) -> None:
    clock = iter([0.0, 4.0, 11.0, 12.0, 22.0, 40.0])
    monkeypatch.setattr(_progress.time, "monotonic", lambda: next(clock))
    with _progress.saying():
        done = _progress.steps("measurement", 5)
        for count in range(1, 6):
            done(count)
    lines = capsys.readouterr().err.splitlines()
    assert lines == [f"MorphoCoverage:   measurement {n} of 5" for n in (2, 4)]
    _progress.stage("silent")
    monkeypatch.setattr(sys, "stderr", None)  # a program without an error output
    with _progress.saying():
        _progress.stage("nowhere to say it")
    assert capsys.readouterr() == ("", "")


def test_a_resample_met_again_is_not_worked_out_again() -> None:
    values = [np.arange(n, dtype=float) for n in (3, 4, 5)]
    for resample, units in ((bootstrap_fields, values), (bootstrap_nested, [[v] for v in values])):
        read: list[bytes] = []

        def mean(sample: np.ndarray, read: list[bytes] = read) -> float:
            read.append(sample.tobytes())
            return float(np.mean(sample))

        found = resample(units, mean, n_boot=300, rng=np.random.default_rng(0))
        rng = np.random.default_rng(0)
        chosen = [rng.integers(0, 3, size=3) for _ in range(300)]
        draws = [np.mean(np.concatenate([values[i] for i in c])) for c in chosen]
        low, high = np.percentile(draws, [2.5, 97.5])
        assert len(read) <= 1 + 3**3
        assert found[1] < low < found[0] < high < found[2]  # widened for three units
        ratio = (found[0] - found[1]) / (found[0] - low), (found[2] - found[0]) / (high - found[0])
        assert np.isclose(*ratio)
