"""``docs/usage.md`` works as written: its examples run on a constructed feature table
(ADR 0016 S2).

- ``<!-- usage: settings -->`` is written, verbatim, as ``settings.toml``.
- The test writes ``features.csv`` and ``fovs.csv`` with the columns the guide names: two
  conditions (``control`` and ``treated``), three biological repeats paired by ``repeat_group``,
  four fields each, and the guide's three feature columns.
- ``<!-- usage: first-analysis -->`` checks the tables and writes the report through ``run_folder``,
  verbatim.
- ``<!-- usage: blot-table -->`` and ``<!-- usage: blot-settings -->`` pass the data check.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from morphocoverage import check_table

PAGE = Path(__file__).resolve().parents[1] / "docs" / "usage.md"


def block(name: str, language: str) -> str:
    """Return the code of the ``language`` block directly under ``<!-- usage: name -->``."""
    marker = f"<!-- usage: {name} -->"
    pattern = re.escape(marker) + rf"\n```{language}\n(.*?)```"
    found = re.search(pattern, PAGE.read_text(encoding="utf-8"), re.DOTALL)
    assert found, f"no {language} block directly under {marker}"
    return found.group(1)


def write_tables(folder: Path) -> None:
    """``features.csv`` and ``fovs.csv`` as the guide describes them; ``treated`` has larger
    areas."""
    rng = np.random.default_rng(3)
    cells, fields = [], []
    for repeat in ("rep1", "rep2", "rep3"):
        for condition, shift in (("control", 0.0), ("treated", 0.4)):
            for number in range(1, 5):
                field = {
                    "image_file": f"{condition}_{repeat}_field{number:02d}.tif",
                    "condition": condition,
                    "biological_repeat": repeat,
                    "repeat_group": repeat,
                }
                fields.append(field)
                for _ in range(6):
                    cells.append(
                        {
                            **field,
                            "area": 300 * (1 + shift) + rng.normal(0, 30),
                            "circularity": 0.7 + rng.normal(0, 0.05),
                            "mean_intensity": 1000 + rng.normal(0, 100),
                        }
                    )
    pd.DataFrame(cells).to_csv(folder / "features.csv", index=False)
    pd.DataFrame(fields).to_csv(folder / "fovs.csv", index=False)


def test_the_guide_s_blot_table_passes_the_check_without_a_word_on_fields(tmp_path: Path) -> None:
    (tmp_path / "blot.csv").write_text(block("blot-table", "text"), encoding="utf-8")
    (tmp_path / "blot.toml").write_text(block("blot-settings", "toml"), encoding="utf-8")
    check = check_table(tmp_path / "blot.csv", tmp_path / "blot.toml")
    assert check.problems == () and "6 observations (blot)" in check.summary()
    assert "A field is identified" not in check.summary()


@pytest.mark.slow
def test_the_guide_s_first_analysis_checks_the_tables_and_writes_the_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    write_tables(tmp_path)
    (tmp_path / "settings.toml").write_text(block("settings", "toml"), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    namespace: dict = {}
    code = compile(block("first-analysis", "python"), "docs/usage.md first-analysis", "exec")
    exec(code, namespace)  # noqa: S102
    assert namespace["check"].ok and not namespace["check"].errors
    result = namespace["result"]
    output = tmp_path / "features__morphocoverage"
    assert Path(result.output) == output and result.reused is False
    printed = capsys.readouterr().out
    assert "MorphoCoverage data check" in printed and str(output) in printed
    for name in (
        "report.html",
        "report_short.txt",
        "report_full.txt",
        "scan.txt",
        "morphocoverage_answers.json",
        "settings_used.toml",
        "morphobricks_entry.json",
    ):
        assert (output / name).is_file(), name
    assert any((output / "figures").iterdir())
    report = (output / "report_short.txt").read_text(encoding="utf-8")
    assert report.startswith("Microscopist's report — 144 cells in 24 fields")
    assert "At a glance" in report and "What is in the dataset" in report
