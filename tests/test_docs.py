"""Documentation examples must run against the current API."""

import os
import re
import runpy
from pathlib import Path

import numpy as np
import pandas as pd
from _helpers_workflows import DOCS

ROOT = Path(__file__).resolve().parents[1]


def test_current_status_example_runs(tmp_path):
    """The 'Current status' example, moved from the README to docs/advanced/how-it-works.md."""
    text = (DOCS / "advanced" / "how-it-works.md").read_text()
    section = re.search(r"## Current status.*?```python\n(.*?)```", text, flags=re.DOTALL)
    assert section, "docs/advanced/how-it-works.md 'Current status' example not found"
    script = tmp_path / "readme_example.py"
    script.write_text(section.group(1))
    cwd = os.getcwd()
    try:
        os.chdir(ROOT)  # the example uses repository-relative data paths
        namespace = runpy.run_path(str(script))
    finally:
        os.chdir(cwd)
    results = namespace["results"]
    assert results and all(r.result.feature_cols for r in results)


def _constructed_wells() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Three wells of 8 fields with a modest field effect: two control, one treated."""
    rng = np.random.default_rng(0)
    rows, fields = [], []
    for well, condition in enumerate(["control", "control", "treated"]):
        for j in range(8):
            name = f"w{well}_f{j}"
            fields.append(
                {
                    "condition": condition,
                    "biological_repeat": "r1",
                    "repeat_group": "r1",
                    "technical_repeat": f"w{well}",
                    "image_file": name,
                }
            )
            offset = rng.normal(0, 0.3)
            for _ in range(30):
                rows.append(
                    {
                        "condition": condition,
                        "biological_repeat": "r1",
                        "repeat_group": "r1",
                        "technical_repeat": f"w{well}",
                        "image_file": name,
                        "ratio": 5 + offset + rng.normal(),
                        "b": rng.normal(),
                    }
                )
    return pd.DataFrame(rows), pd.DataFrame(fields)


def test_objects_or_fields_example_runs(tmp_path, capsys):
    """The usage example of docs/advanced/report/objects_or_fields.md runs against the current
    API."""
    text = (ROOT / "docs" / "advanced" / "report" / "objects_or_fields.md").read_text()
    section = re.search(r"## Checking your own data.*?```python\n(.*?)```", text, flags=re.DOTALL)
    assert section, "docs/advanced/report/objects_or_fields.md example not found"
    script = tmp_path / "objects_or_fields_example.py"
    script.write_text(section.group(1))
    objects, fovs = _constructed_wells()
    runpy.run_path(
        str(script), init_globals={"objects": objects, "fovs": fovs, "features": ["ratio", "b"]}
    )
    printed = capsys.readouterr().out
    assert "How variable are the fields" in printed
    assert "spread over the fields?" in printed


def test_data_format_example_runs_and_prints_what_it_says(tmp_path, capsys):
    """The minimal example of docs/common/data_format.md runs and its comments are true."""
    text = (ROOT / "docs" / "common" / "data_format.md").read_text()
    section = re.search(r"## Minimal example.*?```python\n(.*?)```", text, flags=re.DOTALL)
    assert section, "docs/common/data_format.md example not found"
    script = tmp_path / "data_format_example.py"
    script.write_text(section.group(1))
    runpy.run_path(str(script))
    printed = capsys.readouterr().out.splitlines()
    assert printed == [
        "('condition', 'biological_repeat', 'technical_repeat')",
        "('condition', 'biological_repeat', 'technical_repeat', 'image_file')",
        "6 fields, 5 cells",
    ]


def test_data_format_lists_every_shared_column():
    """Every MorphoBricks shared column is documented in docs/common/data_format.md."""
    from morphocoverage.metadata import MORPHOBRICKS_SHARED_COLUMNS

    text = (ROOT / "docs" / "common" / "data_format.md").read_text()
    for column in MORPHOBRICKS_SHARED_COLUMNS:
        assert f"`{column}`" in text, column


def test_data_format_feature_tables_example_runs_and_prints_what_it_says(tmp_path, capsys):
    """The other feature tables' example of docs/common/data_format.md runs; its comments hold."""
    text = (ROOT / "docs" / "common" / "data_format.md").read_text()
    section = re.search(r"## Other feature tables.*?```python\n(.*?)```", text, flags=re.DOTALL)
    assert section, "docs/common/data_format.md feature tables example not found"
    script = tmp_path / "feature_tables_example.py"
    script.write_text(section.group(1))
    runpy.run_path(str(script))
    printed = capsys.readouterr().out.splitlines()
    assert printed == [
        "('condition', 'biological_repeat', 'image_file')",
        "('dino_0', 'dino_1', 'dino_2')",
        "(4, 7)",
    ]


def _prose(text: str) -> str:
    """A markdown page without its fenced code blocks and inline code."""
    text = re.sub(r"^```.*?^```", "", text, flags=re.DOTALL | re.MULTILINE)
    return re.sub(r"`[^`\n]*`", "", text)


def _anchors(page: Path) -> set[str]:
    """The heading anchors GitHub gives a page: lowercase, punctuation dropped, spaces as
    hyphens, a repeated heading numbered."""
    anchors: set[str] = set()
    text = re.sub(r"^```.*?^```", "", page.read_text(), flags=re.DOTALL | re.MULTILINE)
    for line in text.split("\n"):
        heading = re.match(r"#{1,6}\s+(.*)", line)
        if heading:
            slug = re.sub(r"[^\w\- ]", "", heading.group(1).strip().lower()).replace(" ", "-")
            numbered, n = slug, 0
            while numbered in anchors:
                n += 1
                numbered = f"{slug}-{n}"
            anchors.add(numbered)
    return anchors


def test_every_relative_link_of_the_documentation_points_to_a_file():
    """Every relative link of README.md, AGENTS.md and docs/**/*.md names a file that exists,
    and a link to a heading names a heading of that page."""
    pages = [ROOT / "README.md", ROOT / "AGENTS.md", *sorted((ROOT / "docs").rglob("*.md"))]
    broken = []
    for page in pages:
        for target in re.findall(r"\]\(([^)\s]+)\)", _prose(page.read_text())):
            if re.match(r"[a-z]+:", target):
                continue  # https:, mailto:
            path, _, anchor = target.partition("#")
            linked = (page.parent / path).resolve() if path else page
            if not linked.is_file():
                broken.append(f"{page.relative_to(ROOT)}: {target}")
            elif anchor and linked.suffix == ".md" and anchor not in _anchors(linked):
                broken.append(f"{page.relative_to(ROOT)}: {target} (no such heading)")
    assert not broken, "broken links:\n" + "\n".join(broken)


def test_setup_md_says_what_reads_the_normalised_values_as_the_code_does():
    # One list, in _contrasts.normalised_readers, printed by the overview and the declaration
    # (audit 8B): the page quotes it, with one control and with several.
    from morphocoverage.workflows._contrasts import normalised_readers

    text = " ".join((ROOT / "docs" / "common" / "setup.md").read_text().split())
    assert f"With one control, {normalised_readers()}." in text
    assert f"With several controls, {normalised_readers(several=True)}." in text


def test_the_docs_give_the_exact_chance_of_one_direction_in_every_repeat():
    docs = " ".join((DOCS / "advanced" / "report" / "conditions.md").read_text().split())
    assert "the exact chance that all `n` repeats go the same way is `2^(1-n)`: 25% at 3" in docs
    assert "12.5% at 4" in docs and "3.1% at 6" in docs


def test_the_whole_table_correction_is_described_as_asymptotic_not_exact():
    docs = " ".join((DOCS / "advanced" / "report" / "conditions.md").read_text().split())
    assert "asymptotic high-dimensional, low-sample-size (HDLSS) correlation correction" in docs
    assert "not an exact one" in docs
