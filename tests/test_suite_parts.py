"""The suite split over machines runs every test file once, and its report is whole."""

import sys
import xml.etree.ElementTree as ElementTree
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import suite_parts  # noqa: E402


@pytest.mark.parametrize("parts", [1, 4, 7])
def test_every_test_file_is_in_exactly_one_part(parts):
    split = [suite_parts.part_files(part, parts) for part in range(1, parts + 1)]
    found = {path.relative_to(ROOT).as_posix() for path in (ROOT / "tests").rglob("test_*.py")}
    assert sorted(file for files in split for file in files) == sorted(found)
    assert max(map(len, split)) - min(map(len, split)) <= 1
    with pytest.raises(SystemExit, match="from 1 to"):
        suite_parts.part_files(parts + 1, parts)


def test_the_workflow_runs_every_part_and_joins_as_many():
    workflow = (ROOT / ".github/workflows/tests.yml").read_text(encoding="utf-8")
    assert "part: [1, 2, 3, 4]" in workflow
    assert "suite_parts.py part ${{ matrix.part }} 4)" in workflow
    assert "suite_parts.py join tests.xml 4 " in workflow


def test_the_joined_report_keeps_each_suites_counts_and_needs_every_part(tmp_path):
    reports = []
    for part in (1, 2):
        reports.append(tmp_path / f"part-{part}.xml")
        reports[-1].write_text(
            f'<testsuites><testsuite tests="{part}" failures="0" errors="0" skipped="0">'
            f'<testcase classname="tests.test_x" name="test_{part}"/></testsuite></testsuites>'
        )
    joined = tmp_path / "tests.xml"
    suite_parts.join_reports(joined, 2, reports)
    suites = ElementTree.parse(joined).getroot().findall("testsuite")
    assert [suite.get("tests") for suite in suites] == ["1", "2"]
    assert [suite.find("testcase").get("name") for suite in suites] == ["test_1", "test_2"]
    with pytest.raises(SystemExit, match="1 reports for 2 parts"):
        suite_parts.join_reports(joined, 2, [reports[0], reports[0]])
