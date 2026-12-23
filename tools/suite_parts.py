"""The whole test suite in parts, one GitHub machine for each (.github/workflows/tests.yml).

Usage::

    python tools/suite_parts.py part 1 4                       # the test files of part 1 of 4
    python tools/suite_parts.py join tests.xml 4 part-*.xml    # the 4 parts' reports as one

The files go to the parts by how long they take, longest first, each to the part with the least
so far, so the machines finish together. ``SECONDS`` lists the slowest files only; any other
file counts as ``OTHER``, so a new test file needs no entry. An old entry makes the parts less
even, never incomplete. ``join`` refuses fewer or more reports than parts, so
the ADR 0014 gates never read a report with a part missing as the whole suite.
"""

from __future__ import annotations

import sys
import xml.etree.ElementTree as ElementTree
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Seconds the slowest test files took on GitHub's machines (their JUnit reports, 22 December
# 2026), and the mean of all others.
SECONDS = {
    "test_scenarios_pages": 250,
    "test_scenarios_matrix": 182,
    "test_notebook_route": 149,
    "test_workflows": 70,
    "test_html_plan": 119,
    "test_html_report": 98,
    "test_populations": 93,
    "test_described": 89,
    "test_html_maps": 85,
    "test_retrospective_frontier": 79,
    "test_contracts": 75,
    "test_biological_repeat": 70,
    "test_html_next": 68,
    "test_optimise": 61,
    "test_sufficiency": 34,
    "test_sufficiency_next_field": 26,
    "test_rare_fingerprint": 54,
    "test_report_beside": 54,
    "test_missing_features": 46,
    "test_contracts_incremental": 42,
    "test_guards": 42,
    "test_single_levels": 41,
    "test_setup": 37,
    "test_report_words": 36,
    "test_trial_reference": 35,
    "test_unpaired_screen": 33,
}
OTHER = 5


def part_files(part: int, parts: int, root: Path = ROOT) -> list[str]:
    """The test files of ``part`` (from 1) of ``parts``, relative to ``root``."""
    if not 1 <= part <= parts:
        raise SystemExit(f"part {part} of {parts}: give a part from 1 to {parts}")
    files = sorted(path.relative_to(root).as_posix() for path in root.glob("tests/**/test_*.py"))
    seconds = {file: SECONDS.get(Path(file).stem, OTHER) for file in files}
    taken = [0] * parts
    chosen: list[list[str]] = [[] for _ in range(parts)]
    for file in sorted(files, key=lambda file: (-seconds[file], file)):
        least = taken.index(min(taken))
        taken[least] += seconds[file]
        chosen[least].append(file)
    return sorted(chosen[part - 1])


def join_reports(output: Path, parts: int, reports: list[Path]) -> None:
    """Write the ``parts`` JUnit reports as one, each suite with its own counts."""
    if len(set(reports)) != parts:
        raise SystemExit(f"{len(set(reports))} reports for {parts} parts: every part is needed")
    joined = ElementTree.Element("testsuites")
    for report in sorted(set(reports)):
        joined.extend(ElementTree.parse(report).getroot().findall("testsuite"))
    ElementTree.ElementTree(joined).write(output, encoding="utf-8", xml_declaration=True)


def main(arguments: list[str]) -> None:
    """Print a part's files, or join the parts' reports."""
    match arguments:
        case ["part", part, parts]:
            print(" ".join(part_files(int(part), int(parts))))
        case ["join", output, parts, *reports]:
            join_reports(Path(output), int(parts), [Path(report) for report in reports])
        case _:
            raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
