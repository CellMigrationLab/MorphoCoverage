"""The whole test suite in parts, one GitHub machine for each (.github/workflows/tests.yml).

Usage::

    python tools/suite_parts.py part 1 4                       # the test files of part 1 of 4
    python tools/suite_parts.py join tests.xml 4 part-*.xml    # the 4 parts' reports as one

Every fourth file, in alphabetical order, goes to one part: a new test file needs no entry
anywhere, and no timing table goes stale. ``join`` refuses fewer or more reports than parts, so
the ADR 0014 gates never read a report with a part missing as the whole suite.
"""

from __future__ import annotations

import sys
import xml.etree.ElementTree as ElementTree
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def part_files(part: int, parts: int, root: Path = ROOT) -> list[str]:
    """The test files of ``part`` (from 1) of ``parts``, relative to ``root``."""
    if not 1 <= part <= parts:
        raise SystemExit(f"part {part} of {parts}: give a part from 1 to {parts}")
    files = sorted(path.relative_to(root).as_posix() for path in root.glob("tests/**/test_*.py"))
    return files[part - 1 :: parts]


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
