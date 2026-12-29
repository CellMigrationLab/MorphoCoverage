"""The examples of the text bank say what the pages say (``tools/report_examples.py``)."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
try:
    import report_examples
finally:
    sys.path.remove(str(ROOT / "tools"))


def _words(text: str) -> list[str]:
    """The lines without their numbers: the last digit can differ between computers."""
    return re.sub(r"[-−]?\d[\d.,]*", "0", text).splitlines()


@pytest.mark.parametrize("name", report_examples.NAMES)
def test_an_example_is_what_its_page_says(name: str) -> None:
    written = (report_examples.FOLDER / f"{name}.md").read_text("utf-8")
    assert _words(report_examples.example(name)) == _words(written), (
        "run: python tools/report_examples.py"
    )
