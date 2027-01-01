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


# The groups found on a UMAP, which places the cells slightly differently on another computer
# (pull request 953): their section after its first two paragraphs, and any line naming one.
_GROUPS = re.compile(
    r"(#### Are there distinct groups[^\n]*\n\n[^\n]*\n).*?(?=^#{2,4} )", re.DOTALL | re.MULTILINE
)
_GENERAL = re.compile(r"^Cells that are alike are put in groups[^\n]*", re.MULTILINE)
_ONE_GROUP = re.compile(r"\b[GP]\d+\b")


def _words(text: str) -> list[str]:
    """The lines that do not depend on the computer, without their numbers, whose last digit can
    differ."""
    general = _GENERAL.findall(text)  # how the groups are searched: the same on every computer
    lines = [*general, *_GROUPS.sub(r"\1", text).splitlines()]
    return [re.sub(r"[-−]?\d[\d.,]*", "0", ln) for ln in lines if not _ONE_GROUP.search(ln)]


@pytest.mark.parametrize("name", report_examples.NAMES)
def test_an_example_is_what_its_page_says(name: str) -> None:
    written = (report_examples.FOLDER / f"{name}.md").read_text("utf-8")
    assert _words(report_examples.example(name)) == _words(written), (
        "run: python tools/report_examples.py"
    )
