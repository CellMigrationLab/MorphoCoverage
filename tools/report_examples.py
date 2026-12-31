"""The full examples of the text bank: whole reports of made-up data as plain text, so that each
sentence of ``report_text/*.toml`` can be read filled in and in its place.

``python tools/report_examples.py`` writes them again (``report_text/examples/``);
``tests/test_report_examples.py`` fails when a page says something else.
"""

from __future__ import annotations

import sys
import tempfile
import warnings
from html.parser import HTMLParser
from pathlib import Path

import numpy as np
import pandas as pd

from morphocoverage.workflows import Setup, html_report, report

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "src" / "morphocoverage" / "report_text" / "examples"
sys.path.insert(0, str(ROOT / "data" / "scenarios"))
SCENARIOS = {
    "six_repeats": "e13_known_effects_six_repeats",
    "two_repeats": "e01_two_repeats",
}
NAMES = (*SCENARIOS, "blot")
_HEADINGS = {"h1": "# ", "h2": "## ", "h3": "### ", "h4": "#### ", "summary": "**", "li": "- "}
_BLOCKS = {*_HEADINGS, "p", "tr", "figcaption", "div", "section", "details", "table", "ul"}
_SKIPPED = {"script", "style", "svg", "button", "select", "nav", "head"}


class _Text(HTMLParser):
    """The text of a page as Markdown: its headings, paragraphs, lists and table rows."""

    def __init__(self) -> None:
        super().__init__()
        self.lines: list[str] = []
        self.now, self.start, self.skipped = "", "", 0
        self.tips: list[bool] = []

    def end(self) -> None:
        said = " ".join(self.now.split()).strip(" |")
        if said:
            self.lines.append(f"{self.start}{said}{'**' if self.start == '**' else ''}")
        self.now = self.start = ""

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "span":
            self.tips.append(dict(attrs).get("class") == "tip")
            self.skipped += self.tips[-1]
        self.skipped += tag in _SKIPPED
        if tag in _BLOCKS:
            self.end()
            self.start = _HEADINGS.get(tag, "")
        elif tag in ("td", "th"):
            self.now += " | "

    def handle_endtag(self, tag: str) -> None:
        if tag == "span" and self.tips:
            self.skipped -= self.tips.pop()
        self.skipped -= tag in _SKIPPED
        if tag in _BLOCKS:
            self.end()

    def handle_data(self, data: str) -> None:
        if not self.skipped:
            self.now += data


def text(page: str) -> str:
    """The text of the ``page`` (HTML)."""
    reader = _Text()
    reader.feed(page)
    reader.end()
    # The line of the date and version is another one at each run.
    said = [line for line in reader.lines if not line.startswith("Generated ")]
    return "\n\n".join(said) + "\n"


def _blot() -> tuple:
    """Five blots of three conditions: one drug lowers the protein, one does nothing."""
    rng = np.random.default_rng(7)
    level = {"control": 1.0, "drug_A": 0.5, "drug_B": 1.0}
    rows = [
        {
            "condition": c,
            "biological_repeat": f"blot_{r}",
            "repeat_group": f"blot_{r}",
            "band": mean * rng.normal(1, 0.08),
        }
        for r in range(1, 6)
        for c, mean in level.items()
    ]
    setup = {"readout": "band", "control": {"condition": "control"}, "observation_unit": "lane"}
    return pd.DataFrame(rows), None, setup, None


def _scenario(name: str) -> tuple:
    import make_scenarios  # data/scenarios

    loaded = make_scenarios.load(name)
    return loaded.objects, loaded.fovs, loaded.setup, loaded.feature_tables


def page(name: str) -> str:
    """The report of the example ``name``, as HTML."""
    objects, fovs, setup, tables = _blot() if name == "blot" else _scenario(SCENARIOS[name])
    with tempfile.TemporaryDirectory() as folder, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        made = report(objects, fovs, Setup(**{**setup, "n_jobs": 1}), feature_tables=tables)
        return html_report(made, objects, fovs, folder, feature_tables=tables).read_text("utf-8")


def example(name: str) -> str:
    """The text of the example ``name``."""
    return text(page(name))


def main() -> None:
    FOLDER.mkdir(exist_ok=True)
    for name in sys.argv[1:] or NAMES:
        (FOLDER / f"{name}.md").write_text(example(name), "utf-8")


if __name__ == "__main__":
    main()
