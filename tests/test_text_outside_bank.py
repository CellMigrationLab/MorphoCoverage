"""The report's text is written in the text bank (AGENTS.md section 12): the sentences still in
Python can only become fewer (tools/text_outside_bank.py)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import text_outside_bank as TOOL


def test_no_module_gains_a_sentence_outside_the_text_bank():
    now = {module: len(said) for module, said in TOOL.outside().items()}
    allowed = TOOL.baseline()
    assert not TOOL.risen(now, allowed), "write new text in src/morphocoverage/report_text/"
    fewer = {module: n for module, n in allowed.items() if now.get(module, 0) < n}
    assert not fewer, "run `python tools/text_outside_bank.py --tighten`"


def test_the_scan_reads_sentences_and_leaves_docstrings_errors_and_code():
    source = '''
"""A docstring of more than six words is not a sentence."""
def f(n):
    """Nor is this one of a function here."""
    warnings.warn("a warning with more than six words in it")
    if n:
        raise ValueError(f"an error of {n} with more than six words")
    code = "import pandas as pd from this and that place"
    return f"This sentence of {n} cells is shown to the reader", "a short label"
'''
    assert TOOL.sentences(source) == [(9, "This sentence of {} cells is shown to the reader")]
