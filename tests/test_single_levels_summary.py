"""The text summary of an embedding-only report says the level it read as ``single``."""

from __future__ import annotations

import pytest
from test_single_levels import LEAN, SAID, _embedding_only, _flat, _tables, _without


@pytest.mark.parametrize("case", list(LEAN))
def test_an_embedding_only_text_summary_says_the_level_it_read_as_single(tmp_path, case) -> None:
    """The text summary (short and full, and so the entry's text report) carries the sentence
    for an embedding-only report, which has no ``random_state`` setting; the summary of a
    labelled table is unchanged (no settings sentence at all)."""
    tables = _tables(conditions=("ctrl", "drug"))
    result = _embedding_only(*_without(tables, *LEAN[case]), tmp_path / "lean")[0]
    assert "random_state" not in result.settings
    for detail in ("short", "full"):
        text = _flat(result.summary(detail=detail))
        for line in SAID[case][1]:
            assert line in text
    labelled = _embedding_only(*tables, tmp_path / "labelled")[0]
    for detail in ("short", "full"):
        assert "Settings:" not in labelled.summary(detail=detail)
        assert "No condition column" not in labelled.summary(detail=detail)
