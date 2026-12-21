"""The text summary of an embedding-only report says the level it read as ``single``."""

from __future__ import annotations

import pytest
from test_single_levels import LEAN, SAID, _embedding_only, _flat, _tables, _without

from morphocoverage.workflows import document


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


def _by_another_name(tables):
    """The tables with each folder's repeat paired under another name (``repeat_group``)."""
    return tuple(t.assign(repeat_group="Day " + t["biological_repeat"].str[-1]) for t in tables)


@pytest.mark.parametrize("lean", [False, True], ids=["both levels", "no condition"])
def test_an_embedding_only_text_summary_says_how_the_folders_were_paired(tmp_path, lean) -> None:
    """The pairing note was on the page but left out of the text unless the report also read a
    level as ``single``, and ``document`` left out every settings sentence of a report without
    a ``random_state`` (#724)."""
    tables = _by_another_name(_tables(conditions=("ctrl",) if lean else ("ctrl", "drug")))
    if lean:
        tables = _without(tables, "condition")
    result = _embedding_only(*tables, tmp_path)[0]
    assert "random_state" not in result.settings
    assert ("single_levels" in result.settings) == lean
    said = [result.settings["repeat_pairing"]]
    said += [result.settings["single_levels"]] if lean else []
    for text in (
        result.summary(),
        result.summary(detail="full"),
        document(result).summary(),
        document(result).summary(detail="full"),
    ):
        for sentence in said:
            assert _flat(sentence) in _flat(text)


def test_a_document_without_settings_to_say_gains_no_empty_note(tmp_path) -> None:
    result = _embedding_only(*_tables(conditions=("ctrl", "drug")), tmp_path)[0]
    assert "" not in document(result).notes
