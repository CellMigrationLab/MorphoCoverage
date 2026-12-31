"""Tests of ``glossary``: the report's glossary."""

from __future__ import annotations

import re

from morphocoverage._statistics_roles import comparing_observations_meaning
from morphocoverage.glossary import GLOSSARY, glossary_terms
from morphocoverage.workflows._html_render import in_units


def test_the_glossary_says_unusual_apart_from_nothing_new_a24():
    terms = {term.name: term for term in GLOSSARY}
    assert "definition of new" not in terms["Unusual cells"].meaning
    assert "definition of new" in terms["'Nothing new'"].meaning


def test_the_sign_flip_entry_says_magnitudes_and_exact_or_monte_carlo_578():
    # The test flips the signs of the per-repeat differences and keeps their magnitudes
    # (not a test on the signs alone); it enumerates up to 16 repeats, Monte Carlo beyond.
    meaning = {term.name: term for term in GLOSSARY}["Sign-flip test"].meaning
    assert "test on the signs" not in meaning
    assert "magnitude" in meaning and "mean" in meaning
    assert "exact up to 16" in meaning and "Monte Carlo" in meaning


def test_no_internal_note_reaches_the_reader():
    shown = " ".join(f"{term.name} {term.meaning}" for term in GLOSSARY)
    assert not re.search(r"owner|#\d|\b20\d\d-\d\d", shown)


def test_wells_are_not_said_to_be_in_a_well_or_a_field():
    """A table with one row per well read "Wells of one well share its conditions"."""
    for in_fields in (True, False):
        said = [in_units(t.meaning, "wells", "well") for t in glossary_terms(False, in_fields)]
        said.append(comparing_observations_meaning("wells", in_fields))
        assert not [text for text in said if re.search(r"\bwells (of|in) one (well|field)", text)]
    assert any("One well per condition in each repeat gives no" in text for text in said)
    cells = [in_units(t.meaning, "cells", "cell") for t in GLOSSARY]
    assert cells == [t.meaning for t in GLOSSARY]
