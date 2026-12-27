"""The roles of the two levels of testing in words (owner decision 69): the labels come from
``_statistics_roles`` and appear on every route (library report, page, CSV, notebook; the entry
run in ``test_entry_table``)."""

from __future__ import annotations

import base64
import io
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from _helpers_html import _tables

from morphocoverage import _statistics_roles as roles
from morphocoverage.glossary import glossary_markdown
from morphocoverage.plots_pairwise import (
    CELL_PANEL,
    PAIR_READING,
    PAIRED_PANEL,
    PAIRED_READING,
    PANEL_TITLES,
)
from morphocoverage.workflows import Setup, html_report, report
from morphocoverage.workflows._exploratory import exploratory_line, exploratory_names

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = (
    ROOT / "notebooks/MorphoCoverage_Workflows_Example/MorphoCoverage_Workflows_Example.ipynb"
)


def _flat(text: str) -> str:
    return " ".join(text.split())


def test_evidence_level_follows_the_two_gates():
    passes = pd.Series([True, True, False, False, None])
    confirmed = pd.Series([True, False, False, True, None])
    assert roles.evidence_level(passes, confirmed).tolist() == [
        roles.REPRODUCIBLE,
        roles.EXPLORATORY_SCREEN,
        roles.NOT_A_CANDIDATE,
        roles.NOT_A_CANDIDATE,  # never reproducible without the screen
        roles.NOT_A_CANDIDATE,
    ]


def test_a_test_not_run_is_named_by_the_repeats_it_holds():
    """Never "not a candidate" where the screen was not run (owner, 23 December 2026)."""
    passes = pd.Series([False, False, False, False])
    confirmed = pd.Series([True, False, False, False])
    not_run, enough = pd.Series([True, True, True, False]), pd.Series([True, True, False, True])
    assert roles.evidence_level(passes, confirmed, not_run, enough).tolist() == [
        roles.REPRODUCIBLE,
        "not reproducible (exploratory test not run)",
        "described only",
        roles.NOT_A_CANDIDATE,
    ]
    for note in (roles.EVIDENCE_NOTE, roles.UNPAIRED_EVIDENCE_NOTE):
        assert roles.NOT_REPRODUCIBLE in note and roles.DESCRIBED_ONLY in note


def test_evidence_note_says_why_a_label_is_not_stronger():
    """The four notes: the t test not assessed (with its reason code), not significant, and
    a reproducible verdict on near-identical repeats, or whose screen and repeat means point
    opposite ways (#738); empty otherwise."""
    tests = pd.DataFrame(
        {
            roles.EVIDENCE_COLUMN: [
                roles.EXPLORATORY_SCREEN,
                roles.EXPLORATORY_SCREEN,
                roles.EXPLORATORY_SCREEN,
                roles.REPRODUCIBLE,
                roles.REPRODUCIBLE,
                roles.NOT_A_CANDIDATE,
                roles.REPRODUCIBLE,
                roles.REPRODUCIBLE,
            ],
            "p_paired": [np.nan, np.nan, 0.2, 0.001, 0.001, 0.5, 0.001, 0.001],
            "repeats": [2, 3, 3, 3, 4, 3, 5, 3],
            "near_identical": [False, False, False, True, False, False, False, True],
            "d": [1.0, 1.0, 1.0, 1.0, -1.0, 1.0, 1.0, -1.0],
            # A fold change below 1 is a decrease; a difference below 0 is one.
            "change": [np.nan, 0.5, 0.5, 1.2, 0.8, 0.5, 0.8, 3.0],
            "paired_values": ["normalised"] * 7 + ["raw"],
        }
    )
    assert roles.evidence_note(tests, 3).tolist() == [
        "t test not assessed: few_repeats",
        "t test not assessed: no_variance",
        "t test not significant",
        "near-identical repeats",
        "",
        "",
        roles.OPPOSITE_NOTE,
        f"near-identical repeats; {roles.OPPOSITE_NOTE}",
    ]


def test_the_role_label_is_not_the_benchmark_note():
    """The screen is exploratory by design: its label is not the benchmark-pending note, which
    a benchmark removes, and the benchmark's list never holds the screen."""
    assert roles.NOT_YET_BENCHMARKED not in roles.screen_role("cell")
    assert roles.screen_role("cell") == (
        "exploratory: it describes the cells imaged and is good for finding candidates; it gives "
        "more false positives when the averages change between repeats; whether a difference is "
        "reproducible is tested on the biological repeats"
    )
    assert "it describes the nuclei imaged" in roles.screen_role("nucleus")
    assert roles.NOT_YET_BENCHMARKED not in roles.WITHIN_REPEAT_ROLE
    assert roles.NOT_YET_BENCHMARKED in exploratory_line(["novelty"])
    assert "decides" not in PANEL_TITLES[PAIRED_PANEL] + PAIRED_READING
    assert (
        roles.EXPLORATORY_SCREEN in PANEL_TITLES[CELL_PANEL]
        and roles.EXPLORATORY_SCREEN in PAIR_READING.lower()
    )
    assert roles.REPRODUCIBILITY_ROLE in PAIRED_READING


@pytest.fixture(scope="module")
def reported(tmp_path_factory):
    objects, fovs = _tables()
    setup = Setup(
        readout="area",
        features=("area", "speed", "aspect"),
        control={"condition": "ctrl"},
        observation_unit="cell",
    )
    result = report(objects, fovs, setup)
    page = html_report(result, objects, fovs, tmp_path_factory.mktemp("page")).read_text()
    return result, page


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_the_library_report_names_both_roles_and_as_replicates_once(reported):
    result, _ = reported
    full = _flat(result.summary(detail="full"))
    assert full.count(roles.comparing_observations("cells")) == 1
    assert roles.REPRODUCIBILITY_ROLE in full
    assert roles.EVIDENCE_NOTE in full
    assert "decides significance" not in full
    # The benchmark's list of analyses never holds the screen, whatever it validates.
    names = [
        n for listed in exploratory_names(result.results, result.setup).values() for n in listed
    ]
    assert not any("screen" in name for name in names)


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_the_page_names_both_roles_and_its_csv_carries_the_label(reported):
    result, page = reported
    body = _flat(re.sub(r"<script.*?</script>", "", page, flags=re.DOTALL))
    assert "Paired t-test on the biological repeat means: reproducibility" in body
    assert "Cell-level screen: exploratory" in body
    assert roles.REPRODUCIBILITY_ROLE in body and "Comparing cells" in body
    files = json.loads(re.search(r'id="files-data">(.*?)</script>', page).group(1))
    table = pd.read_csv(io.BytesIO(base64.b64decode(files["feature_discovery.csv"][1])))
    assert table.columns[-1] == roles.EVIDENCE_NOTE_COLUMN
    expected = roles.evidence_level(table["passes"], table["confirmed"])
    assert table[roles.EVIDENCE_COLUMN].tolist() == expected.tolist()
    assert set(table[roles.EVIDENCE_COLUMN]) == {roles.REPRODUCIBLE, roles.NOT_A_CANDIDATE}
    assert table.columns[-2] == roles.EVIDENCE_COLUMN
    notes = roles.evidence_note(table, 3).tolist()
    assert table[roles.EVIDENCE_NOTE_COLUMN].fillna("").tolist() == notes
    assert result.discovery.tests.columns[-1] == roles.EVIDENCE_NOTE_COLUMN


def test_the_owners_words_replace_a_replicate_which_it_is_not():
    """Owner, 22 December 2026: each cell is counted once and comparing cells is
    legitimate, so no text of the package says that a cell is wrongly counted."""
    assert PAIR_READING == (
        "Exploratory: it describes the observations imaged and is good for finding candidates. "
        "It gives more false positives when the averages change between repeats. Whether a "
        "difference is reproducible is tested on the biological repeats."
    )
    assert roles.exploratory_sentences("cells")[1:] in roles.comparing_observations("cells")
    texts = [*ROOT.glob("src/**/*.py"), *ROOT.glob("docs/**/*.md"), NOTEBOOK]
    for path in texts:
        text = _flat(re.sub(r'["\n]', " ", path.read_text(encoding="utf-8")))
        assert "replicate, which it is not" not in text, path


def test_the_notebook_explains_the_two_levels_in_the_same_words():
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    text = _flat(" ".join("".join(c["source"]) for c in cells if c["cell_type"] == "markdown"))
    assert "comparing cells" in text.lower()
    assert roles.REPRODUCIBILITY_ROLE in text
    assert f"`{roles.EVIDENCE_COLUMN}`" in text and f"`{roles.EVIDENCE_NOTE_COLUMN}`" in text
    for level in roles.EVIDENCE_LEVELS:
        assert f"`{level}`" in text


def test_the_owners_words_of_23_december_on_comparing_cells(reported):
    result, page = reported
    texts = [_flat(result.summary()), _flat(result.summary(detail="full")), _flat(page)]
    shows = "compares the cells themselves; it does not show that the difference is reproducible"
    assert all(shows in text for text in texts)
    assert roles.WITHIN_REPEAT_ROLE.endswith(
        "are compared within one repeat: this describes that repeat"
    )
    glossary = glossary_markdown()
    assert (
        "**Comparing cells.**" in glossary and "Cells of one well share its conditions" in glossary
    )
    for text in (*texts, _flat(glossary)):
        for old in ("as replicates, which", "every cell as independent", "its p is too small"):
            assert old not in text
        assert "treating cells as replicates" not in text.lower()
        assert "not independent replicates" not in text


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("unit", ["patch", "tile"])
def test_only_pieces_of_images_are_not_called_individuals(reported, tmp_path, unit):
    """Owner, 23 December 2026: patches and tiles are no individuals."""
    units = {"patch": "patches", "tile": "tiles"}[unit]
    individual = "is counted once, as its own measurement"
    pieces = f"{units[1:]} are pieces of the images, not individuals"
    result, page = reported
    for text in (_flat(result.summary(detail="full")), _flat(page)):
        assert (
            "ach of the cells is counted once, as its own measurement, but the cells of one field"
            in text
        )
        assert pieces not in text
    for others in ("cells", "nuclei", "spheroids", "mice", "textiles"):
        assert f"Each of the {others} {individual}" in roles.comparing_observations_meaning(others)
    named = roles.comparing_observations_meaning(f"image_{units}")  # as "image tile" is kept
    assert named.startswith(f"{units.capitalize()} are pieces of the images, not individuals;")
    objects, fovs = _tables()
    fields = {"readout": "area", "features": ("area", "speed", "aspect")}
    setup = Setup(**fields, control={"condition": "ctrl"}, observation_unit=unit)
    patches = report(objects, fovs, setup)
    page = html_report(patches, objects, fovs, tmp_path).read_text()
    begins = f"{pieces}; comparing them is exploratory. The {units} of one field, and the fields"
    for text in (_flat(patches.summary(detail="full")), _flat(page)):
        assert begins in text and individual not in text
    # The page's glossary too, and no number moves.
    assert _flat(page).count(begins) >= 2
    pd.testing.assert_frame_equal(patches.discovery.tests, result.discovery.tests)
