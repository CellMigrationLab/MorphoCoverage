"""Too few values for the exploratory test, from the table to every place that reads it: the
discovery, the reading, the page, the pairs and the unpaired design (``contrast_cells``)."""

from __future__ import annotations

import html
import re
import warnings

import numpy as np
import pandas as pd
import pytest

from morphocoverage._statistics_roles import NOT_A_CANDIDATE, REPRODUCIBLE, SCREEN_NOT_RUN
from morphocoverage.plots_pairwise import DIFFERENT_REPEATS, pair_note, pairwise_contrasts
from morphocoverage.sampling_unit.contrast_cells import TOO_FEW
from morphocoverage.workflows import Setup, html_report, report

FEATURES = ("band", "loading", "ratio")
EFFECTS = {"band": {"siA": 0.45}, "loading": {}, "ratio": {"siA": 0.6}}
CONDITIONS = ("siCTRL", "siA", "siB")


def _blot(repeats, conditions=CONDITIONS, each=lambda condition, repeat: 1, unpaired=False):
    """A made-up western blot: ``each`` values per condition and repeat, one band an image."""
    rng = np.random.default_rng(3)
    rows = []
    for r in range(1, repeats + 1):
        batch = rng.lognormal(0, 0.1 if unpaired else 0.3, len(FEATURES))
        for c in conditions:
            for k in range(each(c, r)):
                values = {
                    f: 100 * b * EFFECTS[f].get(c, 1) * rng.lognormal(0, 0.06)
                    for f, b in zip(FEATURES, batch, strict=True)
                }
                repeat = f"{c}{r}" if unpaired else f"R{r}"
                where = {"condition": c, "biological_repeat": repeat, "repeat_group": repeat}
                rows.append({**where, "image_file": f"{c}_{r}_{k}", "label_id": 1, **values})
    return pd.DataFrame(rows)


def _fields(table):
    keys = ["condition", "biological_repeat", "repeat_group", "image_file"]
    return table[keys].drop_duplicates()


def _pairs(table):
    return pairwise_contrasts(table, _fields(table), feature="band")


def _report(table, folder=None, control="siCTRL", **fields):
    setup = Setup(
        features=list(FEATURES),
        readout="band",
        observation_unit="blot",
        control={"condition": control},
        **fields,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fovs = _fields(table)
        result = report(table, fovs, setup)
        page = html_report(result, table, fovs, folder).read_text() if folder else ""
    page = re.sub(r"<script.*?</script>|<style.*?</style>", "", page, flags=re.DOTALL)
    return result, _flat(html.unescape(re.sub(r"<[^>]+>", " ", page)))


def _flat(text):
    return " ".join(text.split())


@pytest.fixture(scope="module")
def blot(tmp_path_factory):
    folder = tmp_path_factory.mktemp("blot")
    return (*_report(_blot(4), folder), folder)


def test_the_reproducibility_test_alone_labels_a_blot(blot):
    discovery = blot[0].discovery
    tests = discovery.tests.set_index(["feature", "condition"])
    assert tests["status"].eq(TOO_FEW).all() and not tests["passes"].any()
    assert tests[["d", "p_cells", "q_cells", "d_repeat_mean"]].isna().all(axis=None)
    level = tests["evidence_level"]
    assert level[("band", "siA")] == level[("ratio", "siA")] == REPRODUCIBLE
    assert (level.drop([("band", "siA"), ("ratio", "siA")]) == NOT_A_CANDIDATE).all()
    notes = tests["evidence_note"]
    assert notes[("band", "siA")] == SCREEN_NOT_RUN
    assert notes[("loading", "siA")] == f"{SCREEN_NOT_RUN}; t test not significant"


def test_features_without_a_d_are_ranked_by_the_paired_q_then_p(blot):
    discovery = blot[0].discovery
    paired = discovery.tests[discovery.tests["confirmed"]].sort_values(["q_paired", "p_paired"])
    assert discovery.top() == discovery.confirmed() == paired["feature"].tolist()
    assert len(discovery.top()) == 2
    assert discovery.ranking["score"].isna().all()
    assert discovery.ranking["direction"].iloc[0] == "4 of 4 lower"


def test_no_d_and_no_empty_number_is_shown_for_a_blot(blot):
    result, page, folder = blot
    contrast = result.results["contrast"]
    assert contrast.table[["d_objects", "d_fields", "effect_full"]].isna().all(axis=None)
    assert contrast.repeats[["d_mean", "d_min", "d_max"]].isna().all(axis=None)
    text = _flat(result.summary())
    for shown in (text, page):
        assert "blot-level screen (exploratory) was not run" in shown
        assert "nan" not in re.findall(r"\w+", shown)
        assert not re.search(r"\bd [+-]\d", shown)
    assert "The paired t-test on the repeat means decides alone" in text
    assert "2 of 3 features reproducible across repeats" in page
    cells = pd.read_csv(folder / "figures" / "tests_cell_level.csv")
    assert cells["version"].eq("not run: too few values").all() and cells["d"].isna().all()
    pairs = pd.read_csv(folder / "figures" / "band_pairs.csv")
    assert pairs["status"].eq(TOO_FEW).all() and pairs[["d", "p", "q"]].isna().all(axis=None)


@pytest.mark.parametrize("repeats", [1, 2])
def test_one_or_two_repeats_are_described_with_what_would_allow_a_test(repeats):
    result, _ = _report(_blot(repeats))
    assert not result.discovery.tests["confirmed"].any() and result.discovery.top() == []
    text = _flat(result.summary())
    assert "The values are described. With 3 biological repeats, a test on the repeat" in text
    assert not re.search(r"Cohen's d [+-]\d", text)


def test_one_small_repeat_among_larger_ones_keeps_the_exploratory_test():
    small = _blot(4, each=lambda c, r: 1 if (c, r) == ("siA", 3) else 8)
    discovery = _report(small)[0].discovery
    assert discovery.tests["status"].eq("ok").all() and "band" in discovery.top()
    assert discovery.ranking["score"].notna().any()


def test_a_skipped_condition_beside_a_tested_one_is_named():
    mixed = _blot(4, each=lambda c, r: 1 if c == "siB" else 6)
    result, _ = _report(mixed)
    status = result.discovery.tests.set_index("condition")["status"]
    assert status["siB"].eq(TOO_FEW).all() and status["siA"].eq("ok").all()
    text = _flat(result.summary())
    assert "was not run for siB: it needs at least 2 blots in a typical repeat" in text


def test_a_mouse_per_row_is_decided_by_welchs_test_when_declared_unpaired():
    mice = _blot(5, unpaired=True)
    declared = _report(mice, design="unpaired")[0].discovery
    tests = declared.tests.set_index(["feature", "condition"])
    assert tests["status"].eq(TOO_FEW).all() and tests["d"].isna().all()
    assert tests.loc[("band", "siA"), "evidence_level"] == REPRODUCIBLE
    assert tests.loc[("loading", "siA"), "evidence_level"] == NOT_A_CANDIDATE
    reproducible = declared.tests[declared.tests["confirmed"]]
    assert declared.top() == list(dict.fromkeys(reproducible.sort_values("q_unpaired")["feature"]))
    undeclared = _report(mice)[0].discovery
    assert undeclared.tests["status"].eq(TOO_FEW).all() and undeclared.top() == []


def test_each_control_is_counted_with_its_own_conditions():
    table = _blot(
        4, ("siCTRL", "siA", "DMSO", "siB"), lambda c, r: 6 if c in ("DMSO", "siB") else 1
    )
    controls = {"siCTRL": ["siA"], "DMSO": ["siB"]}
    tests = _report(table, control=controls)[0].discovery.tests.set_index("condition")
    assert tests.loc["siA vs siCTRL", "status"].eq(TOO_FEW).all()
    assert tests.loc["siB vs DMSO", "status"].eq("ok").all()


def test_a_pair_below_the_limits_has_no_d_and_the_note_says_so():
    pairs = _pairs(_blot(4))
    assert pairs["status"].eq(TOO_FEW).all() and pairs["d"].isna().all()
    assert "5 in total" in pair_note(pairs)
    enough = _pairs(_blot(4, each=lambda c, r: 3))
    assert enough["d"].notna().all() and "5 in total" not in pair_note(enough)
    apart = _pairs(_blot(4, unpaired=True))
    assert apart["status"].eq(DIFFERENT_REPEATS).all() and apart["d"].isna().all()
