"""The declared unpaired design in the report (private; ``_report_steps``, ``_document``, the
page): MorphoBricks-Spec ADR 0017.

With ``Setup(design="unpaired")`` the report pairs nothing (``_pairing.paired_inputs``): the
exploratory screen runs as on any tables without paired repeats, and question 9 answers with
Welch's t-test on the biological-repeat means. Here:

- ``unpaired_in_report``: the test of every explainable feature, or, when the biological repeats
  cannot be counted, why it was not run;
- ``with_unpaired_evidence``: ``feature_discovery.csv``'s ``evidence_level``, ``evidence_note``
  and ``confirmed`` read that test beside the screen, and so does every mark made from them;
- ``with_one_test``: the randomizations of the screen over whole biological repeats, wells or
  fields are left out, as the design has one test across biological repeats (owner question 2);
- ``with_unpaired``: question 9 of the document, the test first, then the screen;
- ``with_split_folders_recorded``, ``with_split_folders``, ``split_folders_html``: one biological
  repeat in several folders, said wherever the folders are counted (#737), under either design;
- ``unpaired_html``: the page's block, with the tests and the repeat means as CSV files.

Shared-private: used by ``_report_steps``, ``_document`` and ``html_report``.
"""

from __future__ import annotations

import html
from collections.abc import MutableMapping
from dataclasses import replace
from pathlib import Path
from textwrap import dedent
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from .._statistics_roles import Q_UNPAIRED, unpaired_evidence
from .._style import wrap
from .._too_few import TOO_FEW
from .._unpaired_declared import (
    NEEDS_PAIRED_DESIGN,
    ONE_TEST,
    SPLIT_FOLDERS,
    UNPAIRED_DESIGN,
    declared_unpaired,
    folders_split,
)
from .._wording import SPLIT_FOLDERS_KEY, UNPAIRED_KEY, unpaired_code
from ..sampling_unit._discovery_ranking import RANKING_COLUMNS, rank_features
from ..sampling_unit.contrast_repeats import MIN_REPEATS
from ..sampling_unit.contrast_unpaired import (
    MEAN_COLUMNS,
    TEST_COLUMNS,
    UnpairedContrast,
    unpaired_contrast,
)
from ..sampling_unit.reading_text import NO_CONTROL
from ..sampling_unit.unpaired_text import (
    head,
    said_lines,
    table_columns,
    table_rows,
    tested_rows,
    unpaired_answer,
    unpaired_parts,
)
from ._distribution import fingerprint_features
from ._document import with_text
from ._html_data import data_buttons, write_csv
from ._rare_share import share_column

if TYPE_CHECKING:
    from ..retrospective import MicroscopistReport
    from ._pairing import Paired
    from .setup import Setup

TESTS_CSV, MEANS_CSV = "tests_unpaired.csv", "repeat_means.csv"
# The page's name for q (owner, 2026-10-02; ``_html_render.adjusted_p``).
_PAGE_Q = "adjusted p"


def unpaired_in_report(
    paired: Paired | None, objects: pd.DataFrame, fovs: pd.DataFrame, setup: Setup
) -> UnpairedContrast | None:
    """Each condition against its own control by Welch's t-test on the biological-repeat
    means, from the tables paired by repeat group (``setup``: the report's, every explainable
    table attached); ``None`` unless the Setup given declares the unpaired design and compares
    conditions. Without repeats to count, a result without rows that says why."""
    if paired is None or paired.refused is None or not paired.given.compares:
        return None
    given = paired.given
    if given.design != UNPAIRED_DESIGN:
        return None
    if paired.refused.code != NEEDS_PAIRED_DESIGN:
        said = {"design": UNPAIRED_DESIGN, "refused": paired.refused.code}
        empty = (pd.DataFrame(columns=TEST_COLUMNS), pd.DataFrame(columns=MEAN_COLUMNS))
        return UnpairedContrast(*empty, {**said, "why": str(paired.refused)})
    single = given.single_control
    found = unpaired_contrast(
        objects,
        fovs,
        features=setup.columns,
        control=single,
        contrasts=given.contrast_table if single is None else None,
        scales=given.scales,
        families=given.families(fovs),
        **setup.common,
    )
    also = {
        "whole_tables": list(setup.feature_tables or {}),
        "share": share_column(setup),
        "beyond": bool(given.fingerprint and fingerprint_features(given)),
    }
    return replace(found, settings={**found.settings, **also})


def with_unpaired_evidence(results: MutableMapping[str, Any]) -> None:
    """The discovery's ``evidence_level``, ``evidence_note`` and ``confirmed`` from the screen
    and the unpaired test, and its ranking's marks from them (in place); unchanged without
    either."""
    unpaired, discovery = results.get("unpaired"), results.get("discovery")
    if unpaired is None or discovery is None or not len(discovery.tests):
        return
    not_run = discovery.tests["status"] == TOO_FEW
    refused = unpaired.settings.get("refused")
    tests = unpaired_evidence(discovery.tests, unpaired.tests, MIN_REPEATS, refused, not_run)
    q = {(r.feature, r.condition): r.q_unpaired for r in tests.itertuples()}
    # Ranked again: the features Welch's test finds different come first.
    order, ranking = rank_features(tests, discovery.settings["features"]), discovery.ranking
    named = ranking.set_index("feature")[_named(ranking)]
    ranking = order.join(named, on="feature")[list(ranking.columns)]
    ranked = zip(ranking["feature"], ranking["condition"], strict=True)
    marks = {
        "confirmed": ranking["feature"].isin(set(tests.loc[tests["confirmed"], "feature"])),
        Q_UNPAIRED: [q.get(key, float("nan")) for key in ranked],
    }
    results["discovery"] = replace(discovery, tests=tests, ranking=ranking.assign(**marks))


def _named(ranking: pd.DataFrame) -> list[str]:
    """The columns the report added to a ranking (``_feature_space.with_table``)."""
    return [c for c in ranking.columns if c not in RANKING_COLUMNS]


def with_one_test(results: MutableMapping[str, Any]) -> None:
    """Under the declared unpaired design, the randomizations over whole biological repeats,
    wells or fields left out of the contrasts (no p, and why) and the ranking made from them
    dropped (in place): the design has one test across biological repeats, Welch's, and where
    that one is refused no other replaces it. The effect sizes stay, as a description."""
    contrast, features = results.get("contrast"), results.get("enough_features")
    if not declared_unpaired(unpaired_code(getattr(contrast, "settings", None))):
        return
    results.pop("ranking", None)
    results["contrast"] = _without_p(contrast)
    if features is not None:  # question 2's contrast of each feature
        own = {feature: _without_p(c) for feature, c in features.contrasts.items()}
        results["enough_features"] = replace(features, contrasts=own)


def _without_p(contrast: Any) -> Any:
    """``contrast`` without its randomization test, its status saying why (``ONE_TEST``)."""
    table = contrast.table.copy()
    tested = ~table["status"].astype(str).str.startswith(NO_CONTROL)
    table.loc[tested, ["p_value", "p_bonferroni", "distinct_assignments", "p_floor"]] = np.nan
    table["p_exact"] = False
    table["status"] = table["status"].where(~tested, ONE_TEST)
    settings = {**contrast.settings, UNPAIRED_KEY: NEEDS_PAIRED_DESIGN}
    return replace(contrast, table=table, settings=settings)


def with_unpaired(
    document: MicroscopistReport, result: UnpairedContrast | None
) -> MicroscopistReport:
    """The document with the unpaired test first in question 9, then what it said; its answer
    at a glance and its status are the test's (unchanged without a declared unpaired design)."""
    if result is None:
        return document
    short, sections = dict(document.short), dict(document.sections)
    for detail, texts in (("short", short), ("full", sections)):
        before = texts.get("conditions", "")
        said = unpaired_parts(result, detail)
        texts["conditions"] = f"{said}\n\n{before}" if before else said
    status, text = unpaired_answer(result)
    screen = document.headlines.get("conditions", "")
    statuses, headlines = dict(document.statuses), dict(document.headlines)
    # The test's status alone: the exploratory screen's candidates are hypotheses, no answer.
    statuses["conditions"] = status
    said = bool(screen) and not screen.startswith("not assessed")
    headlines["conditions"] = f"{text}; {screen}" if said else text
    return replace(
        document,
        short=short,
        sections=sections,
        statuses=statuses,
        headlines=headlines,
        inputs={**document.inputs, "conditions": "given"},
    )


def with_split_folders_recorded(results: MutableMapping[str, Any], paired: Any) -> None:
    """The contrast's settings saying that one biological repeat is in several of the folders
    it reads (``SPLIT_FOLDERS_KEY``, in place; #737); unchanged otherwise."""
    contrast = results.get("contrast")
    if contrast is not None and folders_split(paired.refused):
        settings = {**contrast.settings, SPLIT_FOLDERS_KEY: True}
        results["contrast"] = replace(contrast, settings=settings)


def with_split_folders(document: MicroscopistReport, contrast: Any) -> MicroscopistReport:
    """The document saying, under each answer that counts the repeat folders of ``contrast``,
    that they are not independent (``SPLIT_FOLDERS``); unchanged when they may be."""
    if not getattr(contrast, "settings", {}).get(SPLIT_FOLDERS_KEY):
        return document
    said = dedent(wrap(SPLIT_FOLDERS, 2, hang=2))  # with_text indents it
    for key in ("enough", "conditions"):
        if document.inputs.get(key, "not assessed") != "not assessed":
            document = with_text(document, key, said, status=document.statuses[key])
    return document


def split_folders_html(contrast: Any) -> str:
    """The same sentence on the page's card, or nothing."""
    split = getattr(contrast, "settings", {}).get(SPLIT_FOLDERS_KEY)
    return f"<p>{html.escape(SPLIT_FOLDERS)}</p>" if split else ""


def unpaired_html(result: UnpairedContrast | None, folder: Path) -> str:
    """The page's block on the unpaired test: what was compared, the table, what is not
    assessed, and the two CSV files (``""`` without a declared unpaired design)."""
    if result is None:
        return ""
    rows = table_rows(tested_rows(result))
    cells = [f"<tr>{''.join(f'<td>{html.escape(c)}</td>' for c in row)}</tr>" for row in rows]
    heads = "".join(f"<th>{html.escape(c)}</th>" for c in table_columns(_PAGE_Q))
    grid = (
        f'<table class="rows"><thead><tr>{heads}</tr></thead>'
        f"<tbody>{''.join(cells)}</tbody></table>"
        if rows
        else ""
    )
    files = [
        (write_csv(result.tests, folder, TESTS_CSV), "Data (CSV)"),
        (write_csv(result.means, folder, MEANS_CSV), "Biological repeat means (CSV)"),
    ]
    return (
        f"<h3>Unpaired design, declared</h3><p>{html.escape(head(result))}</p>{grid}"
        + "".join(f"<p>{html.escape(line)}</p>" for line in said_lines(result, _PAGE_Q))
        + (f'<p class="tools">{data_buttons(files)}</p>' if len(result.tests) else "")
    )


__all__ = [
    "MEANS_CSV",
    "TESTS_CSV",
    "split_folders_html",
    "unpaired_html",
    "unpaired_in_report",
    "with_one_test",
    "with_split_folders",
    "with_split_folders_recorded",
    "with_unpaired",
    "with_unpaired_evidence",
]
