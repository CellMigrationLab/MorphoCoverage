"""The entry's writer of one report's files (owner decision 101): ``run_folder`` and the guided
session (``guide``) both write through ``write_report``, one orchestration (ADR 0014 S3; audit of
8 December 2026, B4).

Each caller saves the answers (``ANSWERS_FILE``) first: the entry into its fresh staging folder,
the guided session before it asks whether to run. ``write_report`` then writes the scan, the
report's short and full text, its page with the scan and the answers attached, and, with
``archive`` (the guided session's option), the whole folder as ``<folder>.zip``.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from pathlib import Path

from .._observation_units import rows_are_fields
from .._progress import stage
from .._wording import count
from ._before_compare import NOT_PASSED_ON, Findings, findings_text, with_findings
from ._cell_images import CellImages, with_images
from ._report_zip import zip_results
from ._results import Report
from ._setup_parts import many_features_said
from .html_report import html_report
from .retrospective import report
from .scan import DesignScan
from .setup import Setup

ANSWERS_FILE = "morphocoverage_answers.json"
SCAN_FILE = "scan.txt"


def write_report(
    folder: Path,
    scan: DesignScan,
    setup: Setup,
    *,
    notes: Sequence[str] = (),
    findings: Findings = NOT_PASSED_ON,
    fovs_from_observations: bool = False,
    archive: bool = False,
    images: CellImages | None = None,
) -> Report:
    """Write one report's files in ``folder``, beside the answers already saved there: the
    scan, the report's short and full text (``findings``, what preprocessing asks to solve
    before comparing, then ``notes``, first), its page with its figures and,
    with ``archive``, the folder zipped (``zip_results``). ``fovs_from_observations``: a FOV
    table rebuilt from the observations, never passed on as the acquisition's (T5).
    ``images``: where the images and outlines are, for the pictures of the page. Returns the
    report."""
    notes = list(notes)
    (folder / SCAN_FILE).write_text(scan.summary() + "\n", encoding="utf-8")
    rebuilt = fovs_from_observations
    held = [count(len(setup.columns), "measurement")] if setup.columns else []
    held.append(count(len(scan.objects), setup.unit_word, setup.unit_words))
    held += (
        []
        if scan.fovs is None or rows_are_fields(setup.unit_word, len(scan.objects), len(scan.fovs))
        else [count(len(scan.fovs), "field")]
    )
    stage(f"checking the data ({', '.join(held)})")
    with many_features_said():
        result = report(
            scan.objects, scan.fovs, setup, integrity=True, fovs_from_observations=rebuilt
        )
    result = with_images(with_findings(result, findings), images)
    said = [*findings_text(result.results.get("findings"), result.said.words), *notes]
    for name, detail in (("report_short.txt", "short"), ("report_full.txt", "full")):
        text = "\n\n".join([*said, result.summary(detail=detail)])
        (folder / name).write_text(text + "\n", encoding="utf-8")
    # The figures an earlier session left in figures/ are not this report's.
    started = time.time() - 1
    stage("drawing the figures and maps, writing the page")
    attach = [folder / SCAN_FILE, folder / ANSWERS_FILE]
    with many_features_said():
        html_report(result, scan.objects, scan.fovs, folder, attach=attach, notes=notes)
    if archive:
        zip_results(folder, since=started)
    return result
