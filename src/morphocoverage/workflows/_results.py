"""The results of ``report`` and ``optimise`` (private; re-exported by ``retrospective``):
``Report`` and ``Plan``, each with its ``summary``, and the questions each answers.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any

from .._caveats import caveat_lines
from .._fitted import fitted
from .._frozen import owned
from .._style import check_detail, headline, wrap
from .._version import made_with, version_text
from ..retrospective.calibration import calibration_short_parts
from ..retrospective.report import LIMITS_TITLE
from ..retrospective.report_status import calibration_status
from ..sampling_unit import FeatureDiscovery, FeatureRanking
from ..strategies.base import SamplingStrategy
from ._document import plan_settings, report_settings
from ._said import Answered, said
from ._unit_names import in_unit_names, names_of
from .sampling_plan import SamplingPlan, replayed_plan
from .setup import Setup

# The plan's title, in the text and on the page (owner, 2026-10-12).
PLAN_TITLE = "How should I plan the next experiment?"
CALIBRATION_TITLE = (
    "Would a simple rule have been sufficient, and how reliable is each stopping rule?"
)
# The rule check as the "In short" block names it.
CALIBRATION_SHORT = "How reliable was each stopping rule?"
REPORT_QUESTIONS = (
    "unit",
    "controls",
    "enough",
    "profile",
    "inspect",
    "conditions",
    "populations",
)
PLAN_QUESTIONS = ("next_time", "bought", "effort", "order")
# The random orders in which the report replays each rule for "Did I image enough?".
REPORT_ORDERS = 5


@owned("results", "not_assessed", "settings")
@dataclass(frozen=True)
class Report:
    """The REPORT answers: ``results`` by analysis, ``document`` the assembled report.

    ``not_assessed`` holds, by question, why an analysis was not run;
    ``settings`` the replay settings of the run, ``source`` the identity of the tables it was
    computed on (``_source.source_identity``), checked by ``html_report`` and ``document``, and
    ``rows`` which label names which of their rows (``_source.rows_identity``), checked by
    ``html_report``; ``version`` the MorphoCoverage that computed it.
    """

    results: dict[str, Any]
    document: Any
    setup: Setup
    not_assessed: dict[str, str] = field(default_factory=dict)
    settings: dict[str, Any] = field(default_factory=dict)
    source: str | None = None
    rows: str | None = None
    version: str = field(default_factory=version_text)

    @cached_property
    def said(self) -> Answered:
        """What the report answers, section by section, made once for the page and the text."""
        return said(self)

    def summary(self, detail: str = "short") -> str:
        """The report questions (``detail``: ``"short"`` or ``"full"``, as
        ``MicroscopistReport.summary``), then the settings of the run
        and the version."""
        parts = [self.document.summary(REPORT_QUESTIONS, detail=detail)]
        # An embedding-only report replays nothing, but still says the levels it read as one and
        # how it paired the folders (#724); without anything to say there is no closing line.
        if said := report_settings(self.settings):
            parts.append(said)
        parts.append(made_with(self.version))
        return fitted(in_unit_names("\n\n".join(parts), names_of(self.settings)))

    @property
    def ranking(self) -> FeatureRanking | None:
        """The ranking over whole technical repeats (“Do the features differ between conditions?”),
        when several features were
        declared."""
        return self.results.get("ranking")

    @property
    def discovery(self) -> FeatureDiscovery | None:
        """The features the cell-level gate ranks, the paired test beside it (“Do the conditions
        differ?”),
        when several features were declared; ``plots`` draws its best-ranked by default."""
        return self.results.get("discovery")


@owned("results", "not_assessed", "settings")
@dataclass(frozen=True)
class Plan:
    """The OPTIMISE answers: ``results`` by analysis, ``document`` the assembled report.

    ``not_assessed`` holds, by question, why an analysis was not run;
    ``settings`` the computational settings and presets of the run, ``source`` the identity of
    the tables it was computed on, checked by ``document``, and ``version`` the MorphoCoverage
    that computed it.
    """

    results: dict[str, Any]
    document: Any
    setup: Setup
    not_assessed: dict[str, str] = field(default_factory=dict)
    settings: dict[str, Any] = field(default_factory=dict)
    source: str | None = None
    version: str = field(default_factory=version_text)

    def sampling_plan(
        self, rules: Sequence[SamplingStrategy] | None = None, *, chosen: str = ""
    ) -> SamplingPlan:
        """The frozen plan for a live session: ``rules`` among those replayed here (default: all
        of them), status ``replayed``, with how often each stopped too early as evidence."""
        calibration = self.results.get("calibration")
        columns = self.settings.get("columns", {})
        return replayed_plan(self.setup, calibration, rules, chosen, self.source, columns)

    def summary(self, detail: str = "short") -> str:
        """The planning questions, with the calibration of each stopping rule (``detail``:
        ``"short"`` or ``"full"``, as ``MicroscopistReport.summary``), then the settings.

        The rule check ("Would a simple rule have been sufficient, and how reliable
        is each stopping rule?", P5 and P6) is a section of its own, before "What
        this dataset cannot tell me", with its status (``calibration_status``) in
        the "In short" block of the short form.
        """
        short = check_detail(detail) == "short"
        text = self.document.summary(PLAN_QUESTIONS, detail=detail)
        calibration = self.results.get("calibration")
        if calibration is not None:
            status, answer = calibration_status(calibration)
            if short:
                lines, cautions = calibration_short_parts(calibration, indent=2)
                body = "\n".join([*lines, *caveat_lines(cautions, indent=2)])
                glance = self.document.at_a_glance(PLAN_QUESTIONS)
                line = wrap(headline(status, CALIBRATION_SHORT, answer), "  ", hang=5)
                text = text.replace(glance, f"{glance}\n{line}", 1)
            else:
                full = calibration.summary(detail="full")
                body = "\n".join(f"  {row}" if row else row for row in full.splitlines())
            section = f"{headline(status, CALIBRATION_TITLE)}\n{body}"
            head, limits, tail = text.rpartition(f"\n\n{LIMITS_TITLE}\n")
            text = f"{head}\n\n{section}{limits}{tail}" if limits else f"{text}\n\n{section}"
        if "protocol_threshold" in self.settings:  # a plan with a replay
            text = f"{text}\n\n{wrap(plan_settings(self.settings))}"
        return f"{text}\n\n{made_with(self.version)}"
