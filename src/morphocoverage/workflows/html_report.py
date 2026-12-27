"""The report as one HTML page, with its figures as PNG and PDF beside it.

``html_report(result, objects, fovs, folder)`` writes ``folder/report.html``: a single file
that opens in any browser, offline, and can be emailed or archived as it is. It holds:

- a sidebar with every section's status, and **At a glance** (each answer's marker, as a
  chip with its word, and its one-line answer, linking to the section), after **About the
  input** when the caller gives ``notes``: what the input could not give, the very lines the
  text reports start with (the entry's on a feature table: a rebuilt FOV table, the feature
  columns dropped as empty; Spec ADR 0007 T5, T7), never derived here;
- the sections in the order a user acts on them, titled in words (``_html_sections``): the
  data (one row per check, ``_html_cards``), the fields to check and why, with
  ``embedding.MIN_FEATURES`` or more features that vary the whole dataset at once (an **interactive
  PCA and UMAP**, ``_html_figures``), the populations, whether the conditions differ,
  whether enough was imaged (one sentence and a table across the features, then a tab per
  feature and declared target, ``_html_enough``), and the rest; a section this design
  cannot answer is left out (its reason stays in "What this dataset cannot tell me"). Each
  gives what it is for under a "?", its answer first and the rest under "Show more" (the
  words of ``Report.summary``, its aligned tables as sortable tables), and, where an
  analysis follows, **what to do next** with its code (``_html_next``);
- under "Do the conditions differ?", the features reproducible across repeats per
  condition, a **heatmap** of Cohen's d (the features no condition makes a candidate named
  under it), the **figures** of the best-ranked features, each with its text for a figure
  legend folded, then the tests behind the reading, one kind a tab, and under "Show more"
  the section's assumptions only (the readings, the ranking, the plan and the tables within
  single repeats stay in the text report);
- the **glossary** as a drawer on the side, with a search, and the **Files**.

Every figure is also saved in ``folder/figures`` as PNG and PDF (vector, for papers), with
the data it draws as CSV (``_html_data``); a click enlarges it. The page follows the
viewer's light or dark setting, with a switch; it prints with every section open. Nothing on
it is computed anew except the figures: the text is the report's.
"""

from __future__ import annotations

import html
import os
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from .._brick_settings import write_atomic, write_via_temp
from .._rule_tallies import undefined_rules
from .._single_levels import with_single_levels
from .._style import Status
from .._unpaired_declared import declared_unpaired
from .._wording import unpaired_code
from ..sampling_unit.across_text import across_parts
from ..sampling_unit.reading_text import readings_parts
from ..sampling_unit.unpaired_text import unpaired_parts
from ._before_compare import first_card
from ._exploratory import exploratory_html
from ._feature_space import attached
from ._html_cards import (
    chip_words,
    help_icon,
    overview_line,
    readout_summary,
    significant_summary,
    table_checks,
    without_markers,
)
from ._html_data import (
    across_data,
    data_buttons,
    files_body,
    heatmap_data,
    inline_images,
    page_files,
)
from ._html_drawings import drawings
from ._html_enough import enough_body, repeats_seen
from ._html_fields import (
    NEW_STATES,
    NEW_STATES_HELP,
    NEW_STATES_TITLE,
    fields_cards,
    has_new_states,
)
from ._html_heatmap import heatmap
from ._html_map_text import no_map_line
from ._html_maps import maps_body
from ._html_next import CONTROL_CODE, NO_CONTROL, list_fields, populations_next
from ._html_page import (
    glossary_drawer,
    how_to_read,
    navigation,
    page_markup,
    page_texts,
    plotly_scripts,
    settings_line,
    shown_sections,
)
from ._html_plan import plan_card
from ._html_render import Terms, adjusted_p, chip, frame, in_units, text_html
from ._html_sections import (
    assumes_for,
    enough_reading,
    intros_for,
    titles_for,
    unnumbered,
    what_checked,
)
from ._html_tests import page_assumptions, ranking_note, tests_section
from ._sampling_unit import UNIT_KEY, no_field, with_sampling_unit
from ._source import verify_rows, verify_source, verify_tables
from ._unit_names import markup_in_unit_names, names_of
from ._unpaired_answer import split_folders_html, unpaired_html
from ._unshared_repeats import unshared_html
from ._whole_table import whole_summary_html, whole_table_html, whole_table_lines
from .retrospective import REPORT_QUESTIONS, Report

REPORT_FILE = "report.html"


_TERMS = Terms()
# The titles, "?" help and "This assumes" of this page, the chip words the results decide
# (``chip_words``) and the words for its observations, set per page (``_use_words``).
_TITLES: dict[str, str] = {}
_INTROS: dict[str, str] = {}
_ASSUMES: dict[str, str] = {}
_WORDS: dict[str, str] = {}
_UNITS: dict[str, Any] = {"words": "cells", "one": "cell", "in_fields": True}


def _unnumbered(markup: str) -> str:
    """``unnumbered`` in this page's words for its observations."""
    return unnumbered(markup, _UNITS["words"], _UNITS["one"], _UNITS["in_fields"])


def _html(text: str) -> str:
    """The report's text as HTML, under this page's titles, its terms linked."""
    return _TERMS.annotate(_unnumbered(text_html(text)))


def _card(key: str, body: str, chip_html: str = "") -> str:
    """A section: its chip, its title with its "?" help, and its body."""
    return (
        f'<section class="card" id="{key}"><h2>{chip_html} {html.escape(_TITLES[key])}'
        f"{help_icon(_INTROS.get(key))}</h2>{body}</section>"
    )


def _said(answer: str | None) -> str:
    """A headline of the text report as a card's answer: a sentence, its terms linked."""
    if not answer:
        return ""
    return _TERMS.annotate(_unnumbered(html.escape(answer[:1].upper() + answer[1:]))) + "."


def _chip(result: Report, key: str) -> str:
    """The chip of the section ``key``: what its answer found."""
    doc = result.document
    return chip(doc.statuses.get(key), key, doc.headlines.get(key) or "", _WORDS.get(key))


def _warnings(markup: str) -> int:
    """How many warnings stand in ``markup``."""
    return markup.count('class="mark caution"') + markup.count('class="mark problem"')


def _answer(answer: str, view: str, key: str, details: str) -> str:
    """``frame`` with the section's assumption and the warnings counted."""
    return frame(answer, view, _ASSUMES.get(key, ""), details, _warnings(details))


def _data_card(result: Report) -> str:
    """The data: one line of counts, what was read in place of something missing, and the
    design in Details. The checks of the tables are in "Check first", the settings in the card
    of the files (each said once)."""
    doc = result.document
    short = doc.short.get("overview") or doc.overview or ""
    # The folders paired, and the conditions named, under their IDs, each folder beside its ID.
    # A missing condition or repeat column read as one level, single (decision 82).
    # Unpaired: the folder names read as the repeat identity, said (owner decision 77.1).
    notes = ""
    for key in (UNIT_KEY, "single_levels", "repeat_pairing", "folder_repeats"):
        said = (result.settings or {}).get(key)
        notes += f'<p class="note">{html.escape(said)}</p>' if said else ""
    line = overview_line(result)
    design = without_markers(short, line)
    return _card(
        "overview", _answer(_TERMS.annotate(html.escape(line)), notes, "overview", _html(design))
    )


def _checked(result: Report) -> str:
    """What was checked and the settings, for the card of the files."""
    settings = result.settings or {}
    design = unpaired_code(settings), not no_field(settings.get(UNIT_KEY))
    undefined = undefined_rules(result.results.get("sufficiency"))
    lines = "".join(
        f"<li>{_TERMS.annotate(html.escape(line))}</li>"
        for line in what_checked(result.setup, undefined, *design)
    )
    doc = result.document
    declaration = doc.short.get("declaration") or "\n".join(f"- {d}" for d in doc.declaration)
    full = text_html("\n".join(filter(None, [declaration, settings_line(result)])))
    return (
        f'<h3>What was checked, and the settings</h3><ul class="checked">{lines}</ul>'
        f"<details><summary>Other settings</summary>{full}</details>"
    )


def _condition_extras(result: Report, feature_blocks: list[str], folder: Path) -> str:
    """Question 9's figures: the heatmap (its numbers as CSV), the best-ranked features."""
    conditions = []
    contrast = result.results.get("contrast")
    if contrast is not None and len(contrast.table):
        conditions = list(dict.fromkeys(contrast.table["condition"]))
    order, extra = ranking_note(result.discovery), ""
    grid = heatmap(result.discovery, conditions, result.setup.unit_word, order)
    if grid:
        files = heatmap_data(result.discovery, folder, result.results.get("unpaired"))
        # The features no condition makes a candidate, under the heatmap (owner, 2026-10-02).
        unranked = "".join(
            f'<p class="note">{html.escape(line)}</p>' for line in result.discovery._unranked(8)
        )
        extra += (
            f"<h3>Every feature against the control</h3>{grid}{unranked}"
            f'<p class="tools">{data_buttons(files)}</p>'
        )
    across = across_parts(contrast, indent=0) if contrast is not None else []
    if across:  # several controls: the secondary rows, the contrast table (owner, 2026-10-05)
        buttons = data_buttons(across_data(contrast, folder, result.setup))
        extra += "<h3>Compared across experiments</h3>" + _html("\n".join(across))
        extra += f'<p class="tools">{buttons}</p>' if buttons else ""
    # Every other table tested whole (owner, 2026-10-06), its data as CSV.
    extra += whole_table_html(result.results.get("whole_table"), folder, _html, data_buttons)
    if feature_blocks:
        ranked = result.discovery is not None and len(result.discovery.top())
        extra += (
            f"<h3>{'The best-ranked features' if ranked else 'The readout'}</h3>{order}"
            f'<div class="feature-grid">{"".join(feature_blocks)}</div>'
        )
    return extra


def _conditions_card(result: Report, short: str, extras: str, folder: Path) -> str:
    """The features with a reproducible difference per condition, the figures (each with its
    legend), then the tests behind them in Details. The readings, the ranking and the plan are
    not repeated here (owner, 2026-10-02): the text report holds every one."""
    contrast = result.results.get("contrast")
    reading = "\n".join(readings_parts(contrast, indent=2)) if contrast is not None else ""
    summary, named = significant_summary(result, _TERMS.annotate)
    summary = summary or readout_summary(result, _TERMS.annotate)
    unpaired = result.results.get("unpaired")
    if unpaired is not None:  # its own block, first (Spec ADR 0017)
        short = short.removeprefix(unpaired_parts(unpaired)).lstrip("\n")
        summary = unpaired_html(unpaired, folder) + summary
    whole = result.results.get("whole_table")
    if summary and whole is not None and len(whole.tests):
        summary += whole_summary_html(whole)
    rest = short[len(reading) :].lstrip("\n") if reading and short.startswith(reading) else short
    if whole is not None and len(whole.tests):  # its own block, among the extras
        rest = rest.replace("\n".join(whole_table_lines(whole)), "")
    # Without a summary (no reading by verdict), the headline and the readings answer.
    doc = result.document
    answer = "" if summary else _said(doc.headlines.get("conditions"))
    view = (summary or _html(reading)) + split_folders_html(contrast)
    view += unshared_html(result.results.get("unshared"), folder) + extras
    details = named
    if rest.strip():
        # One kind of test at a time (_html_tabs).
        details += "<h3>The tests</h3>" + tests_section(result, rest, _html, folder)
    assumed = page_assumptions(doc.sections["conditions"], contrast)
    if assumed.strip() and assumed.strip() != short.strip():
        details += _html(assumed)
    return _card(
        "conditions", _answer(answer, view, "conditions", details), _chip(result, "conditions")
    )


@contextmanager
def _staged(folder: Path) -> Iterator[Path]:
    """A new folder inside ``folder`` whose ``figures`` this run writes: the page carries
    exactly those files, never one an earlier report left (#726). Moved into
    ``folder/figures`` when the page is made, each replacing the file of its name; any other
    file there is left as it is, and none is touched when the page fails."""
    figures = folder / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".figures-", dir=folder) as held:
        staged = Path(held)
        (staged / "figures").mkdir()
        yield staged
        for path in (staged / "figures").iterdir():
            os.replace(path, figures / path.name)


def html_report(
    result: Report,
    objects: pd.DataFrame,
    fovs: pd.DataFrame | None,
    folder: str | Path,
    *,
    title: str = "MorphoCoverage report",
    attach: Sequence[str | Path] = (),
    feature_tables: Mapping[str, pd.DataFrame | tuple[pd.DataFrame, str]] | None = None,
    notes: Sequence[str] = (),
) -> Path:
    """Write ``folder/report.html`` and its figures (see the module); returns the page's path.

    ``objects`` and ``fovs`` are the tables the ``report`` was run on; ``attach`` are more files
    the page carries for download (the design scan, the saved answers): one not found is named
    in the Files card, and two of one name are both carried (``_html_data.page_files``).
    ``feature_tables`` are the feature tables given to ``report`` (with their tags), attached
    again here. All must be the very tables the report was run on (their
    digests are recorded on the report): the page never mixes its answers with figures or
    downloads from other data. ``notes`` are what the input could not give, each said as given
    in a card after the first (none: no card).
    """
    if not isinstance(result, Report):
        raise TypeError("result must be the Report that report() returned")
    # The figures are drawn from these tables, completed as the report completed them.
    given, unnamed = objects, None if fovs is not None else False
    objects, fovs = with_sampling_unit(objects, fovs, result.setup)[:2]
    unnamed = unnamed if objects is given else True
    verify_source(result.source, objects, fovs)
    verify_rows(result.rows, objects)
    objects = attached(objects, fovs, result.setup, feature_tables)[0]
    verify_tables(result.settings, feature_tables)
    # The tables as the report read them: a missing condition or repeat is single (82).
    objects, fovs = with_single_levels(objects, fovs)
    folder = Path(folder)
    _use_words(result)
    with _staged(folder) as staged:
        figures = staged / "figures"
        doc = result.document
        drawn = drawings(result, objects, fovs, figures, _TERMS.annotate)
        feature_blocks, specs, viz, static, mappable = drawn
        shown = shown_sections(doc, bool(viz), ("next",))
        built = _Built(objects, fovs, figures, feature_blocks, viz, static, unnamed)
        first, status = _first_card(result, "inspect" in shown)
        nav = navigation(
            shown,
            _TITLES,
            {**doc.statuses, "overview": None, "before-compare": status},
            has_new_states(result) and "inspect" in shown,
        )
        sections = [_key_card(result, built, key) for key in shown]
        no_map = no_map_line() if mappable and not viz else ""
        cards = [sections[0], *_notes_card(notes), _glance_card(result, shown), first]
        cards += [*sections[1:], _limits_card(result, no_map)]
        files, images = page_files(staged, page_texts(result), [Path(p) for p in attach])
    cards.append(_card("files", files_body(files, attach, _checked(result))))
    # The page names the q-value the adjusted p (owner, 2026-10-02); then each PNG it
    # carries is given its data, once (past the budget it stays a link, _html_data).
    named = _UNITS["words"], _UNITS["one"]
    cards = [inline_images(adjusted_p(card, *named), images) for card in cards]
    how = _TERMS.annotate(how_to_read(*named, _repeats(result), _UNITS["in_fields"]))
    drawer = adjusted_p(glossary_drawer(how + "".join(cards), _TERMS, _unnumbered), *named)
    ends = (drawer, plotly_scripts(specs, bool(viz)), result.version)
    # A sampling unit that is not a field of view is named in its own words, once, at the end.
    page = markup_in_unit_names(
        page_markup(title, nav, how, cards, files, ends), names_of(result.settings)
    )
    # Last, and whole or not at all: a stopped run leaves the earlier page (#782).
    return write_atomic(folder / REPORT_FILE, page)


def _notes_card(notes: Sequence[str]) -> list[str]:
    """The "About the input" card of ``notes``, each as given, or none without them."""
    if not notes:
        return []
    said = "".join(f"<p>{html.escape(note)}</p>" for note in notes)
    return [f'<section class="card" id="input-notes"><h2>About the input</h2>{said}</section>']


def _repeats(result: Report) -> int:
    """The most biological repeats one condition shares with its control; without a comparison,
    those of the tables."""
    contrast, overview = result.results.get("contrast"), result.results.get("overview")
    if contrast is not None and len(contrast.table):
        return repeats_seen(contrast)
    return 0 if overview is None else int(overview.counts.get("repeats") or 0)


def _use_words(result: Report) -> None:
    """Set this page's titles, "?" help, assumptions, chip words and terms in the report's words
    for its observations (tracks, patches)."""
    units, one = result.setup.unit_words, result.setup.unit_word
    in_fields = not no_field((result.settings or {}).get(UNIT_KEY))
    _UNITS.update(words=units, one=one, in_fields=in_fields)
    named = {NEW_STATES: in_units(NEW_STATES_TITLE, units, one)}
    for held, new in (
        (_TITLES, titles_for(units, one, in_fields) | named),
        (_INTROS, intros_for(units, one) | {NEW_STATES: NEW_STATES_HELP}),
        (_ASSUMES, assumes_for(units, one, _repeats(result), in_fields)),
        (_WORDS, chip_words(result)),
    ):
        held.clear()
        held.update(new)
    _TERMS.use(units, one, declared_unpaired(unpaired_code(result.settings)), in_fields)


@dataclass(frozen=True)
class _Built:
    """What the cards show beside the report's text: the tables, the figures' folder, the
    feature figures' blocks and the maps (interactive markup, static figures)."""

    objects: pd.DataFrame
    fovs: pd.DataFrame
    figures: Path
    feature_blocks: list[str]
    viz: str
    static: list[str]
    unnamed: bool | None  # _html_next.fields_next


def _first_card(result: Report, fields_named: bool) -> tuple[str, Status]:
    """The card "Check first" and its status (``_before_compare``)."""
    doc = result.document
    checks = table_checks(doc.short.get("overview") or doc.overview or "", fields_named)
    status, body = first_card(
        result.results.get("findings"),
        checks,
        _UNITS["words"],
        _UNITS["one"],
        _ASSUMES["before-compare"],
    )
    return _card("before-compare", _TERMS.annotate(body), chip(status, "before-compare")), status


def _glance_card(result: Report, shown: Sequence[str]) -> str:
    """The answers in a line each, with their chips."""
    doc = result.document
    rows = "".join(
        f'<tr><td><a href="#{key}">{html.escape(_TITLES[key])}</a></td><td>{_chip(result, key)}'
        f"</td><td>{_said(doc.headlines.get(key))}</td></tr>"
        for key in shown
        if key != "overview" and doc.statuses.get(key) is not None
    )
    return _card("glance", f'<div class="table-wrap"><table><tbody>{rows}</tbody></table></div>')


def _key_card(result: Report, built: _Built, key: str) -> str:
    """The card of the section ``key``: the data, the maps, the fields, the conditions, the
    plan, or an answer (``_answer_card``)."""
    doc = result.document
    if key == "overview":
        return _data_card(result)
    if key == "dataset":
        return _card(key, maps_body(result.setup, built.viz, built.static, _ASSUMES[key]))
    if key == "next":
        return _next_card(result, built)
    short = doc.short.get(key, doc.sections[key])
    if key == "inspect":

        def card(name: str, body: str) -> str:
            return _card(name, body, _chip(result, key) if name == key else "")

        status = doc.statuses.get(key)
        return fields_cards(
            result, status, _html(short), card, _TERMS.annotate, _ASSUMES[key], built.unnamed
        )
    if key == "conditions":
        extras = _condition_extras(result, built.feature_blocks, built.figures)
        return _conditions_card(result, short, extras, built.figures)
    return _answer_card(result, built, key, short)


def _inside(result: Report, *keys: str) -> str:
    """The short text of the text report's sections ``keys``, for the Details of the section
    that answers them on the page."""
    doc = result.document
    held = [k for k in keys if doc.statuses.get(k) not in (None, Status.NOT_ASSESSED)]
    return "".join(_html(doc.short.get(key, doc.sections[key])) for key in held)


def _answer_card(result: Report, built: _Built, key: str, short: str) -> str:
    """An answer's card: "Did I image enough?" in sentences and tables, the populations with
    what to do next, any other its text."""
    doc = result.document
    full = doc.sections[key]
    answer, view = _said(doc.headlines.get(key)), _html(short)
    details = _html(full) if full.strip() != short.strip() else ""
    if key == "enough":
        assessed = doc.inputs.get(key) != "not assessed"
        # One sentence and a table, then one feature at a time (_html_enough).
        body = enough_body(result, _TERMS.annotate) if assessed else None
        reading = enough_reading(result) if assessed and body is None else []
        if body is not None:  # the section's text is not printed: its exploratory line is
            body += split_folders_html(result.results.get("contrast"))
            answer, view, details = "", body + exploratory_html(result, key), ""
        elif reading:
            # The reading answers in sentences, so the headline is not repeated above it.
            lines = "".join(f"<p>{html.escape(line)}</p>" for line in reading)
            answer, view = "", _TERMS.annotate(f'<div class="reading">{lines}</div>')
            details = f"<h3>The numbers</h3>{_html(short)}{details}"
        details += _inside(result, "unit", "profile")
    elif key == "populations":
        after = populations_next(result, built.fovs, built.objects)
        if not after:  # no group: how they were searched is in Details
            view, details = "", view if doc.statuses.get(key) is Status.NOT_ASSESSED else details
        view += after
    elif key == "controls":
        untested = doc.statuses.get(key) is Status.NOT_ASSESSED
        answer = NO_CONTROL if untested else answer
        view, details = "", CONTROL_CODE if untested else f"{view}{details}"
    return _card(key, _answer(answer, view, key, details), _chip(result, key))


def _next_card(result: Report, built: _Built) -> str:
    """The next experiment, planned with optimise and live (``_html_plan``)."""
    plan = plan_card(result, built.objects, built.fovs, _TERMS.annotate)
    if built.unnamed is not None and result.settings.get("fovs_from_observations"):
        plan = list_fields([c for c in built.fovs.columns if c in built.objects.columns]) + plan
    return _card("next", _answer("", plan, "next", ""))


def _limits_card(result: Report, no_map: str) -> str:
    """What this dataset cannot tell, first ``no_map``, why there is no map, when given."""
    # The page leaves out the sections it cannot answer: their reasons stay here.
    limits, full = (
        "\n".join(
            filter(
                None, [no_map, result.document.limits(list(REPORT_QUESTIONS), d, pointers=False)]
            )
        )
        for d in ("short", "full")
    )
    details = _html(full) if full.strip() != limits.strip() else ""
    return _card("limits", _answer("", _html(limits), "limits", details))


def zip_results(folder: str | Path, *, since: float | None = None) -> Path:
    """Every file of ``folder`` (its subfolders included) in ``folder/<name>.zip``, for
    archiving or sending as one file; that zip, when already there, is replaced, never
    included, and any other zip (an attachment) is included. With
    ``since`` (a ``time.time()``), the figures modified before it are an earlier run's,
    left out as the page leaves them out. Hidden files and folders, those a run is writing
    among them, are left out; the zip is written whole or not at all."""
    folder = Path(folder)
    target = folder / f"{folder.name}.zip"
    return write_via_temp(target, lambda temporary: _zip(folder, target, temporary, since))


def _zip(folder: Path, target: Path, temporary: Path, since: float | None) -> None:
    import zipfile

    with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(folder.rglob("*")):
            inside = path.relative_to(folder)
            hidden = any(part.startswith(".") for part in inside.parts)
            if hidden or not path.is_file() or path == target:
                continue
            earlier = since is not None and path.parent == folder / "figures"
            if not (earlier and path.stat().st_mtime < since):
                archive.write(path, Path(folder.name) / inside)


__all__ = ["REPORT_FILE", "html_report", "zip_results"]
