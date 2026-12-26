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
import re
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from .._brick_settings import write_atomic, write_via_temp
from .._rule_tallies import rule_tallies
from .._single_levels import with_single_levels
from .._style import Status
from .._unpaired_declared import declared_unpaired
from .._wording import listing, unpaired_code
from ..glossary import PHRASES, slug
from ..retrospective.report import LIMITS_TITLE
from ..sampling_unit.across_text import across_parts
from ..sampling_unit.reading_text import readings_parts
from ..sampling_unit.unpaired_text import unpaired_parts
from ._before_compare import findings_card, not_known_note
from ._exploratory import exploratory_html
from ._feature_space import attached
from ._html_cards import check_rows, chip_words, help_icon, readout_summary, significant_summary
from ._html_data import (
    across_data,
    data_buttons,
    files_card,
    heatmap_data,
    inline_images,
    page_files,
)
from ._html_drawings import drawings
from ._html_enough import enough_body, enough_help
from ._html_fields import NEW_STATES, NEW_STATES_HELP, fields_cards
from ._html_map_text import no_map_line
from ._html_maps import maps_body
from ._html_next import list_fields, populations_next
from ._html_page import (
    navigation,
    page_markup,
    page_texts,
    plotly_scripts,
    settings_line,
    shown_sections,
)
from ._html_plan import plan_card
from ._html_render import Terms, adjusted_p, chip, first_sentence, in_units, text_html
from ._html_sections import (
    INTROS,
    TITLES,
    enough_reading,
    heatmap,
    intros_for,
    not_declared,
    titles_for,
    unnumbered,
    what_checked,
)
from ._html_tests import page_assumptions, ranking_note, tests_section
from ._results import PLAN_TITLE
from ._sampling_unit import UNIT_KEY, no_field, with_sampling_unit
from ._source import verify_rows, verify_source, verify_tables
from ._unit_names import markup_in_unit_names, names_of
from ._unpaired_answer import split_folders_html, unpaired_html
from ._unshared_repeats import unshared_html
from ._whole_table import whole_summary_html, whole_table_html, whole_table_lines
from .retrospective import REPORT_QUESTIONS, Report

REPORT_FILE = "report.html"


def _on_page(term: Any, text: str) -> bool:
    """Whether the page's ``text`` (lower case, without tags) uses ``term``: its name or one
    of its phrases, whole."""
    names = (re.sub(r"\s*\(.*\)$", "", term.name), *PHRASES.get(term.name, ()))
    words = {word.lower() for n in names for word in (n, _words(n))}
    # "in" first: it rules most phrases out far sooner than the pattern.
    return any(w in text and re.search(rf"(?<![\w-]){re.escape(w)}(?![\w-])", text) for w in words)


def _glossary_drawer(page: str) -> str:
    """The glossary as a drawer on the side (opened by its tab, the sidebar and every
    underlined term), with a search; printed at the end of the page. Only the terms the
    page uses (``page``, its markup) are in it."""
    # Not read: the tooltips (the glossary's own words) and a map's data (31 MB of numbers).
    page = re.sub(r'(?s)<span class="tip"[^>]*>.*?</span>|<script.*?</script>', " ", page)
    text = html.unescape(re.sub(r"<[^>]+>", " ", page)).lower()
    parts = [
        (
            '<button type="button" class="glossary-tab" aria-controls="glossary">Glossary'
            '</button><aside class="drawer" id="glossary" aria-label="Glossary" '
            'aria-hidden="true"><header><button type="button" class="close" '
            'aria-label="Close the glossary">×</button><h2>Glossary</h2><input type="search" '
            'placeholder="Search the terms" aria-label="Search the glossary"></header>'
            '<div class="drawer-body">'
        )
    ]
    section = None
    for term in (t for t in _TERMS.glossary if _on_page(t, text)):
        if term.section != section:
            if section is not None:
                parts.append("</dl>")
            section = term.section
            parts.append(f'<h3>{html.escape(section)}</h3><dl class="glossary">')
        refs = "; ".join(
            f'<a href="{html.escape(r.url)}" target="_blank" rel="noopener">'
            f"{html.escape(r.text)}</a>"
            if r.url
            else html.escape(r.text)
            for r in term.references
        )
        name, meaning, where = (_words(t) for t in (term.name, term.meaning, term.where))
        parts.append(
            f'<dt id="{slug(term)}">{html.escape(name)}</dt><dd>{html.escape(meaning)}'
            f'<span class="where">Where: {_unnumbered(html.escape(where))}.</span>'
            + (f'<span class="refs">See: {refs}</span>' if refs else "")
            + "</dd>"
        )
    parts.append("</dl></div></aside>")
    return "".join(parts)


_TERMS = Terms()
_INTROS: dict[str, str] = dict(INTROS)
# The chip words the results decide (``chip_words``) and the report's observations, set
# per page like the intros.
_WORDS: dict[str, str] = {}
_UNITS = {"words": "cells", "one": "cell"}


def _words(text: str) -> str:
    """``text``, written of cells, in this page's words for its observations."""
    return in_units(text, _UNITS["words"], _UNITS["one"])


def _unnumbered(markup: str) -> str:
    """``unnumbered`` in this page's words for its observations."""
    return unnumbered(markup, _UNITS["words"], _UNITS["one"])


def _html(text: str) -> str:
    """The report's text as HTML, under this page's titles, its terms linked."""
    return _TERMS.annotate(_unnumbered(text_html(text)))


def _section(
    key: str,
    status: Status | None,
    short: str,
    full: str | None,
    answer: str | None,
    *,
    title: str | None = None,
    body_extra: str = "",
    found: str | None = None,
    next_steps: str = "",
) -> str:
    """A card: its title and status (what it is for under its "?"), its answer in a line,
    its short text, its full text folded, and what to do next."""
    head = ""
    if answer:
        head += (
            '<p class="answer"><strong>In short:</strong> '
            f"{_TERMS.annotate(html.escape(answer[:1].upper() + answer[1:]))}.</p>"
        )
    body = body_extra or _html(short)
    if full and full.strip() != short.strip():
        detail = _html(full)
        body += f"<details><summary>Show more</summary>{detail}</details>"
    return _card(
        key,
        title or TITLES.get(key, key),
        chip(status, key, found or answer or "", _WORDS.get(key)),
        head + body + next_steps,
    )


def _card(key: str, title: str, chip_html: str, body: str) -> str:
    """A section: its chip, its title with its "?" help, and its body."""
    return (
        f'<section class="card" id="{key}"><h2>{chip_html} {html.escape(title)}'
        f"{help_icon(_INTROS.get(key))}</h2>{body}</section>"
    )


def _undefined_rules(result: Report) -> list[str]:
    """The stopping rules that did not apply to any group (one per object, on tracks)."""
    sufficiency = (getattr(result, "results", {}) or {}).get("sufficiency")
    tallies = rule_tallies(sufficiency) if sufficiency is not None else []
    return [t["label"] for t in tallies if t["groups"] and t["undefined"] == t["groups"]]


def _data_card(result: Report, doc: Any, status: Status | None, fields_named: bool) -> str:
    """The data: one row per check with its chip, what was not declared in a line; the
    tables, what was checked and the declaration under "Show more"."""
    short = doc.short.get("overview") or doc.overview or ""
    missing = not_declared(result.setup)
    note = (
        f'<p class="note">Not declared, so not checked: {html.escape(listing(missing, 6))}.</p>'
        if missing
        else ""
    )
    settings = result.settings or {}
    design = unpaired_code(settings), not no_field(settings.get(UNIT_KEY))
    lines = "".join(
        f"<li>{_TERMS.annotate(html.escape(line))}</li>"
        for line in what_checked(result.setup, _undefined_rules(result), *design)
    )
    declaration = doc.short.get("declaration") or "\n".join(f"- {d}" for d in doc.declaration)
    more = (
        f"<details><summary>Show more</summary>{_html(short)}<h3>What was checked</h3>"
        f'<ul class="checked">{lines}</ul>'
        + (
            f"<details><summary>The declaration in full</summary>{text_html(declaration)}</details>"
            if declaration
            else ""
        )
        + "</details>"
    )
    rows = check_rows(short, _TERMS.annotate, fields_named)
    # The folders paired, and the conditions named, under their IDs, each folder beside its ID.
    # A missing condition or repeat column read as one level, single (decision 82).
    # Unpaired: the folder names read as the repeat identity, said (owner decision 77.1).
    for key in (UNIT_KEY, "single_levels", "repeat_pairing", "folder_repeats"):
        said = (result.settings or {}).get(key)
        note += f'<p class="note">{html.escape(said)}</p>' if said else ""
    note += not_known_note(result.results.get("findings"))
    return _card(
        "overview",
        TITLES["overview"],
        chip(status, "overview", "", _WORDS.get("overview")),
        rows + note + more,
    )


def _fields_card(
    result: Report, status: Status | None, short: str, full: str, unnamed: bool | None
) -> str:
    """The fields to check, and why, and the new states apart (``_html_fields``)."""
    chip_html, title = chip(status, "inspect", short), TITLES["inspect"]
    texts = (chip_html, _html(short), _html(full))
    return fields_cards(result, *texts, _card, _TERMS.annotate, title, unnamed)


def _dataset_card(result: Report, viz: str, static: list[str]) -> str:
    """Every feature at once: the interactive PCA and UMAP, the static figures folded."""
    return _card("dataset", _words(TITLES["dataset"]), "", maps_body(result.setup, viz, static))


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


def _conditions_card(
    result: Report,
    status: Status | None,
    short: str,
    full: str,
    answer: str | None,
    extras: str,
    folder: Path,
) -> str:
    """Question 9: the significant features per condition, the figures (each with its
    legend), then the tests behind them, the assumptions under "Show more"; planning the
    next experiment is the page's last section (_html_plan). The readings, the ranking and
    the plan are not repeated here (owner, 2026-10-02): the tabs and the figures hold their
    numbers, and the text report every one."""
    contrast = result.results.get("contrast")
    reading = "\n".join(readings_parts(contrast, indent=2)) if contrast is not None else ""
    summary = significant_summary(result, _TERMS.annotate) or readout_summary(
        result, _TERMS.annotate
    )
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
    # Without a summary (no reading by verdict), the readings answer.
    body = (summary or _html(reading)) + split_folders_html(contrast)
    body += unshared_html(result.results.get("unshared"), folder) + extras
    if rest.strip():
        # One kind of test at a time (_html_tabs).
        body += "<h3>The tests behind the reading</h3>" + tests_section(result, rest, _html, folder)
    # The summary answers, so the headline is not repeated above it (it stays the chip's).
    shown = None if summary else answer
    return _section(
        "conditions",
        status,
        "",
        page_assumptions(full, contrast),
        shown,
        body_extra=body,
        found=answer,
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
    in a card before "At a glance" (none: no card); what preprocessing asks to
    solve before comparing (``_before_compare``), when ``result`` holds it, comes first.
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
    units, one = _use_words(result)
    with _staged(folder) as staged:
        figures = staged / "figures"
        doc = result.document
        drawn = drawings(result, objects, fovs, figures, _TERMS.annotate)
        feature_blocks, specs, viz, static, mappable = drawn
        # The titles name the report's own observations (tracks, patches).
        titles = titles_for(units, one)
        shown = shown_sections(doc, bool(viz))
        nav, glance = navigation(result, shown, titles, _WORDS, _TERMS.annotate)
        subtitle = first_sentence(doc.short.get("overview") or doc.overview or "")
        built = _Built(objects, fovs, figures, feature_blocks, viz, static, titles, unnamed)
        cards = [*findings_card(result.results.get("findings")), *_notes_card(notes), glance]
        cards += [_key_card(result, built, key, shown) for key in shown]
        no_map = no_map_line() if mappable and not viz else ""
        cards += _closing_cards(result, objects, fovs, no_map, unnamed is not None)
        files, images = page_files(staged, page_texts(result), [Path(p) for p in attach])
    cards.append(files_card(files, attach))
    # The page names the q-value the adjusted p (owner, 2026-10-02); then each PNG it
    # carries is given its data, once (past the budget it stays a link, _html_data).
    cards = [inline_images(adjusted_p(card, units, one), images) for card in cards]
    footer = settings_line(result)
    drawer = adjusted_p(_glossary_drawer(subtitle + "".join(cards)), units, one)
    ends = (footer, drawer, plotly_scripts(specs, bool(viz)), result.version)
    # A sampling unit that is not a field of view is named in its own words, once, at the end.
    page = markup_in_unit_names(
        page_markup(title, nav, subtitle, cards, files, ends), names_of(result.settings)
    )
    # Last, and whole or not at all: a stopped run leaves the earlier page (#782).
    return write_atomic(folder / REPORT_FILE, page)


def _notes_card(notes: Sequence[str]) -> list[str]:
    """The "About the input" card of ``notes``, each as given, or none without them."""
    if not notes:
        return []
    said = "".join(f"<p>{html.escape(note)}</p>" for note in notes)
    return [f'<section class="card" id="input-notes"><h2>About the input</h2>{said}</section>']


def _use_words(result: Report) -> tuple[str, str]:
    """Set this page's "?" help, chip words and terms in the report's words for its
    observations (tracks, patches); those words, plural and singular."""
    _INTROS.clear()
    units, one = result.setup.unit_words, result.setup.unit_word
    _INTROS.update(intros_for(units, one, **enough_help(result)), **{NEW_STATES: NEW_STATES_HELP})
    _WORDS.clear()
    _WORDS.update(chip_words(result))
    _UNITS.update(words=units, one=one)
    in_fields = not no_field((result.settings or {}).get(UNIT_KEY))
    _TERMS.use(units, one, declared_unpaired(unpaired_code(result.settings)), in_fields)
    return units, one


@dataclass(frozen=True)
class _Built:
    """What the cards show beside the report's text: the tables, the figures' folder, the
    feature figures' blocks, the maps (interactive markup, static figures) and the titles."""

    objects: pd.DataFrame
    fovs: pd.DataFrame
    figures: Path
    feature_blocks: list[str]
    viz: str
    static: list[str]
    titles: dict[str, str]
    unnamed: bool | None  # _html_next.fields_next


def _key_card(result: Report, built: _Built, key: str, shown: list[str]) -> str:
    """The card of the section ``key``: the data, the maps, the fields to check, the
    conditions, or an answer (``_answer_card``)."""
    doc = result.document
    statuses, headlines = doc.statuses, doc.headlines
    if key == "overview":
        named = "inspect" in shown
        return _data_card(result, doc, statuses.get("overview"), named)
    if key == "dataset":
        return _dataset_card(result, built.viz, built.static)
    short = doc.short.get(key, doc.sections[key])
    if key == "inspect":
        return _fields_card(result, statuses.get(key), short, doc.sections[key], built.unnamed)
    if key == "conditions":
        extras = _condition_extras(result, built.feature_blocks, built.figures)
        return _conditions_card(
            result,
            statuses.get(key),
            short,
            doc.sections[key],
            headlines.get(key),
            extras,
            built.figures,
        )
    return _answer_card(result, built, key, short)


def _answer_card(result: Report, built: _Built, key: str, short: str) -> str:
    """An answer's card: "Did I sample enough?" in sentences and tables, the populations with
    what to do next, any other its text."""
    doc = result.document
    extra, answer, after = "", doc.headlines.get(key), ""
    # One sentence and a table, then one feature at a time (_html_enough).
    enough = key == "enough" and doc.inputs.get(key) != "not assessed"
    body = enough_body(result, _TERMS.annotate) if enough else None
    reading = enough_reading(result) if enough and body is None else []
    if body is not None:  # the section's text is not printed: its exploratory line is
        body += split_folders_html(result.results.get("contrast"))
        extra, answer = body + exploratory_html(result, key), None
    elif reading:
        # The reading answers in sentences, so the headline is not repeated above it.
        lines = "".join(f"<p>{html.escape(line)}</p>" for line in reading)
        extra = _TERMS.annotate(
            f'<div class="reading">{lines}</div><h3>The numbers</h3>'
            + _unnumbered(text_html(short))
        )
        answer = None
    if key == "populations":
        after = populations_next(result, built.fovs, built.objects)
    return _section(
        key,
        doc.statuses.get(key),
        short,
        # The card says it all: the full text, the stopping rules, is in the files.
        None if body is not None else doc.sections[key],
        answer,
        body_extra=extra,
        found=doc.headlines.get(key),
        title=built.titles[key],
        next_steps=after,
    )


def _closing_cards(
    result: Report, objects: pd.DataFrame, fovs: pd.DataFrame, no_map: str, unlisted: bool
) -> list[str]:
    """What this dataset cannot tell (first ``no_map``, why there is no map, when given) and
    the plan of the next experiment (``unlisted``: the page was given no FOV table)."""
    doc = result.document
    # The page leaves out the sections it cannot answer: their reasons stay here.
    limits, full = (
        "\n".join(filter(None, [no_map, doc.limits(list(REPORT_QUESTIONS), d, pointers=False)]))
        for d in ("short", "full")
    )
    plan = plan_card(result, objects, fovs, _TERMS.annotate)
    if unlisted and result.settings.get("fovs_from_observations"):
        plan = list_fields([c for c in fovs.columns if c in objects.columns]) + plan
    return [
        _section("limits", None, limits, full, None, title=LIMITS_TITLE),
        # The next experiment, planned with optimise and live (_html_plan; owner, 2026-10-02).
        _card("plan", PLAN_TITLE, "", plan),
    ]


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
