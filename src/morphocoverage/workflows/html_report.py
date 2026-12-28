"""The report as one HTML page, with its figures as PNG and PDF beside it.

``html_report(result, objects, fovs, folder)`` writes ``folder/report.html``: a single file
that opens in any browser, offline, and can be emailed or archived as it is. It holds:

- a sidebar with every section, and **In short**: a row for each condition with the three
  answers (is the difference reproducible, was enough imaged, what to add), after **About the
  input** when the caller gives ``notes``: what the input could not give, the very lines the
  text reports start with (Spec ADR 0007 T5, T7), never derived here;
- the sections in the order a user acts on them, each under one question (``_html_sections``):
  what to check first (``_before_compare``), the fields with unusual measurements
  (``_html_fields``), all the features at once as an interactive map (``_html_maps``), the
  groups of cells, whether the conditions differ (a heatmap and the figures of the best-ranked
  features), whether enough was imaged, what to add (both ``_html_answers``), the next
  experiment (``_html_needs``, ``_html_plan``) and what the report cannot tell. Without content
  a section is left out;
- in each section the answer, a figure or a table, its legend, "This assumes" and **Details**
  (the words of ``Report.summary``, and what to do next with its code, ``_html_next``);
- the **glossary** as a drawer on the side, with a search, and the **files**.

Every figure is also saved in ``folder/figures`` as PNG and PDF (vector, for papers), with
the data it draws as CSV (``_html_data``); a click enlarges it. The page follows the
viewer's light or dark setting, with a switch; it prints with every section open. Nothing on
it is computed anew except the figures: the numbers are ``results["answers"]``.
"""

from __future__ import annotations

import html
import os
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import pandas as pd

from .._brick_settings import write_atomic, write_via_temp
from .._rule_tallies import undefined_rules
from .._single_levels import with_single_levels
from .._style import Status
from .._wording import unpaired_code
from ..sampling_unit.across_text import across_parts
from ..sampling_unit.reading_text import readings_parts
from ..sampling_unit.unpaired_text import unpaired_parts
from ._answers_text import ENOUGH_WORDS, enough_status
from ._before_compare import Checks, first_card
from ._exploratory import exploratory_html
from ._feature_space import attached, with_table
from ._html_answers import (
    enough_parts,
    fold_changes,
    glance_table,
    plan_parts,
)
from ._html_card import (
    ASSUMES,
    TERMS,
    TITLES,
    UNITS,
    answered,
    card,
    chip_of,
    own_titles,
    own_units,
    repeats_of,
    said_answer,
    text_markup,
    use_words,
)
from ._html_cards import (
    not_compared_line,
    overview_line,
    readout_summary,
    significant_summary,
    table_checks,
    tables_first,
    to_check,
    without_markers,
)
from ._html_data import (
    across_data,
    data_buttons,
    files_body,
    heatmap_data,
    inline_images,
    page_files,
    write_csv,
)
from ._html_drawings import drawings
from ._html_enough import declared_targets, enough_details, precise_view
from ._html_fields import (
    NEW_STATES,
    NEW_STATES_AFTER,
    fields_card,
    flagged_fields,
    new_states_card,
    new_states_line,
)
from ._html_heatmap import heatmap
from ._html_imaged import imaged_table
from ._html_map_text import no_map_line
from ._html_maps import Maps, maps_body
from ._html_needs import FEWER, NO_REPEATS_NUMBER, next_line, next_table, precise_line
from ._html_next import CONTROL_CODE, list_fields, populations_next
from ._html_page import (
    glossary_drawer,
    how_to_read,
    navigation,
    page_markup,
    page_texts,
    plotly_scripts,
    save_tables,
    settings_line,
    shown_sections,
)
from ._html_plan import plan_card
from ._html_render import chip, frame, screen_named, text_html
from ._html_sections import (
    limits_lines,
    own_questions,
    what_checked,
)
from ._html_tests import page_assumptions, ranking_note, tests_section
from ._positive_measures import control_answer
from ._result_answers import ANSWERS_CSV
from ._sampling_unit import UNIT_KEY, no_field, with_sampling_unit
from ._source import verify_rows, verify_source, verify_tables
from ._unit_names import markup_in_unit_names, names_of
from ._unpaired_answer import split_folders_html, unpaired_html
from ._unshared_repeats import unshared_html
from ._whole_table import whole_summary_html, whole_table_html
from .retrospective import REPORT_QUESTIONS, Report

REPORT_FILE = "report.html"


def _titles() -> dict[str, str]:
    """The titles of the page; without fields of view there is no card on the images."""
    return {k: t for k, t in TITLES.items() if UNITS["in_fields"] or k != "before-compare"}


def _data_card(result: Report, imaged: str) -> str:
    """The data: one line of counts, what was read in place of something missing, and in Details
    the table of what was ``imaged``. The design in words is in the card of the files."""
    # The folders paired, and the conditions named, under their IDs, each folder beside its ID.
    # A missing condition or repeat column read as one level, single (decision 82).
    # Unpaired: the folder names read as the repeat identity, said (owner decision 77.1).
    notes = unit = ""
    if no_field((result.settings or {}).get(UNIT_KEY)):  # "About the input" says it
        unit = f"<p>{html.escape(result.settings[UNIT_KEY])}</p>"
    for key in (UNIT_KEY, "single_levels", "repeat_pairing", "folder_repeats"):
        said = (result.settings or {}).get(key)
        notes += (
            f'<p class="note">{html.escape(said)}</p>'
            if said and not (unit and key == UNIT_KEY)
            else ""
        )
    line = overview_line(result)
    line = TERMS.annotate(html.escape(line))
    return card("overview", answered(line, notes, "overview", unit + imaged))


def _checked(result: Report) -> str:
    """What was checked and the settings, for the card of the files."""
    settings = result.settings or {}
    design = unpaired_code(settings), not no_field(settings.get(UNIT_KEY))
    undefined = undefined_rules(result.results.get("sufficiency"))
    lines = "".join(
        f"<li>{TERMS.annotate(html.escape(line))}</li>"
        for line in what_checked(result.setup, undefined, *design)
    )
    doc = result.document
    read = without_markers(doc.short.get("overview") or doc.overview or "", overview_line(result))
    declaration = doc.short.get("declaration") or "\n".join(f"- {d}" for d in doc.declaration)
    full = text_html("\n".join(filter(None, [declaration, settings_line(result)])))
    return (
        f"<h3>What was read</h3>{text_markup(read)}"
        f'<h3>What was checked, and the settings</h3><ul class="checked">{lines}</ul>'
        f"<details><summary>Other settings</summary>{full}</details>"
    )


def _condition_extras(result: Report, feature_blocks: list[str], folder: Path) -> str:
    """“Do the conditions differ?” figures: the heatmap (its numbers as CSV), the best-ranked
    features."""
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
        extra += "<h3>Compared across experiments</h3>" + text_markup("\n".join(across))
        extra += f'<p class="tools">{buttons}</p>' if buttons else ""
    # Every other table tested whole (owner, 2026-10-06), its data as CSV.
    extra += whole_table_html(result.results.get("whole_table"), folder, text_markup, data_buttons)
    if feature_blocks:
        ranked = result.discovery is not None and len(result.discovery.top())
        title = "The best-ranked features" if ranked else "The main feature"
        extra += (
            f"<h3>{title}</h3>{'' if grid else order}"
            f'<div class="feature-grid">{"".join(feature_blocks)}</div>'
        )
    return extra


def _conditions_details(result: Report, short: str, rest: str, folder: Path) -> str:
    """The tests, one kind at a time (``_html_tabs``), then what they assume."""
    details = ""
    if rest.strip():
        details = "<h3>The tests</h3>" + tests_section(result, rest, text_markup, folder)
    full = result.document.sections["conditions"]
    assumed = page_assumptions(full, result.results.get("contrast"))
    if assumed.strip() and assumed.strip() != short.strip():
        details += text_markup(assumed)
    return details


def _conditions_card(result: Report, short: str, extras: str, folder: Path) -> str:
    """The features with a reproducible difference per condition, the figures (each with its
    legend), then the tests behind them in Details. The readings, the ranking and the plan are
    not repeated here (owner, 2026-10-02): the text report holds every one."""
    contrast = result.results.get("contrast")
    reading = "\n".join(readings_parts(contrast, indent=2)) if contrast is not None else ""
    summary, named = significant_summary(result, TERMS.annotate)
    summary = summary or readout_summary(result, TERMS.annotate)
    unpaired = result.results.get("unpaired")
    if unpaired is not None:  # its own block, first (Spec ADR 0017)
        short = short.removeprefix(unpaired_parts(unpaired)).lstrip("\n")
        summary = unpaired_html(unpaired, folder) + summary
    whole = result.results.get("whole_table")
    if summary and whole is not None and len(whole.tests):
        summary += whole_summary_html(whole)
    rest = short[len(reading) :].lstrip("\n") if reading and short.startswith(reading) else short
    # Without a summary (no reading by verdict), the headline and the readings answer.
    doc = result.document
    answer = "" if summary else said_answer(doc.headlines.get("conditions"))
    view = (summary or text_markup(reading)) + split_folders_html(contrast)
    view += unshared_html(result.results.get("unshared"), folder) + extras
    details = named + _conditions_details(result, short, rest, folder)
    return card(
        "conditions", answered(answer, view, "conditions", details), chip_of(result, "conditions")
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
    use_words(result)
    with _staged(folder) as staged:
        figures = staged / "figures"
        doc = result.document
        drawn = drawings(result, objects, fovs, figures, TERMS.annotate)
        feature_blocks, specs, maps, mappable = drawn
        viz = bool(maps.markup)
        compared = ("plan", "enough") if _answers(result) is not None else ()
        shown = shown_sections(doc, viz, ("next", *compared))
        checks = table_checks(doc.short.get("overview") or doc.overview or "", "inspect" in shown)
        if "inspect" not in shown and any(checks):  # the checks of the tables have their card
            shown = [shown[0], "inspect", *shown[1:]]
        built = _Built(objects, fovs, figures, feature_blocks, maps, unnamed, checks)
        first, status, listed = _first_card(result)
        listed += len(checks.problems)
        new = new_states_card(result, card, TERMS.annotate) if "inspect" in shown else ""
        nav = navigation(
            shown,
            _titles() | {NEW_STATES: own_units("New kinds of cells?")},
            _statuses(result) | {"overview": None, "before-compare": status},
            bool(new),
        )
        sections = [_key_card(result, built, key) for key in shown]
        if new:
            place = max(i for i, key in enumerate(shown) if key in NEW_STATES_AFTER)
            sections[place] += new
        no_map = no_map_line() if mappable and not viz else ""
        cards = [
            sections[0],
            *_notes_card(notes),
            _glance_card(result, shown, listed, maps.clearest if viz else ""),
            *([first] if UNITS["in_fields"] else []),
        ]
        cards += [*sections[1:], _limits_card(result, no_map)]
        save_tables(result, figures)
        files, images = page_files(staged, page_texts(result), [Path(p) for p in attach])
    cards.append(card("files", files_body(files, attach, _checked(result))))
    # Each PNG carries its data, once (past the budget it stays a link, _html_data).
    named = UNITS["words"], UNITS["one"]
    cards = [inline_images(screen_named(card, *named), images) for card in cards]
    how = TERMS.annotate(how_to_read(*named, repeats_of(result), UNITS["in_fields"]))
    drawer = screen_named(glossary_drawer(how + "".join(cards), TERMS, own_titles), *named)
    ends = (drawer, plotly_scripts(specs, viz), result.version)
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


@dataclass(frozen=True)
class _Built:
    """What the cards show beside the report's text: the tables, the figures' folder, the
    feature figures' blocks and the maps."""

    objects: pd.DataFrame
    fovs: pd.DataFrame
    figures: Path
    feature_blocks: list[str]
    maps: Maps
    unnamed: bool | None  # _html_next.fields_next
    checks: Checks


def _first_card(result: Report) -> tuple[str, Status, int]:
    """The card on the images, its status and how many things it lists (``_before_compare``)."""
    status, body, listed = first_card(
        result.results.get("findings"),
        UNITS["words"],
        UNITS["one"],
        ASSUMES["before-compare"],
    )
    return (
        card("before-compare", TERMS.annotate(body), chip(status, "before-compare")),
        status,
        listed,
    )


def _glance_card(result: Report, shown: Sequence[str], listed: int, alike: str) -> str:
    """ "In short": a row for each condition, or without a comparison one for each section
    answered; then how ``alike`` the conditions' observations are, what to check first and the
    next experiment."""
    doc, answers = result.document, _answers(result)
    alike = f'<p>{alike} <a href="#dataset">See the figure.</a></p>' if alike else ""
    fields = len({f.field for f in flagged_fields(result)[0]}) if "inspect" in shown else 0
    after = to_check(listed, fields, UNITS["in_fields"]) + new_states_line(result, own_units)
    if answers is None:
        answered_ones = {
            key: said_answer(doc.headlines.get(key))
            for key in shown
            if key not in ("overview", "inspect") and doc.statuses.get(key) is not None
        }
        if "enough" in answered_ones:
            answered_ones["enough"] = _precise(result) or answered_ones["enough"]
        rows = "".join(
            f'<tr><td><a href="#{key}">{html.escape(TITLES[key])}</a></td><td>{said}</td></tr>'
            for key, said in answered_ones.items()
        )
        table = f'<div class="table-wrap"><table class="care"><tbody>{rows}</tbody></table></div>'
        return card("glance", table + not_compared_line(result, shown) + after)
    if planned := next_line(answers.needs):
        after += f'<p><a href="#next">Next experiment</a>: {html.escape(own_units(planned))}</p>'
    return card("glance", own_units(glance_table(answers)) + alike + after)


def _answers(result: Report) -> Any:
    """The answers for each feature and condition (``ResultAnswers``); None without any."""
    answers = result.results.get("answers")
    if answers is None or not len(answers.table):
        return None
    return replace(answers, table=with_table(answers.table, result.setup))


def _ranked(result: Report) -> list[str]:
    """The features in the order of the page: the clearest differences first."""
    discovery = getattr(result, "discovery", None)
    ranking = getattr(discovery, "ranking", None)
    first = [] if ranking is None or "feature" not in ranking else list(ranking["feature"])
    return [str(f) for f in dict.fromkeys([*first, *result.setup.columns])]


def _key_card(result: Report, built: _Built, key: str) -> str:
    """The card of the section ``key``: the data, the maps, the fields, the conditions, the
    plan, or an answer (``_answer_card``)."""
    doc = result.document
    if key == "overview":
        words = UNITS["one"], UNITS["words"]
        return _data_card(
            result, imaged_table(built.objects, built.fovs, words, UNITS["in_fields"])
        )
    if key == "dataset":
        return card(key, maps_body(result.setup, built.maps, ASSUMES[key]))
    if key == "enough":
        return _enough_card(result)
    if key == "plan":
        return _plan_card(result, built.figures)
    if key == "next":
        return _next_card(result, built)
    short = doc.short.get(key, doc.sections.get(key, ""))
    if key == "inspect":

        def shown_card(name: str, body: str) -> str:
            if name == key and built.checks.problems:
                return card(name, body, chip(Status.CAUTION, "before-compare"))
            return card(name, body, chip_of(result, key) if name == key else "")

        status = doc.statuses.get(key)
        words = TERMS.annotate, ASSUMES[key]
        given = result, status, text_markup(short), shown_card
        return fields_card(*given, *words, built.unnamed, built.checks)
    if key == "conditions":
        extras = _condition_extras(result, built.feature_blocks, built.figures)
        return _conditions_card(result, short, extras, built.figures)
    return _answer_card(result, built, key, short)


def _inside(result: Report, *keys: str) -> str:
    """The short text of the text report's sections ``keys``, for the Details of the section
    that answers them on the page."""
    doc = result.document
    held = [k for k in keys if doc.statuses.get(k) not in (None, Status.NOT_ASSESSED)]
    return "".join(text_markup(doc.short.get(key, doc.sections[key])) for key in held)


def _answer_card(result: Report, built: _Built, key: str, short: str) -> str:
    """An answer's card: "Did I image enough?" in sentences and tables, the populations with
    what to do next, any other its text."""
    doc = result.document
    full = doc.sections[key]
    answer, view = said_answer(doc.headlines.get(key)), text_markup(short)
    details = text_markup(full) if full.strip() != short.strip() else ""
    if key == "populations":
        after = populations_next(result, built.fovs, built.objects)
        view, how = tables_first(view)
        details = details or how
        if not after:  # no group: how they were searched is in Details
            view = ""
        view += after
    elif key == "controls":
        answer, untested = control_answer(result, answer)
        code = CONTROL_CODE if UNITS["in_fields"] else ""
        view, details = "", code if untested else f"{view}{details}"
    return card(key, answered(answer, view, key, details), chip_of(result, key))


def _statuses(result: Report) -> dict[str, Status]:
    """Each section's status as its card gives it, for the menu."""
    held, answers = dict(result.document.statuses), _answers(result)
    return held if answers is None else held | {"enough": enough_status(answers)}


def _precise(result: Report) -> str:
    """The answer of "Did I image enough?" without a comparison: the precision of the means."""
    answers = result.results.get("answers")
    return "" if answers is None else precise_line(answers.needs, own_units)


def _enough_card(result: Report) -> str:
    """ "Did I image enough?" of every result; without a comparison with a control, how precise
    each mean is."""
    doc, answers, ranked = result.document, _answers(result), _ranked(result)
    details, warned = enough_details(result, ranked, TERMS.annotate)
    if wells := _inside(result, "unit", "profile"):
        details += f"<h3>How much the fields and the wells differ</h3>{wells}"
    if answers is not None:
        answer, view = enough_parts(answers, ranked)
        details += exploratory_html(result, "enough")
    else:
        view = precise_view(result, ranked)
        answer = _precise(result) or said_answer(doc.headlines.get("enough"))
        details = text_markup(doc.short.get("enough", doc.sections["enough"])) + details
    if answers is not None or _precise(result):  # else the headline names them
        view += declared_targets(result)
    answer, view = (TERMS.annotate(own_units(part)) for part in (answer, view))
    body = frame(answer, view, ASSUMES["enough"], own_units(details), warned)
    if answers is None:
        return card("enough", body, chip_of(result, "enough"))
    status = enough_status(answers)
    return card("enough", body, chip(status, "enough", "", ENOUGH_WORDS[status]))


def _plan_card(result: Report, folder: Path) -> str:
    """ "Is the difference from the control seen, and what should I add?", its numbers as CSV."""
    saved = write_csv(_answers(result).table, folder, ANSWERS_CSV)
    answer, view, details = plan_parts(
        _answers(result), _ranked(result), fold_changes(result.discovery)
    )
    view = TERMS.annotate(view)
    view += f'<p class="tools">{data_buttons([(saved, "Data (CSV)")])}</p>'
    return card("plan", own_units(answered(answer, view, "plan", details)))


def _next_card(result: Report, built: _Built) -> str:
    """ "How should I plan the next experiment?": what each goal needs, then the code of optimise
    and live (``_html_plan``) in Details."""
    answers = result.results.get("answers")
    plan = plan_card(result, built.objects, built.fovs, TERMS.annotate)
    if built.unnamed is not None and result.settings.get("fovs_from_observations"):
        plan = list_fields([c for c in built.fovs.columns if c in built.objects.columns]) + plan
    if answers is None:
        return card("next", answered("", plan, "next", ""))
    view = next_table(answers.needs, answers.settings, own_units)
    if "<table" in view and UNITS["in_fields"] and _answers(result) is not None:
        view += f'<p class="status-line">⚠️ {FEWER}</p>'
    answer = html.escape(own_units(next_line(answers.needs, caution=False)))
    if not view and answers.settings.get("sampled") == "single values":
        answer = answer or NO_REPEATS_NUMBER
    return card("next", answered(answer, view, "next", plan))


def _limits_card(result: Report, no_map: str) -> str:
    """What this dataset cannot tell in a line each, first ``no_map`` (why there is no map); every
    limit of the text report in Details."""
    asked = own_questions(result.document, REPORT_QUESTIONS)
    full = result.document.limits(asked, "full", pointers=False)
    lines, code = limits_lines(result.setup, UNITS["in_fields"])
    items = "".join(f"<li>{html.escape(own_units(t))}</li>" for t in filter(None, [no_map, *lines]))
    return card(
        "limits", answered("", f"<ul>{items}</ul>", "limits", text_markup(full) + own_units(code))
    )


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
