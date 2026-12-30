"""The report as one HTML page, with its figures as PNG and PDF beside it.

``html_report(result, objects, fovs, folder)`` writes ``folder/report.html``: a single file
that opens in any browser, offline, and can be emailed or archived as it is. It holds:

- a sidebar with every section, then a card for each, in the order a user acts on them
  (``answers.sections``): the answer, what is shown and how to read it, a figure or a table, what
  it assumes, and **Details** (the words of ``Report.summary``, and code). What a section says is
  in ``answers``, one module each: its general text, its rules and every possible answer;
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
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from .._brick_settings import write_atomic, write_via_temp
from .._control import NO_CONTROL
from .._gels import lanes_assumed
from .._rule_tallies import undefined_rules
from .._single_levels import with_single_levels
from .._single_values import of_samples
from .._style import Status
from .._wording import listing, plural, unpaired_code
from ..sampling_unit._text_bank import section
from ..sampling_unit.reading_text import readings_parts
from ..sampling_unit.unpaired_text import unpaired_parts
from ._feature_space import attached, with_table
from ._html_answers import (
    across_block,
    controls_of,
    enough_view,
    glance_table,
    lines,
    next_table,
    plan_view,
)
from ._html_card import (
    TERMS,
    card,
    general,
    page_titles,
    part,
    text_markup,
    title_of,
    use_words,
    uses,
    without_code,
)
from ._html_data import (
    data_buttons,
    files_answer,
    files_body,
    heatmap_data,
    page_files,
    write_csv,
)
from ._html_drawings import Drawings, drawings
from ._html_enough import declared_targets, enough_details, precise_view, without_rare
from ._html_fields import fields_body, fields_table, images_body
from ._html_groups import groups_table
from ._html_heatmap import heatmap
from ._html_imaged import imaged_table
from ._html_maps import maps_notes
from ._html_next import CONTROL_CODE, declare_group, list_fields
from ._html_page import (
    glossary_drawer,
    how_to_read,
    navigation,
    page_markup,
    page_texts,
    plotly_scripts,
    save_tables,
    settings_line,
)
from ._html_plan import plan_card
from ._html_render import screen_named, text_html
from ._html_sections import limits_lines, what_checked
from ._html_tests import page_assumptions, ranking_note, tests_section
from ._pairing import paired_inputs
from ._populations import groups_details
from ._result_answers import ANSWERS_CSV, as_saved
from ._said import Said, conditions_of, without_answer
from ._sampling_unit import UNIT_KEY, no_field, with_sampling_unit
from ._source import verify_rows, verify_source, verify_tables
from ._unit_names import markup_in_unit_names, names_of
from ._unpaired_answer import split_folders_html, unpaired_html
from ._unshared_repeats import unshared_html
from ._whole_table import save_whole_table
from .answers import conditions, enough, fields, groups, limits, next_time, overall, overview, short
from .answers.sections import SECTIONS
from .answers.words import Words
from .retrospective import Report

REPORT_FILE = "report.html"


@dataclass(frozen=True)
class _Built:
    """What the cards are made of: the report, its words, the tables, the figures' folder, what
    was drawn, and the answers of the results."""

    result: Report
    words: Words
    objects: pd.DataFrame
    fovs: pd.DataFrame
    named: tuple[pd.DataFrame, pd.DataFrame]  # the same, conditions and repeats by their IDs
    figures: Path
    drawn: Drawings
    unnamed: bool | None  # _html_next.fields_next
    answers: Any  # ResultAnswers; None without a comparison

    def said(self, key: str) -> Said:
        """The answer of section ``key``."""
        return self.result.said.sections[key]

    @property
    def results(self) -> dict[str, Any]:
        """The results of the report."""
        return self.result.results

    def read(self, key: str) -> str:
        """Which tables section ``key`` reads, with both named features and other tables."""
        setup = self.result.setup
        if not (setup.columns and setup.feature_tables):
            return ""
        return SOURCES.uses[key].format(tables=listing(list(setup.feature_tables), 4))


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
    words = use_words(result)
    with _staged(folder) as staged:
        figures = staged / "figures"
        drawn = drawings(result, objects, fovs, figures)
        built = _Built(
            *(result, words, objects, fovs, paired_inputs(objects, fovs, result.setup)[:2]),
            *(figures, drawn, unnamed),
            _answers(result),
        )
        cards, icons = _cards(built, notes)
        save_tables(result, figures)
        files = page_files(staged, page_texts(result), [Path(p) for p in attach])
    said, more = files_answer(files, attach), files_body(files, _checked(built))
    cards["files"] = card("files", said, details=more)
    shown = [screen_named(card, words.one) for card in cards.values()]
    how = TERMS.annotate(how_to_read(words, conditions_of(result.results) > 0))
    drawer = glossary_drawer(how + "".join(shown), TERMS, lambda text: page_titles(text, words))
    ends = screen_named(drawer, words.one), plotly_scripts(drawn.specs, bool(drawn.maps.markup))
    nav = navigation(list(cards), icons, words)
    # A sampling unit that is not a field of view is named in its own words, once, at the end.
    page = markup_in_unit_names(
        without_code(page_markup(title, nav, how, shown, files, (*ends, result.version))),
        names_of(result.settings),
    )
    # Last, and whole or not at all: a stopped run leaves the earlier page (#782).
    return write_atomic(folder / REPORT_FILE, page)


def _cards(built: _Built, notes: Sequence[str]) -> tuple[dict[str, str], dict[str, Status]]:
    """Every card but the files', in the page's order, and the status of those with a badge."""
    makers = {
        "overview": _imaged_card,
        "glance": _glance_card,
        "input-notes": lambda _: _notes_card(notes),
        "before-compare": _images_card,
        "inspect": _fields_card,
        "dataset": _dataset_card,
        "new-states": _new_kinds_card,
        "conditions": _conditions_card,
        "enough": _enough_card,
        "plan": _plan_card,
        "next": _next_card,
        "controls": _known_card,
        "limits": _limits_card,
    }
    cards, icons = {}, {}
    for key in SECTIONS:
        made = makers[key](built) if key in makers else None
        if made is None:  # nothing to show of these data
            continue
        cards[key], status = made
        if status in SECTIONS[key].badges:
            icons[key] = status
    return cards, icons


Card = tuple[str, Status | None] | None
SOURCES = section("sources")


def _imaged_card(built: _Built) -> Card:
    """What was measured; what was read in place of something missing is in Details."""
    # The folders paired, and the conditions named, under their IDs, each folder beside its ID.
    # A missing condition or repeat column read as one level, single (decision 82).
    # Unpaired: the folder names read as the repeat identity, said (owner decision 77.1).
    settings = built.result.settings or {}
    keys = (UNIT_KEY, "single_levels", "repeat_pairing", "folder_repeats")
    read = "".join(f"<p>{html.escape(settings[key])}</p>" for key in keys if settings.get(key))
    table = imaged_table(*built.named, built.words)
    assumes = None if built.words.wells else overview.TEXT.no_wells
    said = built.said("overview").text
    return card("overview", said, details=table + read, assumes=assumes), None


def _glance_card(built: _Built) -> Card:
    """ "In short": a row for each condition, what to check first and the next experiment; the
    names, every advice and the reasons are in Details."""
    first, answers, words = built.said("glance"), built.answers, built.words
    after, table, details = [first.text], "", ""
    if answers is None:
        # Without a table each answer has its question.
        named = [f"{title_of(k)} {built.said(k).text}" for k in ("conditions", "enough")]
        after = [named[0], first.text, named[1]]
    elif held := built.result.said.groups:
        planned = next_time.planned(answers.needs, answers.table)
        given = words, held, planned, controls_of(answers.table)
        table, full = glance_table(*given), glance_table(*given, full=True)
        enough = words(short.TEXT.enough) if words.fields else ""
        details = general(words(short.TEXT.table, enough=enough)) + (full if full != table else "")
    why = [f"{name}: {' '.join(said)}" for name, said in first.lines]
    if following := built.said("next").text:
        held = built.results["answers"]
        numbers = held.needs, held.table, conditions_of(built.results)
        brief = next_time.answer(words, *numbers, brief=True)
        after.append(short.TEXT.answers["next"].format(next=brief))
        why += [short.TEXT.answers["next"].format(next=following)] if brief != following else []
    details += "".join(f"<p>{html.escape(line)}</p>" for line in why)
    said = "".join(f"<p>{html.escape(line)}</p>" for line in after if line)
    about = "" if table else short.TEXT.general_alone
    return card("glance", view=table + said, details=details, about=about), None


def _notes_card(notes: Sequence[str]) -> Card:
    if not notes:
        return None
    return card("input-notes", view="".join(f"<p>{html.escape(n)}</p>" for n in notes)), None


def _images_card(built: _Built) -> Card:
    if not built.words.fields:
        return None
    said, status, _ = built.said("before-compare")
    view, details = images_body(built.results.get("findings"), built.words)
    assumes = "" if status is Status.NOT_ASSESSED else None  # nothing was checked
    return card("before-compare", said, view, details, status=status, assumes=assumes), status


def _fields_card(built: _Built) -> Card:
    said, status, _ = built.said("inspect")
    made = built.result.said
    details = fields_body(built.result, made.fields, made.tables, TERMS.annotate, built.unnamed)
    if made.tables or any(made.fields[0]):
        said = f"{said} {fields.TEXT.answers['details']}"
    values = {"assumes": fields.TEXT.values_assume, "about": fields.TEXT.values_general}
    own = {} if built.words.fields else values
    own["read"] = built.read("inspect")
    return card("inspect", said, details=details, status=status, **own), status


def _dataset_card(built: _Built) -> Card:
    """ "Your dataset at a glance": the closest neighbours, the map with the groups, and how
    similar the conditions are, a question each with its own Details."""
    maps = built.drawn.maps
    seen = built.results.get("overview")
    several = seen is not None and (seen.counts.get("repeats") or 0) > 1
    about = f"{overall.TEXT.map} {overall.TEXT.repeats}" if several else overall.TEXT.map
    alike, grouped = maps.alike, _groups_part(built, 4 if maps.markup else 3)
    parts = [
        part(
            overall.TEXT.neighbours_title,
            alike.answer,
            alike.markup,
            general(overall.TEXT.neighbours_read) + alike.details,
            about=overall.TEXT.neighbours,
            read=built.read("neighbours"),
        )
    ]
    if maps.markup:
        # Without neighbours to count, why is said with the maps.
        grouped = grouped if alike.markup else alike.details + grouped
        view = maps_notes(built.result.setup) + maps.markup
        said = {"about": about, "read": built.read("map")}
        parts.append(part(overall.TEXT.map_title, maps.left, view, maps.details + grouped, **said))
    else:
        parts.append(grouped)
    pairs = built.said("similar").text
    parts.append(
        part(
            overall.TEXT.similar_title,
            pairs,
            built.drawn.similar,
            general(overall.TEXT.distances_read) if built.drawn.similar else "",
            about=overall.TEXT.distances,
            read=built.read("similar"),
        )
    )
    view = "".join(parts)
    return (card("dataset", view=view), None) if view else None


def _groups_part(built: _Built, level: int) -> str:
    """The groups of observations; how they were searched, their rules and the code that declares
    one in Details."""
    result = built.result
    view = groups_table(result, *built.named, built.words, bool(built.drawn.maps.markup))
    said, found = result.document.sections.get("populations", ""), built.results.get("populations")
    # What is missing is in the answer.
    details = "" if found is None else without_answer(result, "populations", said)
    if found is not None:
        details = groups_details(found, result.setup, details)
    details = f"{general(groups.TEXT.assumes) if view else ''}{text_markup(details)}"
    details += declare_group(result, built.fovs, built.objects) if view else ""
    answer = built.said("populations").text
    said = {"about": groups.TEXT.general, "read": built.read("groups")}
    return part(groups.TEXT.title, answer, view, details, level=level, **said)


def _new_kinds_card(built: _Built) -> Card:
    listed = built.result.said.new_kinds
    if listed is None or not built.words.fields:
        return None
    view = fields_table(listed, TERMS.annotate) if listed else ""
    details = _inside(built.result, "inspect")
    said, status, _ = built.said("new-states")
    read = built.read("new-states")
    return card("new-states", said, view, details, status=status, read=read), status


def _checked(built: _Built) -> str:
    """What was checked and the settings, for the card of the files."""
    result = built.result
    settings, document = result.settings or {}, result.document
    imaged = not of_samples(built.results)
    design = unpaired_code(settings), not no_field(settings.get(UNIT_KEY)), imaged
    undefined = undefined_rules(built.results.get("sufficiency"))
    said = "".join(
        f"<li>{TERMS.annotate(html.escape(line))}</li>"
        for line in what_checked(result.setup, undefined, *design)
    )
    read = document.short.get("overview") or document.overview or ""
    declared = document.short.get("declaration")
    declared = declared or "\n".join(f"- {d}" for d in document.declaration)
    full = text_html("\n".join(filter(None, [declared, settings_line(result)])))
    return (
        f"<h3>What was read</h3>{text_markup(read)}"
        f'<h3>{limits.TEXT.files_checked}</h3><ul class="checked">{said}</ul>'
        f"<details><summary>Other settings</summary>{full}</details>"
    )


def _condition_extras(built: _Built, across: str) -> str:
    """“Do the features differ between conditions?” figures: the heatmap (its numbers as CSV), the
    best-ranked features; ``across``: what stands between them."""
    result, folder, feature_blocks = built.result, built.figures, built.drawn.blocks
    named = []
    contrast = result.results.get("contrast")
    if contrast is not None and len(contrast.table):
        named = list(dict.fromkeys(contrast.table["condition"]))
    order, extra = ranking_note(result.discovery), ""
    tested = result.discovery is not None and result.discovery.tests is not None
    files = heatmap_data(result.discovery, folder, result.results.get("unpaired")) if tested else []
    unit, clusters = result.setup.unit_words, built.drawn.clusters
    grid = heatmap(result.discovery, named, unit, order, clusters, folder, files)
    if grid:
        # The features no condition makes a candidate, under the heatmap (owner, 2026-10-02).
        unranked = "".join(
            f'<p class="note">{html.escape(line)}</p>' for line in result.discovery._unranked(8)
        )
        if result.discovery.settings.get("shares"):  # a mark, but no feature counted
            said = conditions.TEXT.heatmap["share"].format(label=result.setup.rare_label)
            unranked += f'<p class="note">{html.escape(said)}</p>'
        read = uses(built.read("heatmap"))
        extra += f"<h3>Every feature against the control</h3>{read}{grid}{unranked}"
    extra += across
    # Every other table tested whole (owner, 2026-10-06), its data as CSV.
    if named := save_whole_table(result.results.get("whole_table"), folder):
        buttons = data_buttons([(f"figures/{named}", "The whole tables (CSV)")])
        extra += f'<p class="tools">{buttons}</p>'
    if feature_blocks:
        ranked = result.discovery is not None and len(result.discovery.top())
        title = "The best-ranked features" if ranked else "The main feature"
        title = "The feature" if len(result.setup.columns) == 1 else title
        extra += (
            f"<h3>{title}</h3>{uses(built.read('features'))}{'' if grid else order}"
            f'<div class="feature-grid">{"".join(feature_blocks)}</div>'
        )
    return extra


def _conditions_details(result: Report, rest: str, folder: Path) -> str:
    """The tests, one kind at a time (``_html_tabs``), then what they assume."""
    details = ""
    if rest.strip():
        details = "<h3>The tests</h3>" + tests_section(result, rest, text_markup, folder)
    full = result.document.sections["conditions"]
    assumed = page_assumptions(full, result.results.get("contrast"), details)
    if assumed.strip():
        details += text_markup(assumed)
    return details


def _conditions_card(built: _Built) -> Card:
    """The answer for all the conditions and the figures; in Details how to read them, a line
    for each condition and the tests."""
    result, results = built.result, built.results
    said, status, each = built.said("conditions")
    contrast, unpaired = results.get("contrast"), results.get("unpaired")
    held = result.document
    rest = held.short.get("conditions", held.sections.get("conditions", ""))
    rest = without_answer(result, "conditions", rest)
    reading = "\n".join(readings_parts(contrast, indent=2)) if contrast is not None else ""
    if unpaired is not None:  # its own block, first (Spec ADR 0017)
        rest = rest.removeprefix(unpaired_parts(unpaired)).lstrip("\n")
    rest = rest.removeprefix(reading).lstrip("\n")
    if conditions_of(results) == 1 or NO_CONTROL in result.not_assessed.get("conditions", ""):
        rest = ""  # one condition, or no control: the answer says it already
    table = None if built.answers is None else built.answers.table
    about, badge = conditions.about(table, status)
    details = general(about)
    details += lines(each) if each else ""
    details += unpaired_html(unpaired, built.figures) + split_folders_html(contrast)
    details += unshared_html(results.get("unshared"), built.figures)
    if "conditions" in held.sections:
        details += _conditions_details(result, rest, built.figures)
    answer = conditions.total(built.words, result.said.groups) if each else said
    lanes = lanes_assumed(getattr(contrast, "settings", None))
    assumes = conditions.assumes(table, lanes)
    across, tested = across_block(results.get("contrast"), built.figures, built.result.setup)
    details += "" if tested else across
    view = _condition_extras(built, across if tested else "")
    given = {"status": status, "assumes": assumes, "badge": badge}
    given["read"] = built.read("conditions")
    return card("conditions", answer, view, details, **given), status


def _answers(result: Report) -> Any:
    """The answers for each feature and condition (``ResultAnswers``); None without any."""
    answers = result.results.get("answers")
    return None if answers is None or not len(answers.table) else answers


def _enough_card(built: _Built) -> Card:
    """ "Did I image enough?" of every result; without a comparison with a control, how precise
    each mean is."""
    result, words, answers = built.result, built.words, built.answers
    (said, status, each), about = built.said("enough"), ""
    itself = words.one in ("image", "field")
    alone = general(enough.TEXT.alone) if words.alone and not itself else ""
    details = enough_details(result, words)
    if wells := _inside(result, "unit", "profile"):
        title = enough.TEXT.differ_title.format(wells=plural(next_time.unit(words)))
        details += f"<h3>{title}</h3>{wells}"
    if answers is None:
        view, more = precise_view(result, words), _inside(result, "enough", said=False)
        details = without_rare(result, more) + details
        about = enough.TEXT.precise["general"].format(well=next_time.unit(words)) if view else ""
    else:
        said, view = "", lines(each) + enough_view(words, answers, built.figures)
    view = f"{alone}{view}{declared_targets(result, words)}"
    assumes = None if words.wells else enough.TEXT.samples_assume
    details = TERMS.annotate(details)
    badge = enough.badge(built.results.get("answers"))
    own = {"assumes": assumes, "about": about, "badge": badge, "read": built.read("enough")}
    made = card("enough", said, view, details, status=status, **own)
    return made, status


def _plan_card(built: _Built) -> Card:
    """ "Is the difference from the control seen, and what should I add?", its numbers as CSV."""
    answers, result = built.answers, built.result
    if answers is None:
        return None
    table = as_saved(with_table(answers.table, result.setup))
    saved = write_csv(table, built.figures, ANSWERS_CSV)
    view, details, texts = plan_view(built.words, answers)
    view = lines(built.said("plan").lines) + view
    view += f'<p class="tools">{data_buttons([(saved, "Data (CSV)")])}</p>'
    return card("plan", view=view, details=details, read=built.read("plan"), **texts), None


def _next_card(built: _Built) -> Card:
    """ "How should I plan the next experiment?": what each aim needs, then the code of optimise
    and live (``_html_plan``) in Details."""
    result, answers = built.result, built.results.get("answers")
    details = plan_card(result, built.objects, built.fovs, TERMS.annotate)
    if built.unnamed is not None and result.settings.get("fovs_from_observations"):
        columns = [c for c in built.fovs.columns if c in built.objects.columns]
        details = list_fields(columns) + details
    view = "" if answers is None else next_table(built.words, answers.needs, answers.table)
    table = None if built.answers is None else built.answers.table
    about = next_time.general(built.words, table, bool(view))
    return card("next", built.said("next").text, view, details, about=about), None


def _known_card(built: _Built) -> Card:
    setup, held = built.result.setup, _inside(built.result, "controls", detail="full", said=False)
    code = CONTROL_CODE if setup.positive is None and built.words.fields else ""
    said, status, _ = built.said("controls")
    return card("controls", said, details=code + held, status=status), status


def _inside(result: Report, *keys: str, detail: str = "short", said: bool = True) -> str:
    """The text of the text report's sections ``keys``, for the Details of the section that
    answers them on the page; ``said=False``: without the answer, which the page has given."""
    held, texts = result.document, []
    for k in keys:
        if k in held.sections and held.inputs.get(k) != "not assessed":
            text = held.sections[k] if detail == "full" else held.short.get(k, held.sections[k])
            texts.append(text if said else without_answer(result, k, text))
    return "".join(map(text_markup, texts))


def _limits_card(built: _Built) -> Card:
    """What these data cannot tell, a line each; the notes and assumptions of the text report
    in Details."""
    document, mapped = built.result.document, bool(built.drawn.maps.markup)
    said, code = limits_lines(built.result.setup, built.words, built.fovs, mapped)
    # Two questions of the text report can be one here: said once.
    full = "\n".join(dict.fromkeys(text_markup(document.limits(())).split("\n")))
    view = f"<ul>{''.join(f'<li>{html.escape(line)}</li>' for line in said)}</ul>"
    return card("limits", view=view, details=full + code), None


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
