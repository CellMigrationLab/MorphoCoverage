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
from . import _said
from ._before_compare import images_body
from ._feature_space import attached, with_table
from ._html_answers import (
    controls_of,
    enough_view,
    fold_changes,
    glance_table,
    lines,
    next_table,
    plan_view,
)
from ._html_card import TERMS, card, general, page_titles, text_markup, use_words
from ._html_data import (
    across_data,
    data_buttons,
    files_answer,
    files_body,
    heatmap_data,
    inline_images,
    page_files,
    write_csv,
)
from ._html_drawings import Drawings, drawings
from ._html_enough import declared_targets, enough_details, precise_view
from ._html_fields import fields_body, fields_table, flagged_fields
from ._html_groups import groups_table
from ._html_heatmap import heatmap
from ._html_imaged import imaged_table
from ._html_maps import maps_body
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
from ._result_answers import ANSWERS_CSV
from ._sampling_unit import UNIT_KEY, no_field, with_sampling_unit
from ._source import verify_rows, verify_source, verify_tables
from ._unit_names import markup_in_unit_names, names_of
from ._unpaired_answer import split_folders_html, unpaired_html
from ._unshared_repeats import unshared_html
from ._whole_table import save_whole_table
from .answers import conditions, enough, fields, short
from .answers.conditions import ACROSS
from .answers.sections import SECTIONS
from .answers.words import Words
from .retrospective import Report

REPORT_FILE = "report.html"


@dataclass(frozen=True)
class _Built:
    """What the cards are made of: the report, its words, the tables, the figures' folder, what
    was drawn, the features in the page's order and the answers of the results."""

    result: Report
    words: Words
    objects: pd.DataFrame
    fovs: pd.DataFrame
    named: tuple[pd.DataFrame, pd.DataFrame]  # the same, conditions and repeats by their IDs
    figures: Path
    drawn: Drawings
    unnamed: bool | None  # _html_next.fields_next
    ranked: list[str]
    answers: Any  # ResultAnswers; None without a comparison

    @property
    def results(self) -> dict[str, Any]:
        """The results of the report."""
        return self.result.results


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
        drawn = drawings(result, objects, fovs, figures, TERMS.annotate)
        built = _Built(
            *(result, words, objects, fovs, paired_inputs(objects, fovs, result.setup)[:2]),
            *(figures, drawn, unnamed),
            *(_ranked(result), _answers(result)),
        )
        cards, icons = _cards(built, notes)
        save_tables(result, figures)
        files, images = page_files(staged, page_texts(result), [Path(p) for p in attach])
    said, more = files_answer(files, attach), files_body(files, _checked(built))
    cards["files"] = card("files", said, details=more)
    named = words.many, words.one
    shown = [inline_images(screen_named(card, *named), images) for card in cards.values()]
    how = TERMS.annotate(how_to_read(words, _said.conditions_of(result.results) > 0))
    drawer = glossary_drawer(how + "".join(shown), TERMS, lambda text: page_titles(text, words))
    ends = screen_named(drawer, *named), plotly_scripts(drawn.specs, bool(drawn.maps.markup))
    nav = navigation(list(cards), icons, words)
    # A sampling unit that is not a field of view is named in its own words, once, at the end.
    page = markup_in_unit_names(
        page_markup(title, nav, how, shown, files, (*ends, result.version)),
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
        "dataset": _maps_card,
        "populations": _groups_card,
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


def _imaged_card(built: _Built) -> Card:
    """What was measured; what was read in place of something missing is in Details."""
    # The folders paired, and the conditions named, under their IDs, each folder beside its ID.
    # A missing condition or repeat column read as one level, single (decision 82).
    # Unpaired: the folder names read as the repeat identity, said (owner decision 77.1).
    settings = built.result.settings or {}
    keys = (UNIT_KEY, "single_levels", "repeat_pairing", "folder_repeats")
    read = "".join(f"<p>{html.escape(settings[key])}</p>" for key in keys if settings.get(key))
    said = _said.imaged(built.words, built.results, built.result.setup).text
    table = imaged_table(*built.named, built.words)
    return card("overview", said, details=table + read), None


def _glance_card(built: _Built) -> Card:
    """ "In short": a row for each condition, what to check first and the next experiment."""
    words, results = built.words, built.results
    found = results.get("findings")
    listed = 0 if found is None or found.unknown else len(_said.finding_rows(found, words))
    odd = len({flag.field for flag in flagged_fields(built.result)[0]})
    checks = [short.first_line(listed, odd, len(_said.in_tables(built.words, results)))]
    if built.answers is None:
        checks.insert(0, _said.differ(words, results, built.result.setup).text)
        checks.append(_said.imaged_enough(words, results).text)
        table = ""
    else:
        held = conditions.groups(built.answers.table, built.ranked)
        table = glance_table(words, held, controls_of(built.answers.table))
    if following := _said.next_experiment(words, results).text:
        checks.append(short.ANSWERS["next"].format(next=following))
    after = "".join(f"<p>{html.escape(line)}</p>" for line in checks if line)
    return card("glance", view=table + after), None


def _notes_card(notes: Sequence[str]) -> Card:
    if not notes:
        return None
    return card("input-notes", view="".join(f"<p>{html.escape(n)}</p>" for n in notes)), None


def _images_card(built: _Built) -> Card:
    if not built.words.fields:
        return None
    said, status = _said.in_images(built.words, built.results)
    view, details = images_body(built.results.get("findings"), built.words)
    return card("before-compare", said, view, details, status=status), status


def _fields_card(built: _Built) -> Card:
    said, status = _said.in_measurements(built.words, built.result)
    tables = _said.in_tables(built.words, built.results)
    view, details = fields_body(built.result, tables, TERMS.annotate, built.unnamed)
    assumes = None if built.words.fields else fields.VALUES_ASSUME
    return card("inspect", said, view, details, status=status, assumes=assumes), status


def _maps_card(built: _Built) -> Card:
    maps = built.drawn.maps
    if not maps.markup:
        return None
    view, details = maps_body(built.result.setup, maps)
    return card("dataset", maps.answer, view, details), None


def _groups_card(built: _Built) -> Card:
    """The groups; how they were searched, their rules and the code that declares one in
    Details."""
    result = built.result
    view = groups_table(result, *built.named, built.words)
    details = _inside(result, "populations", detail="full")
    details += declare_group(result, built.fovs, built.objects) if view else ""
    return card(
        "populations", _said.in_groups(built.words, built.results).text, view, details
    ), None


def _new_kinds_card(built: _Built) -> Card:
    listed = _said.new_kinds(built.results)
    if listed is None or not built.words.fields:
        return None
    said = _said.in_new_kinds(built.words, built.results, len(listed)).text
    view = fields_table(listed, TERMS.annotate) if listed else ""
    return card("new-states", said, view, _inside(built.result, "inspect")), None


def _checked(built: _Built) -> str:
    """What was checked and the settings, for the card of the files."""
    result = built.result
    settings, document = result.settings or {}, result.document
    design = unpaired_code(settings), not no_field(settings.get(UNIT_KEY))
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
        f'<h3>What was checked, and the settings</h3><ul class="checked">{said}</ul>'
        f"<details><summary>Other settings</summary>{full}</details>"
    )


def _condition_extras(built: _Built) -> str:
    """“Do the conditions differ?” figures: the heatmap (its numbers as CSV), the best-ranked
    features."""
    result, folder, feature_blocks = built.result, built.figures, built.drawn.blocks
    conditions = []
    contrast = result.results.get("contrast")
    if contrast is not None and len(contrast.table):
        conditions = list(dict.fromkeys(contrast.table["condition"]))
    order, extra = ranking_note(result.discovery), ""
    grid = heatmap(
        result.discovery, conditions, result.setup.unit_word, order, built.drawn.clusters
    )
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
        extra += f"<h3>Compared across experiments</h3>{general(ACROSS)}"
        extra += text_markup("\n".join(across))
        extra += f'<p class="tools">{buttons}</p>' if buttons else ""
    # Every other table tested whole (owner, 2026-10-06), its data as CSV.
    if named := save_whole_table(result.results.get("whole_table"), folder):
        buttons = data_buttons([(f"figures/{named}", "The whole tables (CSV)")])
        extra += f'<p class="tools">{buttons}</p>'
    if feature_blocks:
        ranked = result.discovery is not None and len(result.discovery.top())
        title = "The best-ranked features" if ranked else "The main feature"
        extra += (
            f"<h3>{title}</h3>{'' if grid else order}"
            f'<div class="feature-grid">{"".join(feature_blocks)}</div>'
        )
    return extra


def _conditions_details(result: Report, rest: str, folder: Path) -> str:
    """The tests, one kind at a time (``_html_tabs``), then what they assume."""
    details = ""
    if rest.strip():
        details = "<h3>The tests</h3>" + tests_section(result, rest, text_markup, folder)
    full = result.document.sections["conditions"]
    assumed = page_assumptions(full, result.results.get("contrast"))
    if assumed.strip():
        details += text_markup(assumed)
    return details


def _conditions_card(built: _Built) -> Card:
    """The conditions, a line each, and the figures; the tests behind them in Details."""
    result, results, words = built.result, built.results, built.words
    table = None if built.answers is None else built.answers.table
    answer = ""
    if table is None:
        answer = _said.differ(words, results, result.setup).text
        view = ""
    else:
        view = lines(_said.by_condition(words, results, result.setup, built.ranked))
    said = _said.differ(words, results, result.setup)
    status = said.status
    contrast, unpaired = results.get("contrast"), results.get("unpaired")
    held = result.document
    rest = held.short.get("conditions", held.sections.get("conditions", ""))
    rest = _said.without_answer(rest, said.text)
    reading = "\n".join(readings_parts(contrast, indent=2)) if contrast is not None else ""
    if unpaired is not None:  # its own block, first (Spec ADR 0017)
        rest = rest.removeprefix(unpaired_parts(unpaired)).lstrip("\n")
    rest = rest.removeprefix(reading).lstrip("\n")
    details = unpaired_html(unpaired, built.figures) + split_folders_html(contrast)
    details += unshared_html(results.get("unshared"), built.figures)
    if "conditions" in held.sections:
        details += _conditions_details(result, rest, built.figures)
    view += _condition_extras(built)
    assumes = conditions.assumes(table)
    return card("conditions", answer, view, details, status=status, assumes=assumes), status


def _ranked(result: Report) -> list[str]:
    """The features in the order of the page: the clearest differences first."""
    discovery = getattr(result, "discovery", None)
    ranking = getattr(discovery, "ranking", None)
    first = [] if ranking is None or "feature" not in ranking else list(ranking["feature"])
    return [str(f) for f in dict.fromkeys([*first, *result.setup.columns])]


def _answers(result: Report) -> Any:
    """The answers for each feature and condition (``ResultAnswers``); None without any."""
    answers = result.results.get("answers")
    if answers is None or not len(answers.table):
        return None
    return replace(answers, table=with_table(answers.table, result.setup))


def _enough_card(built: _Built) -> Card:
    """ "Did I image enough?" of every result; without a comparison with a control, how precise
    each mean is."""
    result, words, answers = built.result, built.words, built.answers
    said, status = _said.imaged_enough(words, built.results)
    alone = general(enough.ALONE) if words.alone else ""
    details = enough_details(result, built.ranked, words)
    if wells := _inside(result, "unit", "profile"):
        details += f"<h3>How much the fields and the wells differ</h3>{wells}"
    if answers is None:
        view, more = precise_view(result, built.ranked, words), _inside(result, "enough")
        details = more + details
    else:
        held = conditions.groups(answers.table, built.ranked)
        kinds = [(g.name, enough.line(words, g.rows, _kind(g))) for g in held]
        said, view = "", lines(kinds) + enough_view(words, answers, built.ranked)
    view = f"{alone}{view}{declared_targets(result)}"
    return card("enough", said, view, TERMS.annotate(details), status=status), status


def _kind(group: conditions.Group) -> str:
    return "embedding" if group.whole else "feature"


def _plan_card(built: _Built) -> Card:
    """ "Is the difference from the control seen, and what should I add?", its numbers as CSV."""
    answers, result = built.answers, built.result
    if answers is None:
        return None
    saved = write_csv(answers.table, built.figures, ANSWERS_CSV)
    folds = fold_changes(result.discovery)
    view, details = plan_view(built.words, answers, built.ranked, folds)
    view = lines(_said.to_add(built.words, built.results)) + view
    view += f'<p class="tools">{data_buttons([(saved, "Data (CSV)")])}</p>'
    return card("plan", view=view, details=details), None


def _next_card(built: _Built) -> Card:
    """ "How should I plan the next experiment?": what each aim needs, then the code of optimise
    and live (``_html_plan``) in Details."""
    result, answers = built.result, built.results.get("answers")
    plan = plan_card(result, built.objects, built.fovs, TERMS.annotate)
    if built.unnamed is not None and result.settings.get("fovs_from_observations"):
        plan = list_fields([c for c in built.fovs.columns if c in built.objects.columns]) + plan
    view = "" if answers is None else next_table(built.words, answers.needs)
    return card("next", _said.next_experiment(built.words, built.results).text, view, plan), None


def _known_card(built: _Built) -> Card:
    setup, held = built.result.setup, _inside(built.result, "controls", detail="full")
    said = _said.known_effect(built.words, built.results, setup).text
    code = CONTROL_CODE if setup.positive is None and built.words.fields else ""
    return card("controls", said, details=code + held), None


def _inside(result: Report, *keys: str, detail: str = "short") -> str:
    """The text of the text report's sections ``keys``, for the Details of the section that
    answers them on the page."""
    held = result.document
    texts = [
        held.sections[k] if detail == "full" else held.short.get(k, held.sections[k])
        for k in keys
        if k in held.sections and held.inputs.get(k) != "not assessed"
    ]
    return "".join(map(text_markup, texts))


def _limits_card(built: _Built) -> Card:
    """What these data cannot tell, a line each; the notes and assumptions of the text report
    in Details."""
    document, mapped = built.result.document, bool(built.drawn.maps.markup)
    said, code = limits_lines(built.result.setup, built.words, built.fovs, mapped)
    full = text_markup(document.limits(()))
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
