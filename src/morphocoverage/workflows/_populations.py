"""“Are there distinct groups of cells?”, "Are there distinct groups of cells?" (private;
``retrospective``, ``_document``).

The groups are found on the cells of every condition pooled, on all the declared features
(``sampling_unit.populations``), and then each condition is asked whether it is enriched in one
(owner, 2026-10-02): per biological repeat, the share of its cells in the population against the
control's, on the log-odds scale (``enrichment_tests``: a small share is as steady there as a
large one, and a population reads like its complement), tested across the repeats by the paired
t-test; a main population, holding most cells, is listed but not tested, its share being all but
the complement of the others'; a repeat where the group is absent from both sides counts as no
change (owner, 2026-10-02). A declared rare label is matched to the group that holds it, and a
group most of whose cells carry it (``LABELLED``) is the label's own: its share is compared in “Do
the conditions differ?”, so it is not tested again here (owner, 2026-10-02). A cell whose label is
missing is unknown: out of both shares of the overlap (owner, 2026-10-05). Each group is a
candidate to validate on the images, given with the rule on the features that picks out its cells
(``sampling_unit._population_rule``). With other feature tables the groups are searched in each
space apart and merged (``_population_spaces``, owner 2026-10-06); the enrichment tests then run
on the merged list."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import pandas as pd

from .._style import table, wrap
from .._wording import count, listing, p_value, percent, percent_fine
from ..metadata import CONDITION_COLUMN, REPEAT_COLUMN
from ..sampling_unit._text_bank import section
from ..sampling_unit.contrast_repeats import MIN_REPEATS, TREND_REPEATS
from ..sampling_unit.populations import Populations, defined_by
from ..schema import observation_words, validate_input_tables
from ..statistics import ALPHA
from ._feature_space import table_columns
from ._population_context import (
    AGAINST_WORDS,
    NOT_NORMALISED,
    against_controls,
    by_evidence,
    compared_values,
    composition,
    few_valued,
    few_words,
    group_words,
)
from ._population_rule_words import RELATIVE, relative_rules, rule_cell, rule_words
from ._population_spaces import (
    described,
    found_words,
    populations_in_spaces,
    space_words,
    undescribed_line,
)
from ._population_tests import enrichment_tests, one_sided
from ._population_text_parts import (
    no_group_answer,
    population_assumptions,
    population_method,
    unpaired_lines,
)

if TYPE_CHECKING:
    from ..retrospective import MicroscopistReport
    from .setup import Setup

TEXT = section("populations")

# A group this labelled (the share of its cells carrying the declared rare label) is the
# label's own: compared as the label's share, never tested as a group too.
LABELLED = 0.9
# A condition that holds fewer of a group's observations than this, where fewer were expected too
# (at its control's shares): its result is shown with a warning, never left out.
MIN_EXPECTED = 5


@dataclass(frozen=True)
class PopulationsResult:
    """The populations, the enrichment tests (``None`` without a control or a second
    condition), the label's overlap and, by group, what it is against the conditions
    (``context``: ``one_image``, ``mostly`` one condition, ``few`` its rule's features with few
    values; ``_population_context``), with ``against`` when the groups are described against their
    compared controls and ``normalised`` when found on normalised values as the experiments
    differ (owner, 2026-10-06, audit 10)."""

    populations: Populations
    enrichment: pd.DataFrame | None  # one row per population and condition (enrichment_tests)
    label: pd.DataFrame | None  # population, held (of the labelled), purity
    control: Any
    context: dict[str, dict[str, Any]] = field(default_factory=dict)
    against: bool = False
    normalised: bool = False
    # Why the values could not be normalised to each own control, when they could not.
    not_normalised: str | None = None


def _context(row: dict[str, Any], marked: pd.DataFrame, several: bool) -> dict[str, Any]:
    """A group read against the conditions: all in one image, mostly one condition (only with
    several: one condition is every group's own, never its shift; decision 82) and a rule on
    few values."""
    mostly = composition(marked, row["population"]) if several else None
    return {"one_image": row["fields"] == 1, "mostly": mostly, "few": few_valued(row, marked)}


def marked_observations(
    populations: Populations, objects: pd.DataFrame, fovs: pd.DataFrame, setup: Setup
) -> pd.DataFrame:
    """The observations a space assessed, with one column per population: 1 in it, 0 not,
    missing unknown (what the enrichment tests and the shares per condition count)."""
    # The validated observations: group columns only in the FOV table are attached to them.
    # Embedding-only (no explainable feature, #649): the other tables' columns, all of them.
    columns = list(setup.columns) or table_columns(setup)
    data = validate_input_tables(objects, fovs=fovs, feature_cols=columns, **setup.common)
    # Each group known where its space assessed the cell: 1 in it, 0 not, missing unknown.
    shares = {name: populations.membership(name) for name in populations.names}
    marks = pd.DataFrame(shares).reindex(data.objects.index)
    complete = data.objects.loc[marks.notna().any(axis=1)]
    return complete.assign(**marks.loc[complete.index])


def populations_in_report(
    objects: pd.DataFrame, fovs: pd.DataFrame, setup: Setup, raw: pd.DataFrame | None = None
) -> PopulationsResult | None:
    """The populations and their enrichment (see the module), or ``None`` with fewer than
    two features. ``objects`` holds the values read (normalised with ``normalize``), ``raw``
    the values before, to name the observations left out for want of their own control
    (audit 8, seed 4)."""
    # Several experiments and no normalize: the values normalised to each own control.
    objects, read, found = compared_values(objects, fovs, setup, raw)
    # With other feature tables, in each space apart and merged (owner, 2026-10-06).
    populations = populations_in_spaces(objects, fovs, read, raw)
    if populations is None:
        return None
    if not populations.names:
        return PopulationsResult(populations, None, None, None, **found)
    marked = marked_observations(populations, objects, fovs, setup)
    control = (setup.single_control or {}).get(CONDITION_COLUMN)
    if setup.comparisons is not None:  # several controls: each condition against its own
        control = setup.comparisons
    enrichment = None
    several = CONDITION_COLUMN in marked and marked[CONDITION_COLUMN].nunique() > 1
    from ._shared import pooled_columns  # _shared imports the assembly, which imports this

    pooled = pooled_columns(marked, fovs, setup, [CONDITION_COLUMN, REPEAT_COLUMN])
    label = None
    if setup.rare_label is not None and setup.rare_label in marked:
        # A missing label is unknown, out of both shares (owner, 2026-10-05).
        known = marked[setup.rare_label].notna()
        flag = marked[setup.rare_label].where(known, False).astype(bool)
        rows = []
        for name in populations.names:
            inside = marked[name].eq(1) & known
            if flag.sum() and inside.sum():
                rows.append(
                    {
                        "population": name,
                        "held": float((flag & inside).sum() / flag.sum()),
                        "purity": float((flag & inside).sum() / inside.sum()),
                    }
                )
        label = pd.DataFrame(rows, columns=["population", "held", "purity"])
    if control is not None and several and not pooled:
        # The declared label's group is compared once, as the label's share (“Do the conditions
        # differ?”).
        own = set(labelled_populations(label))
        names = [name for name in tested_populations(populations) if name not in own]
        enrichment = enrichment_tests(marked, names, control)
    # Each group read against the conditions (audit 10): described against its compared
    # control, mostly one condition, a rule on few values; never by a feature that could not
    # be normalised with the others (``read``, #783).
    against = against_controls(populations.table, marked, read)
    context = {
        row["population"]: _context(row, marked, several)
        for row in populations.table.to_dict("records")
        if row["kind"] == "group"
    }
    return PopulationsResult(populations, enrichment, label, control, context, against, **found)


def labelled_populations(label: pd.DataFrame | None) -> list[str]:
    """The groups most of whose cells carry the declared rare label (``LABELLED``): the
    label's own, whose share “Do the features differ between conditions?” compares, so not tested
    again (owner, 2026-10-02)."""
    if label is None or not len(label):
        return []
    return [str(r.population) for r in label.itertuples() if r.purity >= LABELLED]


def tested_populations(populations: Populations) -> list[str]:
    """The populations and groups whose enrichment is tested: all but the main population,
    whose share is all but the complement of the others' (its test would repeat theirs)."""
    return populations.of_kind("group")


def _tests(result: PopulationsResult, name: str) -> pd.DataFrame:
    if result.enrichment is None or not len(result.enrichment):
        return pd.DataFrame()
    tests = result.enrichment
    return tests[tests["feature"] == name]


def none_apart(result: PopulationsResult) -> bool:
    """Whether the answer is that no group stands clearly apart (owner, 29 December 2026): the
    observations may be one cloud (``one_cloud``), and no group's share differs from the
    control's (p ≤ 0.05). A share that was not tested (no control, fewer than ``MIN_REPEATS``
    repeats, a condition not compared, the declared label's own group) can differ, so the
    groups are then only counted."""
    tests = result.enrichment
    if tests is None or not result.populations.settings.get("one_cloud"):
        return False
    names = tested_populations(result.populations)
    if not names or set(names) - set(tests["feature"]):
        return False
    if tests.attrs["unpaired"] or tests.attrs["undeclared"]:
        return False
    return bool((tests["p_paired"] > ALPHA).all())  # missing: not tested


def _side(row: Any) -> str:
    """``higher in 3 of 3``, ``lower in 2 of 3``, ``no change in 3 of 3``, or ``mixed (1
    higher, 1 lower, of 3)``."""
    n, higher, lower = int(row["repeats"]), int(row["higher"]), int(row["lower"])
    if higher == lower:
        if not higher:
            return f"no change in {n} of {n}"
        return f"mixed ({higher} higher, {lower} lower, of {n})"
    side = "higher" if row["higher"] > row["lower"] else "lower"
    return f"{side} in {max(row['higher'], row['lower'])} of {int(row['repeats'])}"


def _few(test: Any) -> bool:
    """Whether a result rests on too few of the condition's observations (``MIN_EXPECTED``)."""
    return max(test["found"], test["expected"]) < MIN_EXPECTED


def _versus(row: Any) -> str:
    """``6.6% vs 1.6% in day2``: the shares of the condition and of its control, in the middle
    repeat (``mean of day2 and day3``: of the two in the middle)."""
    if pd.isna(row["share"]) or pd.isna(row["control_share"]):
        return ""
    versus = f"{percent_fine(row['share'])} vs {percent_fine(row['control_share'])}"
    if int(row["repeats"]) < 2 or not row["middle"]:
        return versus
    one = int(row["repeats"]) % 2
    return f"{versus} in {row['middle']}" if one else f"{versus}, the mean of {row['middle']}"


def _most_different(tests: pd.DataFrame) -> Any:
    """The row of a group's ``tests`` with the largest difference of shares, then evidence."""
    ranked = by_evidence(tests)
    apart = (ranked["share"] - ranked["control_share"]).abs()
    return apart.idxmax() if apart.notna().any() else ranked.index[0]


def enriched(result: PopulationsResult, name: str, units: str = "cells") -> str:
    """``drugB: higher in 3 of 3, 7.1% vs 1.8% in day2, p 0.040`` for its most different condition
    (``_most_different``) and every other one with p ≤ 0.05, as ``_group_parts`` names them;
    ``, not tested`` below 3 repeats, ``, too few cells`` when few are expected, or ``–``."""
    if not len(tests := _tests(result, name)):
        return "–"
    first = _most_different(tests)
    others = tests.index[(tests["p_paired"] <= ALPHA) & (tests.index != first)]
    return "; ".join(_enriched_words(tests.loc[i], units) for i in [first, *others])


def _enriched_words(best: Any, units: str) -> str:
    """One condition of ``enriched``."""
    versus = _versus(best)
    p = f", p {p_value(best['p_paired'])}" if pd.notna(best["p_paired"]) else ""
    untested = ", not tested" if int(best["repeats"]) < MIN_REPEATS else ""
    few = f", too few {units}" if _few(best) else ""
    versus = f", {versus}" if versus else ""
    return f"{best['condition']}: {_side(best)}{versus}{p}{untested}{few}"


def trends(tests: pd.DataFrame) -> pd.Series:
    """The tests on one side of the control in every repeat, from ``TREND_REPEATS`` repeats:
    with fewer, every repeat goes one way without an effect too often (owner, 2026-10-06,
    audit 10, as the features' trend rule)."""
    return one_sided(tests) & (tests["repeats"] >= TREND_REPEATS)


def _shares_words(t: Any, units: str) -> str:
    """The shares, the p and the warning on few observations of one row of a group's tests."""
    p = f"p {p_value(t['p_paired'])}" if pd.notna(t["p_paired"]) else ""
    few = f"too few {units}" if _few(t) else ""
    return ", ".join(x for x in (_versus(t), p, few) if x)


# How the parts of a group start that the page's table says too (``enriched``).
_IN_THE_TABLE = ("more common in", "less common in", "most different share in")


def _group_parts(result: PopulationsResult, name: str, units: str) -> list[str]:
    """What “Are there distinct groups of cells?” says of a group's conditions: mostly one
    condition (its shift); each
    condition more or less common across repeats (exploratory); a trend from 6 repeats; "not
    tested" below 3 (owner, 2026-10-06, audit 10)."""
    what = group_words(result.context.get(name, {}), units)
    parts = [what] if what else []
    if result.context.get(name, {}).get("one_image"):
        return parts
    tests = _tests(result, name)
    if not len(tests):
        return parts
    trend, first = trends(tests), _most_different(tests)
    for index, t in tests.iterrows():
        side = "higher" if t["d"] > 0 else "lower"
        inside = _shares_words(t, units)
        if pd.notna(t["p_paired"]) and t["p_paired"] <= ALPHA:
            more = "more" if t["d"] > 0 else "less"
            parts.append(f"{more} common in {t['condition']} (exploratory; {inside})")
        elif bool(trend.loc[index]):
            parts.append(f"{t['condition']} {side} in every repeat, not significant ({inside})")
        elif int(t["repeats"]) < MIN_REPEATS and bool(one_sided(tests).loc[index]):
            both = "both repeats" if int(t["repeats"]) == 2 else f"{int(t['repeats'])} repeats"
            inside = f" ({inside})" if inside else ""
            parts.append(f"{t['condition']} {side} in {both}{inside}, not tested")
        elif index == first:
            parts.append(f"most different share in {_enriched_words(t, units)}")
    return parts


def _label_line(result: PopulationsResult, label: str, units: str) -> str | None:
    """Where the declared label's observations are."""
    if result.label is None or not len(result.label):
        return None
    best = result.label.sort_values("held", ascending=False).iloc[0]
    own = best["population"] in labelled_populations(result.label)
    if own:
        return TEXT.group["rare phenotype"].format(
            group=best["population"],
            label=label,
            many=units,
            purity=percent(best["purity"]),
            held=percent(best["held"]),
        )
    return TEXT.group["labelled"].format(
        many=units,
        label=label,
        held=percent(best["held"]),
        group=best["population"],
        purity=percent(best["purity"]),
    )


_KIND_WORDS = {"main": "main (the rest)", "group": "group"}


def one_image_groups(result: PopulationsResult) -> list[str]:
    """The groups whose cells all lie in one image, which can be the reason (owner,
    26 December 2026)."""
    return [name for name, said in result.context.items() if said.get("one_image")]


def _found_words(result: PopulationsResult) -> str:
    """``5 groups of cells (exploratory): 2 stand clearly apart, 1 less clearly, 2 all in one
    image``: the parts that hold a group."""
    pops, single = result.populations, one_image_groups(result)
    table = pops.table[pops.table["kind"].eq("group")]
    held = table[~table["population"].isin(single)]
    clear = int((held["purity"] >= pops.settings["purity"]).sum())
    parts = [f"{clear} stand{'s' * (clear == 1)} clearly apart"] if clear else []
    if less := len(held) - clear:
        none = f"{less} not clearly apart" if single or less == 1 else "none clearly apart"
        parts.append(f"{less} less clearly" if clear else none)
    if single:
        parts.append(f"{len(single)} {'each ' * (len(single) > 1)}all in one image")
    found = f"{count(len(table), 'group')} of {observation_words(pops.settings)[1]}"
    if len(table) == 1:
        parts = [parts[0].removeprefix("1 ").removeprefix("stands ")]
    return f"{found} (exploratory): {', '.join(parts)}"


def _shares_line(pops: Populations, units: str) -> str:
    """``P1 91%, P2 3.4%, G1 20%; 6% in none``: each one's share and the unassigned."""
    shares = ", ".join(f"{r.population} {percent_fine(r.share)}" for r in pops.table.itertuples())
    none = 1 - float(pops.table["share"].sum())
    return f"{shares}; {percent_fine(max(round(none, 9), 0.0))} of the {units} in none"


def populations_text(result: PopulationsResult, setup: Setup, unpaired: str | None = None) -> str:
    """The text of “Are there distinct groups of cells?”, indented for the report;
    ``unpaired``: why a declared control was not used (``control_unused``)."""
    pops = result.populations
    settings = pops.settings
    units = setup.unit_words
    method = population_method(result, setup)
    unfound = no_group_answer(method, pops, setup)
    if unfound is not None:
        return unfound
    lines = [wrap(f"{method}: {_found_words(result)} ({_shares_line(pops, units)}).", 2, hang=4)]
    relative = relative_rules(result, setup)
    lines.append(_groups_table(result, units, relative))
    if result.against:
        lines.append(wrap(AGAINST_WORDS.format(many=units, one=setup.unit_word), 4, hang=6))
    if undescribed_line(pops):
        lines.append(wrap(undescribed_line(pops), 4, hang=6))
    lines += _group_lines(result, units, relative)
    lines += unpaired_lines(result)
    if setup.rare_label is not None:
        line = _label_line(result, setup.rare_label, units)
        if line:
            lines.append(wrap(line, 4, hang=6))
    lines.append(population_assumptions(setup, settings, unpaired))
    return "\n".join(lines)


def _groups_table(result: PopulationsResult, units: str, relative: bool = False) -> str:
    """The table of the groups: each one's kind, size, definition, neighbours inside, rule,
    fields, repeats and its most different condition (where each was found with other
    feature tables); ``relative``: ``relative_rules``."""
    pops = result.populations
    control = result.control
    if isinstance(control, tuple):  # several controls: each condition against its own
        control = "its control"
    heading = f"most different (vs {control})" if control is not None else "most different"
    tested = set(tested_populations(pops))
    own = set(labelled_populations(result.label))
    rows = [_group_row(result, r, tested, own, units) for r in pops.table.itertuples()]
    columns = [
        "population",
        "kind",
        units,
        "defined by",
        "neighbours inside",
        TEXT.group["rule column"].format(relative=f"{RELATIVE}; " if relative else ""),
        "fields",
        "in largest field",
        "repeats",
        heading,
    ]
    if pops.settings.get("spaces"):  # where each was found (owner, 2026-10-06)
        for row, r in zip(rows, pops.table.itertuples(), strict=True):
            row.insert(3, listing([space_words(x) for x in r.found_in], 8))
        columns.insert(3, "found in")
    return table(rows, columns, indent=4)


def groups_details(result: PopulationsResult, setup: Setup, said: str) -> str:
    """``said``, the text report's answer, without what the page's table shows already
    (``_html_groups``): how many groups there are, their size, definition, fields and shares."""
    pops, relative = result.populations, relative_rules(result, setup)
    full = _groups_table(result, setup.unit_words, relative)
    if not pops.names or full not in said:
        return said
    columns, spaces = ["group", "neighbours inside", "in largest field"], []
    if pops.settings.get("spaces"):
        columns, spaces = [*columns, "found in"], [r.found_in for r in pops.table.itertuples()]
    rows = [
        [r.population, percent(r.purity) if pd.notna(r.purity) else "–", percent(r.largest_field)]
        for r in pops.table.itertuples()
    ]
    for row, found in zip(rows, spaces, strict=False):
        row.append(listing([space_words(x) for x in found], 8))
    method = wrap(f"{population_method(result, setup)}.", 2, hang=4)
    rest, units = said.partition(full)[2], setup.unit_words
    for line, short in zip(
        _group_lines(result, units, relative),
        _group_lines(result, units, relative, brief=True),
        strict=True,
    ):
        rest = rest.replace(f"{line}\n", f"{short}\n" if short else "")
    return "\n".join([method, table(rows, columns, indent=4)]) + rest


def _group_row(
    result: PopulationsResult, r: Any, tested: set[str], own: set[str], units: str
) -> list[Any]:
    """One group's row of the table; the declared label's own and the main population are
    not tested."""
    return [
        r.population,
        _KIND_WORDS.get(r.kind, r.kind),
        f"{r.observations} ({percent_fine(r.share)})",
        defined_by(r.defining[:2])
        or ("no rule" if r.kind == "group" and not described(r._asdict()) else "–"),
        percent(r.purity) if pd.notna(r.purity) else "–",
        rule_cell(r),
        r.fields,
        percent(r.largest_field),
        r.repeats,
        enriched(result, r.population, units)
        if r.population in tested and r.population not in own
        else TEXT.group["own label"]
        if r.population in own
        else "the rest (not tested)",
    ]


def _group_lines(
    result: PopulationsResult, units: str, relative: bool = False, brief: bool = False
) -> list[str]:
    """Every group with its rule, its conditions when there is a finding, a line each (``brief``:
    only what the page's table does not show, empty without any)."""
    pops = result.populations
    lines = []
    for name in pops.names:
        row = pops.table.set_index("population").loc[name]
        every = _group_parts(result, name, units)
        parts = [said for said in every if not (brief and said.startswith(_IN_THE_TABLE))]
        context = result.context.get(name, {})
        if context.get("few"):
            parts.append(few_words(context["few"], units))
        rule = rule_words(row, units, relative) if row["rule"] else ""
        if parts or rule:  # every group with its rule, its conditions when there is a finding
            what = (
                " and ".join(defined_by(row["defining"][:2]).split(", "))
                if described(row)
                else found_words(row, rule=False)
            )
            said = f": {'; '.join(parts)}." if parts else "."
            head = name if brief else f"{name}, {percent_fine(row['share'])} of {units}, {what}"
            lines.append(
                wrap(
                    f"- {head}{said}" + (f" {rule[:1].upper()}{rule[1:]}." if rule else ""),
                    4,
                    hang=6,
                )
            )
        elif every:
            lines.append("")
    return lines


def population_of(result: PopulationsResult | None, objects: pd.DataFrame) -> pd.Series | None:
    """Each observation's population (``None`` unassigned), for the maps."""
    if result is None or not result.populations.names:
        return None
    return result.populations.labels.reindex(objects.index)


def with_populations(
    document: MicroscopistReport,
    result: PopulationsResult | None,
    setup: Setup,
    unused: str | None = None,
) -> MicroscopistReport:
    """The report with the groups answered; ``unused``: why a declared control was left unused."""
    if result is None:
        return document
    from ._document import with_text  # the assembly imports this module

    text = populations_text(result, setup, unused)
    if result.not_normalised:  # said, never a silent fallback (audit 12)
        text += "\n" + wrap(f"{NOT_NORMALISED}: {result.not_normalised}.", 2, hang=4)
    plain = "\n".join(line.removeprefix("  ") for line in text.splitlines())
    return with_text(document, "populations", plain, short_text=text)
