"""What to do next, after the answers of the HTML report that call for a look at the images
(private; ``html_report``; owner, 2026-10-02): the step that follows from what was found, with
the code to run it. Planning the next experiment, with ``optimise`` and ``live``, is the page's
last section (``_html_plan``, which reuses ``fov_counts``, ``_optimise_code`` and
``_repeats_line``).

- ``populations_next``: for a group (the most enriched, else the largest but the main one),
  validate it on its images (for example a few of its fields, with their counts), then,
  when it is rare and not mostly one condition, label it with its rule and declare it as the
  rare phenotype, so ``report`` says whether it was seen in enough fields (owner, 2026-10-06,
  audit 10).
- ``fields_next``: run the report again without the fields found to be artefacts.

The code reads ``result`` (the ``Report``), ``objects`` and ``fovs``, as named in the
Python examples of ``docs/advanced/report/running_a_report.md``.
"""

from __future__ import annotations

import html
from collections import Counter
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from .._identity import IdentityKey, identity_key, row_keys
from .._unpaired import UNPAIRED, features_to_watch, unpaired_plan
from .._unpaired_declared import declared_plan, declared_unpaired
from .._wording import count, listing, percent_fine, unpaired_code
from ..data_check import validate_input_tables
from ..metadata import MORPHOBRICKS_GROUP_COLUMNS, REPEAT_GROUP_COLUMN
from ..sampling_unit._discovery_ranking import none_screened
from ..sampling_unit.contrast_repeats import MIN_REPEATS
from ..sampling_unit.populations import traits
from ..schema import observation_words
from ._enough_targets import HELD_BACK
from ._population_context import RARE_SHARE, by_evidence, group_words
from ._population_rule_words import relative_rules, rule_words
from ._population_spaces import described, found_words
from ._populations import labelled_populations, one_image_groups, tested_populations
from ._rule_values import group_labels, labels_code

# The reservoir optimise holds back to judge each stop, as in docs/advanced/report/questions.md (one
# value with the fingerprint's answer, ``_enough_targets.HELD_BACK``).
RESERVOIR = HELD_BACK
# The fields named to open for a group.
FIELDS_SHOWN = 3
_COUNTS = (2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96)


def fov_counts(fovs: pd.DataFrame, group_cols: Sequence[str] | None = None) -> list[int]:
    """Up to 4 field counts optimise can replay: within the fields a well keeps once the
    reservoir is held back (its median well); empty when wells are too small to plan from.
    The wells are the analysis groups: ``group_cols`` (``Setup.group_cols``) when set, else
    the MorphoBricks group columns."""
    names = MORPHOBRICKS_GROUP_COLUMNS if group_cols is None else group_cols
    groups = [c for c in names if c in fovs]
    sizes = fovs.groupby(groups, dropna=False).size() if groups else pd.Series([len(fovs)])
    usable = int(np.floor(float(sizes.median()) * (1 - RESERVOIR)))
    counts = [c for c in _COUNTS if c <= usable]
    if len(counts) > 4:
        picks = np.linspace(0, len(counts) - 1, 4).round().astype(int)
        counts = [counts[i] for i in picks]
    return counts


def _block(steps: Sequence[tuple[str, str]]) -> str:
    """The "What to do next" box: each step's sentence and, when it has one, its code,
    folded (owner, 2026-10-02: the sentence says what to do, the code is there when wanted)."""
    parts = "".join(
        f"<p>{html.escape(line)}</p>"
        + (
            f"<details><summary>Show the code</summary><pre><code>{html.escape(code)}"
            "</code></pre></details>"
            if code
            else ""
        )
        for line, code in steps
    )
    return f'<div class="next"><h3>What to do next</h3>{parts}</div>'


# "Would I see a known effect?" without a positive control: what to do, and the code.
NO_CONTROL = (
    "<strong>Not tested: no positive control was given.</strong> Add a condition known to change "
    "the phenotype.</p><p>If one of your conditions is known to work, name it and run again. No "
    "new data are needed. The code is in Details."
)
CONTROL_CODE = """<p>Write the name of your condition and run:</p><pre><code>\
from dataclasses import replace
from morphocoverage.workflows import PositiveControl, default_novelty, html_report, report

known = {"condition": "NAME OF YOUR CONDITION"}
setup = replace(result.setup, novelty=default_novelty(result.setup.features),
                positive=PositiveControl(known, fovs_seen=10))
result = report(objects, fovs, setup, integrity=True)
html_report(result, objects, fovs, "report_with_positive_control")</code></pre>
<p>The new report says whether your condition is recognised.</p>"""


# The code runs in a notebook as it is; a script needs the guard, as it uses several processes.
_GUARD = '# In a script, run this under: if __name__ == "__main__":\n'


def _mean_tolerances(setup: Any) -> tuple[tuple[float, ...], str]:
    """The tolerances a mean goal plans for, and the code that declares them: the setup's,
    or the default when it declares no mean target (``tolerances=()``, the whole
    distribution; owner, 2026-10-06)."""
    if setup.tolerances:
        return tuple(setup.tolerances), ""
    from dataclasses import fields

    default = next(f.default for f in fields(setup) if f.name == "tolerances")
    return default, f", tolerances={default!r}"


def _optimise_code(
    feature: str, counts: list[int], readout: str | None = None, extra: str = ""
) -> str:
    """The code that plans the fields for the mean of ``feature`` (``extra``: more fields
    of the setup to replace, ``, tolerances=(0.05, 0.025)``)."""
    replaced = ("" if feature == readout else f", readout={feature!r}") + extra
    setup = f"setup = replace(result.setup{replaced})\n" if replaced else "setup = result.setup\n"
    return (
        _GUARD
        + ("from dataclasses import replace\n" if replaced else "")
        + "from morphocoverage.workflows import optimise\n\n"
        + setup
        + f"plan = optimise(objects, fovs, setup, fov_counts={counts}, "
        f"reservoir_fraction={RESERVOIR})\n"
        "print(plan.summary())"
    )


def _repeat_counts(discovery: Any) -> dict[Any, int]:
    tests = discovery.tests
    return {c: int(rows["repeats"].max()) for c, rows in tests.groupby("condition", sort=False)}


def _repeats_line(discovery: Any) -> str:
    """With fewer than MIN_REPEATS biological repeats: how many to plan. When only some
    conditions have so few, those are named (the others are planned in repeats)."""
    unit = observation_words(getattr(discovery, "settings", {}))[0]
    screened = not none_screened(discovery.tests)
    code = unpaired_code(getattr(discovery, "settings", None))
    if code == UNPAIRED:  # an unpaired design: no repeat group to declare (owner, 2026-12-12)
        return unpaired_plan(unit, screened)
    if declared_unpaired(code):
        return declared_plan(unit, screened)
    if code is not None:
        # The repeats are there, unpaired (owner decision 68): never "with 1 biological repeat".
        return (
            "The biological repeats could not be paired with the control "
            f"({code}), so no difference can be called reproducible across repeats: the "
            "paired t-test on the repeat means was skipped. Declare which folders are one "
            f"biological repeat (a '{REPEAT_GROUP_COLUMN}' column in the FOV table, the same "
            "value for a condition's folder and its control's) and run the report again."
            + features_to_watch(unit, screened)
        )
    counts = _repeat_counts(discovery)
    pilots = {c: n for c, n in counts.items() if n < MIN_REPEATS}
    if not pilots:
        return ""
    few = sorted(set(pilots.values()))
    have = " or ".join(str(n) for n in few)
    plural = "s" if few != [1] else ""
    named = "" if len(pilots) == len(counts) else f" for {listing([str(c) for c in pilots], 6)}"
    return (
        f"With {have} biological repeat{plural}{named}, no difference can be assessed for "
        "reproducibility across biological repeats: the test across repeats needs at least "
        f"{MIN_REPEATS}. Plan at least "
        f"{MIN_REPEATS} (more for small effects), each with its own control."
        + features_to_watch(unit, screened)
    )


def pilot_conditions(discovery: Any) -> set[IdentityKey]:
    """The conditions with fewer than MIN_REPEATS biological repeats holding the control."""
    if discovery is None or discovery.tests is None or not len(discovery.tests):
        return set()
    return {identity_key(c) for c, n in _repeat_counts(discovery).items() if n < MIN_REPEATS}


def _chosen_population(populations: Any) -> Any | None:
    """The group to follow: the most consistently enriched, else the largest (never the main
    population, nor a group all in one image: not a result); its row of the table."""
    table = populations.populations.table
    single = one_image_groups(populations)
    tested = [n for n in tested_populations(populations.populations) if n not in single]
    if not tested:
        return None
    name = tested[0]
    enrichment = populations.enrichment
    if enrichment is not None and len(enrichment) and "q_paired" in enrichment:
        # The smallest q, then the largest effect (audit 10).
        rows = by_evidence(enrichment[enrichment["feature"].isin(tested)])
        if len(rows):
            name = str(rows["feature"].iloc[0])
    return table.set_index("population").loc[name].rename(name)


def _labelled(populations: Any, name: str, label: str | None) -> bool:
    """Whether ``name`` is the declared rare label's population (most of it labelled)."""
    overlap = getattr(populations, "label", None)
    return bool(label) and name in labelled_populations(overlap)


def _group_fields(
    result: Any, populations: Any, objects: pd.DataFrame | None, fovs: pd.DataFrame, name: str
) -> list[tuple[str, int]]:
    """Fields holding the group's cells, the most first (at most ``FIELDS_SHOWN``), each
    with its count of them, named by their FOV key, to open."""
    features = populations.populations.settings.get("features") or []
    if objects is None or not features:
        return []
    data = validate_input_tables(
        objects, fovs=fovs, feature_cols=features[:1], **result.setup.common
    )
    key = [c for c in data.fov_key if c in data.objects]
    inside = populations.populations.membership(name).reindex(data.objects.index)
    mine = data.objects.loc[inside.eq(1).to_numpy(), key]
    held = Counter(row_keys(mine, key))  # counted by the typed key: field 1 is not field "1"
    return [
        (" · ".join(text for text, _ in field), count)
        for field, count in held.most_common(FIELDS_SHOWN)
    ]


# A group in this many fields or fewer can be an effect of these fields.
FEW_FIELDS = 3


def not_rare(populations: Any, name: str, share: float, units: str) -> str:
    """Why a group is not suggested as the rare phenotype, or empty: all in one image,
    mostly one condition (its shift), or more than ``RARE_SHARE`` of the cells (owner,
    2026-10-06, audit 10, A13)."""
    what = group_words((getattr(populations, "context", {}) or {}).get(name, {}), units)
    if what:
        return f"It is {what}, so it is not a rare phenotype to declare."
    if share > RARE_SHARE:
        return (
            f"It holds {percent_fine(share)} of the {units}, more than "
            f"{percent_fine(RARE_SHARE)}: not a rare phenotype to declare."
        )
    return ""


def populations_next(result: Any, fovs: pd.DataFrame, objects: pd.DataFrame | None = None) -> str:
    """What to do after "Are there distinct groups of cells?": validate the group on
    its images, then label it with its rule and study it as the rare phenotype; empty
    without a group."""
    populations = (getattr(result, "results", {}) or {}).get("populations")
    row = _chosen_population(populations) if populations is not None else None
    if row is None:
        return ""
    name, share = str(row.name), float(row["share"])
    label = result.setup.rare_label
    units = result.setup.unit_words
    if _labelled(populations, name, label):
        line = (
            f"Nothing to declare again for {name}: the label {label} already marks its "
            f"{units}, and “Did I image enough?” says whether they were seen in enough fields."
        )
        return _block([(line, "")])
    fields = _group_fields(result, populations, objects, fovs, name)
    # A group only another feature table found has no rule in the explainable features.
    what = traits(row["defining"][:2]) if described(row) else found_words(row)
    validate = (
        f"First validate {name} ({percent_fine(share)} of the {units}; "
        f"{what}): open the images of its fields{_where(result, row, fields)}; check "
        f"that its {units} are one state, not the end of a gradient or an artefact."
    )
    if 1 < int(row["fields"]) <= FEW_FIELDS:
        validate += (
            f" {name} is in {int(row['fields'])} fields only: it can be an effect of these fields."
        )
    why_not = not_rare(populations, name, share, units)
    if why_not:  # a whole condition, or not rare: never suggested as the rare phenotype
        return _block([(f"{validate} {why_not}", "")])
    study = _study(rule_words(row, units, relative_rules(populations, result.setup)), units)
    phenotype = f"{name}: {what}" if described(row) else name
    by_position = bool(result.settings.get("rows_by_position"))
    if row["rule"]:
        labels = None
        if objects is not None:  # the share of cells the rule labels, else the cluster's
            labels = group_labels(result, objects, fovs, row["rule_terms"])
            share = float(labels.mean())
        labelled = labels_code(result, name, row["rule_terms"], labels)
    else:
        labelled = _membership_code(name, by_position)
    code = _declare_code(labelled, name, share, phenotype)
    return _block([(validate, ""), (study, code.rstrip("\n"))])


def _where(result: Any, row: pd.Series, fields: list[tuple[str, int]]) -> str:
    """A few of the group's fields, with their counts: not "most of its cells" (audit 10,
    A13); empty without."""
    units = result.setup.unit_words
    cells = int(row["observations"])
    shown = sum(held for _, held in fields)
    return (
        f", for example {listing([f for f, _ in fields], FIELDS_SHOWN)} ({shown} of its "
        f"{count(cells, result.setup.unit_word, units)})"
        if fields
        else ""
    )


def _study(rule: str, units: str) -> str:
    """How to study a validated group: label its cells (with its ``rule`` when it has one)
    and declare it as the rare phenotype."""
    if rule:
        return (
            f"If it is, label its {units} with its rule, {rule}, and declare it as the rare "
            "phenotype: the report then says in “Did I image enough?” whether it was seen in "
            "enough fields of every well. The rule labels new acquisitions the same way; adjust "
            "its thresholds after looking at the images."
        )
    return (
        f"If it is, label its {units} (the clustering's labels) and declare it as the "
        "rare phenotype: the report then says in “Did I image enough?” whether it was seen in "
        "enough fields of every well."
    )


def _membership_code(name: str, by_position: bool) -> str:
    """The code that labels the group's cells with the clustering's labels, found by row
    label: the position, when those of the user's table repeat (``by_position``; #480)."""
    return (
        ("objects = objects.reset_index(drop=True)\n" if by_position else "")
        + 'found = result.results["populations"].populations\n'
        f"objects[{name!r}] = found.membership({name!r}).reindex(objects.index).eq(1)\n"
    )


def _declare_code(labelled: str, name: str, share: float, phenotype: str) -> str:
    """The code that labels the group's cells (``labelled``) and declares it as the rare
    phenotype."""
    return (
        _GUARD + "from dataclasses import replace\n"
        "from morphocoverage import RareTarget\n"
        "from morphocoverage.workflows import report\n\n" + labelled + "setup = replace(\n"
        "    result.setup,\n"
        f"    rare=RareTarget(object_prevalence={round(share, 4)}, detection_probability=0.95,\n"
        f"                    min_fov_occurrences=3, phenotype={phenotype!r}),\n"
        f"    rare_label={name!r},\n"
        ")\n"
        "result = report(objects, fovs, setup)\n"
    )


def fields_value(value: Any) -> Any:
    """One identity value as the Python value its code line writes: text, a whole number, a real
    number or a boolean (numpy scalars as the values they hold), or a date (a repeat column read
    as dates, #338); anything else cannot be written as code without changing its type, so it is
    refused."""
    if isinstance(value, np.datetime64):
        value = pd.Timestamp(value)
    value = value.item() if hasattr(value, "item") else value
    if isinstance(value, str | int | float | bool | pd.Timestamp):
        return value
    raise TypeError(f"a field identity of type {type(value).__name__} cannot be written as code")


def _written(field: Sequence[Any]) -> str:
    """A field's identity as the code writes it: a tuple, a date as ``pd.Timestamp(...)``."""
    values = [f"pd.{v!r}" if isinstance(v, pd.Timestamp) else repr(v) for v in field]
    return f"({', '.join(values)}{',' if len(values) == 1 else ''})"


# The rows named as the report names them when no field was recorded (``_sampling_unit``).
_NAME_ROWS = (
    "# No field was recorded: each row is named, as the report named it.\n"
    'objects = objects.assign(position_id=[f"row {i + 1}" for i in range(len(objects))])\n'
)


def fields_next(
    fields: Sequence[Sequence[Any]], key: Sequence[str], unnamed: bool | None = None
) -> str:
    """What to do after "Which fields have unusual measurements?": once the images confirm
    a field is an artefact,
    the report again without it (``fields``: the flagged fields' values of ``key``, the
    field's identity, one copy of each pair the integrity checks name). The code lists them
    all commented out, to uncomment the line of each one the images show to be an artefact:
    removing a field is opt-in (owner, 2026-10-06, audit 10), and the new states, listed
    apart, are never among them. ``unnamed``: ``None`` when the report was given a FOV
    table; without one the code reads none, and names the rows as the report did (``True``)
    unless the table names its fields (``False``)."""
    if not fields or not key:
        return ""
    shown = list(dict.fromkeys(tuple(fields_value(v) for v in field) for field in fields))
    listed = "".join(f"    # {_written(f)},\n" for f in shown)
    fovs, kept = "None", _NAME_ROWS if unnamed else ""
    if unnamed is None:
        fovs, kept = "fovs[keep]", "keep = ~pd.MultiIndex.from_frame(fovs[key]).isin(artefacts)\n"
    code = (
        _GUARD + "import pandas as pd\n"
        "from morphocoverage.workflows import report\n\n"
        f"key = {list(key)!r}\n"
        "# Every field flagged above (one copy of each pair), commented out: uncomment the\n"
        "# line of each field the images show to be an artefact.\n"
        f"artefacts = [\n{listed}]\n"
        "# Matched on the typed values: 1 and '1' are two fields.\n"
        f"{kept}inside = pd.MultiIndex.from_frame(objects[key]).isin(artefacts)\n"
        f"result = report(objects[~inside], {fovs}, "
        "result.setup, integrity=True)"
    )
    line = (
        "Open the images of the fields above: keep those that show biology. If you confirm "
        "that some should be excluded (out of focus, debris, a field exported twice), "
        "uncomment them in the code below and run the report again without them."
    )
    return _block([(line, code)])


def list_fields(columns: Sequence[str]) -> str:
    """Before the plan of a report given no FOV table: its code needs one, from ``columns`` of
    the observations when the fields imaged were not listed."""
    code = (
        "from morphocoverage.schema import fov_table_from_observations\n\n"
        f"fovs = fov_table_from_observations(objects, {list(columns)!r})"
    )
    return (
        "<p>The report was given no list of the fields, and the plan needs one: a table with a "
        "row per field imaged, the empty ones too. If you have none, make it from the "
        "observations first. The empty fields are then left out, so the plan counts too few.</p>"
        f"<pre><code>{html.escape(code)}</code></pre>"
    )
