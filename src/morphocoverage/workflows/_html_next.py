"""What to do next, after the answers of the HTML report that call for a look at the images
(private; ``html_report``; owner, 2026-10-02): the step that follows from what was found, with
the code to run it. Planning the next experiment, with ``optimise`` and ``live``, is the page's
last section (``_html_plan``, which reuses ``fov_counts``, ``_optimise_code`` and
``_repeats_line``).

- ``declare_group``: for a rare group (the most enriched, else the largest but the main one), the
  code that labels it with its rule and declares it as the rare phenotype, so ``report`` says
  whether it was seen in enough fields (owner, 2026-10-06, audit 10).
- ``fields_next``: run the report again without the fields found to be artefacts.

The code reads ``result`` (the ``Report``), ``objects`` and ``fovs``, as named in the
Python examples of ``docs/advanced/report/running_a_report.md``.
"""

from __future__ import annotations

import html
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from .._identity import IdentityKey, identity_key
from .._unpaired import UNPAIRED, features_to_watch, unpaired_plan
from .._unpaired_declared import declared_plan, declared_unpaired
from .._wording import listing, unpaired_code
from ..metadata import MORPHOBRICKS_GROUP_COLUMNS, REPEAT_GROUP_COLUMN
from ..sampling_unit._discovery_ranking import none_screened
from ..sampling_unit.contrast_repeats import MIN_REPEATS
from ..sampling_unit.populations import traits
from ..sampling_unit.result_rules import RARE_CHANCE, RARE_FIELDS
from ..schema import observation_words
from ._enough_targets import HELD_BACK
from ._population_context import RARE_SHARE, by_evidence
from ._population_spaces import described
from ._populations import labelled_populations, one_image_groups, tested_populations
from ._rule_values import group_labels, labels_code

# The reservoir optimise holds back to judge each stop, as in docs/advanced/report/questions.md (one
# value with the fingerprint's answer, ``_enough_targets.HELD_BACK``).
RESERVOIR = HELD_BACK
# Above the code that declares a group.
DECLARE = (
    "Is {name} one real state on its images? Then declare it as your rare phenotype: the next "
    "report says whether it was seen in enough fields."
)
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


CONTROL_CODE = """<p>Write the name of your condition and run:</p><pre><code>\
from dataclasses import replace
from morphocoverage.workflows import PositiveControl, default_novelty, html_report, report

known = {"condition": "NAME OF YOUR CONDITION"}
setup = replace(result.setup, novelty=default_novelty(result.setup.features),
                positive=PositiveControl(known, fovs_seen=10))
result = report(objects, fovs, setup, integrity=True)
html_report(result, objects, fovs, "report_with_positive_control")</code></pre>"""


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


def _chosen_population(populations: Any, ruled: bool = False) -> Any | None:
    """The group to follow: the most consistently enriched, else the largest (never the main
    population, nor a group all in one image: not a result); its row of the table. ``ruled``:
    among the groups with a rule, which the cells of other images can be labelled with."""
    table = populations.populations.table
    single = one_image_groups(populations)
    tested = [n for n in tested_populations(populations.populations) if n not in single]
    if ruled:
        rules = table.set_index("population")["rule"]
        tested = [name for name in tested if rules[name]]
    if not tested:
        return None
    name = tested[0]
    enrichment = populations.enrichment
    if enrichment is not None and len(enrichment):
        # The smallest p, then the largest effect (audit 10).
        rows = by_evidence(enrichment[enrichment["feature"].isin(tested)])
        if len(rows):
            name = str(rows["feature"].iloc[0])
    return table.set_index("population").loc[name].rename(name)


def _labelled(populations: Any, name: str, label: str | None) -> bool:
    """Whether ``name`` is the declared rare label's population (most of it labelled)."""
    overlap = getattr(populations, "label", None)
    return bool(label) and name in labelled_populations(overlap)


def _shift(populations: Any, name: str, share: float) -> bool:
    """Whether a group is no rare phenotype to declare: all in one image, mostly one condition
    (its shift), or more than ``RARE_SHARE`` of the cells (owner, 2026-10-06, audit 10, A13)."""
    held = (getattr(populations, "context", {}) or {}).get(name, {})
    return bool(held.get("one_image") or held.get("mostly") or share > RARE_SHARE)


def declare_group(result: Any, fovs: pd.DataFrame, objects: pd.DataFrame) -> str:
    """The code that declares a group as the rare phenotype; empty without a rare group, or when
    it is the declared label's already."""
    populations = (getattr(result, "results", {}) or {}).get("populations")
    row = _chosen_population(populations) if populations is not None else None
    if row is None:
        return ""
    name, share = str(row.name), float(row["share"])
    named = _labelled(populations, name, result.setup.rare_label)
    if named or _shift(populations, name, share):
        return ""
    # A group only another feature table found has no rule in the explainable features.
    phenotype = f"{name}: {traits(row['defining'][:2])}" if described(row) else name
    if row["rule"]:
        # The share of cells that the rule labels, else the cluster's.
        labels = group_labels(result, objects, fovs, row["rule_terms"])
        share = float(labels.mean())
        labelled = labels_code(result, name, row["rule_terms"], labels)
    else:
        labelled = _membership_code(name, bool(result.settings.get("rows_by_position")))
    code = _declare_code(labelled, name, share, phenotype)
    return _block([(DECLARE.format(name=name), code.rstrip("\n"))])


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
        f"    rare=RareTarget(object_prevalence={round(share, 4)}, "
        f"detection_probability={RARE_CHANCE},\n"
        f"                    min_fov_occurrences={RARE_FIELDS}, phenotype={phenotype!r}),\n"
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
    """What to do after "Any issues with your measurements?": once the images confirm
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
        "# line of each field that you want to leave out.\n"
        f"artefacts = [\n{listed}]\n"
        "# Matched on the typed values: 1 and '1' are two fields.\n"
        f"{kept}inside = pd.MultiIndex.from_frame(objects[key]).isin(artefacts)\n"
        f"result = report(objects[~inside], {fovs}, "
        "result.setup, integrity=True)"
    )
    line = (
        "The report without the fields that you choose: uncomment them in the code and run it. "
        "Compare the two reports before you decide."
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
