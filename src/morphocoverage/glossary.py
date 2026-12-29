"""The glossary of the report: every test, rule and term it uses, in plain words, with the
papers they come from.

``GLOSSARY`` is a tuple of ``Term`` (``name``, ``meaning``, ``where`` in the report, the
``references``), grouped by ``section``. The HTML report prints it as its last section, and
``glossary_markdown()`` is ``docs/advanced/common/glossary.md`` (a test keeps the two the same). A
reference links to its DOI only where the DOI is established; methods of the lab without a paper are
named without a link.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from ._statistics_roles import (
    EVIDENCE_NOTE,
    EXPLORATORY_SCREEN,
    REPRODUCIBILITY_ROLE,
    UNPAIRED_EVIDENCE_NOTE,
    UNPAIRED_ROLE,
    comparing_observations_meaning,
)


@dataclass(frozen=True)
class Reference:
    """A paper or tool: how to cite it, and its link (``None`` when there is none to give)."""

    text: str
    url: str | None = None


@dataclass(frozen=True)
class Term:
    """One glossary entry."""

    section: str
    name: str
    meaning: str
    where: str
    references: tuple[Reference, ...] = ()


ZWEIFACH = Reference(
    "Zweifach A. Determining how many cells to average for statistical testing of microscopy "
    "experiments. J Cell Biol. 2024.",
    "https://doi.org/10.1083/jcb.202401074",
)
MARCOTTI = Reference("Marcotti et al. J Cell Sci. 2026.", "https://doi.org/10.1242/jcs.264367")
SUPERPLOTS = Reference(
    "Lord SJ, Velle KB, Mullins RD, Fritz-Laylin LK. SuperPlots: communicating reproducibility "
    "and variability in cell biology. J Cell Biol. 2020;219(6):e202001064.",
    "https://doi.org/10.1083/jcb.202001064",
)
PLOTSOFDATA = Reference(
    "Postma M, Goedhart J. PlotsOfData: a web app for visualizing data together with their "
    "summaries. PLoS Biol. 2019;17(3):e3000202.",
    "https://doi.org/10.1371/journal.pbio.3000202",
)
UMAP = Reference(
    "McInnes L, Healy J, Melville J. UMAP: Uniform Manifold Approximation and Projection for "
    "dimension reduction. arXiv:1802.03426. 2018.",
    "https://arxiv.org/abs/1802.03426",
)
COHEN = Reference("Cohen J. Statistical Power Analysis for the Behavioral Sciences. 2nd ed. 1988.")
PLOT_AND_STATS = Reference("Plot&Stats, the Cell Migration Lab's analysis notebook.")
LAB_PAPER = Reference(
    "CCT8 associates with the MYO10 motor domain and regulates filopodia and breast cancer cell "
    "invasion. J Cell Sci. 2026 (the lab datasets).",
    "https://doi.org/10.1242/jcs.265278",
)

# Why the field is what most answers count.
FIELD_COUNTED = (
    "the unit a microscopist acquires, and the unit most answers count, because cells of one "
    "field are not independent of each other."
)

GLOSSARY: tuple[Term, ...] = (
    Term(
        "Reading the report",
        "Status markers",
        "What each answer found: ✅ yes or a clear answer (a condition differs across "
        "repeats, enough was imaged, the data are clean); ⚠️ partly, not yet, a trend "
        "only, or something to look at; ❌ check the data first; ➖ no conclusion possible "
        "here (not assessed, one biological repeat, or no candidate group of cells passed the "
        "check). The word beside the marker says which.",
        "In short, every answer",
    ),
    Term(
        "Reading the report",
        "Assumptions",
        "What an answer rests on that these data cannot check (that the fields are "
        "a random sample of the well). Stated once, after the answer, in grey.",
        "Every answer",
    ),
    Term(
        "The design",
        "Field (FOV)",
        f"One imaged position of the stage: {FIELD_COUNTED}",
        "Everywhere",
    ),
    Term(
        "The design",
        "Biological repeat",
        "An independent experiment (often its date). The replicate that a conclusion about the "
        "conditions must hold across.",
        "Do the features differ between conditions?, the design scan",
    ),
    Term(
        "The design",
        "Sub-experiment",
        "The conditions that share their biological repeats and their control, as when a screen "
        "runs target by target, each with its own control.",
        "Do the features differ between conditions?",
    ),
    Term(
        "The design",
        "Unpaired design",
        "No biological repeat holds both a condition and its control, as when each condition "
        "comes from different patients (each patient a biological repeat, its cores the "
        "fields). A condition is tested across repeats only against the control of the same "
        "biological repeat, so the paired t-test cannot run: the answer names the design "
        "(W_REFERENCE_UNPAIRED) and gives the exploratory screen, each condition against the "
        "control over the whole table, which describes these data and confirms nothing. The "
        'setting design = "unpaired" declares such a design. The '
        "values per repeat may be reported, descriptive only. The cells and fields are never "
        "counted as replicates to confirm a difference.",
        "Do the features differ between conditions?, Any issues with your measurements?, the "
        "data check",
    ),
    Term(
        "The design",
        "Unpaired design, declared",
        'The setting design = "unpaired" declares that each condition comes from different '
        "biological repeats than its control. Each biological repeat counts once, by its mean, and "
        "Welch's t-test compares the means of the two sides; it needs at least 3 biological "
        "repeats on each side. The differences between individuals stay in the comparison, so it "
        "needs larger effects or more biological repeats than a paired test. A feature then "
        "differs between these biological repeats when the exploratory cell-level screen and "
        "Welch's t-test both give p ≤ 0.05, or Welch's t-test alone where too few values left "
        "the screen not run.",
        "Do the features differ between conditions?",
    ),
    Term(
        "The design",
        "Well (technical repeat)",
        "A well, dish or coverslip within a biological repeat (the data's technical_repeat "
        "column); never a biological repeat. Cells of one well share its conditions, so one well "
        "per condition in each repeat gives no within-repeat technical replication. 'single' in "
        "the data when there is one.",
        "The data, the plots (point shapes)",
    ),
    Term(
        "The design",
        "Pilot",
        "A dataset of one or two biological repeats. It gets every answer its design supports "
        "and advice for the next experiment, not a verdict across repeats.",
        "Do the features differ between conditions?, the plan",
    ),
    Term(
        "The design",
        "Normalised values",
        "Each value divided by the mean of the control of its own biological repeat, so a "
        "scale shared by a repeat (a staining or imaging batch) is removed. Needs the control "
        "mean to be above zero.",
        "Do the features differ between conditions?, the plots, the PCA and UMAP",
    ),
    Term(
        "Did I image enough?",
        "Mean-precision rule",
        "Stops once the mean of the readout is precise enough: its standard error at most a "
        "share of the mean you choose, e.g. 5% (its 95% interval is then about ±10%). 'Per "
        "cell' treats cells as independent; 'per field' uses field means.",
        "Did I image enough?",
        (ZWEIFACH,),
    ),
    Term(
        "Did I image enough?",
        "Mean-precision count check",
        "Whether the number of cells the mean-precision rule asks for still gives that "
        "precision when the cells come as whole fields, as they are acquired.",
        "Did I image enough?",
        (ZWEIFACH,),
    ),
    Term(
        "Did I image enough?",
        "JCS spread and plateau rules",
        "Stop once the mean, median, SD and IQR of a feature stabilise as cells are added "
        "(within a tolerance you choose, in the feature's units).",
        "Did I image enough?",
        (MARCOTTI,),
    ),
    Term(
        "Did I image enough?",
        "Held-back fields",
        "Fields set aside before a rule is replayed, so whether the rule stopped too early is "
        "judged on fields it never saw.",
        "How should I plan the next experiment?, the optimise workflow",
    ),
    Term(
        "Did I image enough?",
        "Resolved",
        "The 95% interval of the difference from the control, from the fields resampled as "
        "they were acquired, excludes zero: the difference shows within that repeat.",
        "Did I image enough?",
    ),
    Term(
        "Do the features differ between conditions?",
        "Cohen's d",
        "The difference of two means in units of their pooled standard deviation: 0.2 small, "
        "0.5 medium, 0.8 large by Cohen's convention. Sign: negative is lower than the "
        "control.",
        "Do the features differ between conditions?",
        (COHEN,),
    ),
    Term(
        "Do the features differ between conditions?",
        "Likely range (95%)",
        "How far the difference could move if other fields had been imaged: 95 of 100 such draws "
        "are inside it. When it leaves out 0 (0.2 to 0.9), the difference is seen; when it holds 0 "
        "(-0.3 to 0.9), it is not sure.",
        "Is the difference from the control seen, and what should I add?",
    ),
    Term(
        "Do the features differ between conditions?",
        "Log ratios",
        "The condition divided by its control in each repeat, on a scale where half (×0.5) and "
        "double (×2) are equally far from no change (×1).",
        "Do the features differ between conditions?",
    ),
    Term(
        "Do the features differ between conditions?",
        "Own control and comparison across experiments",
        "With several controls, each condition is compared with its own (own_control). Two "
        "conditions with different controls are compared after each is divided by its own control "
        "(across_normalised).",
        "Do the features differ between conditions?",
    ),
    Term(
        "Do the features differ between conditions?",
        "Cell-level randomization test",
        "Shuffles the condition labels over the cells of a condition and its control, as the "
        "Plot&Stats notebook does. It asks whether these wells differ, not whether the effect "
        "repeats: when the difference varies between repeats it gives p ≤ 0.05 more often "
        "than 5% with no real effect, and the report prints how often beside it. It is named "
        "after the declared observation unit: the patch-level test for patches.",
        "Do the features differ between conditions?",
        (PLOT_AND_STATS,),
    ),
    Term(
        "Do the features differ between conditions?",
        "Balanced test",
        "The cell-level test when the repeats hold different numbers of cells: each draw takes "
        "the same number from every repeat, so none weighs more; d is the median over 100 "
        "draws, and p comes from the labels shuffled within each repeat, one permutation test.",
        "Do the features differ between conditions?",
    ),
    Term(
        "Do the features differ between conditions?",
        "Sparse repeat",
        "A repeat with under a quarter of the median repeat's cells, or fewer than 5. The "
        "exploratory test then uses all cells, so the largest repeats count most, and a warning "
        "names the repeat.",
        "Do the features differ between conditions?, the design scan",
    ),
    Term(
        "Do the features differ between conditions?",
        "Paired t-test on the repeat means",
        "Each biological repeat's condition mean paired with its own control mean, the repeat "
        "as the replicate (as in SuperPlots). Keeps false positives at 5%, but with 3 repeats "
        "only large, consistent effects reach p ≤ 0.05. Given raw and on log ratios to the "
        "control (normalised).",
        "Do the features differ between conditions?: the test behind 'reproducible across "
        "repeats', the result "
        "to report",
        (SUPERPLOTS,),
    ),
    Term(
        "Do the features differ between conditions?",
        "Comparing cells",
        f"{comparing_observations_meaning()} The cell-level screen and the tests within "
        f"one repeat are {EXPLORATORY_SCREEN} for this reason, usable with one or two "
        f"repeats; the paired t-test on the repeat means {REPRODUCIBILITY_ROLE}. "
        f"{EVIDENCE_NOTE}",
        "Do the features differ between conditions?, the tests in its Details",
        (SUPERPLOTS,),
    ),
    Term(
        "Do the features differ between conditions?",
        "Sign-flip test",
        "A two-sided paired permutation test on the mean of the per-repeat differences: each "
        "difference keeps its magnitude while its sign is flipped under the null. The p is "
        "exact up to 16 repeats (every sign assignment enumerated) and Monte Carlo above "
        "(20,000 random assignments). Given only where its smallest p can reach 0.05 "
        "(from 6 repeats).",
        "Do the features differ between conditions?, full detail",
    ),
    Term(
        "Do the features differ between conditions?",
        "Many tests",
        "The p-values are not corrected for the number of tests made. Among many features, some "
        "candidates therefore arise by chance, more when the averages change between repeats. "
        "Reproducible across repeats is stricter: the difference must also hold across the "
        "repeats. A candidate that is not reproducible is to confirm in new repeats.",
        "Do the features differ between conditions?",
    ),
    Term(
        "Do the features differ between conditions?",
        "Candidate and reproducible across repeats",
        "A feature is a candidate when its exploratory cell-level screen has p ≤ 0.05 for a "
        "condition. Reproducible across repeats: a candidate whose paired t-test on the "
        "biological-repeat means also gives p ≤ 0.05, with n repeats (n is said beside it); "
        "with 3 repeats only large, consistent effects reach it. Both tests must pass; where "
        "too few values left the screen not run, the paired test decides alone. One repeat in the "
        "other direction does not forbid it: the report counts the repeats that go the same way. "
        "'p ≤ 0.05, but not a candidate' is a change consistent across the repeats that the "
        "screen does not tell from the spread between the observations. 'Same direction in every "
        "repeat, not significant', said from 6 repeats, is a "
        "consistent trend, not evidence of no effect; with fewer, every repeat goes the same "
        "way by chance too often (1 experiment in 4 with 3 repeats), so it reads 'not "
        "significant across repeats'. With 3 or more repeats that all "
        "give the same change the paired test has no variance to test with and gives no p: "
        "that reads 'not assessed across repeats', with the reason, never 'not "
        "significant'.",
        "Do the features differ between conditions?, the feature ranking",
    ),
    Term(
        "Do the features differ between conditions?",
        "Reagents of one target",
        "Two siRNAs (or other reagents) of one gene, named in the 'target' column: when both "
        "go the same way in every repeat, an off-target effect of one of them is less likely. "
        "Described, not tested.",
        "Do the features differ between conditions?",
        (LAB_PAPER,),
    ),
    Term(
        "Do the features differ between conditions?",
        "JCS effect size",
        "The treated mean minus the control mean over the control SD, from cells drawn as "
        "random cells and as whole fields.",
        "Do the features differ between conditions?, full detail",
        (MARCOTTI,),
    ),
    Term(
        "Figures",
        "PlotsOfData-style plot",
        "Every cell a point in its condition's colour, shaped by technical repeat; the "
        "biological repeats side by side; each repeat's median and the range that holds the "
        "middle half of its cells (quartiles): how the cells spread, not how sure the median "
        "is.",
        "The figures of 'Do the features differ between conditions?'",
        (PLOTSOFDATA, SUPERPLOTS),
    ),
    Term(
        "Figures",
        "PCA and loadings",
        "The two directions along which the standardised features vary most, each labelled "
        "with its share of the variance; an arrow shows how much a best-ranked feature weighs "
        "on each direction. Describes, does not test.",
        "Do the conditions look different overall?",
    ),
    Term(
        "Figures",
        "UMAP",
        "A map that keeps each cell's nearest neighbours close, so it can show groups that PCA "
        "mixes. Its axes have no units and distances between groups are not to scale. "
        "Describes, does not test; on raw values a separation can be a batch between repeats.",
        "Do the conditions look different overall?",
        (UMAP,),
    ),
    Term(
        "Figures",
        "Explainable features",
        "Measurements with a meaning of their own, such as an area or a brightness. The numbers of "
        "an image embedding have none alone, so they are read only together.",
        "Do the conditions look different overall?",
    ),
    Term(
        "Figures",
        "Image embedding (DINOv2)",
        "A long list of numbers that a trained computer model gives to each image of a cell. "
        "Cells that look alike have similar numbers. DINOv2 is one such model.",
        "Do the conditions look different overall?",
    ),
    Term(
        "Figures",
        "HDBSCAN",
        "The method that finds the groups: cells that lie close together, with fewer cells "
        "around them, are one group.",
        "Are there distinct groups of cells?",
    ),
    Term(
        "Figures",
        "Jaccard index",
        "How much two groups overlap: the cells in both, divided by the cells in at least one. 1: "
        "the same cells. 0: none in common.",
        "Are there distinct groups of cells?",
    ),
    Term(
        "Figures",
        "Shape features",
        "Solidity: 1 without dents, lower with dents or long arms. Form factor: 1 for a circle, "
        "lower for a long or rough outline. Eccentricity: 0 for a circle, near 1 for a line. Mass "
        "displacement: how far the bright part is from the middle of the outline.",
        "The names of the features",
    ),
    Term(
        "Figures",
        "Other feature tables and the combined map",
        "Features not read one by one, such as a deep-learning embedding, loaded as named "
        "tables beside the explainable features and never tested feature by feature: each is "
        "tested whole instead, its centre against its control's in every repeat. Each has "
        "its own map; in the combined map every table has the same weight, however many columns it "
        "has (each is divided by its first singular value). Under each map, the share of each "
        "cell's nearest neighbours in its biological repeat, outside its field, that have its "
        "condition, against chance: how far the conditions separate in that table; and within "
        "each condition, the share that have its repeat: how far the repeats do. Describes, "
        "does not test.",
        "Do the conditions look different overall?",
    ),
    Term(
        "The data",
        "Integrity checks",
        "Exact checks for accidents of image analysis: a field exported twice, rows pasted into "
        "another field, a change of units, a summary written twice. A finding is structure to "
        "inspect, not a judgement.",
        "Any issues with your images?, Any issues with your measurements?, the design scan",
    ),
    Term(
        "The data",
        "Unusual cells",
        "Cells far from those of their own control in the same repeat, on values relative to "
        "that control; exploratory, never an error or a new state.",
        "Did I image enough?",
    ),
    Term(
        "The data",
        "'Nothing new'",
        "Whether later fields still showed states earlier fields did not, by the definition "
        "of new declared in the setup; not the same as unusual cells.",
        "Did I image enough?",
    ),
    Term(
        "The data",
        "Positive control (representation)",
        "A condition known to differ, used to check that the features can see the phenotype "
        "at all before 'nothing new' is trusted.",
        "Would I see a known effect?",
    ),
    Term(
        "The data",
        "Between-field share",
        "The part of a feature's variance that lies between fields rather than between cells "
        "of one field: when it is large, more fields help more than more cells per field.",
        "Did I image enough?",
    ),
)


# A term a declared unpaired design names otherwise (owner, 16 Dec 2026): two groups of
# individuals measured once differ between these biological repeats, never "reproducible".
_UNPAIRED_NAMES = {
    "Candidate and reproducible across repeats": (
        "Candidate and differs between these biological repeats"
    ),
}


def _under_unpaired(term: Term) -> Term | None:
    """``term`` as a page of a declared unpaired design defines it; None for the term the
    design replaces (a paired run whose data pair nothing)."""
    if term.name == "Unpaired design":
        return None
    said = {
        "Candidate and reproducible across repeats": (
            "A feature is a candidate when its exploratory cell-level screen has p ≤ 0.05 for a "
            "condition. It differs between these biological repeats, in this unpaired design, "
            "when Welch's t-test on the biological-repeat means also gives p ≤ 0.05, with n "
            "biological repeats on each side (n is said beside it). The first finds candidates; "
            "the second says the mean differs between these biological repeats. A larger p is "
            "not evidence of no difference, and a comparison without a p reads 'not assessed', "
            "with the reason."
        ),
        "Comparing cells": term.meaning.replace(
            f"the paired t-test on the repeat means {REPRODUCIBILITY_ROLE}",
            f"Welch's t-test on the biological-repeat means {UNPAIRED_ROLE}",
        ).replace(EVIDENCE_NOTE, UNPAIRED_EVIDENCE_NOTE),
        "Paired t-test on the repeat means": (
            "Each biological repeat's condition mean paired with its own control mean. Not run "
            "here: the design is declared unpaired, so Welch's t-test compares the "
            "biological-repeat means of the two sides instead."
        ),
    }
    if term.name not in said:
        return term
    name = _UNPAIRED_NAMES.get(term.name, term.name)
    return replace(
        term, name=name, meaning=said[term.name], where="Do the features differ between conditions?"
    )


def glossary_terms(unpaired: bool = False, in_fields: bool = True) -> tuple[Term, ...]:
    """The glossary a page reads: with ``unpaired`` (a declared unpaired design), the terms
    defined by the paired t-test defined by Welch's; ``in_fields`` as for
    ``comparing_observations_meaning``."""
    terms = GLOSSARY
    if not in_fields:
        said = comparing_observations_meaning(), comparing_observations_meaning(in_fields=False)
        # Without a field there is no well either: the test asks about the rows' own things.
        # And the unit is not in a larger one (a lane in a lane).
        unit = f": {FIELD_COUNTED}", ". Most answers count these."
        asked = "whether these wells differ", "whether these cells differ"
        terms = tuple(
            replace(t, meaning=t.meaning.replace(*said).replace(*asked).replace(*unit))
            for t in terms
        )
    if not unpaired:
        return terms
    return tuple(said for term in terms if (said := _under_unpaired(term)) is not None)


# The words the report uses for each term, for its inline tooltips (``html_report``): a term
# not listed here is in the glossary only. Matched whole, ignoring case.
PHRASES: dict[str, tuple[str, ...]] = {
    "Many tests": ("not corrected for the number of tests",),
    "Biological repeat": ("biological repeat", "biological repeats"),
    "Well (technical repeat)": ("technical repeat", "technical repeats", "well", "wells"),
    "Pilot": ("pilot",),
    "Normalised values": ("normalised", "normalised values"),
    "Sub-experiment": ("sub-experiments", "its experiment", "each experiment"),
    "Mean-precision rule": ("mean-precision rule", "mean-precision rules"),
    "Mean-precision count check": ("mean-precision count rule", "mean-precision check"),
    "JCS spread and plateau rules": ("JCS spread", "JCS plateau"),
    "Held-back fields": ("held-back fields",),
    "Resolved": ("resolved",),
    "Cohen's d": ("Cohen's d",),
    "Cell-level randomization test": ("cell-level test", "cell-level gate", "cell-level"),
    "Balanced test": ("balanced",),
    "Sparse repeat": ("sparse",),
    "Paired t-test on the repeat means": ("paired t-test", "paired test", "paired t"),
    "Comparing cells": ("comparing cells",),
    "Sign-flip test": ("sign-flip test",),
    "Candidate and reproducible across repeats": (
        "reproducible across repeats",
        "candidate",
        "candidates",
    ),
    "Candidate and differs between these biological repeats": (
        "differs between these biological repeats",
        "candidate",
        "candidates",
    ),
    "Reagents of one target": ("reagents",),
    "JCS effect size": ("JCS effect size",),
    "PCA and loadings": ("PCA", "loadings"),
    "UMAP": ("UMAP",),
    "Likely range (95%)": ("likely range",),
    "Log ratios": ("log ratios",),
    "Own control and comparison across experiments": ("own_control", "across_normalised"),
    "Explainable features": ("explainable features", "explainable feature"),
    "Image embedding (DINOv2)": ("DINOv2", "image embedding", "embedding"),
    "HDBSCAN": ("HDBSCAN",),
    "Jaccard index": ("Jaccard index",),
    "Other feature tables and the combined map": (
        "other feature tables",
        "combined map",
        "combined space",
    ),
    "Integrity checks": ("integrity",),
    "Unusual cells": ("unusual",),
    "'Nothing new'": ("nothing new",),
    "Positive control (representation)": ("positive control",),
    "Between-field share": ("between fields",),
}


def slug(term: Term) -> str:
    """The anchor of ``term``'s entry in the HTML report (``g-mean-precision-rule``)."""
    return "g-" + "-".join("".join(c if c.isalnum() else " " for c in term.name.lower()).split())


def _reference_markdown(reference: Reference) -> str:
    return f"[{reference.text}]({reference.url})" if reference.url else reference.text


def glossary_markdown() -> str:
    """``docs/advanced/common/glossary.md``: the glossary by section."""
    lines = [
        "# Glossary",
        "",
        (
            "Every test, rule and term the report uses, in plain words, with where it appears "
            "and the papers it comes from. Generated from `morphocoverage.glossary` (the HTML "
            "report prints the same entries); edit them there."
        ),
    ]
    section = None
    for term in GLOSSARY:
        if term.section != section:
            section = term.section
            lines += ["", f"## {section}"]
        lines += ["", f"**{term.name}.** {term.meaning}", "", f"*Where:* {term.where}."]
        if term.references:
            refs = "; ".join(_reference_markdown(r) for r in term.references)
            lines.append(f"*See:* {refs}")
    return "\n".join(lines) + "\n"


__all__ = ["GLOSSARY", "PHRASES", "Reference", "Term", "glossary_markdown", "slug"]
