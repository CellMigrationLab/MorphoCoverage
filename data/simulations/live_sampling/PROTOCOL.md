# Protocol: analysing while imaging

Written on 29 December 2026, before any run of this folder. It is not edited afterwards: departures are
listed in `README.md`. It is a development study. It changes nothing in the package and
is not part of the confirmatory benchmark ([validation](../../../docs/common/validation.md)).

**Seen before writing:** `results/tissue_stopping.csv` and `results/scout_policies.csv` (one sample of
tissue, no conditions), so the weakness of fields imaged side by side and of choosing by score was known.
Only running times of the stopping rules on random numbers were measured.

## The two questions

- **A. One field at a time.** Which rule says "enough" with the fewest fields, without being wrong?
- **B. Overview first.** From a scan at low resolution, which choice of fields, or of single cells, to
  image at high resolution describes the whole sample best with the fewest images?

## The simulated experiment (both modes)

Three biological repeats, a control and a treated condition, one well each: six wells. A well is the
benchmark's tissue (`decisions/tissue.py`): 24 x 24 possible fields, about 45 cells each. Its truth is the
mean over **all** its cells. Values are in SD of the cells, with a mean of 2, so 0.1 SD is 5% of the mean.

| In every scenario unless said | Value |
|---|---|
| Feature in patches three fields wide | 10% of the variance |
| Field-to-field differences besides | SD 0.15 |
| Cell density | uneven, in patches (log SD 0.5); cells of dense fields 0.1 SD higher per SD of density |
| Repeats, wells | SD 0.2 between repeats, 0.1 between wells |
| Rare phenotype | 1% of the cells, in patches; its cells 2 SD higher |
| True difference between the conditions | none |

| Mode | Scenario | What changes |
|---|---|---|
| A | `even` | no patches, no field differences, even density |
| A | `usual`, `usual_raster`, `usual_dispersed` | the table above; fields in random order, side by side, spread out |
| A | `strong` | patches hold 30% of the variance |
| A | `mixed` | every second well as `even`, the others as `strong` |
| A | `niche` | rare cells: 0.5% of all, in one region of 2% of the area |
| A | `wells_differ` | SD 0.3 between wells |
| A, B | `difference` | treated 0.4 SD higher |
| B | `seen`, `half_seen`, `not_seen` | correlation of the low-resolution features with the high-resolution ones 0.9, 0.5, 0 |
| B | `strong_seen` | as `strong`, correlation 0.9 |
| B | `niche_seen`, `niche_not_seen` | as `niche`, correlation 0.9, 0 |
| B | `artefact_seen`, `artefact_not_seen` | 5% of the fields look unusual for nothing; correlation 0.9, 0 |

Fields come in random order in every A scenario without another order in its name; `difference` in B has
correlation 0.9. The overview gives three features per cell: its appearance (follows the feature), a marker (follows
the rare phenotype) and the density of its field (always right). For a field, their averages.

## Methods

**A**, at most 60 fields a well, no "enough" before 5 fields, as in a live session:

- *simple*: a fixed number of fields (5, 10, ... 60); the order of the fields (random, side by side, spread out);
- *of the package*: the live default (precision per cell and per field, 5%), the same at 2.5%, the bootstrap of
  whole fields (95% half-width 0.1 SD), descriptor plateau and spread (0.1 SD), novelty (upper bound 25%), the rare
  plan and the rare incidence rule (a phenotype in 10% of fields, 95%), the live default with the rare plan;
- *of the benchmark*: the confidence sequence (issue 265), half-width 0.1 SD.

Not run: rules that count cells or area (a live session refuses them, or all fields are equal), and incidence coverage
(it needs a list of several states).

**B**, for 5, 10, 20 and 40 images, of fields or of single cells:

- random; evenly spread in space (equal parts of the area, one image in each);
- evenly spread over the low-resolution features, in two readings: *equal shares* (groups of equal size, one
  image in each) and *whole range* (each image as different as possible from the others, k-means++);
- what exists: farthest point in space (`dispersed_order`, fields only), and `decisions/scout.py` with one score, how
  unusual the field or cell looks: strata of the score, the most striking, and random and striking in turn.

## Measures

Per experiment, averaged over its six wells; then the mean over experiments, with its standard error.

| Measure | Meaning |
|---|---|
| images | fields (or cells) imaged; a well where the rule never stops counts 60 |
| error, bias | distance of the estimated mean from the truth, without and with its sign |
| wrong stop | the rule stopped and the mean is more than 0.1 SD off (B: the mean is more than 0.1 SD off) |
| shape error | mean distance of the 10%, 50% and 90% quantiles from the truth |
| rare missed | imaging ended without one cell of the rare phenotype |
| rare share | share of rare cells found, divided by the true share (1 is right) |
| difference claimed | paired t-test on the repeats, p at most 0.05; and the exploratory test on cells. Without a true difference it is a false claim, in `difference` a right one |

## What would make us prefer a method

**A.** Over the scenarios in random order without a true difference, each with the same weight:

1. wrong stops in at most 6% of wells (the benchmark's limit for this question), at the upper 95% bound;
2. at least one field fewer than the smallest **fixed number** that also meets 1.

For a rare phenotype, the same with "rare missed" at most 5%. If no rule meets both, none is preferred. Then
we report, for every rule, the fixed number with as many wrong stops, and the fields saved against it.

**B.** Against random with the same number of images, on the error of the mean at 10 and at 20 images:

1. smaller by more than 2 standard errors of the paired difference, averaged over the `seen` scenarios;
2. in no scenario larger by more than 2 standard errors **and** 10%;
3. bias at most 0.05 SD in every scenario, and a rare share between 0.8 and 1.25 on average.

A choice that finds the rare phenotype more often but fails 3 is reported as a way to **find**, not to **describe**.

## Runs

Short: 250 experiments a scenario, seed 0. Long: seeds 1 to 8, 250 experiments each, kept apart from the short run.
Nothing is tuned between them. A result in a simulation is not evidence about a real overview.
