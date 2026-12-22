# Plan: choosing feature-extraction settings automatically

Fixed on 22 December 2026, before any score was computed. It is not changed afterwards: deviations
are listed in `REPORT.md`. This is a study for the owner's choice (issue #606). It changes nothing in
the package and is not the confirmatory run of module P11.

**Seen before writing:** the code of the three scores, the headline of fiberfeatures' draft PR 363
(one repeat, 15 trials: scores B and C did not beat shuffled conditions, A did, barely), and the
size and columns of the public files. No score had been computed on them.

**Words.** A *setting* is one way to extract features; a *trial* is one setting scored. The cell is
the measurement, the field the sampling, the biological repeat the evidence of reproducibility. All
scores are read within a repeat. A search result is exploratory.

## 1. Scores compared

| Name | What it reads | Source |
|---|---|---|
| `neighbour`, `energy`, `whole_table` | the package's three, called as they are | `score_parameter_trial` |
| `map` | mean average precision: does a field's average rank fields of its own condition before control fields of the same repeat? Rescaled so chance is 0 | `copairs` (BSD-3), used for Cell Painting |
| `classifier` | shrinkage LDA, each condition against the control, trained on the other repeats and tested on the held-out one (each repeat centred on its own control); 2 AUC - 1. With one repeat, held-out fields | scikit-learn (BSD-3) |

**Geometry.** Named features: each column standardised, as today. Embeddings: every score with
(1) `column`, as today; (2) `raw`; (3) `l2`, each cell's vector to length 1; (4) `global`, one scale
for the whole table; (5) `white`, PCA whitening fitted on control cells only. `whole_table` gets
(2)-(5) from the same projection without its per-column scaling.

**Several conditions.** Each score gives one value per condition against the control. Trials are
ranked by the mean, and separately by the worst condition (today's default).

## 2. Data

**Simulations (the truth is known).** Cells have a hidden biology (8 dimensions), fields, wells and
repeats vary, and a setting (4 parameters that matter, 2 that do not) decides how much biology,
brightness, cell density and noise the features carry. All settings see the same cells. The truth of
a setting is how well an ideal reader could separate each condition from the control on biology alone
(`2 Phi(D/2) - 1`, D the Mahalanobis distance), averaged over the conditions. Named features: 30
columns, unequal units, some skewed. Embeddings: 128 dimensions, unequal axes, rotated.

Base design: 3 repeats, control + 3 conditions, 6 fields, 40 cells a field. Scenarios: **clean**;
**null** (no difference); **batch** (null, large shift between repeats); **split** (null, each
condition on its own plate within the repeat); **brightness** (varies between wells); **density**
(conditions differ in cell density, which some settings read); **cell loss** (settings lose 0-80% of
the cells, same truth); **hard one** (one hard condition among four easy); **subgroup** (only a
quarter of the cells respond).

**Real data.** Cell Painting Gallery (CC0), `cpg0016-jump`, `source_4`: one plate of the same layout
from each of 8 batches (separate weeks, used as repeats). Wells: the consortium's 8 positive-control
compounds, one well each; 4 DMSO wells as the control; 4 other DMSO wells as false "conditions".
9 fields a well, at most 40 cells a field, drawn once. For the same wells: CellProfiler features and two
embeddings (EfficientNet, 1,280 numbers per channel; CPCNN). Settings: for named features, 150 random
choices of compartment, feature families, texture scale, channels, and cells at the image edge kept
or not; for embeddings, network x channels x edge cells. These choose among features already
measured; re-running a segmentation is out of reach here.

12 random splits: 3 repeats and 6 fields a well for the search; the other 5 repeats are never seen by
the search. A setting's reference value there is the average rank of three readings: `classifier`,
`map` and `neighbour`. A score is judged **without the reading of its own family**.

## 3. What is measured

- **Regret** (main measure): (best truth - truth of the chosen setting) / (best truth - mean truth of
  all settings). 0 is the best possible choice, 1 is a random pick. 24 settings a dataset, 40 datasets
  a scenario.
- **Fooled**: regret added by a trap, against `clean`; and, without any biology, how much a trap lifts
  the best score, in SDs of the best score under `null`.
- **Size bias**: change of the score with the number of cells, fields and features at equal truth.
  Dimensions 32, 128, 512 and 1,024: the same signal padded with zeros, or with noise.
- **No known conditions**: the neighbour score with wells as labels; the same minus its value among
  control wells; the smallest difference among control wells. **One repeat**: regret with 1, 2 and 3.
- **Luck**: the best of 1, 3, 10, 30, 100 trials, with 3, 6, 12 or 24 fields, 2, 5 or 10 conditions,
  1 or 3 repeats: score lost on new fields and on new repeats, and how often the winner is truly
  better than a default setting. False alarms and power of `max_over_trials_reference`.
- **Optuna** (never a dependency): random, TPE, multivariate TPE, CMA-ES, two scores at once (NSGA-II
  and TPE), with 20, 50 and 100 trials; median and successive-halving stopping compared with
  random search at the same number of extracted fields.

## 4. How a score wins or is ruled out

**Ruled out** if any of these holds:

1. embeddings: rotating the whole embedding changes the score (beyond rounding);
2. a batch between repeats alone lifts the best score by more than 2 SDs of `null`;
3. losing cells at equal truth moves the score by more than half the SD between settings in `clean`;
4. it has no value in more than 1% of the designs it claims to handle;
5. its regret is above 0.5 in `clean` or in `hard one`.

`split` rules nothing out: conditions on separate plates cannot be told from biology by any score. It
is measured to decide the advice.

**Wins** if, among those left, its regret averaged over `clean`, `brightness`, `density`,
`cell loss`, `hard one` and `subgroup` is the lowest, **and** it beats today's default (`neighbour`,
`column`) with a 95% bootstrap interval of the paired difference that excludes 0, **and** its regret
on the real data is not worse than the default's by more than 0.1. If none does, today's default
stays (for embeddings, its best geometry that is not ruled out). Scores whose interval against
the winner includes 0 are reported as tied, and the simplest is recommended.

An Optuna choice "matters" if it changes the regret by at least 0.05 with an interval that excludes 0.

## 5. Order

A small run first (3 datasets a scenario) to find errors and time the full run; the time is written down
before the full run starts. Seeds are fixed. Only small tables, scripts and checksums are committed.
