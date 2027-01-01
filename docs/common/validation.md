# Validation protocol: the benchmark behind the rules

This page fixes, before any confirmatory run, how the rules of MorphoCoverage are measured, and
how those still open are chosen: the purpose, the principles, the selection rule, the designs, and the
modules P0-P11, each in the ADEMP form of Morris, White and Crowther (2019): **A**im,
**D**ata-generating mechanisms, **E**stimands, **M**ethods, **P**erformance measures. It
holds no results, but for one recorded deviation: they are in
[`results/README.md`](../../data/simulations/decisions/results/README.md). It is fixed before the confirmatory runs, to decide empirically what
MorphoCoverage implements; it is not a registered study (owner, 2026-10-13). Any change
after it was fixed is recorded under [Deviations](#deviations) with its reason and date
(plan v2, adopted by the owner, 2026-10-06).

The code is in [`data/simulations/decisions/`](../../data/simulations/decisions/README.md):
one design skeleton, separate outcome generators, one runner, one script per module, the
methods being compared that the package does not hold yet, and one command to run it all. P0 is a test file, [`tests/test_validation_p0.py`](../../tests/test_validation_p0.py).

## Purpose

Two purposes, and the supplementary information (SI) reports both:

- **measure** how the rules the owner has decided behave (P1, P5): how often they are wrong without
  an effect, and what they find with one. These modules choose nothing;
- **choose** a rule that is still open (P2, P3, P4, P6) by a fair benchmark fixed in advance. A
  winner is proposed to the owner, who decides whether the tool changes.

The rules decided (owner, December 2026): each cell is an individual, the field is what is sampled,
and the biological repeat shows whether a difference is reproducible. A **candidate** has an
exploratory randomization test on the cells at p ≤ 0.05. A **reproducible** difference is a
candidate whose paired t-test on the means of at least 3 repeats also has p ≤ 0.05; the tests
decide, not the direction in each repeat. No p-value is corrected for the number of tests. Values
are divided by the control of their repeat, unless the feature has negative values or a control mean
of 0. The exploratory test runs from 2 values in a typical repeat and 5 in total on each side. With
independent donors, Welch's t-test on their means is used, and never called reproducible.

Three kinds of evidence, kept apart:

1. **Proofs and deterministic tests** (P0): estimability, rotation invariance, leakage. No
   simulation.
2. **Confirmatory simulations** (P1-P5 first, then P6-P11).
3. **Stress tests**: they define limitations, with fewer runs, and never choose.

## Principles

1. The biological repeat shows whether a difference is reproducible; claims are contrasts within
   repeats.
2. Normalisation is for seeing; contrasts are for claims.
3. Contrasts in three regimes: **directly paired** (the repeats hold every condition of
   the contrast), else **model-estimated** (the fixed-block model on per-repeat condition
   summaries, `y_rc = mu + alpha_c + beta_r + e_rc`), else **not estimable**, said with its
   reason. Estimability is decided by algebra (the contrast in the row space of the design
   matrix, by SVD with a fixed tolerance); the connectivity graph of conditions and
   repeats gives the explanation.
4. Every embedding analysis that depends on geometry only is invariant to a **global**
   orthogonal change of basis (a hard gate). This rules out coordinatewise centring,
   scaling and tests; it permits centroid or geometric-median centring, global scalar
   scaling, L2 normalisation, Euclidean or cosine distances, PCA subspaces, equivariant
   whitening and singular-value block scaling. No verdict depends on UMAP coordinates;
   HDBSCAN reads the embedding's Euclidean geometry for inference, never UMAP coordinates.
   The exploratory groups of a report are apart from this: they are searched on the UMAP that the
   report shows (owner, 1 January 2027), and decide nothing.
   A batch-specific rotation (each repeat rotated its own way) is a real distortion, a
   scenario, not the invariance test.
5. Sufficiency is target-specific: a mean; a rare state (prevalence and occupancy kept
   apart); a covariance fingerprint.
6. The default estimand is the **cell-weighted repeat mean** (owner, 2026-10-06);
   field-balanced and well-balanced means are declared options. The scale is declared per
   feature, the automatic rule (log ratio when every value is positive, else
   difference) the default.

## Selection rule

Fixed here, before the confirmatory runs, for the modules that choose (P2, P3, P4, P6);
implemented in
[`summary.py`](../../data/simulations/decisions/summary.py), which writes each module's
`summary.csv` and `summary.md`. The other modules report their rates, without a gate or a winner.

**Hard gates.** A method failing any one is ineligible:

- the correct estimand (the declared one; a comparator estimating another is reported and never
  selected);
- finite and converged: at most 1% of the core replicates failed (an exception, or a
  missing or non-finite primary output);
- rotation invariance for embedding methods (P3: the same p-value, or the same centred
  values rotated, after a random global rotation, on the first 5 replicates of every
  point);
- no prohibited information and no leakage (P0);
- correct detection of what is not estimable (P2).

**Missing evidence fails its gate.** An output of a hard gate, a rejection rate or an
interval that is absent at one core design counts as not passed. What does not apply is
declared in the module's script: a method without intervals, a check of one design only
(P2's detection, where the target is not estimable), or a contrast the method says it
cannot answer.

**Calibration gate**, on the core null designs (grid A): 10,000 replicates each; for each
method, the one-sided 95% upper confidence bound of its rejection rate at nominal 0.05,
simultaneous over the `K` gated designs (Clopper-Pearson at level `1 - 0.05 / K`), at most
**0.060** on every one of them. No lower bound: a conservative method is eligible and pays
in power. A sequential rule (P4): the same on its false-stop rate. The Monte Carlo SE of a rate `p`
over `R` replicates is `sqrt(p (1 - p) / R)`: 0.22 points at 5% with 10,000.

**Coverage gate**, for methods giving 95% intervals: the simultaneous lower bound of the
coverage on every core design at least **0.93**; the mean length is reported.

**Power.** Each module declares its alternative classes; each class weighs the same (its
designs averaged first), whatever the number of designs in it. Among the eligible methods:

1. a method is dropped when another is at least as powerful in every class and more
   powerful by more than the tie margin in one (Pareto);
2. the objective is the mean power over the classes;
3. methods whose objective is within **2 points**, or within **2 Monte Carlo SE of the
   paired difference** (the same simulated datasets for every method, the difference
   computed per replicate), of the best are tied;
4. ties are broken by simplicity (a rank declared with each method in its script), then
   runtime, then interpretability.

In P4 the objective is the mean number of fields at the stop (lower is better), the tie
margin 1 field; in P3's centring question, the error of the biology after centring (lower
is better).

**Paired comparison.** Every method runs on the same simulated datasets: replicate `i` of
design `d` of module `m` is simulated from `SeedSequence([seed, crc32(m), crc32(d), i])`,
and the failure rate and runtime of every method are recorded.

**Stress designs** (grid C) are reported, never gated. "Not assessed" is said only for
designs the tool can detect from the data (two repeats, a disconnected design), never for
an assumption it cannot observe (heavy tails, a well batch it was not told of).

**Replicates.** Core null designs 10,000; core alternatives 1,000; stress 1,000; screening
250 per point. A comparator that is slow and never selected (Harmony) runs on the first 1,000
replicates of each design only.

**Workflow.** Development simulations (seed 0: smoke and pilot runs) → methods and tuning
frozen → this protocol committed → confirmatory runs on a new seed, **20261006**, fixed
here. The pilot (1% of the replicates) checks timing, memory, convergence and the
generators only; it is never read as a result.

**What ships.** The winner of each question is proposed; the owner decides. When no method is
eligible, none ships as validated for that design: the report states the limitation. Any departure
from this rule is a documented deviation.

## Grid

**A. Reference (core) designs.** The calibration gate reads these. Around a centre, one
factor at a time, at 3, 4 and 6 biological repeats: wells per condition and repeat 1 or 2;
about 5, 15 or 30 fields per well; 5, 20 or 80 cells per field (low, moderate, high);
field variance share 0.02, 0.1 or 0.3 (low, moderate, high field ICC); balanced or
moderately unbalanced (field counts with a CV of 0.5, overdispersed cell counts); nearly
Gaussian (lognormal, CV 0.3) or skewed (CV 0.8). The centre: 4 repeats, one well, 15
fields, 20 cells, field share 0.1, well share 0.05, repeat share 0.2, balanced, CV 0.3.

**B. Screening.** 32 points per module on a seeded Latin hypercube (McKay, Beckman and
Conover 1979) over the nuisance factors, 250 runs each: to find interactions and
boundaries, never to select.

**C. Stress.** An extreme repeat; a faulty well; heavy tails; informative cluster size;
near-zero denominators; unrecorded wells; MNAR loss; severe imbalance; a confounded
acquisition batch; condition heteroscedasticity; phenotype-dependent segmentation failure;
QC exclusion correlated with condition; plate or session effects; a shared control with few
wells; a treatment changing the cell number; near-duplicate features; values exactly at
thresholds; empty fields omitted from the tables. Each module lists the ones it runs.

**Real-data anchoring.** The ranges above are checked against summary statistics of real
tables: observations per field, the share of empty fields, fields per well, the well,
field and residual variance shares, CV, skewness, density differences between conditions,
correlation spectra, and for embeddings the effective rank, anisotropy and repeat centroid
shifts. They come from the lab's datasets and idr0028 (public), computed by
[`real_parameters.py`](../../data/simulations/decisions/real_parameters.py) into
`data/simulations/decisions/results/real_parameters.csv`, and from the owner's ECM tables,
kept outside the repository (the script reads a path and writes summaries only). idr0139 is
held out and is not read. Ranges come from medians and quantiles; the provenance table
below records them. A **semi-synthetic** layer uses real control observations with an
injected effect: P3 adds it when `DECISIONS_REAL_EMBEDDING` names a table of real control
embeddings (half the fields of each repeat relabelled and shifted).

**Simulator.** One design skeleton
([`design.py`](../../data/simulations/decisions/design.py): repeats, conditions, wells
recorded or not, fields, cells, informative cluster size, empty fields recorded or not,
MCAR, MAR, MNAR and condition-related missingness, connected and disconnected designs,
imaging sessions and acquisition order) and separate outcome generators: scalar features
(`scalar.py`, with the truth of every estimand computed by quadrature), embeddings
(`embedding.py`, global rotation versus batch-specific rotation), populations
(`populations.py`) and sequential acquisition (`sequential.py`).

## Modules

| | Module | Cost | Status |
|---|---|---|---|
| P0 | Analytical and design validation | low | tests, never dropped |
| P1 | Core repeat inference | medium | run; measures, minimum SI |
| P2 | Incomplete and complex contrasts | low-medium | run twice; the model passes and is selected, for the owner to decide; minimum SI |
| P3 | Whole-embedding inference | high | run, the rotation gate missed; minimum SI |
| P4 | Sequential mean sufficiency | high | run, the gate missed by the live rule; minimum SI |
| P5 | Many features | low | run; measures, minimum SI |
| P6 | Rare frequency | low | run, no method passes for the share of cells; exploratory |
| P7 | Populations | high | the report's answer measured; exploratory |
| P8 | Covariance fingerprint | high | the report's answer measured; exploratory |
| P9 | Beyond the mean | medium-high | the report's answer measured; exploratory |
| P10 | Novelty and combined spaces | medium | the report's answer measured; exploratory |
| P11 | Separation score | low | the report's answer measured |

"Ours" below is the package's rule today; a method being compared that the package does not hold is in
`data/simulations/decisions/candidates/`, never wired into the reports.

### P0. Analytical and design validation

- **Aim**: prove what algebra can prove, so no simulation has to.
- **Data**: constructed inputs (random designs; an anisotropic embedding; small tables).
- **Estimands**: none; properties.
- **Methods**: (1) estimability of the proposed contrast layer on complete, connected
  incomplete, disconnected and parent-chain designs, a contrast without a control, and 40
  random designs, the algebraic answer checked against the graph's; the model's estimate
  equal to the mean paired difference in a complete design. (2) Rotation equivariance of
  every embedding operation the package applies: the robust scaling, the centring of the
  tables, the whole-table test, the populations' distance space, the separation score and
  the unusual-observation score (expected to fail: they read the coordinates one at a
  time), and the projection test, the shuffle test, the populations' purity, the
  neighbours of the separation score, the MFA weights and the PCA (expected to hold). A
  failure is recorded as `xfail(strict=True)` with its reason, so a fix shows as an
  unexpected pass and must remove the mark. (3) Leakage: the unusual-observation
  threshold fitted on the reference alone; the population rule's held-out check never
  fitted on the rows it holds out; a sequential rule never reading a field after its stop;
  the package never importing the benchmark's extra. The covariance fingerprint's
  training-only fit has its own regression test with that change (plan v2, Phase 1).
- **Performance**: pass or fail; the expected failures are P0's findings for P3.

### P1. Core repeat inference

Three scripts. They measure the rules above and select nothing.

**The two tests** (`p1_repeat_inference.py`).

- **Aim**: how often the exploratory test, the paired test and the verdict "reproducible" are wrong
  without an effect, and what they find with one.
- **Data**: scalar features, a condition and its control. Core: grid A at 3, 4 and 6 repeats (30
  null designs); alternatives at each number of repeats. Stress: one extreme repeat, a faulty well,
  t3 tails, a gamma with CV 1, informative cluster size, near-zero controls, background-subtracted
  values with negatives, zero-inflated counts without and with an effect, bounded values,
  saturation, unrecorded wells, MNAR loss, severe imbalance, a session confounded with the treatment
  (a 2-fold gap), heteroscedasticity, phenotype-dependent segmentation loss, QC exclusion of treated
  fields, plate effects, a treatment halving the cell number, empty fields omitted. Screening over
  repeats, wells, fields, cells, field and well shares, imbalance and CV.
- **Estimands**: the log ratio (or difference) of the condition's to the control's cell-weighted
  mean, computed by quadrature, not simulated.
- **Methods**: the package's own functions. The exploratory randomization test in the version the
  report reads; the paired t-test on the repeat means (Lord et al. 2020); both together. Beside
  them, the paired test with every field counting alike, and on ratios for a feature with zeros
  (the package compares differences there).
- **Performance**: the share of p ≤ 0.05 without an effect and with one; the coverage, length and
  bias of the paired interval; the chance of p ≤ 0.05 without an effect that the report's formula
  gives for the exploratory test, against the measured one.
- **Alternatives**: a multiplicative effect (0.5 and 1 SD), an additive effect (0.5 and 1 SD,
  normal values; 23 to 44% of these data sets hold a negative value and are tested on differences), an effect varying between repeats (1 SD, spread 0.5 SD), an unbalanced design
  (0.75 SD).

The unpaired design (independent donors, Welch's t-test) is measured by
`data/simulations/unpaired_welch.py`, not here.

**What the exploratory test shuffles** (`p1_shuffles.py`; owner, 2026-12-22).

- **Aim**: what the exploratory test would give if it shuffled whole fields instead of cells, or
  cells within each repeat instead of across all of them, with the same Cohen's d.
- **Data**: 1, 3, 4 or 6 repeats, every field with as many cells: 5, 20 or 80 cells a field, 5, 15
  or 30 fields a well, a field share of 0.02, 0.1 or 0.3; nothing varying but the cells, the fields
  alone, the difference between repeats alone, or both. Without an effect and with 0.5 SD.
- **Methods**: cells across all repeats (the report), cells within each repeat, whole fields across
  all repeats; each on normalised and on raw values.
- **Performance**: the share of p ≤ 0.05 without and with an effect, and the chance the formula
  gives.

**Few values** (`p1_few_values.py`; owner, 2026-12-22).

- **Data**: 1, 2, 3, 5 or 10 values a side in each of 1, 3, 4 or 6 repeats, such as western blots, as
  many in every repeat or not, CV 0.3 or 0.8. Then repeats of 200 cells, with 1, 2, 5 or 10 cells in
  one repeat (both sides, or the condition only) or in the condition in every repeat. Without an
  effect and with one of 1 SD. 1,000 replicates each.
- **Methods**: the exploratory test on raw values, on normalised values, and as the report reads it,
  each also below its limits; the paired t-test; the verdict on both; and the last three without
  the repeats the report warns of (fewer than 5 cells, or a quarter of the median repeat, while
  others hold more). One value a repeat by nature, such as a blot, always counts.
- **Performance**: the share of p ≤ 0.05 without and with an effect, whether the limits allow the
  test, how often no p can be given.

### P2. Incomplete and complex contrasts

- **Aim**: how a requested contrast is computed when its conditions do not share every
  repeat: directly paired, model-estimated, or not estimable. Only a paired test can call a
  difference reproducible: a model that wins gives an estimate with its interval, not that verdict.
- **Data** (`p2_contrasts.py`): scalar features (lognormal, multiplicative effects) on
  per-repeat condition summaries (log cell-weighted means), at 4 and 6 repeats. Core: a
  complete three-condition design; a connected incomplete design (each repeat the control
  and two of three conditions); a control missing from one repeat; a parent chain (P with C
  in half the repeats, C with T in the others: T against P only through C); a matched
  four-arm interaction; the same interaction from two separate experiment sets; and a
  disconnected design whose target is not estimable. Stress: heteroscedasticity,
  heterogeneous effects, an extreme repeat, QC exclusion of treated fields, a weak bridge
  (one repeat linking two sets).
- **Estimands**: the contrast `sum_c w_c alpha_c` on the log scale (a pairwise log ratio,
  a chain, an interaction).
- **Methods**: ours, the direct paired t from 3 repeats holding every condition of the
  contrast (a contrast it cannot answer is not rejected); the fixed-block model wherever
  the contrast is estimable; the three-regime layer (direct, else model, else not
  estimable).
- **Performance**: type I error, coverage, bias, power, the share of contrasts answered;
  hard gates: the algebra agrees with the graph on every checked contrast, and a target
  that is not estimable is said so.
- **Alternative classes**: complete; incomplete (connected, missing control); chain;
  interaction (matched and separate sets).

### P3. Whole-embedding inference

- **Aim**: after the invariance gate, the whole-table test of a mean shift, separately the
  test of a change in distribution, and the centring of embedding tables per repeat.
- **Data** (`p3_embedding.py`): embeddings of 32 or 128 columns (spectrum `j^-0.7` in a
  random basis), an additive repeat batch, 20 cells per field or one image per field (6
  fields), 3, 4 and 6 repeats (12 core null designs). Semi-synthetic real control
  embeddings when given. Stress: rotation, scale and nonlinear batches of twice the size,
  unrecorded wells, a low-rank table (rank 5 of 128), 384 columns, unbalanced fields.
- **Estimands**: whether the condition's mean moves from the control's the same way in
  every repeat (mean shift); whether its distribution differs (distributional); for
  centring, the condition's pooled shift after centring against the true shift (in
  within-group SDs) and the spread left between repeats.
- **Methods**, mean shift: ours, the package's whole-table repeat verdict (leave-one-repeat-
  out projections, the paired t corrected by `sqrt((n - 2) / (2 (n - 1)))`, columns scaled
  per comparison); the same projection test on unscaled field means; the paired
  high-dimensional inner-product U-statistic of the Chen and Qin (2010) family with a
  normal p and with an exact sign-flip p; Hotelling's T² on the first `n - 2` principal
  components (Hotelling 1931); a shrinkage Hotelling with the Ledoit and Wolf (2004)
  covariance and sign-flip p; the per-coordinate minimum p (Bonferroni), a non-invariant
  negative comparator. Distributional: PERMANOVA with permutations restricted within
  repeats (Anderson 2001), the energy distance (Székely and Rizzo 2013) and the MMD with a
  Gaussian kernel (Gretton et al. 2012), summed over repeats. Centring: ours, the median of
  the per-condition coordinatewise medians; the equal-weighted mean of the shared
  conditions' centroids; their geometric median (Weiszfeld 1937); the additive vector model
  `y_rc = alpha_c + b_r` on condition centroids; location-scale per coordinate (ComBat
  without its empirical Bayes step, Johnson, Li and Rabinovic 2007) and Harmony (Korsunsky
  et al. 2019) as limited references.
- **Performance**: rotation invariance (hard gate), type I error, power; for centring,
  the error of the biology and the remaining batch.
- **Alternative classes**: mean: a dense shift (0.3 and 0.6 within-group SD), a sparse
  shift (3 coordinates), a shift along the batch direction. Distributional: those and a
  covariance-only change (a null for the mean question). Centring: additive, scale,
  rotation and nonlinear batches, and an incomplete design (the condition absent from one repeat).
- **Recorded deviation** (owner, 31 December 2026): ours misses the rotation gate. Its columns are
  scaled per comparison, so a rotated copy of the same embedding can give another p. It is kept:
  its false positives are within the limit (3.3 to 4.8% in the 14 designs without a shift of the
  mean), and the same test without scaling, which passes the gate, finds less (50 against 65% at
  0.3 SD with 4 repeats). Principle 4 stays the rule for every other analysis of an embedding.

### P4. Sequential mean sufficiency

- **Aim**: the interval behind "enough fields for the mean", judged as the full sequential
  process the microscope runs, not as a fixed-sample interval.
- **Data** (`p4_sequential.py`): one sample (one condition in one repeat), up to 60 fields
  a well, looks after 5 fields and every 5 after (the live rule: every field); the centre and one factor at a time (two
  wells, 5 or 80 cells, field share 0.02 or 0.3, overdispersed counts, CV 0.8). Stress:
  unrecorded wells, autocorrelated fields along the order (0.6), informative cluster size,
  MNAR loss, empty fields recorded or omitted, t3 tails, wells imaged one after the other.
- **Two questions** (owner, 2026-12-24), each with its own estimand; the stop asks for a relative
  precision of 5%:
  1. *Enough fields for the wells imaged?* The cell-weighted mean of those wells. The gate and the
     choice of a rule read this one.
  2. *Enough wells for the sample?* The mean over the wells that could have been sampled. Reported for
     1, 2, 3 and 6 wells (`wells_1` to `wells_6`), without a pass mark: more fields cannot
     repair a difference between wells.
- **Methods**: ours, the rule a live session decides with: from 5 fields, after every field, stop
  when the upper 95% limit of one standard error of the mean over fields is at most 5% of it. It
  gives no interval of the mean, so its false stops alone are judged. Candidates: the ratio-estimator
  SE with a t quantile; its interval at `1 - 0.05 / K` for `K` looks (Bonferroni over looks);
  Lan-DeMets O'Brien-Fleming spending (Lan and DeMets 1983; O'Brien and Fleming 1979); a
  normal-mixture confidence sequence (Howard et al. 2021); the package's bootstrap of wells then
  fields, widened for the units resampled (Ren et al. 2010); a moving-block bootstrap along the
  acquisition order (Künsch 1989).
- **Performance**: the false-stop rate (a stop whose estimate misses the mean of the wells imaged by
  more than the tolerance; the gate); the same against the sample's mean, and how often the imaged wells
  known perfectly would miss it (`false_stop_sample`, `wells_miss`; reported); the coverage at the stop, the expected fields at the stop
  (the objective), the share never stopping.
- **Classes**: each core design is its own class.

### P5. Many features

- **Aim**: how many false candidates and false reproducible results one report holds, by its number
  of features. No p-value is corrected (owner, 2026-12-28), so this gates and chooses nothing.
- **Data** (`p5_multiple_testing.py`): cells of 10, 30, 100, 300 or 1,000 features in 3, 4 or 6
  repeats, one condition against its control, one well of 15 fields of 20 cells a side, P1's centre
  for the variance shares; features independent or correlated 0.5; no feature or 20% of them with
  an effect of 0.5 SD. Stress, at 100 features and 4 repeats: 3 or 10 conditions sharing the
  control, repeats that differ less or more, near copies (correlation 0.9).
- **Estimand**: which features carry an effect, known by construction.
- **Methods**: the report's rules, a candidate by the exploratory test and a reproducible result by
  both tests. The t-test on the cells stands for the randomization test, whose p it equals to
  within its scatter at these numbers of cells (a test checks it).
- **Performance**, per report: false candidates and false reproducible results (mean and 90th
  percentile), the chance of at least one, the share of what is listed that is false, and the share
  of the real effects found.

### P6. Rare frequency

- **Aim**: the 95% interval of how common a rare, already labelled phenotype is. Whether the
  phenotype was *seen* (`RareTarget`) and whether it differs between repeats are other questions.
- **Data** (`p6_rare_frequency.py`, `tissue.py`): one piece of tissue whose every cell is known,
  30 fields of about 40 cells placed at random, 2% of cells labelled. Core: the labelled cells
  spread evenly, in patches, along a gradient or in one niche of 5% of the area, always 2% on
  average; 5% labelled; 60 fields; 10 cells a field. Stress: fields side by side or spread out,
  120 small fields, 8 fields, 0.2% labelled, crowded patches, and labels that are sometimes wrong.
- **Estimands**, two questions: `share`, the labelled cells over all cells of the tissue;
  `occupancy`, the share of fields that hold one.
- **Methods**, `share`: Wilson's interval with every cell as independent (the usual shortcut); a
  ratio over fields with a t quantile, plain or on the logit scale; whole fields resampled;
  Clopper-Pearson on the cells the fields are worth (Korn and Graubard 1998); a beta-binomial
  model (Williams 1975); the logit interval corrected for known label errors (Rogan and
  Gladen 1978). `occupancy`: Wilson and Clopper-Pearson over fields.
- **Performance**: how often the interval misses the truth (the gate, at most 7%: the
  protocol's coverage of 93%), its width over the truth (the objective), and how often no
  labelled cell is imaged. No labelled cell gives an upper bound, never a relative precision.
- **Classes**: each core design is its own class.

`p4_tissue.py` runs P4's stopping rules, and those a live session runs by default, in the same tissue: a
stress test that selects nothing.
Development numbers of both are in `data/simulations/results/` (`data/simulations/tissue.py`).

### P7-P11 (measured, no choice yet)

Their scripts (`p7_groups.py` to `p11_separation.py`) measure what the report says today; each
script names its data and outputs. The choices below are still to be written in the same form, as a
recorded deviation, before a confirmatory run. Planned content:

- **P7, populations**: HDBSCAN noise (Campello, Moulavi and Sander 2013), balanced
  sampling, stability across biological repeats; enrichment by the paired t versus
  beta-binomial versus Dirichlet-multinomial (Mosimann 1962) or a global composition
  test; generator `populations.py` (none, clear, weak, rare, split, batch-only groups).
- **P8, covariance fingerprint**: training-only PCA, a field-aware k, shrinkage
  covariance, validation grouped by fields and wells.
- **P9, beyond the mean**: the claim defined first (variance, named quantiles), else it
  stays exploratory.
- **P10, novelty and combined spaces**: an empirical threshold from held-out control
  fields; MFA (Escofier and Pagès 1994) as a sensitivity; the MAD floor, including whether
  novelty's `RobustStandardize` takes the geometry rule of `statistics.robust_sd` (it keeps
  its zero rule until then, owner, 2026-10-13); the unusualness threshold.
- **P11, separation score**: chance from a permutation that keeps the hierarchy.

## Minimum SI and exploratory labels

The minimum SI is P0-P5. Until their module validates them, these are labelled
"exploratory" in the report, the page, the docs and the SI: populations (P7), beyond the
mean (P9), the covariance fingerprint (P8), the rare target (P6) and novelty (P10).

These labels mean "not yet validated on benchmark data" (`workflows._exploratory`), and a
module's pull request removes them once it validates its analysis (BENCH-3). They are not the
role label of the multilevel tests: the cell-level screen and the randomization tests within
one repeat are exploratory **by design**: they describe the cells imaged and are good for
finding candidates, and whether a difference is reproducible is tested on the biological repeats
([conditions.md](../advanced/report/conditions.md#the-three-answers)). That role
label (`_statistics_roles.EXPLORATORY_SCREEN`) is permanent: no benchmark result removes it,
and BENCH-3's "update the exploratory labels" never applies to it.

## Provenance of the design ranges

From `data/simulations/decisions/results/real_parameters.csv`: the median, with the 10% and 90%
quantiles (observations, fields) or the range over the features (shares, CV, shape). "Lab" is the
glioma tracks (Lab T), and the CDM morphology (Lab M) and filopodia (Lab F) tables, which hold one
row per field; idr0028 is 30 features of 336 fields, then one feature on its three plates. The ECM
tables, kept outside the repository, and embeddings are not summarised yet. A range changed from
here on is a deviation.

| Parameter | Grid value(s) | Lab datasets | idr0028 | In range |
|---|---|---|---|---|
| Observations per field | 5, 20, 80 | T 4 (3-6) | 28 (15-43); 33 (19-50) | yes |
| Share of empty fields | 0 (core), 0.2 (stress) | 0 | 0; 0.005 | yes |
| Fields per well | 5, 15, 30 (P4: up to 60) | T 7.5, M 18, F 31 | 28 | yes |
| Wells per condition and repeat | 1, 2 | 1 | 1; 2 | yes |
| Repeat variance share | 0.2 | T 0.17 (0.07-0.36), M 0.08, F 0.21, with the well | 0.06 with the well; 0.06 | high for idr0028 |
| Well variance share | 0.05 (0.15 stress) | not separable | 0.15 | the stress value |
| Field variance share | 0.02, 0.1, 0.3 | T 0.07 (0-0.12) | 0.04 (0.01-0.07); 0.04 | yes; 0.3 is above all |
| CV | 0.3, 0.8 | T 0.38 (0.11-0.91), M 0.41, F 0.39 | 0.30 (0.21-0.75); 0.07 | yes |
| Skewness | lognormal, gamma, t3 | T 0.5, M 1.3, F 1.1 | 1.1; -1.2 | yes, but for the left skew |
| Density against the control | 1 (0.5 stress) | 1.1 (1.0-1.25) | 0.70; 0.94 (0.55-3.8) | yes |
| Correlation of the features: effective rank | independent, 0.5 (P5: 0.9) | T 2.1 of 13, M 2.9 of 10 | 4.5 of 30 | correlated, close to 0.5 |
| Embedding dimensions, effective rank | 32, 128 (384, rank 5 stress) | | | not checked |
| Embedding anisotropy | spectrum `j^-0.7` | | | not checked |
| Repeat centroid shift (within-group SDs) | additive batch, size 1 | | | not checked |

## How the benchmark is run

On one computer, from the repository root, with the package installed. One command runs one module
or several, in the order given:

```bash
python data/simulations/decisions run P1 P5 --size full --workers 20 --out decisions_results
```

- **It resumes.** Stopped at any time (`--hours 9`, Ctrl-C), it loses at most the chunks in
  progress; the same command goes on from there, with any number of workers.
- **The result is the same whatever the number of workers**: each replicate has its own seed.
- **Memory**: each worker is one process; `cost.csv` and the summary say how much one took.
- **One version.** `run.json` holds the seed, size, chunk width, designs, methods and a fingerprint
  of the code. A call with any of them changed is refused and says what differs, so stay on one
  commit until a module is complete. The summary refuses a folder whose chunks overlap, are
  incomplete or belong to another run.

`python data/simulations/decisions summarise P1 P5 --out decisions_results` writes each module's
`summary.md` and `summary.csv` (with `selection_<question>.csv` for a module that chooses). `run P0`
runs P0's tests into `p0/p0.txt`; when they fail, no module after it in the same command is run.

## Deviations

- **2026-10-06, amendment to P1, before any confirmatory run** (owner, audit 10). A verdict
  on 3 biological repeats rested on three nearly identical log ratios (SD 0.0018 against a
  median of 0.18 over its family): the paired t-test divides by the repeats' own SD, so
  repeats that agree by chance give a tiny p. P1 adds a method to compare, the moderated paired t
  across a family of features (limma-style empirical Bayes, Smyth 2004:
  `candidates/repeat_means.moderated_t`), and the design points it needs: a null family of
  20 features at 3, 4 and 6 repeats (`core_null_n*_family`) and the alternative class
  `family` (20 features, a fifth with a 1 SD multiplicative effect). Until P1 selects, the
  report keeps the paired t and says when a verdict "rests on 3 near-identical repeats".
- **2026-10-13, not a registered study** (owner). The protocol is fixed before its
  confirmatory runs to decide empirically what MorphoCoverage implements. It is not
  deposited, and the documentation and the paper do not call it a pre-registration. The
  confirmatory seed, the selection rule and the order of work stay as written.
- **2026-10-13, P4's estimand, before any P4 run** (owner). The estimand was the sample's
  mean "given its wells", the wells imaged. It becomes the mean over the wells that could
  have been sampled, the quantity the package's bootstrap of wells then fields targets.
  `sequential.Sequence.truth` changes to it before P4's pilot (roadmap BENCH-1).
- **2026-12-24, P4's estimand in the code, before any confirmatory run.** `sequential.Sequence.truth`
  is now that mean. With one well, its own effect counts as an error of the stop, as it does in a
  real sample.
- **2026-12-24, P4 asks two questions, before any confirmatory run**
  ([owner](https://github.com/CellMigrationLab/MorphoCoverage/pull/864#issuecomment-8023899975)). Judged
  against the wells that could have been sampled, no rule could pass: with one well, even perfect
  knowledge of it is more than 5% off in 45% of the samples. So the gate reads the mean of the wells
  imaged, as before 2026-10-13, and the sample's mean is reported for 1, 2, 3 and 6 wells. The
  bound, the methods and the gated designs do not change; the four `wells_*` points are new.
- **2026-12-24, an addition to P1, before any confirmatory run** (owner, 2026-12-22): the fewest
  values the exploratory test runs with (P1, "The fewest values"). It is a module of its own
  whose points are all stress points, so nothing else in P1 changes and it selects nothing.
- **2026-12-22, missing evidence and mixed runs, before any confirmatory run** (owner). The
  script let a method through when the evidence of a gate was absent, and a resumed run
  could mix seeds or count replicates twice. Both are now refused ("Selection rule" and
  "How the benchmark is run", above). No bound, margin, design or seed changes. P2's `direct` now
  also reports its two checks, which it did not, so that it is judged like the others.
- **2026-12-23, P6 written and a stress test of P4 in structured tissue, before any
  confirmatory run.** P6 was listed as "later". P4's designs, methods and rule do not change.
  P6 was written with development results of its methods already in the repository. What was planned
  and changed: the target is how common the phenotype is ("rare frequency"), not whether enough
  was imaged ("rare sufficiency"); the hierarchical logistic model was dropped; the shares are 2%
  and 5%, with 0.2% as a stress test only, instead of 0.1 to 5%.
- **2026-12-29, the protocol brought in line with the rules the owner decided, before any
  confirmatory run.** The rules are listed under [Purpose](#purpose).
  - P1 selects nothing. Its candidates for another repeat test are gone (the fixed-block model, the
    sign-flip test, the moderated t, a declared scale, always differences, well-balanced means, the
    mixed model, Welch's t on the cells), with the null family and the class `family` they needed.
    It now measures the exploratory test and the verdict on both tests, which it did not hold.
  - Two additions to P1 (owner, 2026-12-22): what the exploratory test shuffles, and repeats with
    very few cells. All their points are stress points.
  - P5 compared corrections for the number of tests. It now counts the false results of a report
    without one, on simulated cells, and gates nothing. The principle on the false discovery rate is
    removed.
  - P2 drops its mixed model, a comparator that could not be selected.
  - P4 compares the rule a live session now decides with, in place of the bootstrap it no longer
    uses, which stays as a candidate; the two-stage bootstrap, a second version of it, is dropped.
  - P3's Harmony, a reference, runs on the first 1,000 replicates of a design. In its incomplete
    design the condition itself, no longer a third one, is absent from a repeat: where every repeat
    holds the condition and its control, every shift per repeat cancels from their difference and
    the centrings cannot differ.
  - The provenance table is filled for the lab's tables and idr0028. The design ranges stay as they
    were.
  - The winner of a module is proposed to the owner; it no longer ships by itself.
  - The benchmark runs on one computer with one command; the Colab notebook is removed.
- **2026-12-30, P7 to P11 run as measurements, and P3 extended, after P0 to P2 and P4 to P6 were
  run.** The scripts `p7_groups.py` to `p11_separation.py` read what the report says today, with the
  package's own functions, and choose nothing: the choices planned above (the enrichment test, the
  fingerprint's covariance, the claim beyond the mean) stay open. P3 adds the report's
  shuffle test, power with 3, 4 and 6 repeats and with wells that differ more, and runs its
  questions on the distribution and the centring on 1,000 replicates instead of 10,000. The runner
  stops when a worker is killed or the hours are over while it waits, and counts processor time.
  They were written after the results of the first half were read, and have no limit fixed in advance.
- **2026-12-31, after the full run: limits missed, and what was done.** The numbers are in
  [`results/README.md`](../../data/simulations/decisions/results/README.md).
  - P3: the whole-table test misses the rotation gate and is kept (owner; see P3). The rule above
    selects the same test without scaling. The centring by the median misses the gate too, and the
    rule selects the mean of the centroids; the package is unchanged, since the errors are equal to
    0.001. The owner has not decided this one yet.
  - P4: the live rule misses the gate (4.8 to 19% false stops against 6%). The rule selects the
    confidence sequence, which needs 50 fields instead of 21. The live rule is unchanged.
  - P2: its coverage gate, 0.93 at once on every core design, cannot be passed with the 1,000
    replicates of the alternatives, even by a perfect method. No winner is read from it. A new run
    needs 10,000 replicates in these designs.
  - P1: `stress_zero_inflated_effect` and `stress_heteroscedastic` were marked as null designs and
    have an effect. Both are marked right from now on; no gate reads them.
- **2026-12-31, P2 is run again with more replicates; written before any result of that run.**
  - What: the 12 core designs of P2 with an effect get 10,000 replicates instead of 1,000. All of
    P2 is run again with a new seed, **20261231**, so no replicate of the first run is used.
  - Why: the coverage gate reads all 24 core designs that can be answered. With 1,000 replicates in
    12 of them, a method whose coverage is exactly 95% passes about 6 times in a million. With
    10,000 in each it passes practically always, so the gate can tell the methods apart.
  - Unchanged: the designs, the methods, the limits (false at most 6%, coverage at least 93%), the
    ties and the order of the rule. The result of this run is read in place of the first one,
    whatever it is, and the first one stays reported.
  - The results of the first run were known when this was written. The winner, if there is one, is
    proposed to the owner, who decides.

## References
- Anderson MJ (2001). A new method for non-parametric multivariate analysis of variance.
  *Austral Ecology* 26:32-46.
- Campello RJGB, Moulavi D, Sander J (2013). Density-based clustering based on
  hierarchical density estimates. *PAKDD*.
- Chen SX, Qin YL (2010). A two-sample test for high-dimensional data with applications to
  gene-set testing. *Ann Stat* 38:808-835.
- Clopper CJ, Pearson ES (1934). The use of confidence or fiducial limits illustrated in
  the case of the binomial. *Biometrika* 26:404-413.
- Escofier B, Pagès J (1994). Multiple factor analysis. *Comput Stat Data Anal*
  18:121-140.
- Gretton A, Borgwardt KM, Rasch MJ, Schölkopf B, Smola A (2012). A kernel two-sample
  test. *J Mach Learn Res* 13:723-773.
- Hotelling H (1931). The generalization of Student's ratio. *Ann Math Stat* 2:360-378.
- Howard SR, Ramdas A, McAuliffe J, Sekhon J (2021). Time-uniform, nonparametric,
  nonasymptotic confidence sequences. *Ann Stat* 49:1055-1080.
- Johnson WE, Li C, Rabinovic A (2007). Adjusting batch effects in microarray expression
  data using empirical Bayes methods. *Biostatistics* 8:118-127.
- Korsunsky I et al. (2019). Fast, sensitive and accurate integration of single-cell data
  with Harmony. *Nat Methods* 16:1289-1296.
- Korn EL, Graubard BI (1998). Confidence intervals for proportions with small expected
  number of positive counts estimated from survey data. *Survey Methodology* 24:193-201.
- Künsch HR (1989). The jackknife and the bootstrap for general stationary observations.
  *Ann Stat* 17:1217-1241.
- Lan KKG, DeMets DL (1983). Discrete sequential boundaries for clinical trials.
  *Biometrika* 70:659-663.
- Ledoit O, Wolf M (2004). A well-conditioned estimator for large-dimensional covariance
  matrices. *J Multivar Anal* 88:365-411.
- Lord SJ, Velle KB, Mullins RD, Fritz-Laylin LK (2020). SuperPlots: communicating
  reproducibility and variability in cell biology. *J Cell Biol* 219:e202001064.
- McKay MD, Beckman RJ, Conover WJ (1979). A comparison of three methods for selecting
  values of input variables in the analysis of output from a computer code.
  *Technometrics* 21:239-245.
- Morris TP, White IR, Crowther MJ (2019). Using simulation studies to evaluate statistical
  methods. *Stat Med* 38:2074-2102.
- Mosimann JE (1962). On the compound multinomial distribution. *Biometrika* 49:65-82.
- O'Brien PC, Fleming TR (1979). A multiple testing procedure for clinical trials.
  *Biometrics* 35:549-556.
- Ren S, Lai H, Tong W, Aminzadeh M, Hou X, Lai S (2010). Nonparametric bootstrapping for
  hierarchical data. *J Appl Stat* 37:1487-1498.
- Rogan WJ, Gladen B (1978). Estimating prevalence from the results of a screening test.
  *Am J Epidemiol* 107:71-76.
- Smyth GK (2004). Linear models and empirical Bayes methods for assessing differential
  expression in microarray experiments. *Stat Appl Genet Mol Biol* 3:Article 3.
- Székely GJ, Rizzo ML (2013). Energy statistics: a class of statistics based on
  distances. *J Stat Plan Inference* 143:1249-1272.
- Weiszfeld E (1937). Sur le point pour lequel la somme des distances de n points donnés
  est minimum. *Tohoku Math J* 43:355-386.
- Williams DA (1975). The analysis of binary responses from toxicological experiments
  involving reproduction and teratogenicity. *Biometrics* 31:949-952.
