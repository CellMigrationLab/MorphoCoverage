# Results of the benchmark

The full run of [the validation protocol](../../../../docs/common/validation.md), 30 and 31 December
2026. Every experiment is simulated, so the truth is known. P1 and P5, and P7 to P11, measure what
the report does and choose nothing. P2, P3, P4 and P6 compare methods, with limits written before
the run.

**In short**

- "Reproducible" keeps its promise: without an effect it is said in 4.3 to 5.3% of the experiments
  for one feature, and in 3.3 to 4.8% for a whole embedding.
- Three repeats often miss a real difference: one of 0.5 SD is found in 29%, against 81% with 6.
- The exploratory answers (candidates, groups, unusual cells, beyond the mean) are often positive
  without an effect. They are leads. Several texts of the report now say so.
- Four limits of the protocol are missed; they are listed under [Limits missed](#limits-missed).

## How to read the numbers

- SD: the spread of the cells. "False": found where nothing differs.
- **Uncertainty** (95% interval of the simulation): with 10,000 experiments at most 1 point on each
  side, and 0.4 near 5%; with 1,000 at most 3.1; with 250 (P7) at most 6.2.
- Unless said otherwise: 15 fields of 20 cells for each condition and repeat, one well
  (P6: 30 fields of about 40 cells; P7: 10 fields). Repeats hold 20% of the variance, fields 10%,
  wells 5%. "Wells differ more": 15%, as in the public set idr0028.
- "Harder designs" are the stress tests of the protocol. They have no limit and choose nothing.

## P1: one feature

**Question:** how often is "reproducible" wrong, and what does it find? 30 designs without an
effect, 10,000 experiments each.

- **False:** 4.9% on average (4.3 to 5.3%), against an aim of 5%.
- **Harder designs**, no effect: 3.7 to 6.0% in 16 designs (1,000 experiments each), such as skewed
  values, lost cells or very uneven fields. In 32 mixed designs of 250 experiments: 2.8 to 8.4%
  (each up to 3.4 points either side), where the exploratory test gives a candidate in 42 to 91%.
- The exploratory test alone gives a candidate in 66% (43 to 84%), because wells and fields differ.
  When nothing varies but the cells, it gives 4.6 to 5.7%. The chance that the report's formula gives is
  54% on average, so it is too low here.
- The 95% interval of the paired test holds the truth in 94 to 96% of the experiments of each design
  (92 to 97% in the mixed ones).

| Real difference, called reproducible | 3 repeats | 4 repeats | 6 repeats |
|---|---|---|---|
| 0.5 SD | 29% | 48% | 81% |
| 0.75 SD, uneven fields | 48% | 72% | 97% |
| 1 SD | 72% | 94% | 100% |
| 1 SD on average, different in each repeat | 39% | 60% | 89% |

- None of the 12,464 reproducible results pointed the wrong way. With 3 repeats and 0.5 SD, they
  show the difference about 23% too large: only the larger ones pass.
- **No test sees a bias.** A condition always imaged in another session, with 2 times more signal, is
  "reproducible" in 100%.
- **Shuffling whole fields instead of cells** (`p1_shuffles.csv`) solves it only when fields alone
  differ (4 to 5% false, against 29 to 30%). When wells and repeats differ too, 37 to 43% are still
  false, against 68 to 69%.
- **A repeat with very few cells** (`p1_few_values.csv`; 4 repeats, 1 SD). Leaving it out helps when
  it holds 1 cell (77% found instead of 59%) and costs when it holds 10 (76% instead of 92%). With
  3 repeats no test is left.
- **Counts with zeros:** the paired test finds 85.6% on ratios and 82.5% on differences, as now
  (1 design of 4 repeats). False: 6.1 and 5.6%.

## P2: conditions that do not share every repeat

**Question:** can a model compare them? **Limits:** false at most 6%, coverage at least 93%.

Run twice: the first run could not decide (below), so these are the numbers of the second, 10,000
experiments for each design.

- **Three methods:** the paired test (today); a model that uses all repeats; and a mix, the paired
  test where it can answer and the model elsewhere.
- **All three pass both limits.** False: 4.6 to 5.3% where they answer. Coverage: 95% (94.6 to 95.4%).
- The paired test cannot answer 3 of the 6 kinds of design. The model answers all.

| A real difference of 1 SD, p at most 0.05 | Paired test | Model | Mix |
|---|---|---|---|
| Every repeat holds all conditions, 4 repeats | 96% | 100% | 96% |
| The control is absent from one of 4 repeats | 71% | 98% | 71% |
| Each repeat holds the control and two of three conditions, 4 repeats | no answer | 96% | 96% |
| Two conditions compared only through a third, 4 and 6 repeats | no answer | 61%, 97% | 61%, 97% |
| A difference between two differences, in separate repeats, 4 and 6 repeats | no answer | 37%, 75% | 37%, 75% |

- **The protocol's rule selects the model**, since it finds the most. Whether the program uses it is the
  owner's decision. It would give an estimate with its interval; only the paired test can call a
  difference reproducible.
- **Harder designs** (1,000 experiments each): the model gives 7.0% false (5.4 to 8.6%) when the effect
  differs between repeats, 7.7% in the first run. In the others: 0 to 5.8%.
- **The first run had no winner, by a fault of the protocol.** With 1,000 experiments in 12 of the
  designs, even a perfect method would almost never pass the limit of the coverage. The change was
  written into the [protocol](../../../../docs/common/validation.md#deviations) before the second run,
  and after the first was read. The first run gave the model 4.6 to 5.3% false and a coverage of 94 to 96%.

## P3: a whole embedding

**Question:** is "reproducible" right for an image model? **Limits:** false at most 6%, and the same
answer after a rotation of the embedding.

- **False:** 3.3 to 4.8% in the 14 designs where the mean does not move (10,000 experiments each).
  In 7 harder designs: 1.5 to 4.7%.
- **The rotation limit is missed:** a rotated copy of the same embedding gives another p. The same
  test without scaling the columns passes it. It is not more correct (3.2 to 4.8% false) and finds
  less: 50% against 65% (0.3 SD, 4 repeats). The two disagree in up to 20% of the experiments with a
  difference of 0.3 SD.

| Real difference, called reproducible | 3 repeats | 4 repeats | 6 repeats |
|---|---|---|---|
| 0.3 SD | 41% | 66% | 92% |
| 0.3 SD, wells differ more | 16% | 24% | 53% |
| 0.6 SD | 85% | 99% | 100% |
| 0.6 SD, wells differ more | 53% | 83% | 98% |

- **The exploratory shuffle of the fields is no evidence of an effect.** With one well that is not
  named and 20 cells per field, its p is 0.05 or less in 97 to 99% of the experiments without an
  effect; with uneven fields in 40%, in an embedding of
  few real dimensions in 77%, and with one image per field in 16 to 21%.
  The fields of one well are alike, and the shuffle takes them as independent. "Reproducible" does not use this test.
- **The shift between repeats** (centring): the present median and the three simple alternatives
  leave the same error, to 0.001 (0.002 with uneven fields). The two stronger
  corrections are not better overall.
- The three tests for a change of distribution are positive in practically every experiment without an effect
  when a field holds 20 cells (81 to 93% with uneven fields, 24 to 42% with one image). None can be used.

## P4: when to stop imaging, for a mean

**Question:** how often does a rule say "enough" while the mean is still more than 5% off? **Limit:**
6%.

- **The live rule misses it:** 13% on average (4.8 to 19% by design), after 21 fields on average.
  Its errors are small: in every design, 95% of the stops are within 9% of the mean.
- The protocol's own choice, a confidence sequence, passes (0.1 to 3.6%). It needs 50 fields on
  average, and says "enough" within the 60 fields of a well in only 52% of the samples.
- **Harder designs** (1,000 experiments each): 10 to 39% too early. Worst when the wells are imaged one
  after another (39%; the confidence sequence 28%) and when neighbouring fields are alike (32%; 14%).
- More fields do not repair the well. With one well, the well itself is more than 5% from the
  sample's mean in 44% of the samples (75% for very skewed values); with 6 wells, in 6%.
- **In simulated tissue** (`p4_tissue.csv`), 5% too early without structure, 18 to 21% with structure
  and fields at random, and 30 to 61% with fields side by side. Fields spread out: 2 to 18%.

## P5: a report with many features

**Question:** how many false results does one report hold? No p is corrected, by decision.

| 100 features, 1,000 reports each | 3 repeats | 4 repeats | 6 repeats |
|---|---|---|---|
| No effect: false reproducible features | 4.9 | 5.0 | 5.0 |
| 20 effects of 0.5 SD: share of them found | 31% | 51% | 81% |
| The same: share of the reproducible features that is false | 38% | 27% | 20% |

- Features independent of each other; with a correlation of 0.5 the averages are close.
- About 5 of 100 features, 50 of 1,000, and 49 for 10 conditions of 100 features.
- How many of the reproducible features are false depends on how many effects are real, which is not
  known for real data.

## P6: how common is a rare kind of cell?

**Question:** does the interval hold the truth? **Limit:** wrong at most 7%.

- **No method passes for the share of cells.** Each cell as independent: wrong in 4.6 to 61%. The
  better methods, which count fields: 2.3 to 8.0%, and 36 to 40% with fields side by side.
- **Harder designs** for these methods: wrong in 22 to 59% when the cells lie in crowded patches, and in
  11 to 37% when labels are often wrong (6% with a correction for known label errors).
- For the share of fields that hold such a cell, Wilson's interval passes (3.9 to 5.0%), but not
  with fields side by side (24%) or when other cells get the label by mistake (up to 66%).
- **Fields chosen on an overview** (`scout.csv`): when the overview shows the region, 5 fields find it
  in every experiment, against 11% at random. The cells are then counted 14 times too often; fields
  at random beside them keep the right number.

## P7: groups of cells

**Question:** is "its share differs" true? 250 reports for each design.

- **Without any group, 41% of the reports (37 to 44%) call at least one group different.** The test
  of one group is right (2.6% of the groups tested): a report lists 14, 19 and 28 groups with 3, 4
  and 6 repeats, and tests each.
- Other data where no share differs: 23 to 32% of the reports with a rare group, 35% with a group that
  overlaps the rest, and 31 to 34% without a group in an embedding or when fields differ more.
- A clear group (20% of the cells) with the same share: called different in 5.7% (4.3 to 7.6%).

| A real group whose share differs: found and called different | 3 repeats | 4 repeats | 6 repeats |
|---|---|---|---|
| 20% of the cells, odds x2 | 41% | 73% | 97% |
| 20% of the cells, odds x4 | 90% | 100% | 100% |
| 3% of the cells, odds x2 | 18% | 33% | 56% |
| 3% of the cells, odds x4 | 57% | 83% | 97% |

- A group that overlaps the rest (1.5 SD) was never found.
- Not simulated: wells that differ in their share of a group.

## P8: the covariance fingerprint

**Question:** is the stated error the true one? One well, 1,000 for each design; tolerance 20%.

| Tissue | Fields | Stated error | True error | Says "enough" | Says it wrongly |
|---|---|---|---|---|---|
| Ordinary | 30 | 17% | 17% | 98% | 7% |
| Fields differ more | 60 | 18% | 18% | 83% | 17% |
| Fields side by side | 60 | 17% | 23% | 91% | 47% |
| Values with extreme cells (heavy tails) | 60 | 25% | 29% | 65% | 18% |
| Read as true for other wells | 30 | 17% | 34% | 92% | 90% |

- Right on average for the well imaged, with fields spread out. Not for other wells, nor for fields
  side by side.
- 5 experiments of one design (6 fields of 5 cells) gave no error to compare.

## P9: beyond the mean

**Question:** is "differs beyond the mean" right? The report compares four things for each feature.

- Each of the four is right: 4.7 to 5.6% false (10,000 experiments).
- **Together, 12 to 18% of the features differ in at least one where no shape changes** (21 designs):
  about 1 in 6.
- With uneven fields and 6 repeats, the 10% and 90% quantiles are each 9% false (7 to 11%).
- Real changes are found with 3 repeats: a spread 1.25 times larger in 73%, 1.5 times in 97%.
- "May split into two groups" was never said, also when a third of the cells moved by 2 SD.

## P10: unusual cells, and new kinds of cells

**Question:** how many are marked when nothing is unusual?

- **Unusual cells:** 1.1 to 1.2% of the control's cells, as intended, but 2.5 to 2.7% of the
  condition's, 3.1 to 3.8% with fields that differ more, 15 features or 5 fields, 7.5% when wells
  differ more, and 28% when the mean moves by 1 SD.
- A planted state (2% of the cells) is marked in 98% of its cells at 4 SD, and in 38% at 2 SD.
- **New kinds: the stated rate is far too low.** 4.2% of the fields are marked, where the report's
  calculation gives 0.4%. With 15 features: 16% (stated 5%). With 5 fields per well: 22% (stated 9%). When
  fields differ more: 10%, and with very skewed values: 8.5% (both stated 0.4%).
- A real new kind of 12 cells in one field is found in 99%, one of 5 cells in 59% (5 SD away).

## P11: the separation score

**Question:** what does it read when nothing differs?

- With one well for each condition and repeat: 59% of the neighbours are of the same condition, where
  chance gives 48%; 77% when wells differ more, and
  64% with 384 columns. More repeats do not help.
- With two named wells: 33%, as by chance. The score cannot tell a treatment from a single well.

## Limits missed

| Limit | Measured | What was done |
|---|---|---|
| P3, same answer after a rotation: the whole-table test | another p | kept, with the reason in the [protocol](../../../../docs/common/validation.md#p3-whole-embedding-inference) (owner, 31 December 2026) |
| P3, the same for the centring by the median | other values | unchanged: the methods that pass leave the same error. Not decided yet |
| P4, false stops of the live rule at most 6% | 13% on average | rule unchanged; the program says how often it stops too early |
| P6, wrong intervals of a rare share at most 7% | up to 7.3% for the best | nothing to choose |

P2's methods pass their limits, in its second run.

## What changed in the program

Texts only; no test, p or number changed.

- "In short" says how many comparisons are reproducible, and how many would be by chance
  ([970](https://github.com/CellMigrationLab/MorphoCoverage/pull/970); P5).
- The number of groups compared; unusual cells; new kinds without "more than chance"; the
  fingerprint for these wells only, with fields spread out
  ([972](https://github.com/CellMigrationLab/MorphoCoverage/pull/972); P7, P8, P10).
- Beyond the mean, about 1 feature in 6; the exploratory map of the distances between conditions,
  with the fields of one well as the reason
  ([973](https://github.com/CellMigrationLab/MorphoCoverage/pull/973); P9, P3).

## What did not change

- The two tests of one feature, and no correction for the number of tests.
- The whole-table test with its scaled columns, and the centring of the tables.
- The live rule. Its printed rate of early stops comes from another study
  ([956](https://github.com/CellMigrationLab/MorphoCoverage/pull/956)), not from P4.
- What the exploratory test shuffles, and repeats with few cells (warned of, never left out).
- Open: ratios for counts with zeros (P1), and the model for conditions that do not share every
  repeat, which the protocol's rule selects (P2).

## What this does not show

- **Real data.** The simulated embeddings were not compared with any real one, and several image
  models or tables together were not simulated. The other ranges are held against real tables in the
  protocol.
- P7 to P11 had no limit written before the run. The labels "exploratory" of these analyses stay.
- P7 to P11 and the additions to P3 were planned after the first half had been read.
- In P1, two designs marked "without an effect" had one: counts with zeros and an effect, and a
  condition whose cells vary more (its mean moves too). They are left out above, and are marked right
  since. In three more (an extreme repeat, a faulty well, another session) the experiment itself is
  biased.
- In P1's designs with normal values, 23 to 44% of the experiments hold a negative value; they were
  tested on differences, the others on ratios.

## The tables

One file for each module, one line for each design: the mean over its experiments, and `_se`, its
standard error, where the value is not a share. `reject:METHOD` is the share (%) with p at most 0.05,
`covered` and `missed` are in %, and the other columns are named in the module's script. They are
columns of the `summary.csv` that `summarise` writes. `replicates` is the largest number of a design:
in P3 the shuffle, the tests of a distribution and the centrings have at most 1,000.
`real_parameters.csv` is not a result: it is the source of the design ranges.

| Modules | Commit of the run | Experiments x methods |
|---|---|---|
| P1, P4, P5, P6, `scout` | `e3b8d96f` | 5,797,000 |
| P2, second run (seed 20261231) | `8cea7a58` | 738,000 |
| P3, P7 to P11 | `a833f208` | 1,846,500 |

The other seeds are 20261006, and `src/` is the same in those two. In 11 of the
8,381,500 a method gave no value: 4 in P4, 2 in P3 (a method only compared) and 5 in P8. The first 3 experiments of 5 or 6 designs of every module
were run again on the code of 31 December, after 0.5.1: all 1,338 rows are identical. P0 (61 checks
pass, 6 fail as recorded) is a test file.
