# Stopping rules: reading a stop, and how often it was too early

A stopping rule says continue or stop after each field. This page is how to read its
decision, what a stop rests on (the order the fields were acquired in), and how its stops
are checked on completed acquisitions: how often a rule stopped before held-back fields
showed the target was met.

To use another rule, see [Swap the stopping rule](live_session.md#swap-the-stopping-rule).

## Reading a decision

Every `StrategyResult` has `explain()`: one line with the decision, each
policy's rule beside its evidence, and the effort, for example
`stop: lofo_novel_fov_upper = 0.24 (stop at <= 0.25, distribution); after 11
FOVs, 1100 cells; treats the fields as a random sample of the well's
positions; a raster over a spatial trend can stop early`. Every stop ends with
what it rests on (see [Acquisition order](#acquisition-order-random-or-dispersed)),
and a rule that treats objects as independent (the mean-precision rule per object)
says so. When the rule decides some of the objective's targets but not all (a
mean-precision rule under a declared rare target) the line says
`stop (decides the population summary only): ...`; when it decides none of
them (a novelty rule under the population objective) it says
`unsupported (the rule itself: continue): ...`, so the rule's own verdict is
never hidden behind the objective's.

Several rules on one acquisition state are read together with
`morphocoverage.results.decision_view(results)`: one entry per target
(population summary, phenotypic fingerprint, rare phenotype), the decision
combined over the rules that decide it and the criteria that decided it,
then the overall decision for the objective; a required target no rule
decides is printed as such and keeps the overall at `unsupported`. The JCB
criterion is named as what it is: the upper 95% limit of the
standard error is 5% of the mean (the quantity `averaging_cv`; the paper's criterion), not a bound of ±5% on the mean's
error; whether the mean was within the declared tolerances is judged on
held-back fields by `report` and `optimise`. `LiveUpdate.summary(detail="full")` ends with
that view, one entry per line ([O4](live_session.md#the-questions)); the default short block opens with
the field and its decision (`✅ field 8 · MOCK · repeat 1A · B6 — enough in this well, repeat 1 of 3: ...`, `⏳
continue: ...` with what is not yet met, `⚠️` at a stop the order check flags, `➖` while a
declared target has no rule), then one table of the rules and, at a stop, each caveat once. `live_session(setup)` runs under
`setup.objective()`, whose components are the declared targets. Read the quantity, not only the word: with nothing new among `k`
FOVs the novelty bound is `1 - 0.05 ** (1 / k)` whatever the data, so a stop
on it after 11 FOVs is a statement about the next field, not about rare
states (`docs/developer/preliminary_findings.md`, entry 3). A rule's threshold is its
own; whether its stops were premature is the retrospective calibration
(`morphocoverage.retrospective.stopping_calibration`).

## Acquisition order: random or dispersed

Every stopping rule reads the fields seen so far as a random sample of the
well's positions. A raster that tiles the well row by row breaks that when
the readout follows a spatial trend (a gradient, an edge, an empty region) or
drifts over the acquisition: the first rows look settled, and the default JCB
pair can say stop after one or two rows while the well's mean is far off. In
audit 4 (a 10 x 10 well, a gradient of ±20%), the overall stop was more than
5% off in every raster run, against 16% of runs with the same wells in random
order; a rare state confined to the last rows was declared ruled out in every
raster run before the raster reached it, and in no random-order run.

The same holds without a trend, when neighbouring fields simply look alike. In simulated tissue with
patches about three fields wide (a tenth of the variance between cells), each rule stopped on a mean
that was too far off (more than 5% of the mean, 0.1 of the cells' SD here) this often:

| Fields imaged | Live session | Its rule per cell, alone | Always 20 fields | The benchmark's 95% interval | Interval valid at every look |
|---|---|---|---|---|---|
| at random | 21%, after 22 fields | 58%, after 4 | 22% | 6%, after 49 | 0%, but 99.6% never stopped within 60 |
| spread out | 17%, after 22 | 66%, after 4 | 15% | 2%, after 49 | 1%, 99.2% never stopped |
| side by side | **51%**, after 18 | **73%**, after 4 | **48%** | **40%**, after 40 | 8%, 84.6% never stopped |

**Spread your fields, and read "enough" as a rough guide.** When the live session said stop in this
tissue, the mean was still more than 5% off in 21% of samples with fields at random positions, 17%
with fields spread out and 51% with fields side by side.

- **A live session runs two rules by default, per cell and per field, and says stop when both agree.**
  In these samples that was the moment the rule per field was met. Read alone, the rule per cell stops
  far too early: it counts cells as independent. In a live session no rule says "enough" before 5 fields,
  a number you can change ([Live session](live_session.md#the-minimum-number-of-fields-before-enough)).
- **"Enough" there is one standard error of at most 5% of the mean** (its upper bound), not a 95%
  certainty. So the session stops earlier than the 95% interval and is wrong more often, also with
  independent fields: 6%.
- **At 2.5% of the mean**, judged against that stricter limit, it is wrong in 16% of samples with
  independent fields. In patches it seldom stops within 60 fields: 29% of samples at random positions
  (9% of all samples stopped wrongly), 22% spread out (3%) and 61% side by side (**42%**).
- The 95% interval is a candidate of [the benchmark](../../common/validation.md) (P4). It is not offered yet.
- An interval that stays valid however often you look (a confidence sequence, Howard et al. 2021) works
  when the fields are independent: 23 fields instead of 14, 1.3% wrong stops instead of 2.9%, and the
  true mean inside at every look in 94% of samples instead of 76%. In patches it almost never stops, and
  side by side it held the true mean in only 68% of samples: it does not replace good placement.

These are simulations of one feature (`data/simulations/tissue.py`), at one tolerance and at most 60
fields. With stronger patches (three tenths of the variance), the 95% interval almost never stops
either (0.3% of samples at random positions).

**Acquire fields in a random or dispersed order** (for example a random
permutation of the planned positions, or a farthest-point order of them,
`morphocoverage.retrospective.stage.dispersed_order`); that makes the rules' premise true instead of hoping
it holds.

`live_session(setup)` also checks the fields of each group so far, and
`LiveUpdate.summary()` prints the result once at a stop (`detail="full"`: beside every stop,
in each rule's line and after the overall decision):

- with `Setup.acquisition_order_col`, a trend of the field means of the
  readout with acquisition order (Spearman, two-sided);
- with `Setup.stage_cols`, alike means in neighbouring fields (Moran's I,
  neighbours within 1.5 times the median nearest-neighbour distance, a
  permutation p-value with a fixed seed), and beside a rare-phenotype stop the
  stage region the fields have covered (in the report: the share of the
  acquired fields' stage extent covered at the recorded order's stop);
- with neither, the stop says that it treats the fields as a random sample of
  the well's positions, and that a raster over a spatial trend can stop early.

The two tests share a 5% level (Bonferroni), and each needs 5 fields with a
mean, the fewest that can raise the caution: with 4, even a perfect order has p = 2/24 = 0.083.
With fewer, or when ties mean that no order of the fields could be flagged, the check says "not
enough fields to assess", never "no trend". When only one of the two tests can run (fewer than 5
fields with a stage position, or an order that is constant or missing), it keeps the whole 5%.
The trend's p-value is exact up to 8 fields (every
order enumerated) and scipy's approximation from 9: at 5%, random fields are flagged in 1.7% of
wells of 5 fields, 3.3% of 6, 4.8% of 7, 4.6% of 8, 5.9% of 9 and 5.4% of 10. A check that flags nothing says so at that threshold, "no trend with acquisition order
or spatial autocorrelation flagged at the Bonferroni threshold of 0.025", never "no
spatial autocorrelation" for a p of 0.037 (audit 10, owner, 2026-10-06). The check **flags, it never vetoes**: a flagged stop stays a stop. A
check that finds nothing does not show the fields to be representative: in a
raster over a gradient it has little power in the first rows, where the
early stops happen. It reads only the fields seen so far, so a replay of the
same prefix gives the same check (`order_check.check_acquisition_order`).
`report` prints the same caution beside each rule's stop ("Did each
criterion say enough?"), computed on the group's acquired fields.

## Enough for the average is not enough for the shape

A rule that watches the mean stops when the mean is known. In simulations of eight distributions
(`data/simulations/shapes.py`, #615, suggested by [Pfannenstill and colleagues](https://doi.org/10.1038/s41592-026-03297-2)),
with fields in random positions and a tolerance of 0.15 SD. The rule here resamples whole fields and
stops when 1.96 standard errors are within the tolerance. **It is not the rule a live session uses by
default**, so these rates say nothing about that rule:

| | Stop on the mean | Stop on the 10%, 50% and 90% quantiles |
|---|---|---|
| Stopped too early for its own target | 4 to 8% of the samples | 0 to 4% |
| Stopped within 60 fields | almost always, after about 41 fields | 1 to 45% of the samples |
| Quantiles still wrong at the stop | 11 to 42% of the stops | |

- The rule on the quantiles is safer mostly because it rarely stops: in 1 to 45% of the samples within 60
  fields.
- **Say what you need.** If the spread or the extremes matter, declare the fingerprint (`Setup(fingerprint=...)`): a stop on the
  mean does not cover them. The share of extreme cells was still off by 20 to 32% of its value at
  that stop.
- **Positions matter more than the rule.** With neighbouring fields alike and imaged side by side, the rule on the mean
  stopped too early in 51 to 68% of the samples.
- Among samples of the same number of fields, the rule's number said almost nothing about which
  one was wrong. The number of fields did most of the work.

No new measure was added for the shape: the package already has the quantiles, the spread and whole-distribution
distances, and none was missing here.

## Does this stopping rule work? Calibration and adequacy points

A stopping rule can depend on the order in which FOVs arrive, so it is checked sequentially, separately from sampling reliability (P6 for the calibration; R2 and P4 for the adequacy points). `morphocoverage.retrospective.replay_acquisitions` holds back the same fixed reservoir per split as `sampling_reliability` and replays the stream in the recorded order (when an acquisition-order column is given) and in seeded random orders (10 by default). After every FOV it records each strategy's decision, computed from the visible prefix only, and, separately, whether the prefix preserves each `OutcomeCriterion` against the reservoir. Outcomes never depend on a strategy.

- `stopping_calibration` finds each rule's first stop and reports, over replayed acquisitions, how often it stopped, the median FOVs at the stop (with its Monte Carlo standard error: a bootstrap of that median over the distinct hold-outs, each with all its runs, since the orders of one split share its reservoir and two splits can hold back the same fields), and the shares of correct stops (preserved at the stop), stops that could not be judged, and runs that never stopped, with whether those had it by the last FOV. The headline risk is the share **not preserved at the stop**. It splits into premature stops (later fields fixed it: preserved by the whole stream), stops the whole stream did not fix either (not preserved by every stream FOV together) and stops not judged at the end (the outcome could not be computed on the whole stream, so it is unknown). The held-back reference is itself a finite sample, so its noise alone can put the whole stream outside the tolerance: the premature share is a lower bound on the stops that came too early, and the total not preserved at the stop an upper bound; the summary prints both. For a fixed-FOV rule in random orders the share of correct stops estimates the same quantity as `sampling_reliability` at that `k`; a test checks this.
- `adequacy_points` gives, per replayed acquisition, the first and the sustained apparent adequacy (from decisions only; a later continue, unsupported or undefined decision breaks a sustained stop) and the first and the sustained realized adequacy (from outcomes only, for all criteria together and each on its own; a later failure breaks it, an undefined outcome is skipped). Sustained realized adequacy is the preferred answer to "how many FOVs did this experiment really need?". For example, decisions that say stop at FOV 16, stay stop to 23, continue at 24 and stop from 25 on give a first apparent adequacy of 16 and a sustained one of 25; outcomes preserved at 10 and 11, not at 12 and from 13 on give a first realized adequacy of 10 and a sustained one of 13. The apparent points use only decisions and the realized points only outcomes; they are never mixed.

Both have a `summary()` in plain sentences. Replayed acquisitions are hold-outs and orders of the same FOVs, not independent experiments.
