# Did I sample enough?

Question 2 of the report asks whether the fields acquired were enough for what you
declared: the difference from the control, the mean of each feature, a rare phenotype,
a fingerprint, and whether one more field would likely have shown something new (R2 and
R3 of [the report's questions](questions.md)). This page gives the answer on the page and in the text report, then the function
behind the stopping rules and the next field, `sufficiency_report`.

## On the page

"Did I sample enough?" answers in one sentence (owner, 2026-10-02): within each
biological repeat, for which features the fields imaged show the difference from
the control in every comparison (a condition against the control in one repeat), in
some or in none; with fewer than 3 biological repeats it first says that no
difference can be called reproducible. With a rare phenotype or a fingerprint
declared, a line each says in how many wells it was seen in enough fields, or is
within its tolerance. A compact table follows, one row per feature: the comparisons
shown and what would show the rest (how many comparisons would need about how many
fields a side, or cells, tracks, patches when the comparison counts those, how
many are not settled and need more than 4 times as many, and in
how many the wells differ too much to tell: more wells in the same repeat would help). The fields a side are projected from
the part of the interval of d within wells only (owner, 2026-10-05): the interval
comes from resampling the wells and then their fields as acquired, fields without
cells included, and a nested bootstrap splits its variance into a part between wells,
which more fields of the same wells do not reduce, and a part within wells, which
shrinks as 1/fields. When the part between wells alone is as wide as the difference,
the answer is that the wells differ too much to tell: more wells in this repeat would help.
More biological repeats answer another question: is it reproducible? "Shown" reads "yes, in these wells", and under the
table once that other wells of the same conditions may differ, which 1 or 2 wells a side cannot
judge (owner, 25 December 2026).

**The answer comes from the interval** (owner, 26 December 2026), not from the difference seen:

| The 95% interval of d | The page says |
|---|---|
| excludes 0 | shown: enough |
| lies between −0.2 and +0.2 | enough: any difference is small (below 0.2 SD) |
| anything else | not settled: every difference inside the interval is possible |

A small difference seen with a wide interval is not a small difference: from −0.85 to +1.06, a large
effect is still possible. "SD" is the spread of the cells of the condition and its control.

**Looked at alone.** A feature can be shown here and still be no candidate once all features are
corrected for. It is then not called enough: "just shown when looked at alone, not after correction for
5 features".

**Each well's own mean.** When a field holds several cells, the rule per field answers and the rule per
cell stands beside it, since cells of one field are more alike than cells of different fields. The rule
per field needs 6 fields with cells: with fewer it says "too few fields", never "not met", and the full
report gives the standard error so far.

With one well a side the interval holds no variation between wells, and the
projection is from its fields alone. Two numbers of fields are given (owner, 25 December
2026), both if the difference is as large as seen here: about how many a side would show it
in 1 experiment of 2, and in 4 of 5 (about twice as many; the comparisons whose wells differ too
much for that are counted apart: they need more wells in this repeat). With 2 or more wells a
side the answer, and the header of the plan's table, add "less often if the wells differ": in simulations with 2 wells, 4 of 5 was 3 of
4 without a true difference between wells and 3 of 5 with a small one. They are rounded ranges,
not one number: the interval comes from random draws, and other draws move the projection.
Another pilot experiment could give another number, which the range does not hold. When the two
sides hold different numbers, they count as the equal sides that compare as precisely,
`2·n1·n2/(n1 + n2)` (owner, 26 December 2026): projected from the smaller side, as before, the
number "for 1 experiment of 2" showed the difference in 31 to 44% of simulated experiments, now
in 50%. Close to
"more than 4 times" or to "the wells differ too much" the range has no upper end ("75 or more"). The number for 4 of 5 keeps the same limit of 4 times the fields acquired: a
range that ends beyond it has no upper end, and one that starts beyond it is said as "4 of 5 needs more than 4 times
the fields", also in the plan of the next experiment. Each end of the interval is moved away from d for the number of fields, by
1.32 times with 5 fields a side, 1.13 with 10 and 1.04 with 30: with fields of several cells, the draws
alone called a difference shown in 10 to 12% of simulated comparisons without one at 5 fields a side,
now in 4 to 7%. A draw in which every cell of both sides has the same value (no spot anywhere)
counts as no difference. The answer comes from 400 draws; when resampling
those draws gives another answer in more than 5% of the resamples (shown, small, more fields, more than 4 times
the fields, more wells), it is close to a limit and 4,000 draws are taken. With one observation per field and no wells, no
field or well holds several observations, and the interval of d is the exact one, from the
noncentral t distribution, instead of the bootstrap's; it takes the fields as sampled independently
of each other, which the table cannot show; with fewer than 5 fields with
observations on either side a comparison is "not assessable", never shown: a percentile
bootstrap of 3 fields a side called 22% of null differences shown (audit 10, owner,
2026-10-06). Its interval is still kept for the plan of the next experiment. A feature that
no comparison could assess keeps its row in the table, with the reason, and the answer
counts it ("enough for 2; not assessable for 1"), never ✅. The fields are
projected only for a feature that differs, a candidate of the screen or reproducible across
repeats, and the answer's line says "needs the most if its difference is real": a feature no
test flags gets no projection (audit 10, owner, 2026-10-06). The plan's repeats needed with
twice the fields halve
only that part within wells too. Then one feature at a time,
as tabs: its comparisons, the precision of each well's own mean and its table within
each repeat; the rare phenotype and the fingerprint have their own tabs after the
features. What every tab would repeat (that this is per repeat, what each well's own
mean is for) is said once, in the card's "?", and the assumptions of these answers
once, at its end. With one feature the card is the same, the comparison table given
once, in full. The stopping rules, the repeats a new experiment would need and the
plan `optimise` would make are not in this card: they are in the text report
(`report_full.txt`) and, on the page, in its last section, "Plan the next experiment".

## How precise now, and how many in all

Under the mean-precision rule the answer gives two numbers (owner, 26 December 2026): the
standard error of each well's mean now, as a share of the mean, and about how many fields the
rule needs in all. For example: "The standard error of the mean is now 4.8% of the mean, with 7
images. If further images vary as these do, the rule needs about 16 images in all: a guide." The
rule asks that the upper limit of the standard error be at most 5%, so the number counts both the
error, which falls with the square root of the fields, and the margin of its upper limit, which
narrows too. A field without cells adds nothing to the precision: the number counts the fields
with cells it takes, then the fields to image if as large a share of them hold cells as here. The
text report gives it for the readout, the page for each feature.

The number is given from 5 fields with cells on (owner, 27 December 2026). From fewer, the spread
between fields is too uncertain: in simulated wells with 2 fields the number was half the real need
or less in about 40% of them, with 5 fields in 9 to 20%. Below 5 the page gives the standard error
now, and why there is no number. With several wells it says how many have none: "For 2
wells the number of images the rule needs in all is not given: from fewer than 5 images with cells it
is often far too low."

## Would other fields change the result?

`report.results["answers"]` holds one answer for each feature (or whole feature table) and condition,
against its own control (owner, 27 December 2026). It asks whether the result would stay almost the
same with other fields of the same wells, not whether there is a difference. The rules are in
`sampling_unit.result_rules`.

- **How far it moves.** Whole fields are drawn again in their wells (the draws of the interval of d). The
  standard error of the difference, in SD of both sides together, is taken from them for each repeat, its
  variance multiplied by fields / (fields - wells), since a sample of n fields drawn again shows
  (n - 1) / n of it. The movement is half the width of the 95% range of the mean over the repeats.
- **Enough**: it moves by 0.2 SD or less, or by 20% of the difference or less. With 1 or 2 repeats it is judged
  for 3 repeats like these. With 1 well on a side, the fields can be enough and the wells stay unknown. A repeat with
  fewer than 5 fields on a side is not judged.
- **Fields needed**: the variance falls with 1 / fields.
- **A whole feature table** (an embedding) is read in the same way: the cells of each repeat are projected on the
  direction in which the other repeats moved, which gives one value for each cell. So it needs 2 repeats. The test
  of the whole table is unchanged.
- **Each repeat** shows higher, lower, almost no difference (the 95% range lies inside -0.2 to +0.2 SD) or "not sure".
  **Together**: reproducible (the test across repeats), the repeats disagree, seen in some, or not seen. **What to add**
  follows from both; after 1 or 2 repeats, what to follow first.

## A rare phenotype and a fingerprint

The covariance fingerprint and the rare target are exploratory (plan v2, owner, 2026-10-06):
not yet validated by the benchmark of [the validation protocol](../../common/validation.md); the
answer says so once, in one line, as it does for novelty below.

With a rare label or a fingerprint declared, the answer says, per well, whether the labelled state was
seen in at least `k` fields and how many fields would see it there with the
declared probability, at the share of fields holding it in the data; and
the fingerprint's error with the fields acquired (estimated from random
halves of each well's fields) against its tolerance, with the fields that
would bring it there. A well where more than 10% of the 20 random halves
have no defined error is not judged, and named; below that share the error
comes from the other halves, and the text says the share (owner,
2026-10-05). The answer is ✅ only when every well was judged and is within the tolerance;
as soon as one was not judged it is ⚠️ (owner, 2026-12-22). When no well can be judged, it reads "not judged in any well"
with the reasons, marked ➖. When the fields `optimise` holds back (35% of a well's)
would themselves err by more than the tolerance, the text report says so
once: the held-back judgement cannot confirm that target, and the estimate is
the guide. On the page each target has its own tab, after the features, and a
line at the top of the card. A covariance criterion, the one the guided session declares,
is named the covariance fingerprint ("The covariance fingerprint of DINOv2 (...)"): it
reads how the features vary together, not their whole distribution (plan v2, owner,
2026-10-06). When every declared target is not assessable, an embedding alone with "the whole
distribution" (`tolerances=()`) on groups too small for its components, the answer gives
each reason and says that no declared target can be judged on these data; `optimise` refuses
with the same words. The declaration then says the fingerprint is "not assessable here", not
that optimise judges it, names a covariance criterion "Covariance fingerprint", and a
criterion without a description is said in words ("the covariance of d0, d1, d2 and 5 more
within 0.2"), never by its metric's code name (audit 10, owner, 2026-10-06).

## The stopping rules and the next field: `sufficiency_report`

Novelty, the chance that one more field shows something new, is exploratory (plan v2, owner,
2026-10-06) until [the validation protocol](../../common/validation.md) validates it.

`sufficiency_report(objects, fovs, feature_cols=..., strategies=..., objective=..., orders=..., novelty=..., novelty_target=..., calibration=...)` answers two questions per analysis group of an analysed dataset:

1. **Did each criterion say enough?** (`enough`) For each criterion, judged by its own threshold and not by held-out FOVs: `sampled_enough` (`yes`, `no` or `undefined` on the acquired FOVs; a fixed-effort rule, an `EffortPolicy` or a strategy flagged `effort_rule`, reports `target reached`, since reaching a fixed effort says nothing about the data), after how many FOVs it was first met across the declared acquisition orders (median and 10-90% range), and the FOVs imaged beyond that point. The recorded and the permuted orders are kept apart (`order_kind` in the stops table; the answer gives each kind in its own clause, for example "in 2 of 9 random orders, first met after ..."), never pooled into one median. A rule that cannot be judged yet gives the reason (`insufficient_reason`); the table across groups counts the groups it judged apart from those with too few fields and those where it is undefined, "0 of 27 judged; 12 too few fields; 1 undefined", never "0 of 40" (audit 10, owner, 2026-10-06); and a rule's caveats (the FOV-size warning of the per-field mean-precision rule, the object-unit JCS assumption of random objects) are carried into its sentence (`warnings`, printed as `Caution:`). Verdicts hold only for each criterion and threshold, so compare several.
2. **Would one more FOV show something new?** (`next_fov`, given a `SupportNoveltyEstimator` that defines "new") The chance, its nominal upper bound (Clopper–Pearson on leave-one-FOV-out outcomes, which are not independent, so its coverage is approximate and is checked by the calibration below), and, for a `novelty_target`, the extra FOVs needed before the bound can fall below it: at least this many if none of them shows anything new, and this many if new FOVs keep appearing at the current rate. The target is also added as a criterion to question 1. `new_observations` lists the observations counted as new so they can be inspected in the images: debris or segmentation errors count as new too.

With `few_fovs`, it also counts the FOVs holding a state that fewer than `few_fovs` other FOVs show: a state recurring in two neighbouring FOVs is not new to the next FOV, yet not established either. It also states what the FOVs rule out: a state that no FOV has shown yet is present in at most `1 - (1 - confidence) ** (1 / k)` of FOVs (about `3 / k` at 95%; `unseen_state_max_frequency`), with the extra FOVs needed to rule out states above `novelty_target`. A small chance for the next FOV is not evidence that no rare state remains (preliminary findings, entry 3). `summary()` states both answers in short (the rules in one table across the groups, each caveat once); `summary(detail="full")` gives every number group by group, and the `answer` columns keep one sentence per group and rule. `final` and `stops` keep the full evidence and stop distributions.

The chance can be checked on the dataset itself (`calibration=CalibrationSettings(...)`, or `morphocoverage.calibration.calibrate_next_fov_novelty`). Random subsets of `k` FOVs predict the chance, and the remaining FOVs, judged against the same subset with the same definition, give the actual rate. A FOV shows something new when at least `min_novel_observations` (`m`) of its unsupported cells form one cluster (linked within `epsilon`), so scattered outliers do not add up to a phenotype. Support mirrors that rule: another FOV covers a cell only with at least `m` cells of its own within `epsilon`, so a single stray cell cannot cancel a new state. The two are not exactly symmetric, since support counts cells in a ball of radius `epsilon` while a new state is a single-linkage chain that can reach beyond it (the module docstring of `support_novelty` gives a case that is counted new in two FOVs although it recurs).

No committed script or results table holds this check on the committed data. The table below was computed on 2026-09-28, at the code of the third audit, with the call beneath it (it replaces a table from an unscripted run of 2026-09-24, before later changes to the calibration and to support novelty, whose values were close but not identical). On idr0028 (12 wells of 28 FOVs; 30 standardized intensity features; `epsilon = sqrt(30)`), pooled over wells with 20 draws each:

| FOVs imaged | `m = 2`: predicted | actual | mean nominal 95% bound | bound held | `m = 3`: predicted | actual | bound held |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 5 | 0.159 | 0.134 | 0.61 | 100% | 0.054 | 0.052 | 100% |
| 10 | 0.091 | 0.079 | 0.38 | 99.6% | 0.025 | 0.025 | 100% |
| 20 | 0.060 | 0.057 | 0.23 | 96% | 0.013 | 0.016 | 99.6% |

```python
# from the repository root, with data/crick_idr on sys.path
import numpy as np
import datasets
from morphocoverage.calibration import calibrate_next_fov_novelty
from morphocoverage.strategies import SupportNoveltyEstimator
from morphocoverage.transforms import Standardize

d = datasets.load("idr0028_screenB")
for m in (2, 3):
    novelty = SupportNoveltyEstimator(np.sqrt(30), 1, Standardize(), 2, m)
    table = calibrate_next_fov_novelty(
        d.objects, d.fovs, feature_cols=list(d.features), novelty=novelty,
        fov_counts=[5, 10, 20], draws=20, random_state=0,
        group_cols=list(d.groups), observation_unit="nucleus",
    )
    print(m, table.groupby("fovs_imaged")[["predicted", "actual", "bound", "bound_held"]].mean())
```

The prediction tracks the actual rate at these settings (at 20 FOVs with `m = 3` it is slightly below it). The bound is conservative here, which is not the same as calibrated: the mean bound sits far above the actual rate, and a bound that ignores the data, `1 - 0.05 ** (1 / k)`, would hold about as often, so "bound held" cannot tell the two apart; that needs settings where the actual rate approaches the bound. Each row pools 12 wells of 20 draws, so a share near 96% has a Monte Carlo standard error of at least about 1.3 points (more, since draws within a well are not independent), and one well alone far more. The fourth audit reproduced the table exactly at `random_state=0`, with similar values at other seeds; it is still not tracked as a script and results table. The unscripted run of 2026-09-24 also found that the definition moves the answer a lot: counting any unsupported cells rather than a cluster gave much higher rates, mostly from scattered cells; letting one cell of another FOV support a cluster gave rates near zero, because stray cells cancelled real groups; and at half the distance the bound held less often. Those variants were not rerun, so their numbers are not given here. With no new FOVs among `k` the bound is `1 - 0.05 ** (1 / k)` (0.14 at 20 FOVs) whatever the data. Random subsets treat FOVs as exchangeable, so this does not test drift along the recorded order, and the actual rate is measured on few remaining FOVs when `k` is close to the group size.

In the calibration, a group too small for a count gets a row with `draws=0` and its `reason` rather than being dropped; a criterion passed twice to `sufficiency_report` is refused. It is self-assessment of one dataset; whether a criterion is right in general is a benchmark question.
