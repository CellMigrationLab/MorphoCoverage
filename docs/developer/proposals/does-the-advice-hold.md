# Does the advice of the report hold?

The report says whether enough was imaged and how many fields and repeats to add. This page checks
that advice on simulated cells whose true difference is known. What was advised was really added, from
the same truth. It was done twice, with the same simulated experiments: with `v0.5.0a3`, and with
`v0.5.0a5`, after the owner accepted the six proposals of the first time.

**In short.** The advice on **fields** holds, as before. The advice on **repeats** now holds too: a true
difference is found in 84 of 100 new experiments, not in 51. Two limits stay. For **small differences** it
is 64 of 100. And **following the advice and testing again** finds a few more differences that do not
exist: 6.1 of 100, not 4.9.

## The promises

A range is the 95% interval. "All situations" are weighed equally, so a share depends on the mix.

| Promise | `v0.5.0a3` | `v0.5.0a5` | Where not to trust it |
|---|---|---|---|
| **"Enough": the result is close to what endless fields of these wells give** (0.2 SD or a fifth) | 98.9% | **Holds.** 98.9% (98.7 to 99.1) of 9,895 | – |
| **"Enough": with other fields of the same wells, the result stays** | 95.2% | **Holds.** 95.2% (94.7 to 95.6) | Fields that vary much: 91%. |
| The same, for the word "reproducible" or not | 87.8% | 88.8% (88.1 to 89.4) keep the same word | A small difference: 81%. "Enough" is about the size, not about this word. |
| **The ± beside the answer** holds what endless fields would give | 93.8% | **Mostly holds.** 93.8% (93.3 to 94.2) | It is not for a second set of fields: it holds that in 81.4% (80.7 to 82.1). |
| **"About n fields": then it is enough** | 95.4% | **Mostly holds.** Then within its limit of the truth: 95.4% (94.5 to 96.2) of 2,191. The number is right in the middle (1.1 times the real need; 0.6 to 1.8 in 8 of 10) | The report itself then says "enough" in only 68%. Expect to be asked for a few more. |
| **"About n fields" for a precise mean of a well**: "enough about 4 times in 10" | 41.9% | **Holds,** as it is now said. 41.9% (40.0 to 43.8) of 2,559 | The number alone. The mean is within 5% of the truth in 86.5%. |
| **"About n repeats": found in about 80 of 100** | 50.6% | **Holds on average.** New experiment: 84.3% (82.4 to 86.0) of 1,587. Repeats added to those there are: 89.3% (87.7 to 90.7), not 65.2% | Small differences: 64% (60 to 68), and 37% when repeats also vary much. Medium 92%, large 99%. |
| **No difference: "reproducible" in at most 5 of 100** | 4.5% | **Holds.** 4.9% (4.3 to 5.6) of 4,032 | After following the advice and testing again: 6.1% (5.4 to 6.9), and 6.9% (5.5 to 8.7) when starting with 3 repeats. |
| **"Candidate"** | 62% | Not a promise: 62% (61 to 64) without any difference, 95% with one | Everywhere. It says that these wells differ, as the report explains. |

**Thirty correlated features** (480 experiments; in three of four, ten features have a difference, else none):

| Promise | `v0.5.0a3` | `v0.5.0a5` | Where not to trust it |
|---|---|---|---|
| A feature without a difference is called reproducible in at most 5 of 100 | 4.2% | **Holds.** 5.0% (4.3 to 5.8) | At least one of them is in 50.4% (46.0 to 54.9) of the experiments. Of the features called reproducible, 14.9% (12.6 to 17.2) have no difference, and 33% (28 to 39) when the true differences are small. |
| "Repeats: n for each condition, about x of y": x are found | 63.1% | **Holds.** A new experiment finds 104.7% (96.8 to 112.5) of the number said | When no feature has a difference: 41% (21 to 60) of the number said. |
| "About n fields make x of y stable" | 98.6% | **Holds.** 98.6% (98.0 to 99.2) of the number said | – |

## What changed the advice on repeats

| | `v0.5.0a3` | `v0.5.0a5` |
|---|---|---|
| "Reproducible" asks that every repeat goes in the same direction | yes | no: the tests decide |
| Repeats advised, in the middle (8 of 10 cases) | 7 (4 to 10) | 11 (8 to 15) |
| Fewer advised than really needed | 52.0% | 27.7% (25.5 to 29.9) |
| True difference found in a new experiment: small | 17.8% | 63.7% (59.5 to 67.7) |
| medium | 57.1% | 92.1% (89.8 to 93.9) |
| large | 79.4% | 98.8% (97.1 to 99.5) |

**The price is more repeats than needed for a large difference:** 9 are advised in the middle, 5 would do.

**Why small differences still fail.** The number comes from the difference seen in the few repeats there are.
A small true difference only gets a number when it looks larger than it is, by chance. So the number
is too small in 69% (65 to 73) of these cases. In the middle 12 are advised and 17 are needed.

**A number of repeats is not always given.** Of the true differences that were not reproducible, 29.5%
(28.3 to 30.8) got one. All shares of "about n repeats" are about these. Of all true differences, 55.6% were
reproducible at once, and 68.3% (67.4 to 69.1) at once or after the advice (62.1% with `v0.5.0a3`).

**A case to see it.** Experiment 607 has a large true difference (0.8 SD). `v0.5.0a3` advised 7 repeats
in all after the first 3, and then said "The repeats disagree", with p = 0.009. `v0.5.0a5` advises 11, and
already says "reproducible" with 7.

```python
import sys; sys.path.insert(0, "data/simulations")
import does_the_advice_hold as d
from morphocoverage.workflows import report

world = d.Truth(d._setting("one", 607), (1, 607))
tables = world.tables(range(7), {d.FIRST: 10})  # range(3): before the advice
found = report(*tables, d._setup(world.names)).results["answers"].table.iloc[0]
print(found[["p", "result", "advice"]])
```

**Testing again after the advice.** Without a difference, 5.2% of the experiments were given a number of
repeats. Of those 208, 13.5% (9.5 to 18.8) became "reproducible" once the repeats were added to the old
ones. In a new experiment of that size it was 4.8% (2.6 to 8.6). So the first repeats, which gave the hint,
should not also prove it.

## The live stop

**DRAFT: the live part with `v0.5.0a5` is still running. The numbers below are those of `v0.5.0a3`.**

4,200 wells, one at a time, their fields in random order; every rule read the same fields. The limit is
the default, 5% of the mean. "Too early": the mean was still more than 5% from the truth. The rules are
the same in both versions, and so is every number.

| Rule | Fields, little / much variation between fields | Distance from the truth (median) | Too early, little / much |
|---|---|---|---|
| **Live session (default)** | 9 / 18 | 1.6% / 2.4% | 4.7% (3.8 to 5.7) / 16.9% (15.3 to 18.5) |
| Counts cells (shown, never decides) | 5 / 5 | 2.2% / 4.5% | 14.0% / 44.8% (42.6 to 46.9) |
| Per field, without the safety margin | 5 / 6 | 2.2% / 3.7% | 13.7% / 37.0% |
| Bootstrap of the fields | 5 / 9 | 2.1% / 3.2% | 11.8% / 29.8% |
| Always 10 fields | 10 / 10 | 1.6% / 3.1% | 4.4% / 27.1% |
| Always 20 fields | 20 / 20 | 1.1% / 2.3% | 0.6% / 14.9% |

- **The default rule is the safest of the rules that watch the data.** Its limit is about the *usual*
  error, not the largest one, so some stops are off by more. It stopped before the usual error was
  really 5% in only 2.8% (2.4 to 3.4) of the wells.
- **Counting cells stops at the minimum of 5 fields,** whatever the wells are like. In the default pair it
  never changed the stop in any of the 4,200 wells.
- These wells have fields that do not depend on their neighbours. With patches or fields side by side the
  stop is worse ([Stopping rules](../../advanced/live/stopping_rules.md)).

## New proposals, for the owner

Nothing of this is changed. The default is to leave the report as it is.

1. **Say that the number of repeats is too small for small differences.** Suggestion, beside "about a 4 in 5
   chance": "For a small difference (0.2 SD) the chance is lower: in simulated data 6 in 10." A larger margin
   for all would not do it: with twice the repeats now advised, the calculated chance for a small difference is
   79% (77 to 81), and large ones would get even more repeats than they need.
2. **Say that the safest proof is a new experiment.** The page already says to choose the number of repeats
   before testing again. Suggestion, to add: "If these repeats gave you the idea, test it on new repeats only."

## The first proposals, all accepted

The owner accepted them on 29 December 2026. They were measured again here.

1. One repeat in the other direction does not forbid "reproducible": the tests decide. **It helped.**
2. 1.5 times as many repeats are advised. **It helped.** The calculated chance of p ≤ 0.05 was 83%; found: 84%.
3. The report says to choose the number of repeats before testing again.
4. ± is "how far it can be from what endless fields of these wells would give".
5. For a precise mean: "enough about 4 times in 10". **Right:** 41.9%.
6. "The repeats go in different directions" replaces "The repeats disagree". It is said in 37% (36 to 39) of the
   experiments without a difference. "Find out why the repeats differ" is said in 14% of them.

## What was simulated

- **One feature:** 16,128 experiments, one condition against its control. True differences: none, 0.2,
  0.5 and 0.8 SD. Repeats 3, 4, 5, 6; fields 3, 5, 10, 20 for each condition and repeat; on average 20, 50 or 200
  cells in a field. Every combination was used equally often.
- **Variation,** from the real data in `data/simulations/decisions/results/real_parameters.csv`. Fields: 2%
  or 12% of the variance. Repeats: 3% shared by both conditions and 1% of their own, or 12% and 8%. The part
  of their own makes the difference change between repeats.
- **Thirty features:** correlation 0.5; 3, 4 or 6 repeats, 5 or 10 fields, 50 cells; 480 experiments. The
  shares there are known less well: to about 4 or 5 points when one experiment counts once, and to 8 points
  for the number of features found with the repeats advised.
- **The answers are the program's.** On three experiments they were compared with the full `report()`: the same.
  "Reproducible" after the advice comes from the same tests without the rest of the report.
- **Not covered:** several wells for each condition and repeat, several conditions, unequal numbers of
  fields, neighbouring fields that are alike, rare cells, embeddings, 1 or 2 repeats, different donors. The advice was
  followed once, not again and again. The candidate test used 999 shuffles, not 9,999.
- Simulated data only. How often a real experiment looks like one of these situations is not known.

Every number of `v0.5.0a5`: `data/simulations/results/does_the_advice_hold.csv`. The numbers of `v0.5.0a3` are
in the same file at tag `v0.5.0a5`. To run it again (a bit more than two hours on four processors), see
`data/simulations/does_the_advice_hold.py`.
