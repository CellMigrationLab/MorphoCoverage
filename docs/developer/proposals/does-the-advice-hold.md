# Does the advice of the report hold?

The report says whether enough was imaged and how many fields and repeats to add. This page checks
that advice on simulated cells whose true difference is known. What was advised was really added, from
the same truth. Tested: tag `v0.5.0a3`. What was changed afterwards is at "Proposals, all accepted".

**In short.** The advice on **fields** holds. The advice on **repeats** does not: a true difference was
found in 51 of 100 new experiments, not in 80. The main reason is a rule, not chance: "reproducible"
asks that every repeat goes in the same direction, and the number of repeats is calculated without it.

## The promises

A range is the 95% interval. "All situations" are weighed equally, so a share depends on the mix.

| Promise | Found | Where not to trust it |
|---|---|---|
| **"Enough": the result is close to what endless fields of these wells give** (0.2 SD or a fifth) | **Holds.** 98.9% (98.7 to 99.1) of 9,895 | – |
| **"Enough": with other fields of the same wells, the result stays** | **Holds.** 95.2% (94.7 to 95.6) | Fields that vary much: 91%. |
| The same, for the word "reproducible" or not | 87.8% (87.1 to 88.4) keep the same word | A small difference: 80%. "Enough" is about the size, not about this word. |
| **The ± beside the answer** | Holds the truth in 93.8% (93.3 to 94.2), but a second set of fields in only 81.4% (80.7 to 82.1) | Everywhere: two sets of fields both vary. |
| **"About n fields": then it is enough** | **Mostly holds.** Then within its limit of the truth: 95.4% (94.5 to 96.2) of 2,191. The number is right in the middle (1.1 times the real need; 0.6 to 1.8 in 8 of 10) | The report itself then says "enough" in only 68%. Expect to be asked for a few more. |
| **"About n fields" for a precise mean of a well** | **Does not hold.** Its rule is met in 41.9% (40.0 to 43.8) of 2,559 | Everywhere. The mean is within 5% of the truth in 86.5%. |
| **"About n repeats": found in 80 of 100** | **Does not hold.** New experiment: 50.6% (48.1 to 53.1) of 1,512. Repeats added to those there are: 65.2% (62.8 to 67.6) | Small differences (18%), and medium ones when repeats vary much (37%). It holds for large ones (79%), and for medium ones when repeats vary little (82%). |
| **No difference: "reproducible" in at most 5 of 100** | **Holds.** 4.5% (3.9 to 5.2) of 4,032 | After following the advice and testing again: 5.5% (4.8 to 6.3), and 7.5% (6.1 to 9.3) when starting with 3 repeats. |
| **"Candidate"** | Not a promise: 62% (59 to 65) without any difference, 95.5% with one | Everywhere. It says that these wells differ, as the report explains. |

**Thirty correlated features** (480 experiments; in three of four, ten features have a difference, else none):

| Promise | Found | Where not to trust it |
|---|---|---|
| A feature without a difference is called reproducible in at most 5 of 100 | **Holds.** 4.2% (3.5 to 4.8) | At least one of them is in 45.2% (40.8 to 49.7) of the experiments. Of the features called reproducible, 13.6% (11.3 to 15.9) have no difference, and 32.5% (26.5 to 38.5) when the true differences are small. |
| "Repeats: n in all, for about x of y" | **Does not hold.** A new experiment finds 63.1% (57.6 to 68.6) of the number said | Repeats that vary much: 53%. Small differences: 35%. |
| "About n fields make x of y stable" | **Holds.** 98.6% (98.0 to 99.2) of the number said | – |

## Why the repeats advised are too few

Two reasons add up. In the 1,512 experiments that were given a number of repeats:

| New experiment with the repeats advised | Found |
|---|---|
| p ≤ 0.05, the only thing that is planned for | 70.0% (67.6 to 72.2) |
| "Reproducible": p ≤ 0.05 **and** every repeat in the same direction | 50.6% (48.1 to 53.1) |

**1. The same direction in every repeat.** With more repeats it becomes more likely that one goes the
other way. So more repeats can make "reproducible" *less* likely. For a difference 1.2 times as large as
its SD between repeats:

| Repeats | 3 | 4 | 6 | 8 | 12 | 24 |
|---|---|---|---|---|---|---|
| p ≤ 0.05 | 23% | 38% | 66% | 83% | 97% | 100% |
| "Reproducible" | 23% | 38% | 47% | 38% | 23% | 6% |

**2. The number comes from few repeats.** Three or four repeats that happen to look alike give a number
that is too small. It was below the real need in 52% (50 to 55) of the cases, and in 95% for small
differences.

**A case to see it.** Experiment 607 has a large true difference (0.8 SD). The report of its 3 repeats
advises 7 in all (and 14 fields, not 10). With 7, p = 0.009, and the report says "The repeats disagree.
Check why the repeats differ". With the 14 fields too it is not reproducible.

```python
import sys; sys.path.insert(0, "data/simulations")
import does_the_advice_hold as d
from morphocoverage.workflows import report

world = d.Truth(d._setting("one", 607), (1, 607))
tables = world.tables(range(7), {d.FIRST: 10})  # range(3): before the advice
found = report(*tables, d._setup(world.names)).results["answers"].table.iloc[0]
print(found[["p", "result", "advice"]])
```

"The repeats disagree" is also said in 40% of the experiments *without* any difference: wells that vary
in the usual way are enough for it.

## The live stop

4,200 wells, one at a time, their fields in random order; every rule read the same fields. The limit is
the default, 5% of the mean. "Too early": the mean was still more than 5% from the truth.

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

## Proposals, all accepted

The owner accepted the six proposals on 29 December 2026. They are in the report since version 0.5.0. The
numbers on this page are those of `v0.5.0a3`, before the change; the simulation was not run again.

1. **Should one repeat in the other direction forbid "reproducible"?** Suggestion: no. Let the test
   decide, and say "in 6 of 7 repeats" beside it. Then 75% of the medium differences are found
   now or after the advice, not 71%, and 94% of the large ones, not 92%. The price without a difference:
   5.1% (4.5 to 5.9) now, not 4.5%, and 6.2% (5.5 to 7.0) after the advice, not 5.5%. The number of
   repeats then means what it says.
2. **Should the number of repeats be larger?** Suggestion: after 1, advise 1.5 times as many. The calculated
   chance of p ≤ 0.05 is then 83% (82 to 84), not 70%. Until then, do not say "at least a 4 in 5 chance".
3. **Testing again after adding repeats.** Suggestion: one sentence, "Decide the number of repeats
   before you look again: testing after each new repeat finds more differences that do not exist."
4. **The words of ±.** Suggestion: "± is how far it can be from what endless fields of these wells would
   give". That is what it holds.
5. **Fields for a precise mean.** Suggestion: say that after these fields the rule is met about 4 times in 10.
   A larger number was not tested.
6. **"The repeats disagree".** Suggestion: say "the repeats go in different directions", which is what is
   seen, and keep "check why" for a repeat that stands far from all the others.

## What was simulated

- **One feature:** 16,128 experiments, one condition against its control. True differences: none, 0.2,
  0.5 and 0.8 SD. Repeats 3, 4, 5, 6; fields 3, 5, 10, 20 for each condition and repeat; on average 20, 50 or 200
  cells in a field. Every combination was used equally often.
- **Variation,** from the real data in `data/simulations/decisions/results/real_parameters.csv`. Fields: 2%
  or 12% of the variance. Repeats: 3% shared by both conditions and 1% of their own, or 12% and 8%. The part
  of their own makes the difference change between repeats.
- **Thirty features:** correlation 0.5; 3, 4 or 6 repeats, 5 or 10 fields, 50 cells; 480 experiments. The
  shares there are known less well: to about 4 or 5 points when one experiment counts once.
- **The answers are the program's.** On three experiments they were compared with the full `report()`: the same. "Reproducible"
  after the advice comes from the same tests without the rest of the report.
- **Not covered:** several wells for each condition and repeat, several conditions, unequal numbers of
  fields, neighbouring fields that are alike, rare cells, embeddings, 1 or 2 repeats, different donors. The advice was
  followed once, not again and again. The candidate test used 999 shuffles, not 9,999.
- Simulated data only. How often a real experiment looks like one of these situations is not known.

Every number: `data/simulations/results/does_the_advice_hold.csv`. To run it again (about 90 minutes on four
processors), see `data/simulations/does_the_advice_hold.py`.
