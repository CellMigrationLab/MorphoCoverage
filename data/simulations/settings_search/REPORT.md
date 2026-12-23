# Choosing feature-extraction settings automatically: what we found

A study for issue #606. Plan: [PLAN.md](PLAN.md), fixed before any result. What was done otherwise: [DEVIATIONS.md](DEVIATIONS.md).
Nothing in the package changed. All results are exploratory.

## Summary

You can let a program try many settings and keep the ones that separate your conditions best. It works,
with three conditions.

1. **Keep today's score, `neighbour`.** It asks whether each cell's nearest neighbours come from the same
   condition. No other score beat it clearly enough to replace it, and the same score works for named
   features and for AI embeddings.
2. **Always check the winner on fields the search never saw, against your default settings.** Keep the
   default if the winner is not better there. In simulations the winner of 30 trials was
   truly better than the default 8 times in 10, and 9 times in 10 once confirmed. Six to twelve fields per
   condition and repeat are enough to start.
3. **Use a smart search, and a short one.** Optuna's usual method found with 20 trials what a random search
   needed 100 for.

No score can see through a bad layout. If each condition sits on its own plate, every score rewards the plate.
And on real plates, scores mostly preferred the settings with the most features, so a search can say "measure
more" without teaching you much.

**How to read the numbers.** *Error* runs from 0 (the best setting was chosen) to 1 (no better than picking at
random). In the simulations the best setting is known. On real plates it is not: the reference there is how well
a separate method recognises the compounds on another plate.

## Which score, when

| Features | Situation | Score to use | What fools it | Evidence |
| --- | --- | --- | --- | --- |
| Named | Conditions known | `neighbour`, averaged over the conditions | Uneven brightness (error +0.28), a subgroup of responding cells (+0.22), density (+0.19) | Simulation: error 0.42. Classifier 0.36, whole-table 0.42 (no clear difference). Energy 0.58 and mAP 0.71 are worse |
| Embedding | Conditions known | `neighbour`, on raw values or as today | The same, less strongly | Simulation: 0.24 whatever the scaling. Energy on whitened values 0.20 (no clear difference) |
| Both | Conditions known | `neighbour` on one joint table, each column standardised | As above | Simulation: 0.28, against 0.36 when each kind is scored apart |
| Any | One hard condition among easy ones | The same average, then look at the hardest condition | Ranking by the worst condition alone is noisier: 0.50 against 0.42 (named) | It does help the hardest condition itself: 0.48 against 0.54 |
| Any | Conditions not known | `neighbour`, with the wells as if they were conditions | Differences between wells that are not biology | Simulation: named 0.27, embeddings 0.11; as good as knowing the conditions |
| Any | One repeat | `neighbour` | Nothing says whether it holds in another repeat | Simulation: named 0.81, embeddings 0.45. With 3 repeats 0.62 and 0.37 |
| Any | Conditions on separate plates | **None** | Everything: all scores rise, by 2 to 65 times their usual variation | Change the layout; no score repairs it |

## The six questions

### 1. Which score finds the best settings?

Average error over six simulated situations (`results/verdicts.csv`), each score with its best scaling:

| Score | Named | Embeddings |
| --- | --- | --- |
| Classifier tested on a held-out repeat | 0.36 | 0.24 |
| `neighbour` (today's default) | 0.42 | 0.24 |
| `whole_table` | 0.42 | 0.22 |
| `energy` | 0.58 | 0.20 |
| mAP, positives within a repeat | 0.71 | 0.40 |

**Under the rules of the plan, no score replaces the default.** The classifier's advantage for named features
(0.06) could be chance (95% interval: from 0.16 better to 0.03 worse). So could every advantage for embeddings.

One rule turned out stricter than we expected. A score was to be ruled out if losing cells, with nothing else
changed, moves it by more than half the usual difference between settings. **Nearly every score fails this,
today's default included** (0.55 for a limit of 0.50 with named features). Only `whole_table` passes for named
features, and it is not better than the default. The practical lesson is in step 2 of the strategy.

**Does scaling matter for embeddings?** Standardising each column does change the geometry, as suspected:
rotating an embedding then changes the score. For `neighbour` it costs nothing (0.24 with or without). For `energy`
and `whole_table` it matters a great deal: 0.43 and 0.48 on raw values, 0.20 to 0.28 otherwise.

**Real plates** (8 plates, 8 compounds, public Cell Painting data; 28 named settings and 63 embedding settings).
For named features, `whole_table` came closest to the reference (error 0.01), then `energy` (0.05);
`neighbour` had 0.29 (0.19 when all scores face the same reference). But a rule that reads no score at all,
"take the setting with the most features", did as well as the best of them (0.01). The real data therefore
cannot settle which score is best. For embeddings, one network (CPCNN, trained on this type of image) was so far
ahead that nearly every score found it.

### 2. What fools the scores?

- **A batch between repeats:** nothing, because conditions are compared within a repeat.
- **A batch that follows the conditions:** everything. No score survives it.
- **Brightness that varies between wells** hurts every score (error +0.1 to +0.3), the classifier most.
- **Density:** hurts `neighbour`, `whole_table` and the classifier by up to 0.3, mAP hardly.
- **Fewer cells:** most scores fall when cells are lost. With 8 cells a field instead of 40, `neighbour` falls
  from 0.121 to 0.094 with nothing else changed. A setting that drops cells is therefore penalised, rightly or not.
- **Position on the plate:** control wells given names of their own reached 64% of the compounds' best score with
  named features (`neighbour`), and 42 to 44% with embeddings. Much of a "good" score is the place in the plate.

### 3. Can settings with different numbers of features be compared?

**Partly.** Extra numbers that carry nothing change nothing, if columns are not standardised. Standardising them
inflates `energy` (2 to 11) and `whole_table` (0.7 to 4.2) for the same information; `neighbour`, mAP and the
classifier hold. Extra numbers that are pure noise lower `neighbour`, as they should, but push mAP to its maximum
even when the conditions do not differ: do not use mAP to compare sizes. Whitening on the control cells becomes
erratic when the embedding has as many numbers as there are control cells, or more. So: `neighbour`, raw or
standardised, for 32 to 1,024 numbers.

### 4. Without known conditions, or with one repeat

Treating each well as a condition works as well as knowing the conditions, with at least two wells per
condition. Do not subtract the score between control wells: that made choices worse (0.64 to 0.99).
With one repeat a search still helps with embeddings (0.45) but hardly with named features (0.81).

### 5. How much data before the winner is really better?

Simulated searches with `neighbour` on named features, 20 experiments a line, 30 random trials
(`results/luck.csv`). "Truly better" means better than the default setting in the simulation's truth.

| Fields per condition and repeat | Error, 1 repeat | Error, 3 repeats | Truly better, 3 repeats | The same, once confirmed on new fields |
| --- | --- | --- | --- | --- |
| 3 | 0.55 | 0.42 | 80% | 92% |
| 6 | 0.39 | 0.32 | 84% | 89% |
| 12 | 0.37 | 0.25 | 85% | 94% |
| 24 | 0.32 | 0.24 | 88% | 90% |

- **Fields:** the big gain is from 3 to 6; beyond 12 little is added.
- **Repeats:** three repeats help more than twice the fields in one repeat.
- **Conditions:** 2, 5 or 10 made no clear difference.
- **Trials:** 10 instead of 3 helps most (error 0.54 to 0.35 with 6 fields, 3 repeats); 30 gives 0.32, and 100 no better.
- **The winner's score is always too high:** by 27% on average against new fields, 38% against
  new repeats. Report the score on the fields set aside, not the one the search ended with.
- **Confirming** raises "truly better" from 81% to 90% on new fields, over all lines of the table and the other
  designs. On three new repeats it was 85%.

**The comparison with chance** (`max_over_trials_reference`; 60 searches a line, 10 trials, p at or below 0.05,
`results/reference.csv`) is right only when whole wells are shuffled:

| Wells per condition and repeat | What is shuffled | False alarms, nothing differs | Real differences found |
| --- | --- | --- | --- |
| 1 | fields | **88%** | 100% |
| 2 | fields | **48%** | 98% |
| 2 | whole wells | 2% | 7% |

Two wells always differ a little, and with one well per condition that looks like a treatment. So name the wells,
and read a small p without them as "these wells differ", nothing more. With two wells per condition the correct
version almost never finds a real difference: it needs more wells. How often it errs depends on how different the
simulated wells are; that it errs does not.

### 6. Which Optuna choices matter?

Simulated searches, named features, 80 per line (`results/optuna.csv`):

| Search | 20 trials | 50 | 100 |
| --- | --- | --- | --- |
| Random | 0.27 | 0.26 | 0.22 |
| **TPE (Optuna's default)** | **0.19** | 0.20 | 0.18 |
| TPE, stopped early (median) | 0.19 | 0.19 | 0.21 |
| CMA-ES | 0.20 | 0.19 | 0.19 |
| Two scores at once (mean and worst) | 0.27 to 0.30 | 0.20 to 0.24 | 0.19 to 0.23 |

- **The method matters:** TPE beats random at 20 trials by 0.08 (interval 0.03 to 0.13).
- **More trials hardly matter** beyond 20 to 50 with these 5 settings. More settings may need more.
- **Stopping bad trials early** gave no clear gain over plain TPE for the same number of extracted fields.
- **Two scores at once** gave no clear gain.

### Extra: cell or field, and averaging embeddings

- **Score cells, not field averages:** the same or better in simulations (named 0.42 against 0.54; embeddings
  0.24 against 0.27, no clear difference).
- **An embedding can be averaged over a field.** It is safe with `neighbour`, worse with the classifier (0.24
  against 0.39). The median, or adding the spread, did not clearly help.
- **Record the field.** Leaving out a cell's own field did not change which setting won, but ignoring it nearly
  doubles the score when nothing differs (0.08 to 0.15).

## Recommended strategy

1. **Layout first.** Every condition on every plate. Name some control wells as if they were conditions.
2. **Set fields aside** before the search: half of them, or better a whole repeat. Measure the *same cells* in
   every trial, so that no setting wins or loses by dropping cells.
3. **Trial 0 is your default.** Then 20 to 50 trials with Optuna's TPE. No early stopping.
4. **Score each trial** within each repeat, with the cell's own field left out:

   | | Score | Scaling | Conditions |
   | --- | --- | --- | --- |
   | Named features | `neighbour` | each column standardised (today's) | average, then look at the worst |
   | Embeddings | `neighbour` | raw or standardised | the same |
   | Both | `neighbour`, one table | each column standardised | the same |

5. **Read the control wells, not the p-value.** The comparison with chance needs named wells, several a condition. If wells of the same control separate nearly as well as your conditions, the
   search is choosing on position, not biology.
6. **Confirm** the winner against trial 0 on what you set aside. Not better: keep the default.
7. **Prefer the simpler setting** when two are close: more features usually score a little higher.
8. **Report it as exploratory.** The final claim needs biological repeats and its own statistics.

## What remains unknown

- **The real best setting on real images.** The plates only offered settings already measured, and each compound
  sat in the same well on every plate, so compound and position cannot be separated.
- **Whether "more features is better" holds** outside this dataset.
- **Whole-image embeddings:** averages of cells stood in for them.
- **Whether CPCNN had seen these compounds** when it was trained ([Moshkov 2024](https://doi.org/10.1038/s41467-024-45999-1)).
- **Bigger searches,** with more than 5 settings, and searches on embeddings: the Optuna comparison used named
  features only.
- **mAP as published** compares wells across plates ([Kalinin 2025](https://doi.org/10.1038/s41467-025-60306-2));
  our version for that did better (0.66 named, 0.30 embeddings) but still not better than `neighbour`.

## Questions for you

1. **Should the check on unseen fields become part of every search?** Suggested answer: yes. It is proposed for
   fiberfeatures and MorphoFeature in separate pull requests.
2. **Should searches rank settings by the average over conditions instead of the worst one, which is today's
   default?** Suggested answer: yes for searches, with the worst condition shown beside it.
3. **Should embeddings skip the column standardisation in `score_parameter_trial`?** Suggested answer: no change
   needed while `neighbour` is the default; add it only if `energy` is to be used on embeddings.
