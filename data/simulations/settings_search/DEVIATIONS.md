# Deviations from the plan

`PLAN.md` is unchanged. What was done otherwise, and when it was decided.

**After the pilot (1 to 3 datasets a question), before the full run, 22 December 2026:**

1. `map_across` is added for information and cannot win: average precision with its positives in the
   *other* repeats, as Cell Painting uses it across plates. The planned `map` compares fields
   of one well with each other, which is not how it was published.
2. The classifier reads at most the 128 first principal components of its training cells: without
   this, rotating the embedding changed it, and wide tables took too long.
3. Real data: "cells at the image edge" is a setting of the embeddings only (the CellProfiler tables
   already leave those cells out); CPCNN gives one vector for all channels, so it has no
   channel choice. That leaves 64 embedding settings.
4. Real data: 20 cells a field, and one EfficientNet number in four (320 a channel), for time.
5. Real data: the reference classifier is trained on one unseen repeat and tested on another, over all
   pairs, so it is computed once.
6. Luck: the fields vary at 5 conditions and the conditions at 6 fields, not every combination; 20
   datasets instead of 40.
7. `max_over_trials_reference`: one condition against the control, 10 trials, 39 shuffles, 60 datasets:
   each shuffle scores every trial again.

**Computing time stated before the full run:** about 3 hours on 4 processors (scores 35 min, real data
60, luck 30, chance reference 35, Optuna 30, the rest 20), under 4 GB of memory.

**During the full run:** the neighbour search was compiled with numba. On 40 simulated tables
(all nine scenarios, 1 to 3 repeats) it gives the same numbers exactly, so no result depends on it.
The real-data searches were stopped at 51 of 428 jobs, unread, and started again with faster code
(repeated work removed, principal axes by `eigh`): on real and simulated tables no score differs by
more than 1e-13. CPCNN with its edge cells dropped is no longer a setting: its files mark every cell as
reaching outside the image, so no cell was left. That leaves 63 embedding settings.

**Added at the owner's request, 22 December 2026, before any result of the full run was read:**

8. *Cell or field?* `neighbour` and `classifier` on the same cells read three ways: per cell with the
   field known (own field left out, fields weighing equally), per cell with the field ignored, and one
   average a field, standing for a whole-image feature. All nine scenarios and the real data.
9. *Both kinds mixed:* named features and an embedding of the same simulated cells, scored in one
   table (all columns standardised, or each table brought to the same weight) or apart and averaged.
   Simulations only.

Neither can change which score wins under the plan's rules.

10. *Can an embedding be averaged over a field?* (owner's question; added to 8, after its trial on one
    dataset and before its run): the field as the mean of its cells, their median, their mean and
    spread, or the mean of cells first brought to length 1.

**Added after the real-data results were read, so explorative (`results/real_after.csv`):**

11. The CPCNN setting is so far above the 62 EfficientNet settings that nearly every score finds it. The
    regret is given again among the EfficientNet settings only.
12. The plan judges each score without the reading of its own family, so the scores meet different
    references. The regret is given again with one reference for all.
13. Control wells against control wells: the best score is compared on the same three splits, with the
    rank correlation between the settings' scores for compounds and for control wells.
14. A rule that reads no score, "take the setting with the most features", is added as a baseline
    (`results/most_features.csv`).

**Details the plan left open, fixed before the full run:**

15. Luck: the new fields and new repeats hold 6 fields a condition, and every table 20 cells a field.
16. Optuna: every search uses `neighbour` on named features, 80 searches a line.
