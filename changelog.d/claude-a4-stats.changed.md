- **One comparison has one d and one p.** The panels under a feature figure, the heatmap, the
  tables and the figure legends show the same numbers: those of the report's table, normalised to
  the control and with the same number of observations from each repeat. The panels no longer change
  between raw and normalised values, and every pair of conditions is compared, also with several
  controls. `d_all` and `p_all` in the pairs CSV pool every raw value.
- **A very small repeat is no longer left out of the exploratory test.** Every observation is used,
  and a warning beside the result names the repeat and says what can be done. A condition whose
  repeats hold only part of the control's is compared with the control of its own repeats, where it
  had no test before.
- **Groups of cells**: a result with fewer than 5 cells found and fewer than 5 expected keeps its p,
  with the warning "too few cells". The shares shown are those of the repeat in the middle, so they
  go the way of most repeats.
- The heatmap sorts the features that are not candidates by the size of their d. A field is not
  flagged as unusual for a difference of one step of the data. The change of the median is left out
  where each repeat holds one value.
- `class_contrast` keeps a very small repeat too, so its d and p change where there is one.
  `measurement_figures(discovery=...)` shows the d and p of `compare_measurements`.
- `<feature>_pairs.csv` has one row for each pair, without the column `values` (raw or normalised).
  `pairwise_contrasts` has no `references` any more, and `APART`, `APART_MARK` and
  `PAIR_NOTE_SEVERAL` are gone: every pair is compared in the repeats it shares.
