- **`score_parameter_trial` says what it left out, and refuses settings it cannot use.** A shared
  repeat with too few fields was dropped from a pair's median without a word; `limitation` and the
  pair's `reason` now name it (the score is unchanged). A batch column without a value read as
  clean or as split; it reads "not assessed". Without a control, a capped score (`max_points`)
  depended on the order of the rows, through the order of the conditions in a pair; the pairs now
  follow their natural order, so such a score may differ once from an earlier run, and which of
  the two is `condition` and which `reference` in `pairs` can swap. `k`,
  `max_points`, `random_state`, `batch_col`, `weights` and `pairs` are checked.
  `src/morphocoverage/sampling_unit/trial_score.py`; tests `tests/test_trial_score.py`.
