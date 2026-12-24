- Seven private names that were repeated in a second module without need
  (`schema._UNIT_ALIASES`, `schema._check_planes_as_fields`, `retrospective._text.unit_plural`
  and four helpers of `retrospective.adequacy`). Each stays where it is defined.
  No result changes.
- **Public names that nothing uses are removed**: `transforms.ColumnWeights`,
  `calibration.pool_calibration`, `workflows.benchmarks.grid_warnings` (`Benchmark.summary` still gives
  the warnings), `strategies.scalar_precision.required_fovs`, `statistics.first_detection_fovs` (use
  `fovs_to_detect(..., 1)`), `StrategyResult.runtime_seconds` (use `compute_seconds`),
  `integrity.CHECKS`, `metadata.OPTIONAL_GROUP_COLUMNS` and `retrospective.report.SHORT_QUESTIONS`; and
  four repeats of names kept elsewhere: `DEFAULT_UNIT_WORD` and `PLANE_LEVEL_UNITS` in `schema`,
  `RELATIVE_TOLERANCE` in `strategies.scalar_precision`, `sampling_profile` in `retrospective.report`.
