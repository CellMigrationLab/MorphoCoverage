- **The setting names of 0.3 and earlier are no longer explained:** a key under `[common]` or `[table]` is refused as
  unknown, and an output of 0.3 cannot be given as settings. Write a new file with `morphocoverage settings -o FILE`.
- Public names that nothing used: `transforms.ColumnWeights`, `calibration.pool_calibration`,
  `workflows.benchmarks.grid_warnings` (use `Benchmark.summary`), `strategies.scalar_precision.required_fovs`,
  `statistics.first_detection_fovs` (use `fovs_to_detect(..., 1)`), `StrategyResult.runtime_seconds` (use
  `compute_seconds`), `integrity.CHECKS`, `metadata.OPTIONAL_GROUP_COLUMNS`, `retrospective.report.SHORT_QUESTIONS`, the
  benchmark scores `FrechetError`, `EnergyError` and `MMDError`, `distances.frechet_distance` and `distances.mmd_squared`.
- The module `moved_settings`, and `tools/compare_statistics_0_2_0.py` with its records.
