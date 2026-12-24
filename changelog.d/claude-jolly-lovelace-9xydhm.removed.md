- **The setting names of 0.3 and earlier are no longer explained** (owner, 24 December 2026). A key
  under `[common]` or `[table]` is refused as any unknown setting (`ENTRY_SETTING_INVALID`), and the
  message lists the known names. An output of 0.3 can no longer be given as the settings of a new run.
- **The comparison with version 0.2.0** (`tools/compare_statistics_0_2_0.py`) and its records in
  `data/reference` are removed. Its exact p-values stay, as a helper of the tests.
