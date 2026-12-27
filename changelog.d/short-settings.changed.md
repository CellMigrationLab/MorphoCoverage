- `morphocoverage check` on a feature output lists on stderr the settings left at their default, and
  `settings_used.toml` marks them `# default` (Spec ADR 0007 A16, owner decision of 26 December
  2026: a setting that has a default may be left out, in every program). The settings that must be
  given do not change: `entry.aim` and `entry.features`.
