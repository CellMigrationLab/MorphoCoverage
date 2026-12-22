- **`--set` is read by the settings parser every MorphoBricks brick shares** (`_brick_settings.parse_set`). A key set
  twice is refused (the last value was kept without a word), and so is a second line inside one `--set` (it was
  dropped). A deeper key can be named: `--set 'entry.select.channel="x"'` changes that column's value and keeps the
  others of the settings file; `--set 'entry.select={channel="x"}'` still replaces the whole table. Refusals keep the
  code `ENTRY_SETTING_INVALID`; their `subjects` now hold the whole `--set` item. No result changes.
