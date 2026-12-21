# Changelog

## Unreleased

### Breaking

- **MorphoCoverage now depends on morphobricks-preprocessing (v0.11.3) and uses its entry code**
  (owner decision D5 of 21 December 2026, which reverses "MorphoCoverage pins no MorphoBricks
  library" of 19 November 2026). `pip install morphocoverage` now also installs
  `morphobricks-preprocessing` from its `v0.11.3` tag, which brings `morphobricks-normalization`,
  `pyarrow`, `tifffile` and `imagecodecs`, and needs NumPy 2 (the floor moves from 1.24 to 2.0).
  The run record (`morphobricks_entry.json`), its identity, reuse or refusal of an existing
  output, the output's place and its exclusive publication are preprocessing's code, no longer a
  copy; `import morphocoverage` still loads no MorphoBricks library (the entry loads it on first
  use, about a second). What you may notice:
  - **An earlier output is not reused**: the record's `brick` part now holds the thread setting
    (`brick.threads`, recorded, not identity; it was `execution.threads`), `weights` and
    `provider_manifest_sha256`, and the libraries no longer list `pip`, `setuptools` or `wheel`,
    so the identity differs: give a new output folder (the code identity of a new version
    differed anyway).
  - **An output written under an uncertain code identity** (an editable install, a library
    without `RECORD`) now warns `EntryIdentityWarning` when it is written, saying it will never be
    reused, and the `ENTRY_IDENTITY_UNCERTAIN` refusal names the library to reinstall when a
    library, not MorphoCoverage, is what is uncertain.
  - **`ENTRY_OUTPUT_PLACE` for an output inside the feature output** now reads "is inside the run
    folder" (preprocessing's text; the feature output is MorphoCoverage's run folder), was "the
    feature output". The code and the refusal are unchanged.
  - **Parquet is always readable**: `pyarrow` comes with preprocessing, so the refusal "Parquet,
    which needs pyarrow, not installed" is gone (it can no longer happen); a `pyarrow` that is
    installed but cannot be imported is still `coverage_table_unreadable`.
  - Running the entry from a source tree that is not installed (no `pip install -e .`) now raises
    `PackageNotFoundError` instead of writing an output with an uncertain identity.
  The two setting refusals MorphoCoverage raises itself (`ENTRY_SETTING_MISSING`,
  `ENTRY_SETTING_INVALID`) keep a small local copy of preprocessing's constructors until those are
  public (roadmap GR1); their texts are unchanged and tested against preprocessing's. Results do
  not change. `src/morphocoverage/workflows/_entry_record.py`, `_entry_errors.py`, `_snapshot.py`
  (`_entry_identity.py`, `_entry_publish.py` removed); tests `tests/test_entry_conformance.py`,
  `tests/test_entry.py`.

- **The entry's settings moved to `[entry]`: `[common]` keeps no key and `[table]` is gone**
  (MorphoBricks-Spec ADR 0013 and its amendment of 16 December 2026). Every key of the run is in
  `[entry]`, under the same name: `object_set`, the guided session's answers (`aim`, `features`,
  `readout`, `observation_unit`, the controls, `design`, ...) and `n_jobs` (were in `[common]`),
  and a feature table's `format`, `fovs`, `columns`, `group_cols` and `select` (were in
  `[table]`). `[common]` is for the keys several bricks share (`channel_ids`, `device`,
  `keep_border_objects`), none of which MorphoCoverage takes. `[objective]`, `[rare]` and
  `[calibration]` stay. **How to update a file:** move every line of `[common]` and `[table]`
  under `[entry]` unchanged (`[table.columns]` becomes `[entry.columns]`), or write a new file
  with `morphocoverage settings -o FILE --feature-output OUTPUT`. An old file, mapping or `--set
  common.aim=...` is refused (`ENTRY_SETTING_INVALID`), one line per key with its new place and
  the line to write; `load_settings`, `update_settings` and `save_settings` raise `SettingsError`
  with the same lines, and `save_settings` writes nothing. An earlier output given as the
  settings still works, its recorded keys read under the new names (its `settings_used.toml`
  given as a file says to give the folder). The recorded settings change names, so an output of
  0.3 is not reused: give a new output folder. Results do not change.
  `src/morphocoverage/moved_settings.py`; tests `tests/test_moved_settings.py`.

### Added

- **Parameter-search scores: one number per trial of a parameter search.**
  `morphocoverage.sampling_unit.score_parameter_trial(objects, fovs, features=..., method=...,
  control=..., pairs=..., weights=..., options=TrialScoreOptions(...))` scores how well one
  trial (a segmentation or feature-extraction setting run on the same fields) separates the
  conditions within the biological repeats, so an optimiser can compare trials. Three scores,
  ported from fiberfeatures' optimizer study (draft PR #363): `neighbour` (A, the default for
  now: the field-weighted nearest-neighbour lift over chance), `energy` (B: the energy distance
  between field means) and `whole_table` (C: the whole-table test's mean projection); which
  one to use is still to be benchmarked. Without a control, or when the design is unpaired, every
  pair of conditions sharing a biological repeat is scored and the others are listed as
  `not_paired`. One shared repeat is scored with its limitation stated; none, a missing feature,
  a field without a complete observation or no varying feature give a stated status
  (`not_assessed`, `not_comparable`), never a 0. A batch column is reported (`batch_flag`), not
  penalised. Not in the top-level `__all__`.
  `src/morphocoverage/sampling_unit/trial_score.py`, `_trial_methods.py`;
  `docs/advanced/optimise/parameter_search_scores.md`; tests `tests/test_trial_score.py`.

- **The unpaired design: a test for conditions imaged in different biological repeats
  (MorphoBricks-Spec ADR 0017).** In a tissue microarray each condition comes from different
  patients, so no biological repeat holds both a condition and its control and the paired t-test
  has nothing to pair. Declare `design = "unpaired"` under `[entry]`, or
  `Setup(design="unpaired")`, and question 9 opens with Welch's t-test on the biological-repeat
  means: the number of biological repeats on each side, the fold change (or difference) with its
  95% interval, t, degrees of freedom, p and q. It needs 3 biological repeats on each side and the
  `repeat_group` column; a comparison it cannot test is listed with its reason, never left out.
  More cells or fields of one patient never count as more repeats, and one patient in several
  folders is refused until the folders are merged. A patient imaged without cells is named beside
  n. A difference it finds *differs between these biological repeats*; the report does not call
  it reproducible (`evidence_level` keeps the value `reproducible` in `feature_discovery.csv`).
  It is the one test across biological repeats: the randomization over whole repeats and the
  ranking made from it are left out under this design. What reads the control of the
  same repeat is "not assessed under the unpaired design". From Python alone:
  `morphocoverage.sampling_unit.unpaired_contrast`. False-positive rate and power by simulation:
  `data/simulations/unpaired_welch.py`, read in `docs/advanced/report/conditions.md`.
  **The default is `"paired"` and paired results do not change.** The design is never read from
  the tables: the data check names the setting when the tables pair nothing. The settings
  record, the settings template and `guided_answers.json` now list the design.
  Not in this first version, to be added later: panel A does not draw the test's interval, and
  the planning text does not give its power.

### Changed

- **The report says when the cell-level screen and the test across repeats disagree in direction
  (#738).** A feature can pass both with opposite signs, for example when one repeat holds most
  of the cells. `feature_discovery.csv` then has `screen and repeat means in opposite directions` in
  `evidence_note` (it was empty), and the report gives a caution naming the features. Both
  designs. `evidence_level`, every p and q and every mark are unchanged.
  `src/morphocoverage/_statistics_roles.py`; tests `tests/test_statistics_roles.py`,
  `tests/test_unpaired_limits.py`.

- **`tests_cell_level.csv` and `heatmap_d.csv` say when no paired test was run (#727).** When the
  repeats were not paired (unpaired tables, or a declared unpaired design), both files gain a last
  column, `test_across_repeats`: `paired t-test not run: <code>`, `Welch's t-test`, or `Welch's
  t-test not run: <code>`. A `False` in `significant_across_repeats` is then not read as a
  negative test. The files of a paired report are unchanged.
  `src/morphocoverage/_statistics_roles.py` (`across_column`); tests
  `tests/test_unpaired_limits.py`, `tests/test_unpaired_screen.py`.

- **One individual in several folders: the folders are no longer presented as independent
  (#737).** When a repeat group holds several folders of one condition (`repeat_group_merged`),
  the test across repeats was already refused, but other parts still counted and resampled the
  folders without saying so. "Did I image enough?", "Do the conditions differ?" and the figure
  legends now say that the folders are not independent. No number changes.
  `src/morphocoverage/workflows/_unpaired_answer.py`; tests `tests/test_unpaired_limits.py`.
- **The page of a report written again into the same folder lists this report's files only
  (#726).** `html_report` read the files to carry from `figures/` by their time, with a second of
  allowance, so a file an earlier report had just written there (an old `<feature>_pairs.csv`) could
  appear on the new page. The figures are now written in a staging folder and moved into
  `figures/` once the page is made. A file an earlier report left there is not deleted, since it may
  be yours, and `zip_results` without `since` still includes it: give a new folder to have only
  this report's files. A page that fails leaves the earlier figures as they were.
  `src/morphocoverage/workflows/html_report.py`; tests `tests/test_html_report.py`.

- **Question 6 no longer calls influence checked when no group could be weighed (#725).**
  "Checked" now means at least one group was weighed: at least one field was left out and the
  result recomputed. When every group has fewer than 4 fields, or a mean of 0, nothing was
  weighed: "influence" is left out of the inspection's `checked` setting, and the report says
  so. With 3 fields in every group the short and full texts read "No field stands out under the
  declared thresholds (count checked). Influence on the result was not checked: no group could
  be tested by leaving one field out (fewer than 4 fields in 6 groups)." (they read "(influence,
  count checked)"), and the answer at a glance reads "no field stands out; influence not checked:
  no group could be tested by leaving one field out (fewer than 4 fields in 6 groups)" (it read
  "no field stands out; influence not judged in 6 groups (fewer than 4 fields)"). The fields
  listed, every statistic, p-value and table are unchanged. With one group weighed, influence
  stays checked and the other groups are named as before. When groups are also set aside for
  another reason (no control in their repeat, one paired repeat, negative values), the reasons are
  all said in one list, in the answer at a glance and in the short and full text. Owner decision 13 of 15 December 2026.
  Reproducibility needs biological repeats; the field, never the cell, is the unit left out.

- **A missing condition or repeat column is worded so no row reads as a replicate.** The
  sentence in the report's settings, the page's data card and the data check now says "No
  biological repeat column: all rows are read as one biological repeat, named 'single';
  reproducibility across biological repeats cannot be assessed." and "No condition column: all
  rows are read as one condition, named 'single'." (it said "every row is one ..."). The text
  summary of an embedding-only report (`result.summary()`, the entry's `report_short.txt` and
  `report_full.txt`) now carries this sentence too; it had no settings line. Labelled tables
  are unchanged.

- **A direct `sufficiency()` call without a FOV table gives `<NA>`, not 0, for the empty-field
  count.** In `next_fov`, `fovs_without_observations` is unknown (`<NA>`) when no FOV table is
  given (as in `dataset_overview`), since the fields acquired without observations cannot be
  known from the observations alone. The notebook's `acquisition_overview` now carries
  `fovs_from_observations` and `acquisition_scope` beside its counts. A hand-built `next_fov`
  row that has no `acquisition_scope`, or is on acquired fields with an unknown empty count,
  is refused with `fields_judged_scope_missing` or `fields_judged_empty_count_unknown`
  (`FieldsJudgedRefused`), no longer a bare `KeyError` or `TypeError`.
- **An unpaired design gets the exploratory screen.** When the repeats pair by a valid
  `repeat_group` but no biological repeat holds both a condition and its control (for example
  different patients per condition), the report now runs the exploratory screen, as it does
  when the repeats cannot be paired at all (decision 68): each condition against the control
  over the whole table, labelled exploratory (it treats every observation as a replicate,
  which it is not, so it describes these data and confirms nothing), with the code
  `W_REFERENCE_UNPAIRED` where decision 68 gives its pairing code (owner decision of
  12 December 2026, answer 5 on #708). Before, question 9 read "nothing compared" and
  screened nothing, so correct metadata gave less than missing metadata. Question 9's headline
  reads "... (the paired test across repeats was not run: no biological repeat holds both a
  condition and its control, W_REFERENCE_UNPAIRED)", its section ends "Exploratory screen only
  (W_REFERENCE_UNPAIRED): ..." with the design named and the values per repeat descriptive
  only; `feature_discovery.csv` gives `t test not assessed: W_REFERENCE_UNPAIRED`; the report's
  settings record `repeats_unpaired`; the page's plan says the paired test needs a condition
  and its control in one repeat (never to declare `repeat_group`). As with decision 68,
  question 2 compares over the whole table and question 6 judges influence on the
  field-weighted mean. The check's warning says only the exploratory screen runs. Paired
  designs and tables without `repeat_group` are unchanged. The figure still leaves out the d
  between conditions of different repeats (the entry below); the screen's whole-table d is in
  question 9, `tests_cell_level.csv` and `heatmap_d.csv`, labelled exploratory, and question
  9's "no such d is given" paragraph is now said only where the screen does not run (the
  paired contrast read alone). Question 2's one line in either screen (this one and decision
  68's) now says "over the whole table (the exploratory screen)"; paired designs are unchanged.
- **No cross-repeat d when nothing is paired.** When no condition shares a biological repeat
  with its control (question 9's "nothing compared"), the readout figure's panel B and
  `figures/<readout>_pairs.csv` leave out the pairs imaged in different repeats, instead of
  giving their Cohen's d marked †: that d holds the difference between the repeats, so it is no
  comparison (owner decision of 12 December 2026). With no pair left (two conditions), the
  figure is panel A alone (no panels B and C) and no pairs CSV is written; panel A and
  `<readout>_repeats.csv` stay. Question 9 now says that no such d is given, instead of
  pointing to panel B and the pairs table. When some repeats are paired, a cross-repeat pair
  keeps its d, marked †. `plots_pairwise.DIFFERENT_REPEATS` names that status;
  `workflows.figures.paired_only` drops the pairs.
- **The advice for observations of fields missing from the FOV table names both cases.**
  The refusal is unchanged; its fix now reads "Either add those fields to the FOV table, if
  they were sampled, or leave their observations out, if the field was left out on purpose
  (for example a failed image; the entry's status table says why)", then the spelling check
  as before.

- **An unpaired design is named, not only refused.** When no biological repeat holds both a
  condition and its control (for example different patients per condition), question 9 at a
  glance reads "nothing compared: no biological repeat holds both a condition and its control,
  an unpaired design (W_REFERENCE_UNPAIRED); ..." and its section says what may be reported:
  the values per repeat, descriptive only (with the HTML page, panel A of the readout's figure
  and `figures/<readout>_repeats.csv`), and that a d between conditions imaged in different
  repeats (marked † in panel B; status "imaged in different repeats" in `figures/<readout>_pairs.csv`) is not a comparison.
  The check warns "The design pairs nothing (W_REFERENCE_UNPAIRED)" instead of advising to
  leave those repeats out; the advice stays when only some repeats miss their control.
  `NOTHING_COMPARED` keeps its first words. No unpaired test is added; the exploratory
  screen now runs in this case (the first entry above).
- **The column-name spelling check is cached, so a parameter search no longer repeats it on every
  trial.** `score_parameter_trial` checks every column of the table for a typing error of a
  shared name (`conditon`), and the edit distance behind it (`_spelling.edits`) took about half of
  a trial's CPU time on a table of a few dozen columns, and most of it on a wide one. The
  distance of two names depends on the two names alone, so it is now memoised
  (`functools.lru_cache`, 4096 name pairs, strings only: no table or value is kept). Results,
  messages, warnings and suggestions do not change. `src/morphocoverage/_spelling.py`; test
  `tests/test_metadata.py::test_edit_distance_is_cached_without_changing_it`.

### Fixed

- **`score_parameter_trial` refuses a trial that lost a whole field (#746).** A field listed in the
  FOV table with no row in the observation table (a failed image, every cell filtered out) was
  silently dropped, and the trial could then score higher than with it. The trial is now
  `not_comparable`, with a reason naming the fields, also when a condition lost all its fields
  (which raised "conditions not in the trial"). Trials with every field present score as before.
  `src/morphocoverage/sampling_unit/trial_score.py`; tests `tests/test_trial_score.py`.
- **"Could I have sampled more efficiently?" states the recorded order's own gap** (#564). The
  headline "another order needed fewer fields (up to n fields)" gave the gap between the slowest and
  the fastest of all orders: with the recorded order at 6 fields, random ones at 4 and dispersed
  ones at 10 it said 6 fields, not 2, and it gave a gap when the recorded order never got there. It
  now gives the recorded order's fields beyond the fastest other one, and no number when it never
  got there. The marker and the groups counted do not change.
- **The text of an embedding-only report says how the folders were paired** (#724). The pairing
  sentence was on the page, but in `Report.summary()` only when a missing level was also read as
  `single`, and `document()` left out every settings sentence of such a report. Both now say
  each sentence the settings hold.

- **The page leaves out the data check's warning by its category** (`DataCheckWarning`, a
  `UserWarning`), not by its first words (#658): rewording it cannot bring it back.
- **A direct `sufficiency_report(objects, None, ...)` call runs.** Without a FOV table it
  failed with `AttributeError` before the FOV table was rebuilt from the observations. It now
  rebuilds it (with the usual warning), and `next_fov` says `acquisition_scope` "fields with
  observations" with `fovs_without_observations` unknown (`<NA>`), as the report does. The
  rebuilt table takes `acquisition_order_col` and `stage_cols` from the observations when
  each field holds one value of them (a value that varies within a field is refused); its
  row order is never an acquisition order, so the recorded order still needs
  `acquisition_order_col`.
- **A grouping declaration of any ordered form groups as a list.** The analyses that pair the
  repeats (`feature_discovery`, `feature_ranking`, `condition_contrast`,
  `distribution_contrast`, `object_rule_check`, `unusual_objects`, `effect_preservation`,
  `normalize_to_control`, `normalize_to_own`) read `group_cols` once: a generator was read
  empty after the pairing (groups pooled, or a refusal), and a `pd.Index` or numpy array
  raised an ambiguous truth value.
- **A group column named as a result column is refused, never overwritten.** A group column
  named `objects`, `empty_fields`, `fovs_from_observations` or `acquisition_scope` (or as
  another column the overview's layout, the notebook's `acquisition_overview` or `next_fov`
  writes) lost its labels to the counts or the provenance, so two groups read as one. It is
  refused with its name and the remedy (rename it, in the tables and in the argument that
  declared it). The overview and the notebook's acquisition table also list only the
  groups acquired: a categorical group column's unused categories give no row of 0 fields
  (`observed=True`; pandas 2.x grouped them by default).
- **`fields_judged` refuses an invalid scope or count by code.** A null `acquisition_scope`
  is `fields_judged_scope_missing`; a scope that is neither "acquired fields" nor "fields with
  observations", or contradicts `fovs_from_observations`, is the new
  `fields_judged_scope_invalid`; a count that is not a whole number of at least 0, or more
  empty fields than fields, is the new `fields_judged_count_invalid`. Before, an unknown scope
  was read as acquired fields and a fractional count truncated.
- **Coded refusals can be pickled.** `PairingRefused`, `DescriptionRefused` and
  `FieldsJudgedRefused` reach a parent process as themselves, with their code, not as a
  `TypeError`.
- **An unpaired design holding `repeat_folder` is refused by the check, the report and
  `plots()` alike.** With a valid `repeat_group` that pairs nothing (`W_REFERENCE_UNPAIRED`),
  the check accepted the column and the report failed in the exploratory screen with a bare
  `ValueError` after computing the paired contrast. The check, the report and `plots()` now
  refuse it with `repeat_folder_column_held` before anything is computed, with one control
  or with several own controls (each condition read against its own control, as the
  figures read it; the check reads several controls as their pool, as the entry declares
  them).
- **No part of a split figure keeps a d between different repeats when the design pairs
  nothing.** With several controls, a part showing no condition beside its own control kept
  the d of conditions imaged in different repeats. The declared design is now read over
  every condition.
- **Question 6 names every comparison with one paired repeat.** A comparison whose group was
  set aside for another reason (negative values), or whose groups are also held by another
  comparison, was left out of "influence not assessed for ...".
- **The producer record's generation tells absent, unreadable and read apart.** A
  `morphobricks_entry.json` that appeared, disappeared, became unreadable or changed while
  read passed the generation check (both reads gave no digest); a record that is not UTF-8
  lost the digest of its bytes. Each such change is now refused with `coverage_export_malformed`
  as another generation of the output; a stable invalid record is still accepted with its
  reason.

- **A named pipe put in place of an input file after it is checked is refused, not waited
  on.** On POSIX the entry opens every file it reads (a feature table, its FOV table, a feature
  output's files) with `O_NONBLOCK` and checks the open descriptor a regular file before a byte
  is read, then reads that descriptor only; a named pipe swapped in between the check and the
  open is refused at once (`is not a regular file`, under the input's usual refusal code)
  instead of waiting for a writer. Windows opens as before.
- **An unreadable or malformed producer record is no longer read as no record.** A feature
  output's own `morphobricks_entry.json` is optional and information only: absent, the run
  record's `source` is `{"feature_output_identity": null}` as before; valid, its identity as
  before; there but unreadable, not JSON or without an `identity`, `source` also gives
  `feature_output_record_invalid` with the reason (not refused). Records of absent and valid
  producer records are unchanged.
- **What the snapshot detects is stated as best effort.** The `snapshot` docstring and the
  data-format page now say there is no atomic snapshot of several files, that not every
  transient change is seen (a file replaced and put back between two checks), and that inputs
  must be complete and unchanged while the entry runs. The tests that hold on POSIX only (a
  restored modification time seen by the change time, a file replaced or removed while open)
  are skipped elsewhere, with the reason.
- **Unknown counts of empty fields stay unknown, and their tables say why.** The overview's
  fields by condition and repeat (`results["overview"].layout`) and the next-field table
  (`results["sufficiency"].next_fov`) gain two columns at their end, `fovs_from_observations`
  and `acquisition_scope` (`acquired fields`, or `fields with observations` when the FOV table
  was rebuilt from the observations), so their CSV says what a blank count means. Question 2's
  "not informative" line now takes the fields it was judged at from that scope (every field,
  when rebuilt) and never reads the unknown count as 0. `dataset_overview` called
  without a FOV table now gives that count as unknown (`<NA>`), as the report does, instead
  of 0. The page's data write an unknown count as `null`, never
  the text `<NA>`. Every other output is unchanged.
- **A pickled experiment block keeps every field.** `ExperimentBlock` is rebuilt after
  pickling (a described `Setup` sent to worker processes) from its dataclass fields, so a
  field added later with a default is no longer reset to it.
- **A direct analysis pairs a lean table through its own field column.** With a custom
  `fov_col` (or `group_cols`), a direct call that pairs the biological repeats
  (`normalize_to_control`, `normalize_to_own`, `feature_discovery`, `feature_ranking`,
  `condition_contrast`, `distribution_contrast`, `object_rule_check`, `unusual_objects`,
  `effect_preservation` and `representation_control`) now attaches a lean observation table's
  condition through that column before pairing, as `check_tables`, `run_folder` and `report()`
  already did. Before, such a table was refused (`repeat_group_split`: "add the condition
  column") although `check_tables` accepted it; it now gives the result of the same table with
  the condition written in it. Tables that hold the condition, and calls with the default field
  column, are unchanged.
- **The descriptor-spread resamples describe one value as `describe` does.** The vectorised
  descriptors of the object resamples now give NaN for every descriptor of a sample of fewer
  than two values, as `statistics.describe` does (before: the value as mean and median, and an
  IQR of 0); they are registered as `describe`'s fast variant and tested against it on random,
  constant, missing, tied and single-value samples. No result changes: the descriptor-spread
  rule never resamples fewer than two objects.
- **The notebook's acquisition table counts fields as the report does.** `acquisition_overview`
  now counts each field's objects by the count the report's overview reads, and lists a
  missing group label as its own row instead of dropping it (a validated table cannot hold
  one). Its values are unchanged; `objects` is now always a whole number (before, `12.0` when
  some field held no object).

- **Question 6 decides "one paired biological repeat" for each condition.** Before, influence
  was left unassessed only when the whole design had one paired repeat; a condition paired
  with its control in one repeat, beside conditions paired in three or more, was still judged.
  Now each condition is decided against its control: one paired repeat means its groups are
  named as not judged ("one paired biological repeat only for drugB, so there is no result
  across repeats to sway"), the control's fields are judged against the other conditions
  only, and the answer names the conditions ("influence not assessed for drugB: one paired
  biological repeat"; `one_repeat_conditions` in the inspection's settings). Designs where
  every condition has two paired repeats or more, and designs with one paired repeat in all,
  are unchanged.
- **Question 6 no longer calls influence checked with one paired biological repeat.** With one
  repeat holding a condition and its control (n = 1) the result is that repeat's change alone,
  with no test across repeats: its groups are named as not judged (`skipped_one_repeat` in the
  inspection's settings), "influence" is left out of `checked`, and the answer reads "influence
  not assessed: one paired biological repeat" (owner decision of 12 December 2026).
- **Question 6 no longer calls influence checked when nothing is paired.** A group that no
  comparison of its repeat holds is named as not judged (`skipped_unpaired` in the inspection's
  settings); a comparison whose mean is missing on one side is named with its own reason; when
  no group is judged against its comparison, "influence" is left out of `checked` and the answer
  reads "influence not assessed: no biological repeat holds both a condition and its control".
- **The acquisition-order caution no longer fires on four fields, and less often by chance on five
  to eight.** The trend test used scipy's approximate Spearman p-value, which is far too small for
  few fields: four fields in perfect order gave p = 0 (exact: 2/24 = 0.083), and 8.3% of random
  wells of 4 or 5 fields were flagged at 5%. It now uses the exact p-value the field-size check
  already had (one implementation, `_rank_correlation.spearman`; exact up to 8 fields, scipy's
  approximation from 9, as before). **The caution can differ for wells of 4 to 8 fields**, and with
  it question 2's ⚠️; no rule's stop or continue changes. **At any number of fields, the caution can
  also appear where one of the two tests no longer runs** (fewer than 5 located fields, or an order
  that is constant or missing), since the other then keeps the whole 5%. Wells of 4 fields gain a
  warning: a stop there says "the acquisition order was not checked", where an unflagged one read as
  a standing assumption. At least 5 fields are needed to raise
  it (4 before); with fewer, or when ties mean no order could be flagged, the check says "not
  enough fields to assess", not "no trend". An acquisition order that is constant or missing for a
  field is named as the reason; it read "no trend ... (Spearman p = nan)".

## 0.3.0 - 2026-12-10 (the owner tags it)

One entry for any feature table (ADR 0007 T1-T13), the shared statistics computed once, and the ADR 0014 gates.
It changes 68 of the 3686 recorded statistics outputs compared against 0.2.0, each explained below
(`data/reference/statistics_0_2_0_comparison.json`), and renames the refusal code `coverage_export_missing`
to `coverage_input_missing` where the path is neither input (breaking).

### Added

- **Public names and schema of the unresolved status** (owner decision 48). New in
  `sampling_unit.contrast_cells.__all__`: `UNRESOLVED` (the status text, starting
  "numerically unresolved"), `CellTest` (a named tuple `d, p, unresolved`), `cell_test` (the
  cell-level test returning it), `for_correction` (the p a correction family reads: an
  unresolved test as 1) and `skip_doubles`; `cell_randomization` keeps its `(d, p)` return.
  `trusted_test`'s dictionary gains the key `unresolved` (bool). The cell table
  (`contrast_cells.cell_table`, `condition_contrast(...).cells`) gains the column
  `unresolved`: for each row, a list of the p columns whose test is unresolved (`[]` when none,
  e.g. `["p_cells"]`); those p and their q are NaN. `feature_discovery`, `feature_ranking`,
  `condition_contrast` and `pairwise_contrasts` give the status `UNRESOLVED` in their `status`
  column, with p, q (and Bonferroni p) NaN and the gate false. New in `statistics.__all__`:
  `scaled_by_power_of_two`. `contrast_cells.refined` takes the keyword
  `unresolved` (a boolean array, whose flags it also sets for the tests its rerun leaves
  unresolved). These are owner-approved for v0.3.0 (decision 48).

- **The entry on any feature table** (MorphoBricks-Spec ADR 0007, amendment of 5 December 2026,
  T1-T13, accepted 6 December 2026; T1-T12 done, T13 partial: the round trip on a real
  fiberfeatures output waits for fiberfeatures to write its `fovs.csv`). `morphocoverage run|check <input>` and `run_folder(input,
  ...)` take a feature output, unchanged, or a feature table: one CSV, TSV or Parquet file of
  observations from any brick or software, decided by what the path is. A new `[table]` settings
  section says how to read it: `format`, `fovs` (its FOV table; without one, the table is
  rebuilt from the observations, recorded as `fovs_from_observations` and said first in the
  report), `columns` (other column names, mapped explicitly), `group_cols` and `select` (rows
  of several channels or planes). A named feature column with no value is dropped and listed.
  The output is `<table stem>__morphocoverage`; its record's identity is the SHA-256 of each file
  read with the settings (`input_kind = "feature_table"`). The near-miss fix now also gives the
  settings line (`[table.columns]`, or `table.group_cols` / `table.select`).
- **`morphocoverage.check_table(path, settings=None, *, fovs=None)`** (a `DataCheck`, by
  `check_tables`) and **`morphocoverage.load_table(...)`** (a `LoadedTable`: the tables, the
  feature columns, the SHA-256 of each file, what was mapped, selected and dropped), in
  `morphocoverage.__all__` (module `workflows.table_input`).
- **Two refusal codes**: `coverage_input_missing` (the path is neither a feature output nor a
  file) and `coverage_table_unreadable` (an unknown extension, `.xlsx` included; Parquet without
  pyarrow; a file that cannot be parsed; a column the settings name that is not there). A table
  the data format refuses is `coverage_tables_refused`, as before.
- **`morphocoverage check <table>` is `check_table`** (Spec ADR 0007 T8, #674). The check of a
  feature table (`run_folder(table, check=True)` and `morphocoverage check <table>`) needs only
  what `check_table` needs: the table, the `[table]` settings and the `[common]` keys the check
  reads (`features`, `readout`, `observation_unit`, `control`). It no longer asks for `aim`,
  `readout` or `observation_unit` first (`ENTRY_SETTING_MISSING`). `run_folder` returns the
  `DataCheck` in the new `EntryResult.check` (no record: none is planned before every setting is
  given), never raising for bad data; the command line prints it (`output` and `check`: `ok`,
  `understood`, `problems`, `summary`) and exits 0, or, when the check finds an error, also
  refuses as `run` would (`coverage_tables_refused` on stderr, exit 1). A table check no longer
  decides reuse (`ENTRY_OUTPUT_EXISTS` comes from `run`, still before anything is written) and no
  longer refuses an empty `common.readout` (`run` does). The check of a feature output is
  unchanged. Refusal codes are unchanged.
- **`report.html` says what the input could not give** (#673): the entry's notes on a feature
  table, the FOV table rebuilt from the observations (T5) and the feature columns dropped as
  empty (T7), are now also on the page, in an "About the input" card before "At a glance",
  word for word as `report_short.txt` and `report_full.txt` start with them (the same
  `Prepared.notes`; `html_report(..., notes=...)`, a new keyword, none by default). A feature
  output has no notes: on the same code its page is the same, byte for byte, with or without
  the keyword.

- **ADR 0014 gates.** MorphoBricks-Spec's shared gates (ADR 0014 S9) are vendored in
  `tools/gates/`, pinned in `tools/gates.PIN` (checked by `tests/test_gates_pin.py`), and run in CI
  beside the brick's own audit, against `tools/gates_baseline.json` (151 existing findings, to
  shrink) with the register `tools/gates_register.toml`. `pyproject.toml` gives each module its
  layer for G8. `tests/test_route_equivalence.py` checks that `morphocoverage run` writes every
  file `run_folder` writes and refuses with the same codes. No result changes.
- **The example notebook runs in CI and is compared with the Python route.** Its logic moved
  into two public modules that `morphocoverage.workflows` does not import or re-export:
  `workflows.notebook_steps` (reading the boxes' text, the features by prefix, the recorded order
  and stage, the positive control with its `repeat_group` pairing, the acquisition overview,
  `save_results`, and the LIVE replay `first_group`/`play_into_folder`/`feed_tables`) and
  `workflows.notebook_figures` (its four figures, built without pyplot). Its cells call them.
  The shared runner executes it on `tests/notebook_tables` (four wells of idr0028 screen B),
  with the register's speed-up replacements. `tests/test_notebook_route.py` compares every file
  it saves (49) with the same calls made from Python, on the same code (all 49 compared). No
  result changes.

- **`tools/compare_entry_outputs.py`** (ChatGPT review bq B5, L47): the entry's outputs on
  fixed inputs compared between two commits, file by file, with per-file manifests (inputs,
  outputs, provenance, the tool's own SHA-256), in `data/reference/entry_outputs/`. On PR #680's
  head against main `a3d95c8` and against `4342a41`: a feature output's 14 files are the same
  (its record differs only in the digests of the page and the answers, whose one difference is
  the time they were saved); a table's 33 files differ only in the text the CHANGELOG lists
  (the scan of declared features, the rebuilt FOV table's notes); an export with a field named
  `NA` was refused (`coverage_tables_refused`) and now runs (decision 33). No CSV and no number
  differs. The 0.2.0 statistics comparison on the merged head: 3686 leaves, the same 68 changes.
- **The feature-table entry reads each file once** (review bn B1). A table, its FOV table and an
  exported feature output's tables are hashed and parsed from one snapshot of the same bytes
  (spooled to disk above 64 MiB), so the SHA-256 in the record is the digest of what was read.
  A file changed or removed while it is read is `coverage_table_unreadable` (a feature output's
  table, `coverage_export_malformed`); the export check and the read of a feature output are one
  step.
- **More refusals of a feature table** (review bn B2). Two columns with the same name after
  `[table.columns]` (`ENTRY_SETTING_INVALID`, `table.columns`), a header with a name twice in
  the file (CSV, TSV or Parquet), Parquet when pyarrow cannot be imported and a file the system
  cannot read (`coverage_table_unreadable`) are refused, by `check_table`, `run` and `check`
  alike. Identity columns are read with no missing-value tokens: `NA`, `None`, `null` or `nan`
  is a name; only an empty cell is missing (and refused as before). Feature columns keep pandas'
  missing-value tokens.
- **Recorded settings are checked as given ones** (review bn B3). A replayed record's settings
  (`settings_from`) that do not apply to the input (a table's `[table]` or `features` on a
  feature output, a feature output's `object_set` on a table) or that have the wrong type or an
  unknown choice are `ENTRY_SETTING_INVALID`, with the fix to delete them from a copy of the
  earlier `settings_used.toml` and give that as the settings; `check`
  and `run` refuse alike. A recorded `object_set` the export does not hold is now refused this
  way.
- **A rebuilt FOV table is said everywhere** (review bn B4). `check_tables(...,
  fovs_from_observations=...)` and `report(..., fovs_from_observations=...)` (new keywords,
  False by default) carry it: the data check warns that no FOV table was given, the overview
  and page give the empty-FOV count as unknown ("?") instead of 0, and the report and page say
  the effort is undercounted. The entry and `morphocoverage scan` pass it, so `scan` of
  tables with no FOV table now warns.
- **`morphocoverage scan` of a feature table is told its declared features and control**
  (review bn), so its data check matches `check_table`. `check` of a table is documented as a
  data check, not a full preflight. `table.fovs` stays part of the output identity: a run with
  another FOV table path, same bytes or not, is `ENTRY_OUTPUT_EXISTS` (tested).
- **CI runs on documentation-only pull requests** (review bm B3): the gates, the gate pin and the
  Spec pin no longer skip them.
- **The notebook's guided session is a tested route** (review bm, owner decision 19 of 7
  December 2026). `tests/test_notebook_route.py` drives it with typed answers and compares its
  18 files with the Python API's, beside the 49 files of the saved-settings route. The gates
  register lists the Example loader and LIVE branches as demonstrations, not supported routes.

- **Public names for fiberfeatures' coverage screen.** `morphocoverage.sampling_unit` exports
  `smallest_p` (the smallest p the randomization test can give), `paired_test_note` (why
  `feature_discovery`'s tests hold no paired p, the report's own caution, or None) and the
  constants `EFFECT_CAP`, `GATE_ALPHA` and `N_PERMUTATIONS`. They are there so that
  fiberfeatures can call `feature_discovery` instead of keeping a copy of its statistics; that
  migration is not done yet (fiberfeatures still holds copies), and needs a measured parity check. The report's caution now comes from `paired_test_note`; its text is unchanged.
  No result changes.
- **`statistics.spread_is_zero_at(sd, scale)` and `statistics.mean_is_zero_at(mean, scale)`**
  (also in `statistics.__all__`): the vectorised forms of the zero-spread and zero-mean rules.
  `spread_is_zero` and `mean_is_zero` now call them, with the same values (including NaN and
  the boundary at `RELATIVE_TOLERANCE` times the scale), and the |d| randomization engines'
  `sampling_unit._null_counts` calls them instead of keeping a copy of the rules.

- **`feature_discovery.csv` gains the column `evidence_level`** (owner decision 69). The
  last column of `feature_discovery(...).tests` (and of `feature_discovery.csv`, on every
  route that writes it: the entry run, the library report's page): per feature and
  condition, `reproducible` (the cell-level screen and the paired t-test on the repeat means
  both give q ≤ 0.05, i.e. `confirmed`), `exploratory` (the screen only, i.e. `passes` and not
  `confirmed`) or `not a candidate`. After it, `evidence_note`, short and machine-readable:
  `t test not assessed: few_repeats` or `t test not assessed: no_variance` (an exploratory
  test with no paired p), `t test not significant` (an exploratory test with one),
  `near-identical repeats` (a reproducible test with `near_identical`, which keeps its label
  but carries the warning), empty otherwise. The number of repeats is the existing column
  `repeats`. Every existing column and value is unchanged; both are derived from `passes`,
  `confirmed`, `p_paired`, `repeats` and `near_identical`.

### Changed

- **Cells are unique individuals, never pseudo-replicates** (owner decision 115). The report,
  the page, the glossary and the docs now say that a cell-level comparison describes the cells
  imaged, that reproducibility needs biological repeats, that cell-level p and q values check the
  data's distribution, and that microscopes sample fields of view (the sampling unit) while the
  cell or object is the observation. The glossary term "Pseudo-replication" is now "Treating
  cells as replicates": its anchor in `report.html` moves from `#g-pseudo-replication` to
  `#g-treating-cells-as-replicates`, and `_statistics_roles.pseudo_replication` and
  `pseudo_replication_meaning` are renamed `treating_as_replicates` and
  `treating_as_replicates_meaning`. The report's sentences say "treated as a replicate, which
  it is not" for the exploratory screen and the tests within a repeat, "independent" for
  observations and "independent of each other" or "independent samples" for fields, never
  "independent draws". On unpaired tables the page's tests paragraph says what the screen
  does: "Normalised: divided by the control's mean over the whole table; the repeats are not
  paired, so there is no repeat to balance over or to take a control from." (it said
  "Balanced: as many from each repeat; normalised: divided by each repeat's control mean",
  which describes the paired screen), and its other versions "Raw: not divided by the
  control's mean." Owner decision 134: the plan for 1 or 2 repeats says "no difference can be
  assessed for reproducibility across biological repeats" (it said "can be called
  significant"), and a figure legend no longer says "0 wells per condition in each repeat"
  when no technical-repeat column is given (no well is counted, so none is said). The
  numbers, verdicts and output tables are unchanged.
- **The FOV contract and the roadmap moved to MorphoFeature** (owner decision 121): every
  shared MorphoBricks contract lives in MorphoFeature `docs/advanced/contracts/`. The FOV
  contract is now MorphoFeature `docs/advanced/contracts/morphobricks-fov-contract.md`, and the
  roadmap `docs/developer/morphobricks-roadmap.md`; `docs/advanced/common/morphobricks_fov_contract.md`
  and `docs/developer/common/roadmap.md` here are one-line stubs pointing there.
- **A table without a condition or biological-repeat column reads the level as `single`**
  (owner decision 82; fixes #481). As morphobricks-preprocessing reads a missing folder level
  (one member, `single`, the Spec's `morphobricks_normalization.records.SINGLE`, here
  `_style.SINGLE_LEVEL`), the data check (`check_tables`, `check_table`, the entry's `check`,
  the scan and the guided session) first asks, as a warning ("No condition column was found."):
  name the column (`[table.columns] condition = "<column>"`, or `biological_repeat = ...`), or
  accept one level. Otherwise `report` and `html_report` read every row as one condition, or one
  repeat, `single` (`_single_levels`, the one place that writes it), and say so in the report's
  settings and the page's data card ("No condition column: every row is one condition,
  'single'."). One condition compares nothing; one repeat skips the t test across repeats; the
  rest runs (decision 81). The page of such a table no longer fails with `KeyError: None`
  (#481). A control, a positive control (its selector or `pair_cols`) or `group_cols` that names
  a missing level is refused with the words it had before, never matched against `single`; the
  data check names the analysis groups the report reads (`condition ('single')`). Repeats that
  cannot be paired keep their caution: the whole table cannot show how much repeats vary. A
  column that holds `single` is a label like any other. With one condition, a group of
  question 10 is no longer called "mostly <condition>, 100% of its cells: its shift, not a
  subpopulation".
- **Repeats that cannot be paired: the exploratory screen runs, only the paired test is
  skipped** (owner decision 68 of 8 December 2026, which amends decision 59; decision 77).
  With a control and `biological_repeat` but no valid `repeat_group` (absent, empty, split,
  merged, disagreeing, or carried by the observations alone without naming every folder:
  `repeat_group_incomplete`), the entry refused the tables and library `report` wrote "not
  compared" under question 9, with no test at all. Now, on a feature table and on a feature
  output, in `check`, `run` and `report`:
  - *The exploratory screen runs, the control kept.* Each condition is compared with the
    control over the whole table (`workflows/_pairing.screen_inputs`): the cell-level
    randomization test with every observation treated as a replicate, which it is not, its
    chance of p ≤ 0.05 without an effect printed beside it, and the unit-level randomization, its units the
    technical repeats or else the repeat folders, each a unit of its own. These are the
    comparisons the analyses already make on a table without biological repeats
    (`repeat_col=None`); no test was added. The folder label is read as an analysis group
    (the column `repeat_folder`, `_wording.UNPAIRED_COLUMN`; a table that already holds a
    column of that name is refused by name, with the code `repeat_folder_column_held`, by
    `check`, the entry's preflight and `report` alike, before anything is computed: ChatGPT
    review cd, B4; before, `check` accepted it and the report failed midway with a bare
    `ValueError`), never as a repeat to pair, so nothing is
    joined by a folder label, no test is balanced over repeats, and the normalised version
    divides by the control's mean over the whole table, never by "the control of its own
    repeat".
  - *Only the paired t-test across biological repeats is skipped*, with the reason and its
    code: under question 9 ("Exploratory screen only (`repeat_group_absent`): ..."), in the
    answer's headline, in the screen's caution, on the page's card and in each figure legend.
    The readings carry the verdict "no repeats paired" (`reading_text.WHOLE_TABLE`) and the
    results record the code in `settings["repeats_unpaired"]`. The words are those of
    `_statistics_roles`: the screen is "exploratory: every cell is treated as a replicate,
    which it is not ...", the paired t-test the one that "assesses whether the
    difference is reproducible across biological repeats". In `feature_discovery.csv`,
    `evidence_note` reads `t test not assessed: <code>` (for example `t test not assessed:
    repeat_group_absent`), never `few_repeats`: the repeats are there, unpaired.
  - *Never "1 biological repeat", never a technical repeat* (review of #694). The page's
    plan no longer says "With 1 biological repeat ... Plan at least 3" of repeats it could
    not pair: it says they could not be paired with the control, the code, and to declare
    `repeat_group`. Its "Across repeats" tab says the test was skipped, with no rows of
    "higher in 1 of 1". The unit above the field, when it is the repeat folder, is called a
    "repeat folder" in every text, card and legend ("with the repeat folder as the unit",
    "3 repeat folders per condition", "more repeat folders (biological repeats)"), never a
    technical repeat or a well, and the screen's column name is never printed. The words
    are chosen in one place (`_wording.technical_words`, `well_words`, `technical_named`;
    `contrast_sampling.units_said`).
  - *`check` warns instead of refusing* (Spec T13: it accepts what `run` accepts):
    `check_tables` and `scan_design` give the warning "The biological repeats cannot be
    paired to their control (code): only the exploratory screen runs.", by the routine the
    report pairs with (`_repeat_groups.paired_or_named`). The entry's preflight
    (`entry.refuse_unreadable`, formerly `refuse_unpaired`) no longer refuses such tables.
  - *An undescribed feature output with `common.control` and no `repeat_group` runs again*:
    the screen, the paired test skipped with its reason.
  - *The folder names read as the repeat identity are said* (decision 77.1): without the
    pairing, the analysis groups, the separation of the conditions within each repeat and
    any centring per repeat still read `biological_repeat`; the report's settings line and
    the page's overview now say so (`settings["folder_repeats"]`). They say it too when no
    control is declared (ChatGPT review cd, B1): the refusal was dropped when nothing was
    compared, so a report without a control read the folders as the repeats in silence. It
    records no `repeats_unpaired` and no section says "not compared": nothing was asked to
    be compared.
  - *Still refused*, by `check` and `run` alike: a `repeat_group` or `condition_id` that is
    not one label (`*_invalid`, decision 77.3: `report` raises), conditions that cannot be
    named (`condition_id_*`, `condition_id_incomplete` included: without the conditions
    nothing can be compared, the screen neither), a control named by a folder label or that
    is no condition. A repeat group without a control field stays a warning (decision
    77.2). The planning workflows (`optimise`, `benchmark`) still refuse unpaired repeats.
    The Foundation's object rule and the unusual observations, which read the control of
    the same repeat, are still not run ("not compared", with the code).
  - *Words of a comparison over the whole table.* A table without a `biological_repeat`
    column and with a control read "in one None" and "its one None" in the readings; they
    now read "over the whole table", with the verdict "no repeats paired" instead of "one
    repeat", "to compare with the control, over the whole table" under question 2, and
    the figure legend no longer counts "1 biological repeat". Likewise over the whole table:
    question 2 asks "Over the whole table, does the difference from the control show? ...
    each condition against the control" (it read "Within each repeat ... the control of the
    same repeat", its column "enough in this repeat?" now "enough?"), the page reads "Over
    the whole table, the fields imaged show ..." and "over the whole table" in a feature's
    tab, and the discovery says "normalised to the control over the whole table" with a
    column "direction" (`higher`) in place of "repeats" (`1 of 1 higher`). No number
    changes.
  - *The figure legends count the tables the comparison read*: on tables whose condition
    folders are not their IDs they counted every observation "in repeats without the
    control, not compared".
  The roles are unchanged and said: the cell- and field-level randomization tests are the
  exploratory route, the paired test across biological repeats the test of reproducibility.
- **The two levels of testing are named by their roles** (owner decisions 67, 69 and 71). The
  words come from one place, `morphocoverage._statistics_roles`, shared by the report text, the
  page, the CSV, the glossary and the notebook. No analysis value changes.
  - The verdict "significant across repeats" is renamed "reproducible across repeats"
    everywhere it is shown (the reading per condition, the discovery, the page's cards, plan
    and next steps, the legends, the glossary entry "Candidate and reproducible across
    repeats", the docs); "no feature can be called significant" reads "… reproducible", and
    the plan's "no difference can be called significant" for 1 or 2 repeats reads "no
    difference can be assessed for reproducibility across biological repeats". The
    negative verdict "not significant across repeats" is unchanged.
  - The sentence on treating cells as replicates says the excess false positives come from the variance
    between repeats and between fields that the test leaves out; with fewer than 3 repeats
    the page's screen line takes its role from `_statistics_roles.screen_role`.
  - The paired t-test on the repeat means "assesses whether the difference is reproducible
    across biological repeats" instead of "decides": the page's tests paragraph ("Paired t-test
    on the biological repeat means: reproducibility"), the pairwise figure's panel C title and
    reading, and the discovery's assumption ("only the paired t-test ... decides
    significance" is gone).
  - The cell-level screen is "exploratory" in the pairwise figure's panel B ("discovery"
    before).
  - The randomization tests within one repeat are labelled exploratory: "Within each repeat
    (exploratory):", "Ranking within repeats (wells as the unit, exploratory)", and their
    test sentence names the role.
  - Treating cells as replicates is explained once in the report (the discovery's
    assumption), on the page (the tests paragraph), in the glossary (new entry "Treating cells
    as replicates") and in
    `docs/advanced/report/conditions.md`.
  - The benchmark-pending note (`workflows._exploratory`, "not yet validated by the
    benchmark") is separate from the screen's role label: the docs (`validation.md`) say the
    role label is permanent and BENCH-3 never removes it.
  - The README no longer says fields are shuffled without a `technical_repeat` column: they
    are only with `Setup(fields_independent=True)`, as the code does.
  - The notebook gains a markdown cell on the two levels and their roles.

- **`check_tables` and `scan_design` refuse repeats that cannot be paired to the control**
  (owner decision 59, 8 Dec: refuse up front rather than degrade). **Amended by owner decision
  68 (entry above): these tables are no longer refused; the check warns and the run screens
  the conditions.** As first made:
  With a control, tables with `biological_repeat` but no (or an ambiguous) `repeat_group` were
  accepted, and `report` ran them without pairing ("not compared"). Now `check_tables` and
  `scan_design` report an error naming the `PairingRefused` code, the scan's status is a
  problem and its later checks (copied fields and rows) are skipped, and the entry
  (`morphocoverage check` and `run`) refuses such tables, where on 12e0c8a `run` wrote a full
  report saying the conditions were not compared (on a feature table it then failed building
  the page). Library `report` still degrades as before. The owner chose to refuse (decision
  59): `check` reports the error and `run` writes nothing.

- **One reader of a CSV or TSV on every entry route** (owner decision 33 of 7 December 2026;
  ChatGPT review bq B4). The feature-table entry, a feature output's export, the guided session
  (its notebook and `guide`) and a live folder's object files now read a delimited table by one
  rule (`workflows/_table_read.py`). In an identity column (the groups, the field identifiers,
  the description's IDs and the declared `fov_col` and `group_cols`) only an empty cell is
  missing: a non-empty cell, `NA`, `None`, `null` and `nan` included, is a name. **An R-written
  `NA` in an identity column now becomes a group named "NA"** on every route; before, the export,
  the guided session and the live folder read it as missing (refused, or a live field that
  raised), while the table entry kept it. Write an empty cell for a missing identity. Other
  columns keep pandas' missing-value tokens. A column name given twice and a row with more or
  fewer fields than the header (before, pandas filled a short row and read a long first row
  shifted under an implicit index) are refused on every route: `coverage_table_unreadable`
  (feature table), `coverage_export_malformed` (feature output), a `ValueError` naming the
  table (guided session, `guide`; asked again in the guided questions) or a live field read
  again on the next poll. Every committed CSV and TSV of the repository's `data/`, `tests/` and
  `notebooks/`, compressed or not (455 files with the test-data store's copy, 30 of them
  `.csv.gz`), reads the same as before. A table compressed as its name says (`.gz`, `.bz2`,
  `.xz`, `.zip`, `.tar` of one file; `.zst` with `zstandard`) is still read, as pandas read it:
  its bytes on disk hashed, its text within read. A line of spaces is skipped and a field may
  be of any length, as before. Newly refused, where pandas read on: **a header with two or
  more empty names** (`x,,` or `,,x`; one empty name is still `Unnamed: <position>`), now
  refused for its columns without a name; and **a header ending in a delimiter its rows lack**
  (`a,b,` over rows `1,2`), refused as rows with fewer fields than the header, where pandas
  read an empty third column. The notebook (`MorphoCoverage_Workflows_Example`) now loads its
  CSV files through the same reader (`notebook_steps.read_csv_tables`), so its `NA` group and
  its `001` position are names there too, in the group columns and FOV column it declares as
  well. A live folder's object files read the session's declared `fov_col` and `group_cols` as
  text too (before, a declared group column's `NA` in an object file was missing).

- **A FOV table rebuilt from the observations is unknown effort in the returned objects too**
  (Spec ADR 0007 T5; ChatGPT review bq B2, L44). Before, only the text said the fields acquired
  empty were unknown; the objects held 0. Now `Report.results["overview"]` (`DatasetOverview`)
  has `counts["empty_fields"]` `pd.NA`, a nullable `Int64` `layout["empty_fields"]` of `<NA>`,
  and two new `settings`: `fovs_from_observations` (`False` with a FOV table given) and
  `acquisition_scope` (`"acquired fields"` with a FOV table given, `"fields with observations"`
  when rebuilt). The sufficiency's `next_fov["fovs_without_observations"]` is `<NA>`, the
  notebook's `acquisition_overview` `empty_fields` too, and the embedding-only report (no
  explainable feature) keeps the flag, its note and its settings, which it dropped before.
  `report_full.txt` says "N fields with cells", no longer "N acquired fields", of a rebuilt
  table. `Report.settings["fovs_from_observations"]` is always there, `True` or `False`, as
  the overview's. With a FOV table given nothing changes but these settings.

- **What a file read by the entry guarantees, and more changes detected** (ChatGPT review bq
  B3, L45). Guaranteed: the SHA-256 recorded is the digest of the bytes parsed. Detected, best
  effort: the file's stamps now include its change time and are also taken on the open file
  after its bytes are read, so a same-length edit whose modification time was put back (on
  Linux and macOS; on Windows the change time is the creation time) and a file replaced and
  replaced back are refused as changed while read (NFS, SMB or an old overlayfs may report or
  cache the stamps of the path and of the open file differently: best effort there too); a
  path that is not a regular file (a named pipe, a folder) is refused before it is opened (a
  pipe blocked the read before). A feature output's `run_manifest.json` and own `morphobricks_entry.json` are
  read from one snapshot each, each set's `coverage.json` is read once for the settings and the
  run, and all three must be unchanged once every table is read, else
  `coverage_export_malformed`. A file not there when it is opened stays
  `coverage_export_missing`. Documented in `docs/common/data_format.md`.

- **Breaking change to a public refusal code: a path that is neither a feature output nor a
  file** (a preprocessing run folder, a folder without an export, a path that is not there) is
  now `coverage_input_missing` (Spec ADR 0007 T1, T11), no longer `coverage_export_missing`.
  Code that matches `coverage_export_missing` (or `described.EXPORT_MISSING`) to detect a
  wrong path given to `run_folder` or `morphocoverage run|check` must match
  `coverage_input_missing` (`described.INPUT_MISSING`) instead. `coverage_export_missing` stays
  for an export whose table or object set is missing, and for `morphocoverage settings
  --feature-output` on a folder without an export. The feature output route, its verification
  against `run_manifest.json` and its other codes are unchanged.
- **`morphocoverage settings --feature-output` on a folder without an export** (#674) no longer
  says "MorphoCoverage reads feature tables only": it says a feature table needs no
  `--feature-output`. Codes unchanged. (`ENTRY_SETTING_MISSING`'s fix text is preprocessing's,
  copied: it still names `--run-folder RUN`, an accepted alias of `--feature-output`; it changes
  in preprocessing first.)

- **The label check's separating features are `statistics.cohen_d`.** The Cohen's d of each
  feature, labelled cells against the others (`workflows._label_control`), divided by the
  plain average of the two variances, `sqrt((s1² + s2²) / 2)`. It now uses the pooled variance
  weighted by each side's `n - 1`, as every other Cohen's d of the package does. A feature
  whose pooled SD is zero up to rounding is dropped, as an exact zero was before. Values change
  when the labelled and unlabelled counts differ and so do their variances, which is the usual
  case for a rare label. With equal counts the two formulas are mathematically equal (the
  values agree up to floating-point rounding, not bit for bit), except that a feature whose
  spread is tiny but not zero (at most `RELATIVE_TOLERANCE` of its mean absolute value) is now
  dropped as zero spread instead of giving a very large d.
- **The three |d| randomization tests share one rule for zero spread, ties and the p**
  (`sampling_unit._null_counts`). The field-level test (`condition_contrast`,
  `feature_ranking`), the cell-level test (`contrast_cells.cell_randomization`) and the
  balanced test (`_balanced`), with `feature_discovery` through the last two, keep their fast
  vectorised arithmetic. Each now reads a spread as zero by `statistics.spread_is_zero`'s rule
  (an SD of at most `RELATIVE_TOLERANCE` of the values' mean absolute value) and gives
  `(k + 1) / (B + 1)` from one function. Each counts a shuffled |d| as at least as extreme as
  the observed one when it is at least `observed - (1e-12 + 1e-12 * observed)`: one allowance
  in d units, absolute and relative to the observed |d|, with no factor for the values'
  offset (ChatGPT review bl; both 1e-12 are starting values, not a proven bound). Each
  computes the observed |d| directly (two passes; the cell-level test's reported d is still
  `statistics.cohen_d`) and each shuffle by its fast sums wherever their error bound certifies
  the shuffle's decision, else directly; a test whose observed or shuffled kind of result
  cannot be certified even directly is numerically unresolved: see Fixed. An infinite |d| and an
  undefined one keep each engine's rule. The rules that can move a value
  against 0.2.0:
  - the field-level test scaled a relative 1e-12 by the values' level over their spread
    (`max(1, mean|x| / SD)`), about a third of |d| on near-constant values with an offset, and
    counted shuffles up to that much smaller as ties. Its p, and so its q, Bonferroni p and
    gate, is now lower on such data: in the comparison below, 12 field-level p moved, and each
    new p equals the exact p of an independent reference (exact rational field means of the
    stored values, all 924 assignments enumerated, the zero-spread rule applied exactly;
    `statistics_0_2_0_exact.json`), which every 0.2.0 p among them misses: e.g. 0.028 and
    0.037 to 2/924 = 0.0022 (only the observed assignment and its mirror reach the observed
    |d|) and two gates from fail to pass on a feature of level 1e6 and spread 3e-6. The row of
    #678 (spread 3e-12 of a level of 1: 0.814 in 0.2.0, 0.253 now) is resolved by that
    reference too: 254 of its 924 assignments have zero spread by the rule, none within
    rounding of the threshold, and the exact p is 0.253 (the 0.439 of the values less their
    level, cited before, is another test: translated, the threshold moves with the values);
  - an observed |d| that is rounding noise of zero ties shuffles of exactly 0 again (p 1), as
    0.2.0's absolute 1e-12 did in the cell-level and balanced tests; 0.2.0's field-level test
    and the first version of this change (a purely relative allowance) did not, which could
    lower p;
  - the cell-level and balanced tests compared ties with an absolute 1e-12; the relative part
    now widens that for |d| above 1. No comparison row moved by it;
  - the cell-level test's observed |d| now comes from the arithmetic its shuffles use, not
    from `cohen_d`'s. On few observations at a large level the two differ by more
    than the tie allowance, and the cell-level p moves to the p of the same values less their
    level (translation-invariant): in the comparison below, 0.032 to 0.038 (its q 0.064 to
    0.076) on 6 against 6 cells at a level of 1e6 (`small_n_offset_1e6`; 0.038 is also what
    both versions give on the values less the level, with the same random state). The
    independent review of this change found the same on 17 of 1000 random small-n,
    large-offset cases, e.g. 0.425 to 0.455 (scale 1, offset 1e6, seed 34, 6 against 3);
  - the cell-level null now counts a shuffle that leaves neither side any spread as a perfect
    separation (an infinite |d|) when the means differ. Before, rounding could make that
    shuffle's pooled variance slightly negative. Its square root was then NaN and the shuffle
    was not counted, so p came out too small (two-valued data: 0.458 against the exact 0.486);
  - a draw of the balanced test is undefined when its pooled SD is zero by that rule, judged
    against the mean absolute value of the observations that draw takes on its two sides
    (`n_a + n_b` of them), as `statistics.cohen_d` judges those sides. Before, the rule was
    only a pooled variance under 1e-13 of the centred values' mean square; that floor is kept
    beside the new rule, since it is what the engine's sums of squares resolve (a draw of
    zeros whose centre is set by observations it leaves out keeps a rounding variance there).
    A draw changes only when its SD is at most 1e-12 of its own mean absolute value and above
    that floor (second review, ChatGPT bj). Because the floor is kept, the single draw of
    every observation equals `statistics.cohen_d` only above it: a genuinely nonzero variance
    at or below it gives no d there (a stable fallback is #677).

  The p-values of ordinary data are unchanged at the same seed (a test pins them); that is an
  observation on the tested data, not a guarantee.
  `data/reference/statistics_0_2_0_comparison.json` (`tools/compare_statistics_0_2_0.py`, both
  sides run from clean worktrees in one environment, 0.2.0 at 3173588; the raw records and the
  reason of each changed row beside it) compares 3686 selected output leaves of 14 datasets,
  booleans and status strings included, not every number every public route produces; a
  frozen lab dataset (`data/lab/cct8_cdm_morphology`) is one of them. 68 leaves changed, each
  listed with its reason: 39 label-check d (the entry above), 2 control cancellation (the
  entry below), 25 field-level rows (12 p moved by the tie allowance, 9 q, Bonferroni p or
  gates that follow from them, and the 4 rows of #678's near-threshold feature, now certified)
  and 2 cell-level
  rows (`feature_discovery`'s `p_cells` and `q_cells` on `small_n_offset_1e6`, the observed
  |d| from the centred sums). On the other compared datasets no cell-level or balanced p, and
  no `feature_discovery` p or q, differs from 0.2.0; on small-n, large-offset data a
  cell-level p can. Every enumerated field-level row (94, both routes) now has the exact p of
  the reference; 0.2.0 misses it on the 12 rows above (and the 2 of #678). On one row
  (`omitted_outliers` r3) the tie allowance itself counts 46 assignments whose |d| differs
  from the observed one by about 1e-15 of it, below what double precision resolves: p 0.061
  with the allowance (both versions), 0.011 with exact ties.
- **The cell-level test's normalised version refuses the control means `normalize` refuses.**
  `contrast_cells.normalised` divided by any control mean above 0. It now applies
  `normalize.control_mean_refusal`, the rule `normalize_to_control` reads, and gives no
  normalised test when a repeat's control mean is undefined, negative or zero up to rounding.
  The last case is the one that changes: a positive mean that is rounding noise of zero
  (control values of both signs) no longer gives an enormous fold change. The normalised test
  is refused and the cell-level test falls back to the raw one, as intended, not to a missing
  d: in the comparison, `feature_discovery` gives `normalised` false (was true) and the raw d,
  1.686, in place of the normalised 0.928.
- **`transforms.RobustStandardize` reads its scale from `_robust_sd.robust_sd`.** Its rule
  (the SD where the MAD is at rounding level) is now that module's `"novelty"` rule, so the
  MAD and its fallback are computed in one place. The transform's values are unchanged
  (bit-identical in a test), since benchmark module P10 has not yet decided on its rule.

### Fixed

- **One pairing for the check, the run and the page; no guessed repeat or condition** (ChatGPT
  reviews bx and by of the pairing check and of the condition IDs on unpaired tables; owner
  decisions 59 and 60).
  - *A lean observation table is paired as the check paired it* (bx B1). The check paired the
    observations with the FOV table's `condition` attached; the report paired the table as
    given, by its repeat label alone, and said "not compared (`repeat_group_split`)" of a table
    the check had accepted. The pairing itself (`_repeat_groups.paired_tables`) now attaches
    the columns a lean table leaves to the FOV table, through the field identifier, by the
    validator's own steps (`_field_identity.with_field_identity`), and the check pairs the
    tables as given. Nothing is joined by a repeat label or an object label.
  - *An ID carried by the observations alone names every acquired folder* (bx B2, by B4). A
    folder of the FOV table whose fields hold no observation kept its folder label as its
    repeat group, or as its condition ID, and could merge with an unrelated one. It is refused:
    `repeat_group_incomplete`, `condition_id_incomplete` (put the column in the FOV table). A
    folder a table holds and the FOV table does not list is refused the same way.
  - *The control is looked for in each repeat group* (bx B3). The warning "N repeats have no
    control field" read the folder labels: it warned of `DrugA/experiment_23` paired with
    `CTRL/rep1`, and missed a repeat group without a control whose folder shared its name. It
    now reads the paired tables and names the repeat groups, their folders beside them. The
    entry on a feature output gives the scan the control of the settings and pairs the tables
    for the Setup the run will read (`entry.refuse_unpaired`): an export without `repeat_group`
    and without a description, with `common.control`, passed `check` and `run` wrote a report
    that compared nothing; both now refuse it (`coverage_tables_refused`).
  - *A canonical ID that is not one label is refused by the pairing* (bx B4): a list, or a tuple
    holding one, in `repeat_group` or `condition_id` gave a pandas `TypeError` in `report` and
    in `check_tables` (the tuple). Every route now refuses it by code (`repeat_group_invalid`,
    `condition_id_invalid`), and the check's own copy of the rule is gone.
  - *The page's maps read the paired tables* (bx B5, by B1). The maps, their legend, their
    points' CSV and the separation under them read the tables as given: conditions by folder
    label under a report naming them by ID, and repeats by folder label, so the separation of
    the conditions "within each repeat" was computed across two repeat groups when folders
    shared a label. They now read the tables and the Setup the report ran; the points' CSV keeps
    each point's source folders in a `folder` column when they differ from the IDs. The note
    under the maps no longer says normalised values take a batch out when none are shown.
  - *Condition IDs that cannot be read are an error of the check without a control too* (by
    B2). With no control, `check` accepted a table whose `condition_id` was empty, split or
    merged, and `run` failed once it was computing. `check_tables` now reads the IDs as the
    analyses do whatever the control.
  - *An embedding-only report records the pairing it could not make* (by B3): it said "no
    control is declared" of a declared control, recorded the Setup without it and kept no
    folder beside the IDs. It now says "not compared", with the code, and records the Setup
    given, `repeat_pairing` and `folder_labels`, as the report with features does.
  - *A control that is no condition is refused on unpaired tables* (by B5): `report` dropped it
    with the pairing and gave `repeat_group_absent` as the reason. It is now
    `condition_not_found`, as the entry above for decision 60 says.
  - *The folder labels are declared as the repeat groups in the settings* (owner decision 68,
    the declaration only). A table with `biological_repeat` and no `repeat_group` is refused
    with a control (decision 59), and `[table.columns]` refused one column mapped to two names,
    so the file had to be edited. `repeat_group = "<the biological repeat's column>"` in
    `[table.columns]` now writes `repeat_group` from that column: explicit, recorded with the
    mapping in the run record, never inferred, refused when a table has a `repeat_group` of its
    own; the refusal's fix names the line. The rest of decision 68 (run the exploratory
    cell- and field-level screen with the control kept when the repeats cannot be paired, skip
    only the paired test across repeats, `check` warning instead of refusing) is not in this
    change (it is the first entry under Changed).
  Changed behaviour, for the owner's sign-off: the page's separation scores and map labels on
  tables whose folder labels are not their IDs; the new refusals; and the check's warning.
  The tests and their roles are unchanged: the cell- and field-level randomization tests stay
  the exploratory route, the paired test across biological repeats the reproducibility one.

- **The field-level test is resolved wherever a power of two scales its field means exactly**
  (review of the unresolved status, decision 47). Field means of 1, 0.9, 0.8, 0.95 against x,
  0.1, 0.2, 0.15, with x = 5e-324, 1e-310 or 3e-308, were "numerically unresolved" with d NaN:
  scaling 1 into [0.5, 1) rounds the subnormal mean, and the test was withheld although the
  means need no scaling at all. `_binary_scale.scaled_exactly` now scales by the largest power
  of two that loses no digit while the largest value stays below `2**500` (no sum of squares
  overflows), and the test gives d 9.37 and the exact p 1/35, as before the status existed. It
  stays unresolved only when no power of two is exact (`2**1023` beside `3 * 2**-1074`).

- **The blockers of ChatGPT review bv of the unresolved status** (owner decisions 47 and 66).
  B1: the shared family (`workflows._families`) now replaces the contrast's unresolved flag for
  the version it shares in both directions, so a finite p and q never sit beside
  `unresolved=['p_cells']`; `contrast_cells.refined` refuses a flag array whose elements share
  memory (a zero-stride view) and a flagged test with a finite p, and raises when a rerun leaves a
  test unresolved and no flag array was given (before, its NaN p read as no test). B2: one power of
  two is exact only within the range of float64 (`_binary_scale.scaled_exactly` says when it is not);
  the field-level test reads its values only through field means, so a field whose values cancel
  (`sum |x| / |sum x|` above 2**20) has its mean taken in exact rational arithmetic
  (`_binary_scale.exact_mean`), and fields that span more than a scale can hold, or whose means
  would underflow beside their values, are replaced by their exact means before scaling: twelve
  fields `[2**1020, -2**1020, 3k 2**-1020]` (or `[1e20, -1e20, 3k]`), six a side, gave "the field
  means do not vary" where the exact p is 2/924, and now give 2/924; field means even a scale of
  their own cannot hold exactly give the unresolved status, never "no variation". The cell-level
  test and `cohen_d` are unchanged: a value the scale loses is at most 2**-1021 of the largest,
  below their relative thresholds and the tie allowance. A control mean is `_binary_scale.stable_mean`
  (`np.mean` when finite, else exact): two control values of 1e308 normalise (before, refused as
  an undefined mean) in `contrast_cells.normalised` and in `normalize.control_means`, and
  `contrast_cells.normalisation_refusal` gives the reason a normalisation is refused (a control
  mean refused, with its repeat, or a quotient beyond float64). B4: the paired sign-flip test and
  the paired t scale their differences by one power of two (both are scale invariant), and the
  tests across repeats and across experiments form differences that would overflow from scaled
  means (`contrast_repeats.tested_differences`): four differences of 1e308 give the exact p 0.125
  (before 0.75). B3: `tools/compare_statistics_0_2_0.py` checks the unresolved status in both
  directions on both routes (unresolved means no p, adjusted p or passing gate; a finite p means a
  resolved status with its adjusted p and gate), checks the type of each leaf it reads, and
  refuses an enumerated `condition_contrast` row the reference lacks, as it did for
  `feature_ranking`.

- **Conditions are named by their ID when the repeats are not paired** (owner decision 60, a
  v0.3.0 blocker, present since v0.2.0). On tables with `condition_id` but no (or an
  ambiguous) `repeat_group`, library `report()` raised `ValueError` ("results from different
  acquisitions cannot be assembled"), with or without a control: the workflows fell back to the
  tables as given, so the analyses read the folder labels while the overview read the IDs. From
  the table entry with no control, `check` said ok and `run` crashed (Spec ADR 0007 T13). The
  unpaired fallback of the workflows now names the conditions by their ID in every table,
  feature tables included (`_repeat_groups.paired_tables(..., repeats=False)`: the same
  checks without the repeat groups), refuses a control named by its folder label, and the
  report names each folder beside its ID. With a control the entry still refuses such tables
  (decision 59). No value changes. Changed behaviour: on unpaired tables, a selected
  condition (control, experiment key or target) that the tables do not hold is now refused
  (`condition_not_found`), as the paired path already did since #628; it used to be ignored.

- **`check` refuses a table whose repeats `run` cannot pair** (MorphoBricks-Spec ADR 0007 T8,
  T13, RE1). With a control (the entry's case), once the tables are otherwise valid, `check_tables` now pairs the repeats as the analyses pair
  them (`_repeat_groups.paired_tables`) and reports a `PairingRefused` as an error with its code
  and message (`repeat_group_absent`, `repeat_group_empty`, ...). A feature table with
  `biological_repeat` but no `repeat_group` (a MorphoFeature run's top-level `fovs.parquet`, for
  one) passed `morphocoverage check` ("the tables can be analysed"), and `run` computed the
  report, then failed building the page with `repeat_group_absent`. Both now refuse it
  (`coverage_tables_refused`, naming `repeat_group_absent`) before anything is computed or
  written. Without a control nothing is paired and the check is unchanged; no measured value
  changes. The README says `repeat_group` is required when repeats are compared, and which FOV
  table of a MorphoFeature run to give (`coverage/<set>/fovs.parquet`).

- **`html_report` writes the page of a report whose repeats could not be paired.** `report`
  ran such tables without pairing ("not compared", with the reason), but the page's maps still
  normalised to the declared control, which paired the repeats and raised `PairingRefused`
  (`repeat_group_absent`) with three or more features; the guided session's page too. The maps
  now read the Setup through `paired_inputs`, as the feature figures do.

- **The entry routes' reader and the live and guided routes keep absent apart from empty**
  (ChatGPT review bu, B1-B3, B5). The one reader of a CSV or TSV (`_table_read.read_delimited`)
  now tells a quoted record from a blank line: a quoted `" "` or `""` alone on a line of a
  wider table is a row too short, refused (pandas read it as a row it padded with missing
  cells; in a one-column table it is a row, as pandas reads it); a NUL byte is refused (pandas
  cut a field at it, so `A\0B` and `A` were one group); and the rows the width check reads
  must be the rows pandas reads, the identity columns' text cell for cell, else the table is
  refused. A live object file that leaves a metadata column empty in some rows is refused,
  naming the column (before, `astype(str)` made the empty cell the name "nan" under pandas 2,
  which matched a manifest field named "nan"; pandas 3 kept it missing). A live object file must be a regular file before a size of zero
  counts as a field without objects (`_entry_record.regular_file`, the check `snapshot` uses):
  a named pipe is refused, never an empty acquired field. `guide` passes
  `fovs_from_observations` to `report` when the scan rebuilt the FOV table, so the guided
  report says its fields without observations are unknown (`pd.NA`), never 0 (T5). No
  analysis value of a table read before changes.

- **The randomization tests no longer read a cancelled spread as a perfect separation**
  (ChatGPT review bo). The fast sums of the cell-level and field-level tests, one pass over
  values centred once, cancel the within-side spread of a nearly perfect separation: sides
  `[0, 2**-28]` and `[1, 1 + 2**-28]` gave a pooled variance of exactly 0 there, an infinite
  observed |d|, while `cohen_d` is finite (on three against three such values the cell-level
  p was 0.052 against the exact 0.1). Each test now also computes the observed labelling
  directly (each side's mean, then the squares of the deviations) and, when the two disagree
  beyond the tie allowance, computes the observed labelling and every shuffle directly: the
  same keys, labellings and draws. The field-level test takes its field means of the values
  less their common mean, its zero-spread rule still read on the field means as given. No
  output of the 0.2.0 comparison changed with it. (The switch on the observed labelling alone
  is replaced by error bounds on every shuffle: see "Numerical validity" below, review bs.)
- **A test the arithmetic cannot resolve says so** (review bo; owner decision 23). When even
  the direct |d| and `cohen_d` (or `separation_d`) disagree on whether the sides vary (a
  spread at the zero-spread threshold), the test has a d and no p, with the status
  `numerically unresolved` (`_null_counts.UNRESOLVED`). Before, the cell-level test gave a NaN
  p that `feature_discovery` called "no spread within the condition and the control", or a
  p from an infinite |d|, and the field-level test gave p 1, the flat feature's. The status is
  in `feature_discovery`'s, `feature_ranking`'s, `condition_contrast`'s and the pairwise
  plots' `status`, and in the cell table's new `unresolved` column (the p columns concerned);
  the reading and the text report say "unresolved" rather than read another version. Such a
  test never passes a gate: it stays in its correction family as a p of 1 (a test that rejects
  nothing; its own p, q and Bonferroni p NaN), so withholding it never lets another test pass.
  Its shuffles are still drawn, so the generator ends where the balanced-first route skips it
  to (before, an undefined observed |d| returned without drawing).
- **Numerical validity of the randomization tests beyond the observed labelling** (ChatGPT review
  bs, blocker 1). Agreement of the fast and direct arithmetic on the observed labelling did not
  certify the shuffles, and an undefined intermediate could read as zero spread: values `[1..6]`
  and `[7..12]` times 1e200 (six singleton fields a side) overflowed every sum of squares,
  `cohen_d` gave 0 and the field-level test p = 1, where the exact p is 2/924. Now
  `statistics.cohen_d`, `jcs_effect_size`, the field-level, cell-level and balanced tests first
  multiply their values by one power of two (`statistics.scaled_by_power_of_two`): exact, and d
  and the relative zero-spread and zero-mean rules are invariant to it, so every value in the
  normal range is unchanged bit for bit (tested; values spanning more than float64's range are
  not scaled exactly, see review bv above) while values of 1e200, 1e300, 1e-310 or 2**-1070
  give the unscaled result. `statistics.spread_is_zero_at` no longer reads an undefined (NaN) SD
  as zero spread (the descriptive scalar `spread_is_zero` still does, as its callers read a single
  value). The cell-level and field-level tests bound the error of their fast sums and of the
  direct computation (worst-case float64 bounds for the scaled values; `_null_counts.fast_band`,
  `direct_band`) and score directly every shuffle whose decision the fast bound cannot certify
  (`_null_counts.undecided`, `scored`); the observed labelling is always computed directly. A test
  whose observed labelling, or any shuffle, has a kind of result (zero spread or not, zero
  difference or not) that even the direct bound cannot certify is unresolved. The direct
  computation's own rounding at the tie boundary is what the 1e-12 allowance absorbs, as before:
  these bounds certify that the fast sums decide as the direct computation does, not that every
  possible input is resolved exactly. The engines refuse values that are not finite (`ValueError`;
  missing values are dropped before the tests): the cell-level test (`cell_test`), the field-level
  test (`permutation_p`) and the balanced test (`balanced_draws`). The descriptive `d_fields` of
  the field-level test is taken on the field means of the same scaled values (decision 50:
  computed as before, so unchanged in the normal range); before, fields near 1.6e308 gave plain
  means that overflowed, a d of -inf, a false perfect separation. Values that only become
  non-finite when normalised (treated values near 1e10 over a control mean near 1e-300) leave the
  normalised test out, as a control mean that cannot divide does (`contrast_cells.normalised`
  gives `None`); before, the whole cell table raised. The balanced test is scaled the same way but
  has no unresolved status: a draw below its kept 0.2.0 variance floor reads as flat, a scope left
  to #677.
- **One correction family for an unresolved test everywhere** (review bs, blocker 2; owner
  decision 47). The refinement that reruns low p-values with the shuffles their family needs
  (`contrast_cells.refined`, new keyword `unresolved`) counted only the tests with a p, so
  withholding a p lowered the others' reruns; it now reads the same family mask as the corrections
  (`_null_counts.in_family`: the tests with a p and the unresolved ones), in `feature_discovery`,
  the cell table, `feature_ranking`'s floors sentence and `condition_contrast`'s Bonferroni count.
  Every sentence and column that states a family's size reads the same mask
  (`_null_counts.family_rows`): the contrast's "Bonferroni-corrected over n comparisons", the
  ranking's and the discovery's "over n tests" (the discovery's per sub-experiment too), their
  per-feature `tests` column and the ranking's floors, where they counted only the tests with a p
  while the numbers counted the unresolved ones too. A test that becomes unresolved only when it
  is rerun with more shuffles is marked unresolved before the correction (its `unresolved` entry
  in the cell table, its status in `feature_discovery`), so it stays in its family as p = 1;
  before, it lost its p, kept the status "ok" and left the correction. Its shuffles are NaN
  (`permutations`, `balanced_permutations` of the cell table and the discovery), as for a test
  unresolved at the first count, since no p rests on them. A test the report's shared family
  (`feature_discovery` over every feature) leaves unresolved has no p or q in the contrast's cell
  table either, and is listed in its `unresolved` column, instead of keeping the contrast's own.
  The public `refined` keeps its `(p-values, shuffles)` return and sets such a test's flag in the
  `unresolved` array it is given, which must be a writable boolean numpy array (`ValueError`
  otherwise, before any rerun). The cell table's `unresolved` column read back from a CSV (pandas
  writes the list as `"['p_cells']"`) or from Parquet (a numpy array) is read as the list, by the
  reading and the cell text; any other text is refused. Whether a field-level test can reach the
  gate is decided from its design floor before it runs, the same way for a resolved and an
  unresolved test (`_reach.with_test`; `feature_ranking` no longer runs a test it then marks out
  of reach, so an unresolved reason is never overwritten). The two modules keep their reach rules
  (feature_ranking: floor above 0.05; condition_contrast: floor times the tests kept, Bonferroni),
  unchanged. The pairwise plot marks an unresolved pair `?` (its own mark, in the static figure
  and on the page, whose hover says "unresolved (...)", not "not tested"), and a pair, or a
  discovery test, with fewer than 2 observations of a side says so instead of "one value
  everywhere" / "no spread". The wording "unresolved (spread at rounding)" is now "unresolved
  (beyond the precision of the values)", since a shuffle at the tie boundary can leave a test
  unresolved too.
- **The balanced-first route skips the keys of the test as provided exactly for every
  generator** (review bs, FILE). `advance(k)` skips `k` doubles only for the PCG generators;
  others (MT19937, Philox, SFC64) now draw and discard them in bounded blocks
  (`contrast_cells.skip_doubles`). The package's own generators are PCG64: no value changes.
- **The 0.2.0 comparison's exact reference is an enforced gate** (review bs, blocker 3).
  `diff` refuses a reference that omits a row the frozen datasets enumerate (`exact_keys`,
  the rule alone, without enumerating) or a row the head record enumerated, or holds an extra
  row; a missing p passes only when the row's status is numerically unresolved and its q (or
  Bonferroni p) and gate are withheld; the reference's tool, lab-table hashes, rules, Python,
  platform, NumPy and pandas must match both records (`reference_problems`). The allowance is
  now decided in exact rational arithmetic (`at_least_within_allowance`; the 94 rows are the
  same), and the summary lists the rows where the allowance changes the raw conclusion
  (`allowance_changes_conclusion`: omitted_outliers near r3, 10/924 under exact ties, 56/924
  under the allowance; decision 49 keeps the allowance's p).

### Removed

- **Breaking change to the public API: `statistics.effective_sd_upper_bound_factor` is removed**
  (owner-approved; it was in `statistics.__all__`). Nothing in the package used it after the
  FOV-unit JCB bound switched to a bootstrap of whole fields (2026-10-05). Replacement:
  `statistics.sd_upper_bound_factor(df, confidence)`, which takes an integer number of degrees
  of freedom and raises `ValueError` for a fractional one (the removed function accepted any
  real `df >= 1`), so a caller with a fractional `df` must choose its own rounding.

## 0.2.0 (3 December 2026; the MorphoBricks v0.10.0 release)

### Added

- **The entry on a feature output (MorphoBricks-Spec ADR 0007 J2 and E8; owner decision of 19
  November 2026).** `morphocoverage.run_folder(feature_output, output=None, *, check=False,
  settings=None)` and the console script `morphocoverage run|check <feature_output>`. The one
  required path is a feature brick's output, MorphoFeature's run folder holding its
  MorphoCoverage export (`coverage/<object set>/coverage.json`, schema 3, with `objects`,
  `fovs` and the feature tables, CSV or Parquet), never a preprocessing run folder: no
  preprocessing run folder or image is opened, and no MorphoBricks library is imported or
  declared (the dependencies are unchanged). Every file the entry reads is first verified
  against the SHA-256 that MorphoFeature's `run_manifest.json` records for it (owner decision of
  2 December 2026, B7 Q7): a changed byte, a file the manifest gives no digest for, or no
  readable manifest is `coverage_export_malformed`, naming the file, before any of its values
  is read. Its structure checks are the existing refusals
  (`DescriptionRefused` with its codes, the data check), plus three codes of the same family:
  `coverage_export_missing` (no export at the path, a run folder given in its place included, or
  a table missing), `coverage_export_malformed` and `coverage_tables_refused`. The guided
  session's answers are the settings of `[common]`; the run writes the guided report (the page,
  its figures, the short and full text, the scan, the saved answers) with `settings_used.toml`
  and, last, `morphobricks_entry.json` into `<feature output name>__morphocoverage` next to the
  input, published by one exclusive rename. A rerun with the same tables, code and settings is
  reused, nothing written; any other identity is refused (`ENTRY_OUTPUT_EXISTS`, naming the
  field), an output not as its record lists it is `ENTRY_OUTPUT_INCOMPLETE`, and an uncertain
  code identity (an editable install, a source tree) is never reused
  (`ENTRY_IDENTITY_UNCERTAIN`). The `ENTRY_*` texts are copied from preprocessing's
  constructors (question 11) and tested against them, and the record against preprocessing's
  checker, in the test environment only. The record and the reuse rule are implemented here,
  with the same schema and identity rule as preprocessing's, since MorphoCoverage pins no
  MorphoBricks package.
- **Settings as one file (MorphoBricks-Spec ADR 0011, migration row 7).** `defaults.toml`
  (package data) and `morphocoverage.settings`: `load_settings`, `update_settings`,
  `save_settings` (TOML, or JSON by suffix), `request_parameters`, `objective_config` and
  `calibration_settings`. Sections: `[common]` (the entry's settings: the object set, the
  guided answers, `n_jobs`), `[objective]` and `[rare]` (`ObjectiveConfig` and its
  `RareTarget`) and `[calibration]` (`CalibrationSettings`), each key of the last three off by
  default (`objective_config` then gives `ObjectiveConfig`'s population). The ADR 0011 module
  is vendored byte for byte as `_brick_settings.py` with its own `_brick_settings.PIN`.
  `morphocoverage settings -o FILE` writes every default; with `--feature-output
  FEATURE_OUTPUT` (or its other name `--run-folder`, every brick's name for the input; both
  given is refused, owner decision of 2 December 2026, B7 Q5), the file to fill for the entry:
  a `"<CHOOSE: ...>"` placeholder listing the allowed values for each required setting, and
  each optional setting named in a comment.
- **`[objective]`, `[rare]` and `[calibration]` are entry settings** (owner decision of 2
  December 2026, B7 Q4): declared, settable, recorded and part of the identity, like
  `[common]`'s. Off unless given; given, they are the new `Setup` fields `sampling_objective`
  (the objective a stop must cover, in place of the one the declared targets make) and
  `calibration` (`CalibrationSettings`: the report's next-field prediction checked by
  shuffling; it needs a definition of new and `fov_counts` of at least its `min_fovs`), and
  `Setup.rare` (a whole `RareTarget`, in place of the guided preset of `common.rare_label`).
  A value `Setup` refuses is `ENTRY_SETTING_INVALID`, before anything is computed.
  `calibration.check_calibration` gives that refusal before the report runs.
- **The entry's declaration inventory of the full `Setup`** (row E5; owner decision of 2
  December 2026, B7 Q6): `workflows/_entry_inventory.py` lists every `Setup` field as a
  setting, made from settings (the aim's targets, the definition of new), a fact of the export
  (the FOV key, the feature tables and their tags, the experiment description) or fixed at
  `Setup`'s default (`normalize`, `rules`, `random_state`, `minimum_detection`, ...), which a
  settings file cannot set (refused, never ignored); with `run_folder`'s parameters and the
  command line's flags. Tests pin it against `dataclasses.fields(Setup)`, the declaration and
  the `Setup` of entry runs.

### Changed

- **Version 0.2.0** (the wave's next minor for every brick). `morphocoverage.__all__` gains
  `run_folder`, loaded on first use, so `import morphocoverage` still loads no plotting
  library. AGENTS.md section 3 no longer says the package has no command line of its own: ADR
  0007 J2 asks for the `morphocoverage` console script (`python -m morphocoverage.workflows`,
  the guided session, is unchanged).

### Fixed

- **#659. The guided session keeps identity columns as text when it reads a CSV.** `guide`
  (and its feature-table question) read every CSV with plain `pd.read_csv`, so `position_id`
  `001` and `01` both became the number 1: two fields merged silently (or, with a repeated
  label, the tables were refused as duplicates). The contract's string identity columns
  (`condition`, `biological_repeat`, `technical_repeat`, `position_id`, `image_file`,
  `fov_id`, `repeat_group`, `condition_id`, `technical_repeat_id`) and the `fov_col` and
  `group_cols` given to `guide` are now read as text; `label_id`, `patch_id`, `z`/`t`/`c`,
  coordinates and every other column keep their types, and an empty cell stays missing (never
  the text `"nan"`), refused where an identity needs a value. Expected difference: CSV tables
  whose identifiers differ only by leading zeros now give more fields and groups; numeric
  identity labels read from CSV are text (`"1"`, ordered as text: `"10"` before `"2"`), and
  answers saved by an earlier session for a CSV table are not reused (its checksum changes).
  DataFrames given to `guide` are taken as they are, so a DataFrame observation table whose
  identity columns are numeric, given with CSV feature or field tables (now read as text), is
  refused with the column that disagrees instead of being joined: give both as text, or both as
  DataFrames. A one-shot `group_cols` (a generator) is read once and kept, never used up before
  the setup reads it. Parquet tables are not read yet (D8).
- **#646. The mean-precision check no longer draws for minutes when one field is an outlier.**
  When the rule asks for more than `RULE_DRAW_LIMIT` (100) times the objects a group acquired,
  its row of `object_rule_check` reads "not assessable: the rule asks for N cells, X times the M
  acquired (more than 100 times), so whole fields were not drawn", and nothing is drawn. On the
  v27 export, a DrugA field raised by 100 over a control mean of 0.25 made the rule ask for 11
  and 45 million cells, drawn 4,000 times each for more than 15 minutes; it now takes under a
  second. Rows at or below the limit are unchanged, draw for draw. The limit, 100, was set by
  the owner (2026-11-28).
- **The reference check reads a PDF date with a local offset as a stamp.** `reference_compare`
  removed only `/CreationDate (D:...Z)`, so on a machine off UTC (`+03'00'`) every PDF, and every
  page carrying one, was reported as changed: 382 false differences on the #646 change, 0 once
  fixed.
- **#649. Embedding-only reports find their populations.** A Setup without a readout or an
  explainable feature (the other feature tables alone) was refused in the populations
  (`feature_cols must contain at least one explicitly selected feature`) whenever a group was
  found. The populations now validate the observations on the tables' columns, all of them, as
  the report's data check does; a report with explainable features is unchanged.
- **#650. A described Setup runs with `n_jobs` other than 1.** The experiment block and the
  target suggestions hold read-only `mappingproxy` mappings, which cannot be pickled to worker
  processes. They are now pickled as plain dicts and made read only again on load; the
  results are those of `n_jobs=1`.

### Changed

- **#656. The lasso on the PCA and UMAP no longer shows an effect size.** Its "Features that
  set them apart" table computed a Cohen's d in the browser over the average of the two
  variances, not the pooled variance of `statistics.cohen_d`, so it could differ from the
  report's d under the same name. It is removed (owner, 2026-11-30): every d of the report is
  `statistics.cohen_d`'s, computed in Python; read the condition matrices and the heatmap for
  it. The lasso still lists the conditions, fields and populations of the points drawn
  around. Expected difference: the HTML page only (the lasso panel and two help sentences);
  no number of any result or text report changes.
- **#646 (partly), #501. The whole-field draws of the mean-precision check are about twice as
  fast, draw for draw.** `object_rules._fovs_until` finds the prefix of each batch that reaches
  the rule's objects chunk by chunk and never gathers the unused tail. It keeps the same random
  numbers, batches and sums, so every output is equal bit for bit (a test against the former
  version on seeded fields, the outlier case included). The time is still proportional to the
  objects the rule asks for, so #646's outlier case stays slow.
- **#644. UMAP layout is explicit; embeddings do not change.** `embedding._umap` now passes
  `compatibility_layout=True` to `umap.UMAP`, for the maps' UMAP and the UMAP the populations
  (question 10) are clustered on. `True` is the umap-learn 0.5 layout and the 0.6 default,
  so the same data, settings and seed give the same embeddings and populations as before;
  the value is now explicit, so a later umap-learn default cannot change them silently. It is
  recorded as `compatibility_layout` in the settings of `embed` and `find_populations`. The
  floor is now `umap-learn>=0.6`. `False` (the layout umap-learn plans as its default) is
  deferred: in a test with 2160 Gaussian cells and a 240-cell blob, HDBSCAN found 2 clusters
  (2161 and 239 cells) with `True` and 41 with `False` (largest 358 cells, 300 unassigned),
  so no main population was named. It is to be revisited with a retuning of the populations.
  No cache or run identity includes the UMAP settings and no embedding is cached.

### Removed (compatibility sweep, 2026-11-13)

The code is not in production yet, so compatibility paths for earlier outputs are removed.
The scientific refusals are unchanged. The "sweep" labels are the compatibility-sweep
inventory's, not the Stage 2 MC-1/MC-2 of the experiment description.

- **Sweep MC-1.** `coverage.json` `schema_version` 1 and 2 are no longer read. Only 3 is read. Any
  other version is refused with `coverage_version_unknown`. A schema-3 export without the
  `experiment` block still defaults no control (`experiment_block_missing`).
- **Sweep MC-2.** `html_report(..., check_source=False)` is removed. The page always checks that
  `objects` and `fovs` are the tables the report was run on, and refuses a report that records
  no source. The separate row-count check is gone too: the source digest already covers it.
- **Sweep MC-3.** `next_fov` and `final` sufficiency tables are no longer read in their older forms.
  A `next_fov` table without `uninformative` and a `final` table without `warning_list`
  are no longer accepted. The joined `warnings` text is no longer read as a fallback.

### Fixed

- **#514.** The benchmark's fixed-block contrast engine (`candidates/fixed_block.py`) refuses
  weights that are not a contrast (`check_weights`: finite real numbers, at least two not 0,
  summing to 0) in `regime`, `graph_estimable`, `Layout.contrast`, `fit_model` and
  `contrast`: `{"A": 1.0}` was tested as A's mean by the direct test and as A minus the
  baseline by the model. Zero-sum weights, rescaled or not, are unchanged.
- **#519.** The benchmark's exact sign-flip tests (`candidates/hd_tests.py`: `sign_flip_u`,
  `shrinkage_hotelling`) refuse more than 16 repeats (`MAX_EXACT_REPEATS`) instead of
  building all 2**n sign assignments in memory (n = 25 needed more than 800 MB for the signs
  alone). Up to 16 repeats, and the benchmark's 3-6, they are enumerated as before.
- **#524.** The benchmark's `semi_synthetic` (`data/simulations/decisions/embedding.py`)
  refuses a repeat of fewer than 2 fields (it got no treated field), a shift asked of values
  that do not vary (it gave a zero shift), values that are not finite and values and
  metadata of different lengths; a draw of two rows that cancel is drawn again instead of
  giving a zero direction. Draws that do not cancel are unchanged.
- **#520.** The benchmark's `colab.run` stops with an error when P0 (the deterministic tests)
  fails, naming its report, instead of discarding pytest's exit code and running P1-P5 as if
  the gate had passed.
- **#569.** `data/crick_idr/jcs_effect_fovs.py` judges two IQR bands as overlapping only when
  they intersect (`bands_overlap`, endpoints included), whichever is higher: a band wholly
  below the other read as overlapping. Inverted or missing quartiles are refused. The
  committed `results/jcs_effect_fovs_pairs.csv` is unchanged (all 400 rows agree).
- **#574.** The glioma dataset card (`data/lab/cct7_cct8_glioma_cdm_tracks/card.toml`) no
  longer says that `Unique_ID` and `File_name` are checked by `convert.py`: the converter
  never reads them, so the card now says they are not checked; `experiment_nb` is checked
  against `Repeat`, as before. Their format was not reconstructed (the owner's source is not
  in the repository); the stored tables are unchanged.
- **#640 (part).** The workflows example notebook pairs the positive control's fields by
  `repeat_group` (`pair_cols=("repeat_group",)`), not by the folder label
  `biological_repeat`, and stops with what to add when the FOV table has no `repeat_group`.
  Run on the bundled idr0028 example, the report assesses the positive control. The
  notebook's analysis groups are unchanged (the workflows already read each folder label as
  its repeat group).
- **#576.** The lab converters read the source's `Repeat`, the glioma `TRACK_ID` and the
  filopodia count through `convert_tools.whole_numbers`, which stops, naming the source
  rows, unless every value is a finite whole number of at least 1 (repeats) or 0 (track IDs,
  counts): `astype(int)` truncated a repeat of 1.8 to 1 and a count of 5.9 to 5. The stored
  tables hold only such values (repeats 1-3, track IDs from 1, counts from 7).
- **#577.** The lab converters hash a downloaded source archive in chunks
  (`hashlib.file_digest`) instead of reading it whole into memory (381 MB for CCT8 CDM
  morphology); the md5 and the member's sha256 are checked as before.
- **#583.** The reference check (`data/reference/reference.py`) refuses a job whose kind is
  not one it runs or whose name is not one plain word (a separator, `.` or `..`), and a job
  listed twice, before anything runs; the owner's job names are checked the same way, and
  `run_job` refuses a target outside `OUT` before removing it. A job list could make it
  remove a folder outside `OUT` (`../.. victim`).
- **#591.** The benchmark's Colab notebook (`data/simulations/decisions/benchmark_colab.ipynb`)
  no longer puts the GitHub token in the clone URL, where it was in the command, in the
  clone's `.git/config` and in the error of a failed clone: git reads it through a
  `GIT_ASKPASS` helper from the clone's environment, the remote is checked to be the
  token-free URL, and a failed clone raises with git's message (token masked), not the
  command. A clone made by the earlier cell keeps the token in
  `/content/MorphoCoverage/.git/config` until that Colab session ends.
- **#547.** `BenchmarkRecord.as_row` (and so `records_to_frame`) exports each outcome
  metric's config id as `outcome_id.<name>` beside `outcome.<name>`: two metrics given the
  same label (`RelativeMeanError("feature_a", label="readout_error")` and the same for
  `feature_b`) could not be told apart once exported. The existing columns are unchanged.
- **#449.** The detection-adjusted unseen-state bound names each group by reading its rows by
  column name: a group column that is not a Python identifier (`"plate id"`, `"class"`)
  raised `AttributeError`, since `itertuples` renames it, whenever an adjusted bound was
  available. The bound and its wording are unchanged.
- **#448.** The guided session asks again, instead of keeping only the last condition, when
  treatment keys entered for one control repeat or are empty, and when a condition given a
  control later finds both its proposed key and its own name taken under that control (the
  condition holding the key was overwritten). Every condition assigned to a control is kept.
- **#430.** `plan_objects_to_average` refuses `sample_cols` under which one sample holds
  both control and other cells, naming the samples: each was centred on its own mean, so the
  treatment's shift entered the within-sample SD (a plan of 107 cells instead of 1 in the
  issue's example). Add the column that tells them apart, such as the condition.
- **#581.** A `FrozenDict` or `FrozenList` built by its constructor now freezes what it is
  given, so `freeze`, which returns such a container unchanged, no longer keeps a caller's
  inner list or dict that could still change a snapshot. Pickling, copying and `freeze` of
  plain containers behave as before.
- **#551.** `document` compares the parts' Setups field by field with a contrast table
  compared by its values (`DataFrame.equals`): a Setup declared with `contrasts=` raised
  "the truth value of a DataFrame is ambiguous" even against itself. Different contrast
  tables are still refused as different Setups.
- **#532.** The descriptor-spread resample helpers (`strategies._descriptor_resamples`)
  refuse with a `ValueError` what they cannot resample: no value (a `ZeroDivisionError`
  before), no FOV, no resample, or positions that are not one FOV of `k` per value. Their
  caller, `DescriptorSpreadEstimator`, already reports these cases as not yet possible, so
  no result changes.
- **#485.** A complex column of another feature table is refused by `attach_feature_tables`
  ("has complex columns"), before any float cast dropped its imaginary part: an infinity in
  the imaginary part went unseen and a varying one was listed as constant. Nullable real
  columns are read as before.
- **#495.** `ColumnWeights` refuses booleans and text as weights (`True` became 1.0 and
  `"2.0"` 2.0 through `float`); `BlockWeights` refuses an `inertia_radius` that is not a
  boolean (the text `"False"` turned the radius correction on while its provenance said
  `"False"`) and block feature names that are not non-empty text (they were recast with
  `str`). Valid settings give the same results.
- **#491.** `whole_table_tests` refuses `permutations` that is not an integer of at least 1
  (0 drew no shuffle and still gave `p_shuffle = 1.0`; negative, fractional, boolean and
  text values were not checked) and a `random_state` that is not a non-negative integer.
- **#528.** `repeat_effect` refuses a `level` outside (0, 1) (1 gave an infinite interval, a
  negative level an invalid quantile) and an infinite per-repeat contrast (it gave NaN bounds
  after runtime warnings). A missing contrast still gives no interval (NaN), as documented.
- **#538.** Stage coordinates a float cannot hold are refused with the contract's
  `ValueError`: a Python integer too large for a float (it raised a bare `OverflowError`) as
  not finite, and an integer beyond 2**53 that a float would round (`2**53` and `2**53 + 1`
  became one position) as not held exactly, in `stage_matrix` and `check_xy` alike. Nothing
  is rounded or rescaled.
- **#544.** Imaged areas that are each finite but whose total overflows a float (two fields
  of `1e308`) are now a problem of `_areas.area_problem`: `ImagedAreaEstimator` reports the
  area `not_applicable` with that reason, so `FixedAreaStrategy` no longer stops on an
  infinite total, and a benchmark refuses the dataset instead of recording an infinite
  `area`/`total_area`.
- **#418.** `robust_sd(values, "geometry")` of a 1-D sample of one value returns 0 (no
  spread) instead of raising `IndexError`: `constant_columns` sized its zero SD by a second
  axis that a 1-D sample does not have.
- **#578.** The glossary's "Sign-flip test" no longer calls it "the exact test on the signs":
  it is a two-sided paired permutation test on the mean of the per-repeat differences, each
  difference keeping its magnitude while its sign is flipped, exact up to 16 repeats and
  Monte Carlo (20,000 assignments) above, as `sign_flip_test` computes it. The source is
  `glossary.py`; `docs/common/glossary.md` is re-rendered from it. The test is unchanged.
- **#90 (part).** A paired test across repeats that gives no p because 3 or more repeats all
  give the same change is now "not assessed across repeats" (`reading_text.NOT_ASSESSED`),
  never "not significant": in the reading, the summary, and the page's table across repeats,
  where the verdict gives the reason (`contrast_repeats.NO_SPREAD`). Panel C of the figures
  marks such a pair "=" with its reason, apart from "–" (fewer than 3 repeats imaged both),
  in the static figure, its legend and the interactive hover, which said "fewer than 3" for
  both. "Plan the next experiment" keeps a condition whose repeat plan has no estimable
  answer, as "not assessable" with the plan's status, instead of leaving it out (and then
  saying every condition was significant). The shared machine-readable status vocabulary of
  #90 is not part of this change.
- **#557.** The PCA figure's loading labels are placed beside their own arrows. Labels were
  moved apart from the lowest up and returned in that order, while the names followed the
  loadings' order, so a feature's name could sit at another feature's arrow; the positions
  now come back in the loadings' order (`plots_embedding._spread_labels`).
- **#555.** `percent` (and `percent_fine`) no longer raises a math domain error for a share
  just below 100% (1 - 1e-12, or the float just below 1): the gap to 100% was rounded to 0
  before its log was taken. The gap is now kept to the digits a float holds of it, so such a
  share reads `99.9999999999%`, never `100%`; ordinary shares read as before.
- **#628 (item 3).** On exports that name conditions by `condition_id` or pair repeats by
  `repeat_group`, the acquisition anomalies' rows now name their folders, as the comparison
  rows and the fields to check do: a `folder` column and the folders in the row's field
  (`ctrl · repeat rep1 · img0 (folder control/rep1)`), in the report and on its page
  (`_pairing.with_folder_labels`). A table whose folders are their IDs is unchanged.
- **#642.** `html_report`, `plots` and `plots_of_data` with `group_cols=("condition",
  "repeat_group")`, the groups of MorphoFeature's notebooks, no longer raise "group_cols ...
  hold ['repeat_group'], which the figure does not place". The figures place `repeat_group`
  as their biological-repeat level (`_repeat_groups.repeat_level`), labelled by its values;
  the pairwise matrix pairs by it and the HTML report's interactive figures read it. Nothing
  falls back to the folder label `biological_repeat`; `group_cols` naming both columns are
  refused, since a figure has one repeat level. The `biological_repeat` path is unchanged.

### Changed

- **Q-MC-a.** `microscopist_report` refuses (`ValueError`) a result that records no acquisition
  identity, alone or beside others. It used to assemble such a result with a note saying it
  could not be checked against the others; `_acquisition.unchecked_note` is removed and
  `check_one_acquisition` returns nothing. Results of two acquisitions are still refused.
- `retrospective.redundancy_distance` returns a `RedundancyResult` (`table`, the former
  per-group DataFrame, and `settings`, with the acquisition identity, the features, stage
  columns, bins, share, unit, permutations, seed and observation unit) instead of a bare
  DataFrame, so it is checked against the other results like the other 18 result types.
  `microscopist_report(redundancy=...)` takes that result (a DataFrame is refused), and
  `optimise(..., redundancy_bins=...)` stores it in `Plan.results["redundancy"]`.
- `representation_control` without a positive control ("not assessed") validates the tables
  and records their acquisition identity before it returns, so the report accepts that
  result instead of refusing it. Tables it used to return early on without checking are now
  validated like every other call.

- **Q-MC-b.** `repeat_plan` refuses (`ValueError`) a contrast table without `mean`,
  `control_mean`, `log_ratio_se` or `difference_se`. It used to plan such a table on Cohen's d
  without saying so. The plan still rests on d when a value or its sampling error is not
  finite.
- `repeat_plan` also refuses a table without `d_low`, `d_high` or `between_share`. Without
  `d_low` it used to return an empty plan without saying why, and without `between_share` it
  used to halve the whole sampling error with twice the fields. `across_repeats` refuses a
  table without `mean` or `control_mean` (it used to return an empty table). Missing
  values in these columns are handled as before.
