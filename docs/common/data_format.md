# Data format: the two tables MorphoCoverage reads

MorphoCoverage asks whether the fields of view (FOVs) of an acquisition were
enough. To answer, it needs to know which fields were acquired and what was
measured in each. It therefore reads two linked tables:

- the **FOV table**: one row per acquired field, *including fields in which
  nothing was measured*;
- the **observation table**: one row per phenotype observation (a cell, a
  nucleus, a patch, a slice, an embedding), with the field it came from.

Column names follow the MorphoBricks shared contract (`AGENTS.md` §5). The
validator is `morphocoverage.validate_input_tables`; every workflow
(`report`, `optimise`, `benchmark`, `plots`, `live_session`) calls it, so the
rules below hold everywhere. Check your tables before a first analysis with
`morphocoverage.check_tables` (see [Checking your tables](#checking-your-tables));
`report`, `optimise`, `benchmark` and `plots` also run it and pass its
warnings on (the report prints them at the end of its overview).

## Mandatory columns

| Column | Table | Type | What MorphoCoverage does with it |
| --- | --- | --- | --- |
| a field identifier: `position_id`, `image_file` or `fov_id` | both | string | Identifies the field, the unit that is counted, resampled and revealed whole. When `fov_col` is not given, the first of `position_id`, `image_file`, `fov_id` that holds values is used. Use `position_id` when one file is not one field (one file per z-plane, or several stage positions in one file). |
| feature columns | observations | numeric | The phenotype. Always named explicitly (`feature_cols`, or `Setup.readout` and `Setup.features`), never inferred. Missing values (NaN) are kept and reported; infinite values are refused. |

Give the FOV table whenever fields were imaged (a table without fields, such as a western
blot: see [Tables without a field of view](#tables-without-a-field-of-view)). Without it, fields that
hold no observation vanish, effort is undercounted and every sampling answer
is optimistic. If no acquisition record exists,
`morphocoverage.schema.fov_table_from_observations` rebuilds one from the
observations. It warns every time, because it cannot know about empty fields.
`validate_input_tables` called without `fovs` does the same, with a
`MissingFovTableWarning`, and records `fovs_from_observations=True` on the
result.

## Optional columns

| Column | Table | Type | When present |
| --- | --- | --- | --- |
| `condition` | both, or FOV table only | string | Experimental group. A default analysis group and part of field identity. Needed to declare a control (`Setup.control`), to normalise to it, and for the condition contrast. |
| `biological_repeat` | both, or FOV table only | string | Biological repeat, `YYYY_MM_DD` or `single` in MorphoBricks; any label is accepted. A default analysis group and part of field identity. Normalisation and the condition contrast work within each repeat. Formerly named `repeat`: that name is refused (see [The former name `repeat`](#the-former-name-repeat)). |
| `repeat_group` | FOV table (may also be in the observation table) | string | The confirmed biological repeat a folder belongs to: the canonical repeat ID of the MorphoBricks experiment description (MorphoBricks-Spec experiment-v1 section 3.4), written beside the folder label `biological_repeat`, which stays the field's identity. **Repeats are paired by it, never by `biological_repeat`** (#617): the condition contrast, the feature ranking and discovery, the normalisation to the control of the same repeat, the object rule, unusual observations within their sub-experiment and a positive control paired within repeats all read it, so `CTRL/rep1` and `DrugA/experiment_23` in one repeat group are one biological repeat, and `rep1` of two conditions may be two. Required whenever the FOV table has a `biological_repeat` column and an analysis pairs repeats: without it, or when it is ambiguous (a folder in two groups, a group holding two folders of one condition, a field without a value, an observation table that disagrees), the paired analysis is refused with the reason (`PairingRefused`, its `code`). A value that is not one label (a list, a tuple) is refused by every route, the report included (`repeat_group_invalid`). When the observation table alone carries the column, it must name every folder of the FOV table: a folder whose fields hold no observation has no known repeat group, and its folder label is never read as one (`repeat_group_incomplete`; put the column in the FOV table). A lean observation table that leaves `condition` or `biological_repeat` to the FOV table is paired through its field identifier, as the validator attaches those columns, by the check and the report alike. Refused, `report` still compares each condition with the control by the exploratory screen (owner decision 68): over the whole table, every observation counted as independent, the units a randomization shuffles being the technical repeats or else the repeat folders, with the screen's chance of p ≤ 0.05 without an effect beside it; only the paired test across biological repeats, the test of reproducibility, is skipped, and “Do the features differ between conditions?” says so with the code ("Exploratory screen only (`repeat_group_absent`)"). No test is balanced over repeats and nothing is normalised to the control of its own repeat (the screen's normalised version divides by the control's mean over the whole table), the object rule and the unusual observations are not run, `html_report` writes its page without the maps normalised to the control, and the report says that the folder names in `biological_repeat` were read as the repeat identity by what it still reads per repeat (the analysis groups, the separation of the conditions, a centred view). With a control, `check_tables` and `scan_design` report the same refusal as a warning (its code, such as `repeat_group_absent`) once the tables are otherwise valid, so `morphocoverage check` and `run`, on a feature table or a feature output, accept such tables alike. Conditions that cannot be named and an ID that is not one label stay refused (`coverage_tables_refused`). A repeat group that is valid but holds no control field is not refused: the check warns, naming the repeat group and its folders. When no repeat group holds both a condition and its control (an unpaired design, as when each condition comes from different patients), the check warns that the design pairs nothing (`W_REFERENCE_UNPAIRED`): the paired test across biological repeats is not run, the exploratory screen still runs, and the values per repeat are descriptive only. If the biological repeats are different individuals for each condition, declare `design = "unpaired"`. Give folders of different conditions the same `repeat_group` only when they truly are one biological repeat. Nothing falls back to the folder label. In a table of your own whose folder labels are the repeats, set it to `biological_repeat`; the entry on a feature table declares the same without editing the file, by mapping `repeat_group` to the biological repeat's own column in `[entry.columns]` (`repeat_group = "<that column>"`, owner decision 68: explicit, recorded with the mapping, never inferred, and refused when a table has a `repeat_group` of its own); a table with labels equal to their groups gives the same results as before. The analyses that pair repeats take `repeat_col="repeat_group"` by default; `repeat_col="biological_repeat"` named explicitly pairs by folder name and is refused while the tables hold `repeat_group` (`PairingRefused`, code `repeat_col_pairs_by_folder_label`). A column of your own named with `repeat_col` (or `repeat_col=None`, the whole table one repeat) is your explicit declaration and is used as given. Never a feature. |
| `condition_id` | FOV table (may also be in the observation table) | string | The condition's ID in the MorphoBricks experiment description, beside the folder label `condition`, which stays the field's identity (experiment-v1 section 3.4; `v33`: the folder `control` has the ID `ctrl`). With it, the paired analyses and the workflows name every condition by its ID, so a control is declared by its ID (`Setup(control={"condition": "ctrl"})`); a control named by a folder label that is not an ID is refused with the ID to use (code `condition_named_by_folder_label`), as is a positive control, a Setup `experiment` mapping, comparisons or a contrast table that names one; a positive control or an `experiment` key that matches no condition is refused, listing the IDs (code `condition_not_found`). `check_tables`, `scan_design`, the overview and the plots read conditions by their IDs too. The outputs keep the folder label beside the ID: the per-repeat rows of the condition contrast gain `folder` and `control_folder` (`DrugA/experiment_23`), the fields to check and the acquisition anomalies' rows (`folder`) name their folders, and the report and its page say once which folders are named by which ID. Each folder must have one ID in every field and each ID one folder (else `PairingRefused`: `condition_id_empty`, `condition_id_split`, `condition_id_merged`, `condition_id_disagrees`, `condition_id_without_condition`, and `condition_id_invalid` for an ID that is not one label). When the observation table alone carries it, it must name every condition folder of the FOV table: a folder acquired without observations has no known ID and is never left under its folder label among the IDs (`condition_id_incomplete`). `check_tables` reports each of these as an error, with or without a control, so the entry refuses such tables before anything is computed. A control that is none of the conditions is refused (`condition_not_found`) on tables whose repeats cannot be paired too, never dropped with the pairing. A table without it names conditions by their folder labels, as before. Never a feature. |
| `technical_repeat` | both, or FOV table only | string | Technical repeat within the biological repeat: a well, a dish, a coverslip. Never a biological repeat. A default analysis group and part of field identity. The overview counts technical repeats. Plots shape points by them and resample them before fields. The contrast shuffles whole technical repeats when its smallest p can reach 0.05 after the Bonferroni correction, 4 a side for one contrast. `Setup` derives the hierarchy "field within technical repeat within repeat" from it, for "more fields or more technical repeats?". `single` means one technical repeat per repeat (see [A level with one member](#a-level-with-one-member-single)). |
| `technical_repeat_id` | FOV table | string | The technical repeat's ID in the MorphoBricks experiment description, beside the folder label `technical_repeat`. A shared column: read as metadata, never a feature, and not used for grouping (the technical repeat is identified with its condition and biological repeat). |
| `target` | FOV table (may also be in the observation table) | string | What each condition acts on, for example the gene two siRNAs silence (`CCT8` for `siCCT8#5` and `siCCT8#8`; `non-targeting` for the control). Not a group column. “Do the features differ between conditions?” then says, per target with two or more reagents, in how many repeats all of them are on the same side of the control; this is described, not tested. One target per condition, or the contrast raises. |
| other group columns | both, or FOV table only | any | Named with `group_cols`, for example `batch`. Each combination of group values is analysed apart. Without a `technical_repeat` column, one nested within condition and biological repeat (a `well` column) is the unit the condition contrast shuffles. |
| `z`, `c`, `t` (or `z0`, `z1`) | observations | integer | Plane, channel and time point within one position. Required when one position spans several files, so the files can be told apart. Never new fields, and never features: naming one in `feature_cols` raises. Rows of several planes, channels or time points in one field are refused unless each row measures a whole plane (see [Planes are not fields](#rules-the-validator-enforces) and [Features measured per plane](#features-measured-per-plane)). Read in lowercase only, so a column `Z`, `Metadata_Z`, `plane`, `slice`, `channel` or `frame` raises as a near miss. |
| acquisition order | FOV table | numeric, datetime or timedelta | Named with `acquisition_order_col` (MorphoBricks suggests `acquisition_order`). The recorded order in which fields are replayed; text is refused, since it would sort `'10'` before `'2'`, and so is a categorical column (owner, 2026-10-12). Without it only random orders are replayed; the order of the rows or of the file names is never taken for it. |
| stage coordinates | FOV table | numeric, finite | Named with `stage_cols` (MorphoBricks suggests `stage_x`, `stage_y`). Used for dispersed orders, stage travel, redundancy distance and spatial blocks; an infinite coordinate raises, and so does an integer a float cannot hold exactly (beyond 2**53), which would place two positions at one. |
| imaged area | FOV table | numeric, positive | Named on `FixedAreaStrategy`. The physical area of each field, for area-based stopping. A missing, infinite, zero or negative area makes the rule not applicable, and a text column raises; a benchmark record's effort refuses all of them. |
| a rare-state label | observations | boolean or 0/1 | Named with `Setup.rare_label`. An independent label of the rare phenotype, so held-back fields can judge whether it was seen. A missing value means unknown: the observation is left out of every share (owner, 2026-10-05). |
| a class | observations | text | Named with `class_col` of `sampling_unit.class_contrast`: a cell type or a marker state such as Ki67-positive. It compares the classes within the same fields ([Classes of cells](../advanced/report/conditions.md#classes-of-cells-within-the-same-fields)); the report does not read it. Never a feature, a field or a group. A missing value means unknown: the observation is left out and counted. |
| `label_id`, `patch_id`, `mask_file`, `patch_file` | observations | any | Provenance, kept for tracing an observation back to its image; never features. `label_id` and `patch_id` also identify an observation within its field for the other feature tables. `check_tables` also reads CellProfiler's `ObjectNumber`, `object_id` or `label` as the object label. |
| `valid`, `reason` | observations | boolean, text | CellPatcher marks a patch it could not cut with `valid=False`. Such rows are still analysed as observations, so the validator warns (`InvalidRowsWarning`); filter them out first if they are not meant. |

## Tables without a field of view

Every table has a sampling unit. By default it is the field of view. A western blot, or cells
whose field was not recorded, has none; `report(objects, None, setup)`, `html_report`, the figures
and `morphocoverage run` on a table then use:

1. the field column, when there is one (`position_id`, `image_file` or `fov_id`);
2. else the column you name, such as a well or an animal: `Setup(fov_col="well")` in Python, or
   `position_id = "well"` in `[entry.columns]` of the settings file;
3. else each row.

The report says which unit it used, and names it: with `Setup(fov_col="well")` it asks "Which wells
should I look at?", and with each row "Which rows". There the level above the unit, which
other reports call a well, is "technical repeat". It keeps the word "field" when the column's name
makes no plain word (`fov_nr`, `w1`), when a label in the table itself holds "field", "imaged" or
"well" (names such as "well 3" or "A3" are fine), and when `[entry.columns]` renames the column to `position_id`. The files of the figures
keep it too, but describe no interval with one value per condition and repeat (a western blot:
[an example to copy](../usage.md#western-blots-and-other-single-values)). The guided session asks for the column when no field was recorded. When it is each row, no field was recorded: a row counts as one
field for comparing the conditions only, and "Did I image enough?" and "Why count fields?" say "not
assessed: no field recorded". The page then plans biological repeats only, and `optimise` and
`benchmark` refuse the rows. `optimise`, `benchmark` and a live session, which plan or judge the acquisition of
fields, still need the FOV table in Python.

Several rows of one condition and repeat, of a unit such as `lane` or `animal`, give a warning:
number the readings of one sample in a column `technical_repeat`, and their mean is used; without
it each row counts on its own. The columns of a table that no setting names and nothing reads (a
column `operator`, for example) are named by `check` and at the top of the report: every row
counts, whatever they say.

The column `gel` of a table of blots (or of another unit of the list in the
[guide](../usage.md#western-blots-and-other-single-values)) is read by its name: a difference is
called reproducible only when, in at least one repeat, a gel holds both the condition and its
control. The repeats without such a gel are named in a warning, and their values are used.
An empty cell counts as a gel that is not known. In a table of cells or fields the column is not
used.

## A level with one member: `single`

A hierarchy level that the experiment does not have is written as the value
`single`, CellPatcher's convention: the level exists and has one member.
`biological_repeat="single"` is one biological repeat, and
`technical_repeat="single"` one technical repeat in each biological repeat.
MorphoCoverage treats `single` as any other label: a group of one member,
counted as one repeat in the overview and resampled as one unit. An empty
cell means something else: the value was not recorded. An empty
`technical_repeat` (or `position_id`) in every row is read as the column
being absent; a partly empty one, or an empty `condition` or
`biological_repeat` value, is refused, since the observation's group would
be unknown.

A table with no `condition` column, or no `biological_repeat` column, in
either table is read the same way (owner decision 82, as
morphobricks-preprocessing reads a missing folder level). The data check
(`check_tables`, `check_table`, `morphocoverage check`, the scan and the
guided session) first asks, as a warning: name the column that holds the
level (on a feature table, `[entry.columns] condition = "<column>"` or
`biological_repeat = "<column>"`; in Python, rename it), or accept one
level. Otherwise `report` and `html_report` read all rows as one condition,
or one biological repeat (its `repeat_group` too), `single`, and say so in
the report's settings and the page's data card ("No condition column: all rows
are read as one condition, named 'single'."). One condition leaves nothing to compare;
one repeat leaves the paired t test across repeats without replicates, so it
is skipped with its reason; everything else runs.

## The former name `repeat`

MorphoBricks named the biological repeat `repeat` before it became
`biological_repeat` (`technical_repeat` is unchanged). The former name is no
longer accepted (owner ruling, 2026-11-10: no backward compatibility before
the first pipeline release). A table or file with a `repeat` column is
refused as a misspelt `biological_repeat` (below), even when `group_cols` or
`fov_col` names it; nothing is renamed for you. Rename the column (a file
written with the old name must be written again). An argument that names
`repeat`, such as a key of `control`, is refused too.

## Rules the validator enforces

- **Exact names.** Column names are lowercase and exact. A near miss raises,
  with the column it probably means ("did you mean 'biological_repeat'?"),
  so a misspelt group cannot silently merge repeats: `Biological_Repeat`,
  `Technical_Repeat`, `biological repeat` or `technical repeat` (a space for
  the underscore), `biologicalrepeat` (no separator), `technicalRepeat` or
  `PositionID` (camelCase), `technical.repeat` (a dot), `Conditions` (a
  plural), `condition ` (a trailing space), `Repeat.1` (the copy pandas
  names when a file has two `Repeat` columns), `Z` for `z`, or a byte-order
  mark that a spreadsheet wrote before the first header. Short and other
  names of the two repeats are near misses too: `bio_repeat`, `biol_rep`,
  `biological_replicate` for `biological_repeat`; `tec_repeat`,
  `tech_repeat`, `tech_rep`, `technical_replicate` for `technical_repeat`;
  and `Repeat`, `repeats` or `Metadata_repeat` for the former `repeat`.
  So are typing errors of the shared names: one letter added, missing,
  changed or swapped with its neighbour (`conditon`, `image_flie`,
  `postion_id`), or two in the repeats' longer names (`biological_repat`,
  `techincal_repeat`); a longer name (`technical_repeat_id`) is not one.
  CellProfiler's `Metadata_` prefix before such a name (`Metadata_Z`,
  `Metadata_condition`) and the other names of a plane, channel or time
  point (`plane`, `slice`, `channel`, `frame`, `timepoint`, ...) are near
  misses too, since such a column would otherwise be ignored and its planes
  counted as fields. Name the column in `group_cols` or `fov_col` to use it
  anyway.
- **Each column name once.** A table with two columns of the same name (as
  `pd.concat(axis=1)` can make) raises before anything else, and so does a
  column named twice in `feature_cols` or `group_cols`. Features are an
  ordered list, not a set (whose order changes between runs) or a mapping (whose
  keys alone would be read), and must be real
  numbers (complex values raise).
- **One row per field.** Every field appears once in the FOV table, and
  every observation's field must be listed there.
- **Field identity.** A field is identified by its group columns together with
  its identifier. Well `J23` of plate `1A` and well `J23` of plate `2A` are two
  technical repeats, and `field_001.tif` in two wells is two fields.
- **Group values live where they are unambiguous.** `condition`,
  `biological_repeat` and `technical_repeat` may be only in the FOV table.
  They are then copied onto the observations, which is allowed only when the
  field identifier maps to a single value; when field names restart in each
  repeat, the copy goes through the group columns the observations do carry
  (the biological repeat and the field name together). A MorphoBricks column
  in the observations but not in the FOV table raises.
- **No missing identity or group values.** A missing value in a field
  identifier or a group column raises, because the observation's field or
  group would be unknown.
- **Empty optional columns count as absent.** Producers that write every
  column, as CellPatcher does, leave `position_id` empty when one file is one
  field and `technical_repeat` empty when there are no wells. A column that is
  empty in every row is therefore read as absent. When only the observation
  table's copy is empty, the FOV table's values are used. A column that is
  only partly empty still raises, since it is ambiguous. A column you name
  explicitly in `group_cols` or `fov_col` is always kept.
- **Empty fields are effort.** A field with zero observations is a real
  result: the microscope looked and found nothing. Keep it in the FOV table.
  A failed image (unreadable, failed segmentation) is not an empty field. Mark
  it in its own column, or leave it out and say so.
- **Every observation belongs to a listed field.** Observations of a field the
  FOV table does not list are refused. Add the field to the FOV table if it
  was sampled; if the FOV table left it out on purpose (a failed image, as a
  feature brick's FOV table does), leave its observations out too, since adding
  the field back would count a failed field as sampled. The entry's status
  table says why a field was left out.
- **Planes are not fields.** When the field identifier is found automatically
  as `image_file` or `fov_id`, and each field holds a single `z`, `c` or `t`
  value (on the observations, or in the FOV table) that varies across fields,
  each "field" may be one plane of a position: with several observations per
  field this raises, with one row per field it is a warning. A FOV-table `z`
  or `t` counts only when one of its values recurs in several fields, since a
  stage height or an acquisition time distinct in every field is not a plane.
  File names that differ only by a plane, channel or frame token (`pos_z01.tif`
  and `pos_z02.tif`, Operetta's `...p01-ch1sk1...`) give a warning. Supply
  `position_id`, or pass `fov_col` if each file really is one position. A
  `position_id` whose values differ only by such a token (slices saved one per
  file, named after the file) gives the same warning, and each is still counted.
  If each is its own place in the sample (tumours `T1` and `T2`, tissue
  sections), nothing needs to be done; if not, keep one plane or channel of
  each stage position and measure again.
- **Planes within a field are not new observations.** When the rows of one
  field carry several values of `z`, `c` or `t` (or `z0`), an object measured
  in five planes would count as five objects, so the table is refused, unless
  `observation_unit` is `"slice"`, `"plane"` or `"frame"` (each row measures a
  whole plane). Turn each feature into one per plane with
  [`planes_as_features`](#features-measured-per-plane), keep one plane, or
  declare the plane-level unit.
- **One stain setting at a time.** A table made from RGB images whose `rgb_preset`
  holds several settings is refused, also one field at a time in a live session: a
  difference between conditions could be the setting. Keep one setting's rows,
  `objects[objects["rgb_preset"] == ...]`. A table that names `rgb_preset` in
  `group_cols` is accepted, since its settings are then never pooled.
- **One field is one stage position.** When the field identifier was chosen
  automatically and a position-like column (`series`, `scene`, `site`,
  `position`, with or without `Metadata_`) varies within a field, one file
  holds several positions (a `.nd2`, `.czi` or `.lif`), and the table is
  refused: supply `position_id`, one value per stage position.
- **Declare what a row is.** Pass `observation_unit` (`"cell"`, `"nucleus"`,
  `"patch"`, ...) when rows are not ordinary objects. The report's words follow it
  (tracks, patches, the patch-level test). Otherwise the rows are analysed as
  generic objects, every result records that the unit was assumed
  (`observation_unit_declared=False`), and the report calls them cells (owner,
  2026-10-02: "cells could be the default").

## Reading a CSV or TSV

Every route reads a CSV or TSV the same way (the feature-table entry, a feature output's
export, the guided session, its notebook and `guide`, and a live folder's object files):

- an identity column (`condition`, `biological_repeat`, `technical_repeat`, the field
  identifiers, the description's IDs, and the `fov_col` and `group_cols` you declare) is read
  as text, and **only an empty cell is missing** there: `NA`, `None`, `null` or `nan` is a
  name, so an `NA` written by R is a group named "NA". Write an empty cell for a missing value;
- every other column is read with pandas' missing-value tokens (`NA`, `NaN`, `null`, an empty
  cell, ...), its type as pandas reads it;
- a column name given twice, two or more columns without a name, and a row with more or
  fewer fields than the header (a header ending in a delimiter its rows lack included), are
  refused: name every column, quote a value that holds the delimiter, and write every field of
  every row. A blank line, or one of spaces and tabs only, is skipped, but a quoted record is
  a row: `" "` or `""` alone on a line of a table of several columns is a row too short,
  refused. A NUL byte is refused, and the rows must read the same field by field as pandas
  reads them, the identity columns' text cell for cell;
- a live folder's object file is a regular file (a named pipe or a device is refused; a
  zero-byte regular file is a field without objects), and a metadata column it repeats from
  the manifest is filled in every row: an empty cell there is refused, never read as "nan";
- the guided session, its notebook, `guide` and a live folder read a table compressed as its
  name says (`.csv.gz`, `.bz2`, `.xz`, `.zip` or `.tar` of one file; `.zst` with
  `zstandard`): its bytes on disk are hashed, its text within is read. The feature-table
  entry and a feature output's files are not read compressed;
- `label_id`, `patch_id`, `z`, `c` and `t` are never read as text: they keep the number pandas
  reads, unless you declare one in `group_cols`;
- a live folder given its own `reader` leaves all of this to that reader, and a column named in
  `metadata_dtypes` gets the type given there instead of text;
- a Parquet file keeps the types it was written with.

What a file read by the entry (a feature table, its FOV table, a feature output's files)
guarantees: the SHA-256 recorded for it is the digest of the very bytes parsed, and only a
regular file is read. The path is checked before it is opened and the open file before a byte
is read; on Linux and macOS the file is opened without waiting, so a named pipe put in its
place meanwhile is refused at once instead of waiting for a writer.

A change while a file is read is detected on a best-effort basis only, from the file's device,
inode, size, modification and change times, taken before it is opened, on the open file
before and after its bytes are read, and after: a file edited (even to the same length, its
modification time put back), replaced or removed while it is read is refused. A feature
output's `run_manifest.json`, its own `morphobricks_entry.json` and each set's
`coverage.json` must still be the bytes read when it was opened once every table is read, or
it is refused (`coverage_export_malformed`). This is not a guarantee:

- the files are read one after another, not as one atomic snapshot of the whole input;
- not every transient change is seen: a file replaced and put back between two of those
  checks, or a change that leaves every one of those stamps equal, cannot be seen;
- the change time catches a modification time put back on Linux and macOS only (on Windows it
  is the creation time), and a network or layered file system (NFS, SMB, an old overlayfs) may
  report the path and the open file differently or cache them.

So give the entry inputs that are complete and that nothing changes while it runs, not files
still being written.

A feature output's own `morphobricks_entry.json` is optional and is information only: the
run record's `source` gives its `feature_output_identity`, or `null` when the feature output
has none. One that is there but cannot be read, is not JSON or has no `identity` is not
refused: its identity is `null` and `source` also gives `feature_output_record_invalid`, the
reason, so a missing record and a broken one are told apart. The report says so first, and
every `run` and `check` warns of it. `source` describes the features as they were when the
output was made: when an equal output is reused, it is not refreshed, even if that record has
changed or gone since. The warning is always about the record there now.

## Checking your tables

`check_tables` runs every rule above without stopping at the first problem.
With several controls, give them with their conditions, as `Setup` takes them
(`control={"condition": {"ctrlA": ["drug1"], "ctrlB": ["drug2"]}}`): each condition is
then looked for beside its own control, repeat by repeat.
It says what it understood, then lists each error and each warning with
how to fix it; `summary(detail="full")` also says where each one is (the
table, the column, how many rows and the first few), as does the error
`raise_if_errors` and every refusal raise:

```python
from morphocoverage import check_tables

check = check_tables(objects, fovs, feature_cols=["area", "intensity"],
                     observation_unit="cell", control={"condition": "MOCK"})
print(check.summary(detail="full"))
check.raise_if_errors()  # or: if check.ok: ...
```

```text
❌ MorphoCoverage data check — 2 errors, 1 warning; the tables cannot be analysed until the errors
   are fixed

What was understood
  - 6 observations (cell); 5 rows in the FOV table.
  - A field is identified by 'image_file' within condition, technical_repeat.
  ...

Errors (must be fixed)
  ❌ 1. Feature 'intensity' is not numeric.
       Where: observation table, 2 rows: row 1 (intensity='12,5'); row 4 (intensity='n/a').
       Fix: Convert the column to numbers (a decimal point, not a comma; empty cells for missing
       values).
  ...
```

The first line's marker is ❌ with an error, ⚠️ with warnings only and ✅
with neither.

Errors stop the analysis. They cover every rule above: misspelt MorphoBricks
columns, a missing or unmatched field identifier, empty identifiers or group
values, a field listed twice, observations of fields missing from the FOV
table, identifiers that equality would merge (`True` and `1`, `1` and `1.0`,
`0.0` and `-0.0` in one column of the two tables, #420) or that hold the control
character `\x1f`, missing, non-numeric or infinite features, a column with two
roles, and planes or channels counted as fields. Where it can tell, an error says
what was probably meant:
- a label typed differently in the two tables (`' drug'` or `'Drug'`
  against `'drug'`);
- a number in one table against text in the other (`5` against `'05'`);
- a feature name that differs only in case or spaces (`'Area '` for
  `'area'`);
- the values that exist when the control matches nothing.

Warnings do not stop it but are often mistakes:
- no FOV table (the workflows need one);
- an undeclared observation unit;
- fields with no observation, so you can confirm that they are real empty
  fields and not failed images;
- an observation table with no rows;
- rows that are exact copies of another row (a file read twice; rows with no
  feature value, such as failed segmentations, are left out);
- observations that repeat another of the same field in every feature while
  another column differs (a merge with a table that has one row per channel,
  or a table appended to itself with a fresh index);
- an object label (`label_id`, `ObjectNumber`, `object_id` or `label`) twice
  in one field, and, for fields named by multi-position files (`.nd2`,
  `.czi`, `.lif`, ...), a `label_id` that repeats within one file;
- group labels within one table that differ only in spaces, case, zero
  padding or number against text (`'drug'`, `'drug '` and `'Drug'`; `'B2'`
  and `'B02'`; `1` and `'1'`), which are analysed as separate groups;
- a column that is not an analysis group but looks like one: constant within
  each field and splitting a group into blocks (an undeclared `well` or
  `plate` column, whose fields are then pooled);
- a technical repeat (a well) that holds no observation in any field, which
  was probably never imaged;
- a plate well named in several conditions of one repeat (a plate-map
  typo, or different plates with the same well names);
- features with missing values;
- features that equal the output of a random number generator (below);
- repeats without the declared control (checked against the fields in the
  observations when there is no FOV table);
- one row per file with its own `z`, `c` or `t`, or file names that differ
  only by a plane token, which may be planes counted as fields;
- observations marked `valid=False` by CellPatcher.

`data/synthetic` holds a small acquisition whose answers are known, and
`tests/test_human_errors.py` breaks it in each of these ways; read the test
to see the message each mistake gives.

`validate_input_tables` and every workflow run the same check when they
refuse tables, so their error carries the full report after its first line.

**Values that equal the output of a random number generator.** Placeholder
or simulated values are sometimes left in a table by mistake. The check
compares each feature of the observation table with the normal and uniform
draws of NumPy (`np.random.seed`, `np.random.default_rng`) and Python
(`random`), for 45 common seeds: 0 to 13, 21, 42, 69, 99, 100, 101, 111, 123,
321, 333, 666, 777, 999, 1000, 1024, 1234, 1337, 2020 to 2026, 3407, 4321,
9999, 12345, 31415, 54321 and 123456. A match means that every value compared
equals the draws after one shift and one scaling, at the precision of the
table. It is a fact to check, not a judgment: in simulated or example data it
is expected. No value is removed and no statistic changes.
- **Finding nothing proves nothing.** Sorting or filtering the rows hides a
  match, and so does another seed, another program or another calculation.
- It finds columns drawn one after another or as one table, values drawn
  apart for each condition (the first 10 conditions), and columns with missing
  values. It does not find values drawn with another average per field or repeat.
- It needs at least 25 values, with at least 100 rounding steps between the
  smallest and the largest (for example 0.00 to 1.00 in steps of 0.01). Whole
  numbers, such as counts, are not compared.
- **Chance of a false match:** below 1 in 10¹² for a table of 500 features.
  The smallest and the largest value fix the shift and the scaling. Each other
  value then agrees by chance at most 1 time in 10, so 25 values agree at most
  1 time in 10²³, and up to 7 × 10¹⁰ comparisons are made.
- In a table with more than 2,000 features, only the first 2,000 are compared, to limit the
  time; the summary of the check then says so.
- A match may start within the first 5,000 draws. Once one column matches, the
  others are looked for up to draw 5,000,000 of the same generator, and values
  beyond that draw are not compared (the message says how many were).

**For a program.** Each problem of `check_tables(...).problems`, and of the JSON that
`morphocoverage check` prints, has a `code`: one word for its kind that stays the same when the sentence
is reworded. These are the codes that the check gives itself:

`column_misspelt`, `columns_not_a_list`, `condition_not_found`, `condition_without_control`,
`bands_saturated`, `control_column_absent`, `control_invalid`, `control_not_found`,
`feature_absent`, `feature_complex`, `feature_infinite`, `feature_is_coordinate`,
`feature_is_identifier`, `feature_looks_random`, `feature_named_twice`, `feature_not_numeric`,
`feature_values_missing`, `field_identifier_absent`, `field_identifier_in_one_table`,
`field_listed_twice`, `field_not_in_fovs`, `field_with_several_groups`,
`fields_without_observations`, `file_with_several_positions`,
`fov_col_invalid`, `fovs_not_a_table`, `group_column_absent`, `group_column_not_in_fovs`,
`group_column_undeclared`, `group_named_twice`, `identity_empty`, `identity_not_a_label`, `image_converted_twice`,
`invalid_rows`, `label_twice_in_field`, `labels_almost_alike`, `level_not_recorded`,
`no_feature`, `no_field_identifier`, `no_fov_table`, `no_observations`, `no_shared_gel`,
`observation_unit_invalid`, `observation_unit_undeclared`, `observations_not_a_table`,
`planes_as_fields`, `repeated_column`, `repeated_observations`, `repeated_rows`,
`repeats_almost_alike`, `repeats_without_control`, `several_proteins`, `several_rows`, `tables_refused`,
`stain_settings_mixed`, `technical_repeats_without_observations`, `unpaired_repeat_in_both_arms`,
`W_REFERENCE_UNPAIRED`, `well_in_several_conditions`, `white_partly_missing`.

When the biological repeats or the condition IDs cannot be read, the problem has the code of that refusal,
the same as in `morphocoverage run`:

`condition_id_disagrees`, `condition_id_empty`, `condition_id_incomplete`, `condition_id_invalid`,
`condition_id_merged`, `condition_id_split`, `condition_id_without_condition`,
`condition_named_by_folder_label`, `repeat_col_pairs_by_folder_label`,
`repeat_folder_column_held`, `repeat_group_absent`, `repeat_group_disagrees`,
`repeat_group_empty`, `repeat_group_incomplete`, `repeat_group_invalid`, `repeat_group_merged`,
`repeat_group_split`, `repeat_group_without_biological_repeat`, `unpaired_without_repeat_group`.

**Features that repeat one measurement** (owner, 2026-10-05). The report's
"The data" also compares the declared features of the observation table pair
by pair, on the rows where both are finite. A copy, an exact affine relation
(`1 − x`, a change of units; the largest residual within 1e-4 of the column's
range) or a near copy (|Pearson r| ≥ 0.999) counts one measurement several
times in the tests, the heatmap and the discovery. Related features
are grouped and each group is said once as a ⚠️ caution, for example
"Porosity X (mean) and Porosity Y (mean) are copies of Porosity (mean), and
Porosity (mean) = 1 − HDM: one measurement counted 4 times in each test
family; keep one of them." Nothing is dropped or merged and no statistic
changes: declare the features again with one of each group. Constant
features are left to the few-distinct-values check, and other feature tables
are not compared, since their dimensions are expected to correlate. With
several controls the check also runs within each experiment: a control, the
conditions declared under it and its parent when one is linked. A relation
found in some experiments but not on all rows is said once, naming where it
holds: "in VEC and THBS5 only, Porosity (mean) = 1 − HDM; elsewhere they are
not one measurement, so the experiments may have been processed
differently." One that holds in every experiment, with other coefficients
in each, is said as such. One that holds on all rows is said once, not again per
experiment, and an experiment with fewer than 10 rows where both values are
finite is not checked for that pair (owner, 2026-10-05).

## Minimal example

```python
import pandas as pd
from morphocoverage import validate_input_tables

fovs = pd.DataFrame(
    {
        "condition": ["control"] * 3 + ["drug"] * 3,
        "biological_repeat": ["2026_01_01"] * 6,
        "technical_repeat": ["B02", "B02", "B03", "C02", "C02", "C03"],
        "image_file": ["f1.tif", "f2.tif", "f1.tif", "f1.tif", "f2.tif", "f1.tif"],
    }
)
# One row per cell; f2.tif of well C02 held no cell and appears only in fovs.
objects = pd.DataFrame(
    {
        "condition": ["control", "control", "control", "drug", "drug"],
        "biological_repeat": ["2026_01_01"] * 5,
        "technical_repeat": ["B02", "B02", "B03", "C02", "C03"],
        "image_file": ["f1.tif", "f2.tif", "f1.tif", "f1.tif", "f1.tif"],
        "area": [210.0, 188.5, 240.1, 305.2, 290.0],
    }
)
data = validate_input_tables(objects, fovs=fovs, feature_cols=["area"], observation_unit="cell")
print(data.group_cols)  # ('condition', 'biological_repeat', 'technical_repeat')
print(data.fov_key)  # ('condition', 'biological_repeat', 'technical_repeat', 'image_file')
print(len(data.fovs), "fields,", len(data.objects), "cells")  # 6 fields, 5 cells
```

## Other feature tables: embeddings beside the named features

Feature tables come one per provenance (fiberfeatures, CellProfiler, DINOv2),
each with a name and **tagged** explainable or non-explainable (owner,
2026-10-06); any mix is allowed:

```text
feature_tables={"fiberfeatures": (fiber, "explainable"),
                "CellProfiler": (profiler, "explainable"),
                "DINOv2": (dino, "non-explainable")}
```

The tag is `"explainable"` or `"non-explainable"`, in any case, with `_` or a
space accepted for the hyphen (`"non_explainable"`); any other tag is refused.
A bare DataFrame, `{"DINOv2": dino}`, is non-explainable, so a call written
before the tags gives the same report.

- An **explainable** table's columns are named features, as the
  observation table's own numeric columns are: each is declared in
  `Setup.features` (or as the readout) under its name in the report, and tested
  one by one (the discovery, the heatmap, the SuperPlots, "Did I sample
  enough?" per feature). With no features declared, every column of the
  explainable tables is a feature; the readout is always declared. See
  [Feature tables and maps](../advanced/report/feature_tables_and_maps.md#explainable-and-non-explainable-tables).
- A **non-explainable** table, such as the deep-learning embedding of a DINO
  model, is not read one by one (owner, 2026-10-05). Several can be loaded
  side by side, a DINOv2 and a DINOv3 embedding say, to compare the models.
  They are never tested feature by feature: each is tested whole, beside the
  per-feature tests (owner, 2026-10-06,
  [the whole-table test](../advanced/report/conditions.md#the-whole-table-test-other-feature-tables)),
  and a dataset may have no named feature at all
  ([embedding-only reports](setup.md#embedding-only-reports-no-named-features)); they join the PCA and UMAP (one map per
  table, and a weighted combined map first), the populations (searched in each
  table, in the named features and in the combined space), the copy checks
  (on each table apart) and their own fingerprints, never novelty or unusual
  observations, which read the named features only (owner, 2026-10-06;
  [Feature tables and maps](../advanced/report/feature_tables_and_maps.md)).

Pass them by name to `report`, `html_report`, `scan_design` and `guide`;
`attach_feature_tables` checks them on their own.

One row of a table is one observation, identified as the observation table
identifies it: the field key columns the observation table holds (the analysis
groups and the field identifier, as the validator resolves them), then
`label_id`, `patch_id` and `z`, `z0`, `z1`, `c`, `t` when the observation table has them
(#404). `patch_id` is CellPatcher's patch: grid and random patches have no `label_id`
and share a field. It is positional (`image_0000_cell_00001`, the image's place in its folder)
and repeats across the folders of a combined tree run (two folders of one image each both
give `image_0000_cell_00001`), so it is always read after the field key, never alone. A
`label_id` or `patch_id` column empty in every observation is read as absent, as CellPatcher
writes an empty `label_id` for grid and random patches (an empty column of the same name in a
feature table is then ignored too); one with a value in some observation must be in every
feature table, which a table keyed by `label_id` alone beside cell-mode patches is refused for.
The field key is matched by its typed value, as the validator reads it: field `1`
and field `"1"` are two fields (#420). The within-field columns are matched as
text, a whole number written as a decimal read as that whole number, so `1`,
`1.0` and `"1"` are one label (a CSV column with one empty cell is read as
decimals; owner, 2026-10-06). The observations must be told apart by these
columns (several cells of one field need a `label_id`). Each table must:

- hold every identity column, filled in every row: a `label_id` or `patch_id`
  empty in some rows of the observation table or of a feature table is refused
  (#596), never matched as the text `"nan"`;
- match every observation exactly once: no observation missing, no row matching
  none, no observation twice;
- agree with the observation table on MorphoFeature's patch identity when both
  hold it (`patch_set`, `object_set`, `parent_id`): checked against the matched
  observation, never features (#603);
- hold numeric feature columns only: every column but the identity, none named
  like MorphoBricks metadata (`condition`, `z`, `label_id`, ...), and none
  without a single value (one field of a [live session](../advanced/live/online_acquisition.md#several-feature-tables)
  may have one: `one_field=True`);
- hold no infinite value; missing values are kept and counted, never imputed:
  each analysis that reads the table leaves out the observations missing one of
  its values, and says how many;
- have a non-empty name of its own, other than `named features`, `explainable`,
  `combined` and `observation table` (the names of the named features, of the combined
  space and of the observation table's own features beside explainable
  tables), compared ignoring case.

A column name found in two tables is no longer refused (owner, 2026-10-06): the
observation table's columns keep their names, and every other table's copy is
prefixed with its table's name, `"fiberfeatures: area"`; a name found once is
kept. The renaming is said once, in the line of the table, and the new name is
the one to declare in `Setup.features`. Two embeddings with the same column
names (DINOv2 `f0`, DINOv3 `f0`) load together this way.

Every problem is raised at once, naming the table; a column with one value
everywhere is accepted and listed, as no analysis can use it. In the combined
space, each table, robustly standardised, is divided by its own first singular
value over `sqrt(n - 1)` (MFA; owner, 2026-10-06), so every table's first axis
has variance 1, whatever its number of columns and the order of the tables. The
named features then count for one half and all the non-explainable tables
together for the other half; the tables of a half share it equally, so a second
image model takes nothing from the named features (owner, 30 December 2026).
With tables of one kind only, each has the same weight. An explainable
table follows the features' normalisation (`Setup.normalize`); a
non-explainable table is never divided by a control: an embedding has no ratio
scale; it is centred per repeat instead
([batch normalisation](../advanced/report/feature_tables_and_maps.md)).

```python
import numpy as np
import pandas as pd
from morphocoverage.workflows import attach_feature_tables

# One row per image; the DINO table names its images the same way.
key = {"condition": ["ctrl", "ctrl", "drug", "drug"], "biological_repeat": ["R1"] * 4,
       "image_file": ["a.tif", "b.tif", "a.tif", "b.tif"]}
objects = pd.DataFrame({**key, "area": [210.0, 190.0, 240.0, 236.0]})
fovs = pd.DataFrame(key)
dino = pd.DataFrame({**key, **{f"dino_{j}": np.arange(4.0) + j for j in range(3)}})
tables = attach_feature_tables(objects, fovs, {"DINOv2": dino})
print(tables.identity)  # ('condition', 'biological_repeat', 'image_file')
print(tables.columns["DINOv2"])  # ('dino_0', 'dino_1', 'dino_2')
print(tables.objects.shape)  # (4, 7)
```

## Features measured per plane

A feature extractor may measure every object once per z-plane, channel or
time point. The planes are not fields and their coordinate is not a feature,
so such a table is refused as it is. When the question is how an object
differs between planes, turn each feature into one feature per plane first,
then declare the new names (as `feature_cols`, or as `Setup.readout` and
`Setup.features`):

```python
import pandas as pd
from morphocoverage import planes_as_features, validate_input_tables

# Two cells, each measured in planes z = 0 and z = 1 of one field.
objects = pd.DataFrame(
    {
        "condition": ["control"] * 4,
        "biological_repeat": ["2026_01_01"] * 4,
        "position_id": ["P1"] * 4,
        "label_id": [1, 1, 2, 2],
        "z": [0, 1, 0, 1],
        "area": [210.0, 190.0, 240.0, 236.0],
    }
)
fovs = pd.DataFrame(
    {"condition": ["control"], "biological_repeat": ["2026_01_01"], "position_id": ["P1"]}
)
per_object, features = planes_as_features(objects, fovs, features=["area"])
print(features)  # ['area_z0', 'area_z1']
data = validate_input_tables(per_object, fovs=fovs, feature_cols=features, observation_unit="cell")
print(len(data.fovs), "field,", len(data.objects), "cells")  # 1 field, 2 cells
```

Objects are matched across planes by `label_id` within the field (`object_col`
names another identifier), so the same label must name the same object in
every plane, as a 3D segmentation or a 2D one tracked across planes gives.
Labels that restart in each plane without tracking do not name one object,
and nothing in the table can tell; the pivot refuses what it can see: a
missing identifier, a label twice in one plane of a field, or an object
missing from a plane that other objects were measured in. An object that
spans only some planes of a stack (or stacks of different depth) can be kept
with `allow_missing_planes=True` (opt-in): its features in the missing planes
are missing values (NaN), treated as any missing value. CellPatcher writes a
patch's plane as `z0` (with `z1 = z0 + 1`); without a `z` column, `z0` is the
`z` axis (names still say `area_z0`), and a patch spanning several planes is
refused. `axes=("z", "c")` splits along two axes (`area_z0_c1`). The FOV
table is unchanged, and each field stays one FOV.

Split channels by name, not by number: `axes=("channel_id",)` gives `mean_DNA`
and `mean_ACTIN` whatever the channel order of each image. The number `c` is a
position in one image's channel list, so `c = 0` can be DNA in one image and
actin in another; a split by `c` is refused when the table's `channel_id` shows
this. Without `channel_id` it cannot be checked: split by `c` only if every
image has its channels in the same order. The same holds for keeping one
channel: `objects[objects["channel_id"] == "DNA"]`.

One stain under two names (`DAPI` and `Hoechst`): give it one name first,
`objects.assign(channel_id=objects["channel_id"].replace({"Hoechst": "DAPI"}))`,
then split by `channel_id`. IDs made per image: drop the column,
`objects.drop(columns="channel_id")`, then split by `c`, only if every image has
the same channel order.

## One row per image: how many cells, how dense, how they are on average

`summarise_fields` makes a table of images from a table of cells. Use it to look at the images, for
example at one that lost most of its cells:

```python
import pandas as pd

from morphocoverage.field_summary import summarise_fields

fovs = pd.DataFrame({"position_id": ["p1", "p2"], "analysed_um2": [2000.0, 2000.0], "cut": [1, 0]})
cells = pd.DataFrame({"position_id": ["p1"] * 3, "label_id": [1, 2, 3],
                      "area": [210.0, 250.0, 200.0], "axis_deg": [170.0, 10.0, 0.0]})
axis = {"summary": "axial_angle", "angle_unit": "degrees"}
images = summarise_fields(cells, fovs, kinds={"area": "linear", "axis_deg": axis},
                          area_col="analysed_um2", border_col="cut")
print(images.table[["position_id", "n_objects", "density", "area_mean", "area_n"]].to_string())
print(images.reasons["reason"].unique())
```

```text
  position_id  n_objects  density  area_mean  area_n
0          p1          4    0.002      220.0       3
1          p2          0    0.000        NaN       0
['no_objects']
```

- **Each image is a row**, those without cells too. When cells lie in several planes, pass `planes`, a table
  of every plane acquired.
- **Cells cut by the border count** in the number and the density (`border_col`). They are not in the
  averages, which rest on the complete cells of the table (`area_n`). Without `border_col` the count
  leaves them out, and `reasons` says `border_not_given`.
- **One kind of object at a time.** A table with cells and nuclei (`object_set`) is refused: summarise
  each apart.
- **You say what each feature is**, in the words of the feature manifests, whose entries can be passed as
  they are. An angle is averaged as an angle: axes at 170 and 10 degrees give 0, not 90. A
  `"directional_angle"` tells 10 from 190 degrees, an `"axial_angle"` does not. A `"position"`, an
  `"embedding"` or a `"none"` is never averaged.
- **Cells of one image are not independent**, and neither is an image a biological repeat. This table
  describes the images; the comparison of conditions stays with `report`.
- **To read this table with `report`**, declare `observation_unit="fov_summary"`. Otherwise its rows are
  taken for cells.

## From a CellPatcher export

CellPatcher's `patches.csv` carries the shared columns: `condition`,
`biological_repeat`, `technical_repeat` (from a `<condition>/<repeat>/<well>/`
folder level, `single` without one), `position_id`, `image_file`, `mask_file`
and `patch_file`; a `patches.csv` written before the renaming names the
biological repeat `repeat`, which is refused (see
[The former name `repeat`](#the-former-name-repeat)): write it again. It can be read
directly as the observation table, one row per patch
(`observation_unit="patch"`), once a feature-extraction step has added
feature columns. For the FOV table, prefer the list of every image given to
CellPatcher. `fov_table_from_observations(patches, ["condition",
"biological_repeat", "technical_repeat", "image_file"])` is a fallback: it
loses images that gave no patch, such as images without any segmented cell
in `cell` mode.

## Values that were not measured: only measured values count

A feature brick can mark values as not measured: a neighbour distance for a cell with no
neighbour, or a number it computed but does not trust. MorphoFeature exports them beside the
features, in `applicability`: one row per value, with the observation, the `feature`, the
`state` (such as `undefined` or `border_truncated`), a `detail` and the brick (`provider_id`).

`morphocoverage run` reads that table with the export. **A value with a row is left out of every
analysis**, also when the exported table holds a number there; a value without a row is kept as
it is. Nothing is imputed. The report opens with how many values were left out and why. A feature
left without any measured value is dropped and named.

The report also opens with the cells the feature extraction left out before the analysis (most
often those cut by the image border), by reason. A field that lost all its cells this way is
said to be left out. It is not an empty field.

With your own tables, do the same before you call `report`:

```python
from morphocoverage.applicability import measured_only

measured = measured_only(objects, {"fiberfeatures": fibres}, applicability, fovs=fovs)
measured.reasons  # how many values were left out, by reason
# then use measured.objects and measured.tables["fiberfeatures"]
```

## From a MorphoFeature export: the experiment description

MorphoFeature exports each set as `coverage/<set>/` (`objects`, `fovs`, `tables/`) beside a
`coverage.json`. Since MorphoFeature's MF-5b, an export of a described run (one whose FOV
table carries `repeat_group`, `condition_id` and `technical_repeat_id`) has
`coverage.json` `schema_version` 3, ending with an `experiment` block: the description's
SHA-256, its conditions with their source folders, each condition's `reference` (its
control), the repeat groups with their source repeats, and each condition's `target` and
`treatment_key` as descriptive suggestions. `morphocoverage.described` reads it beside the FOV
table (MC-2):

```python
from morphocoverage.described import read_experiment
from morphocoverage.workflows import described_setup, report

experiment = read_experiment("features/coverage/Cells", fovs)  # every export of the analysis
setup = described_setup(experiment, readout="Cells__area", features=("Cells__area",))
result = report(objects, fovs, setup)
```

- **The controls default to the description's references**: one control when every other
  condition references it, else each condition against its own reference, so a chain
  (`VEC_SiCol6a1 -> VEC_SiNC -> VEC`) is compared as a chain. A control declared in
  `described_setup` (or `scan.setup`) overrides them, and the report states the override
  beside the description's reference. A condition whose control has no field in the
  export is not compared, and one sharing no biological repeat with its control is not
  paired (`W_REFERENCE_UNPAIRED`); the report says both. `scan_design(...,
  description=experiment)` suggests the description's control instead of a name read as
  one, and `guide(..., description=experiment)` asks no control question when the
  description gives the controls. Tables that carry `condition_id` never get a control
  guessed from a name, even without their `coverage.json`: the scan says the controls come
  from the description or are declared by ID.
- **The targets are suggestions only**: `experiment.target_suggestions` prefills the reagent
  grouping, and `Setup(targets=...)` refuses it until confirmed:
  `targets=experiment.target_suggestions.confirm()` (or with edits,
  `confirm({"DrugB": "SRC"})`). The confirmed copy is all the report reads: equal values
  are grouped exactly as written (`SRC` is not `src`). `guide(..., description=experiment)`
  shows them and asks whether to use them as suggested, edit them or leave them; Enter
  leaves them unconfirmed. For tables that carry `condition_id`, the scan's "several
  conditions are compared" suggestion points to these suggestions (or to a grouping
  declared by condition ID, `Setup(targets={...})`), not to a `target` column.
- **Refused** (`DescriptionRefused`, its `code`): a `coverage.json` `schema_version` other
  than 3 or a description `schema_version` other than 1 (`coverage_version_unknown`,
  `description_version_unknown`); an unexported set (`coverage_set_not_exported`, with the
  reason the export gives: a time series is not exported, save one time point
  of each image and measure those); a
  malformed block (`experiment_block_malformed`: references that form a cycle, `A -> B ->
  A` or longer, and a key named twice in one JSON object included); a block that disagrees with the FOV table
  (`experiment_block_disagrees_with_fovs`); exports of two descriptions in one analysis
  (`experiment_descriptions_differ`); unconfirmed suggestions (`suggestion_not_confirmed`).
  A described FOV table whose `coverage.json` has no block defaults no
  control (`experiment_block_missing`) and never guesses one from the folder names, but
  controls declared by their IDs are accepted. Nothing is read from a folder name.

**Versions of one model.** When a run measured one image model with several settings (two input or crop
sizes), each version is a table of its own and its entry in `coverage.json` names the model
(`"model": "morphoembed:dinov2_vits14_reg4"`). The report reads it as
[`Setup.table_models`](setup.md#features-from-explainable-tables): the versions share the weight of one
model. An entry without `model` is a model of its own.

Without a `coverage.json`, the tables are read as before: nothing is defaulted.
