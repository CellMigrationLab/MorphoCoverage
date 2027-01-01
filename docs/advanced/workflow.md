# Workflow: the entry, its settings and development

The command line, the settings file and a development installation of MorphoCoverage. These sections
were the README's; the entry guide, [How to use MorphoCoverage](../usage.md), runs the same entry from
Python.

## Run on a feature output

The pipeline's entry (MorphoBricks-Spec ADR 0007, version 0.2.0): give MorphoCoverage the output of a feature brick, MorphoFeature's run folder with its MorphoCoverage export, never a preprocessing run folder. It reads the export's tables, checks their structure and writes the guided report into `<feature output name>__morphocoverage` next to it, with the settings used and a run record (`morphobricks_entry.json`); a second run with the same tables, code and settings reuses that output, and anything else is refused, never overwritten.

```bash
morphocoverage settings -o settings.toml --feature-output run__morphofeature   # the file to fill
morphocoverage check run__morphofeature --settings settings.toml           # every check, nothing written
morphocoverage run run__morphofeature --settings settings.toml
morphocoverage run run__morphofeature --settings run__morphofeature__morphocoverage  # the same settings again
```

`--feature-output` also has the name every brick gives its input, `--run-folder`; give one of them, not both. From Python: `morphocoverage.run_folder("run__morphofeature", settings="settings.toml")`. The settings file is MorphoBricks-Spec ADR 0011's (`morphocoverage.settings`: `load_settings`, `update_settings`, `save_settings`; Spec ADR 0013): `[entry]` holds how to run: the object set, the guided session's answers (`aim`, `features`, `readout`, the controls, `design`, ...), `n_jobs` and, for a feature table, how to read it; `[common]` holds the keys several bricks' entries share (`channel_ids`, `device`, `keep_border_objects`), none of which MorphoCoverage takes, so it stays empty; `[objective]`, `[rare]` and `[calibration]`, off unless given, hold the objective a stop must cover (by default the one the declared targets make), the rare target (in place of the preset that `rare_label` makes) and the calibration of the next-field prediction; the entry records each one given and its output depends on it, and the library builds `ObjectiveConfig` and `CalibrationSettings` from them. A refusal is one JSON object on stderr with its `code` (exit status 1).

`features = "all"` names every named feature of the object set (an embedding's columns are not), except the columns that are no biology: positions (a word for a place and then the axis, such as `center_x` or `bounding_box_minimum_y`; `velocity_x` and `displacement_x` are measured, so they stay), identifiers, labels, patch coordinates and the size of the image itself. The names decide (`workflows/_no_measurement.py`), read after the last `__`, since a feature output gives a unit per column but not its role; the report says how many columns were left out and names them all. A feature you name in the list, or as the readout, is always tested. The output records the full list of names, never the word. Every feature is then tested, as when they are named one by one; no p is corrected for their number. A feature with no value for more than 1% of the observations is left out of the maps, the populations and the whole-table tests, which keep every observation; it is still tested on its own, and the report names it with its share ([a feature with many missing values](report/feature_tables_and_maps.md)). A typed list that holds every one of these features is read the same way; in a shorter list each feature is named, and kept everywhere. A feature table (next section) does not say which of its columns are features, so name them there. A name that is not in the feature output is refused with the closest names.

When the feature output passes on what preprocessing found (`report_findings.json`, the list "solve these first" of its report page), the report has the card "Any issues with your images?": each finding to solve first, and in its Details what preprocessing did not check and the other notes of its report page (`others` in the file), which are named and never counted. "In short" counts the findings ("To check first"), and "Do the features differ between conditions?" keeps its own answer. No test and no number changes. When the pixel sizes differ or some are missing, the warning is said again beside the numbers a pixel size enters: above the differences between conditions, in the plan, and under the figure of each feature measured in µm or pixels (the units come from the feature output; without them it speaks of areas and lengths in general). A feature table brings the file too, when it lies in the output of the brick that measured it: the record beside it (`morphobricks_entry.json`) must list both the table and the file, with their digests. Without the file the card says that what preprocessing found is not known: that does not say that it found nothing. When the file was made but cannot be used (of another version of preprocessing, changed, damaged or missing), the report is made, and the card, both text reports and a warning on the terminal say so: run preprocessing on the images again, measure again and make a new report to see the problems with the images. A table without fields (a blot, single values) comes from no image, so its report has no such card. The guided session reads the tables alone, never the file, and says the same.

When the feature output names the preprocessing run it was measured on, and the images and outlines are still there, the page has the section "What do the cells behind a result look like?" after the tests. For the 3 best-ranked features (reproducible ones first), it shows in each repeat the 3 cells closest to the median of each condition and, on a click, a low, a middle and a high one (10%, 50% and 90%). A feature in the same group of the heatmap's clustered order as one already shown is skipped, and the section names it. The rule chooses them, never a person, and `figures/pictures.csv` lists every one. Images that were moved: `images = "<the preprocessing run folder>"` under `[entry]` (the images and outlines are found where the run read them, or beside the run folder under the same names). No pictures: `images = "none"`. Films, stacks, colour images and OME-Zarr have no pictures: one line says so. The images are only shown: no result reads them.

## Run on a feature table from any brick

`morphocoverage run` and `morphocoverage check` also take a feature table: one file with a row per observation (a cell, a patch, an image), written by fiberfeatures, MorphoObjects, CellProfiler or any other tool (MorphoBricks-Spec ADR 0007, amendment of 5 December 2026). What the path is decides: a folder holding `coverage/<object set>/coverage.json` is a feature output, a file is a feature table, and anything else is refused (`coverage_input_missing`). The table needs the columns of the [data format](../common/data_format.md): a field identifier (`position_id`, `image_file` or `fov_id`), `condition`, `biological_repeat`, and the feature columns you name. `repeat_group` is required, not optional, whenever repeats are compared (a `control` is declared): the repeats are paired to their control by it, never by the folder label in `biological_repeat`, so on a table with `biological_repeat` but no valid `repeat_group` only the exploratory screen runs (each condition against the control over the whole table, every observation counted as independent: it finds candidates, with a higher false-positive rate), the paired test across biological repeats, the test of reproducibility, is skipped with its reason (`repeat_group_absent`), and `check` warns of it (owner decision 68). The line `repeat_group = "<the biological repeat's column>"` in `[entry.columns]` declares that the folder labels are the repeats. MorphoCoverage reads CSV (`.csv`), TSV (`.tsv`, `.tab`) and Parquet (`.parquet`, read with `pyarrow`, installed with MorphoCoverage), by the extension or `entry.format`; it never guesses a format, and an Excel file is refused: save the sheet as CSV.

A fiberfeatures table has one row per image (or cell) and channel. Say which channel to analyse, and give the FOV table fiberfeatures writes beside it, so that fields in which nothing was measured still count:

```toml
[entry]
aim = "population"
features = ["nematic_order", "linearity_mean", "entropy_mean"]
readout = "nematic_order"
observation_unit = "cell"             # what one row is; "image" for a table with one row per image
control = {condition = "ctrl"}
fovs = "fovs.csv"                     # next to features.csv
select = {channel_id = "collagen"}    # the rows of one channel
```

A MorphoFeature run already holds the FOV table of each object set: pass `fovs = "<run>/coverage/<set>/fovs.parquet"` (the run's top-level `fovs.parquet` has no `repeat_group`, and is refused when a control is declared), or point `run` at the MorphoFeature run folder itself, the feature-output entry, which reads that export without the table's keys (`format`, `fovs`, `columns`, `group_cols`, `select`). In a table of another tool whose repeat column already names the biological repeats, declare it: in `[entry.columns]`, map `repeat_group` to the same column as `biological_repeat` (`repeat_group = "<that column>"`). It is your declaration that the folder labels are the repeats; it is recorded with the mapping and never inferred.

```bash
morphocoverage check features.csv --settings settings.toml   # the data check, nothing written
morphocoverage run features.csv --settings settings.toml     # writes features__morphocoverage/
```

When the table is still in the output folder of the tool that wrote it (the folder holds a `morphobricks_entry.json`), both commands refuse the default place (`ENTRY_OUTPUT_PLACE`): nothing is written inside another tool's output. Give `--output` with a folder outside it:

```bash
morphocoverage check my_output/features.csv --settings settings.toml --output my_report
morphocoverage run my_output/features.csv --settings settings.toml --output my_report
```

`check` also says when "Did I image enough?" cannot judge every comparison: it needs at least 5 fields a side, the condition and its control, in each biological repeat, and, with one value for each condition and repeat (a blot), which values are exactly 0 (on a feature output in `notes`, on a table in `understood`). `check` on a table is `check_table`: it needs only the keys of `[entry]` that say how to read the table and the ones the check reads (`features`, `readout`, `observation_unit`, `control`), not `aim`, and prints the data check: as text on a terminal, else as one JSON object (`output` and `check`: `ok`, `understood`, every problem with its `where`, `fix` and `code`, and the `summary`). It finds the problems of the tables that `run` would refuse them for; the pairing of the repeats to the control is checked once the other errors are fixed, so a second `check` may find it. When it finds an error it refuses as `run` would (`coverage_tables_refused`: on stderr the data check as text, then one JSON object as the last line; without a terminal nothing is written on stdout; exit status 1), and `run` refuses the same tables before anything is computed or written. It is a data check, not a full preflight: a table that passes it can still be refused by `run`, which asks for every setting and refuses a setting of its own (an empty `readout`, a positive control or an experiment mapping that names no condition) that `check` does not read, or an existing output.

For a table whose channel names are its only channel column, `group_cols = ["channel"]` analyses each channel apart instead (fiberfeatures also writes the channel index `c`, which the data format's plane rule reads, so select one channel there). A column that splits a field into several rows (a channel, a plane, a time point) is never ignored: until the settings say what it is, the table is refused, and the fix names both lines.

A table from another tool whose columns carry other names is mapped, never guessed. Each line is `data-format name = "column in your table"`; the columns are renamed before the check, and the mapping is recorded:

```toml
[entry.columns]
condition = "Treatment"
biological_repeat = "Replicate"
repeat_group = "Pair"
image_file = "ImageNumber"
```

A column that looks like a key and is not mapped (`Biological Replicate`, `Condition`) is refused, and the fix gives the `[entry.columns]` line to add.

Without `fovs`, the FOV table is rebuilt from the observations: fields with no observation are then missing, so the effort is undercounted and every sampling answer is optimistic. The report says so first, in its text and on its page (`report.html`, "About the input"), and the record holds `fovs_from_observations = true`; the result's tables that count fields without observations hold that count as unknown (blank in a CSV), beside their `fovs_from_observations` and `acquisition_scope` columns (see [Running a report](report/running_a_report.md)). A named feature column with no value in any row is dropped and listed in the record and the report (text and page); a column with some values keeps them all, missing ones included (nothing is imputed). The control is `entry.control`; without one, the comparisons say "not applicable: no control is declared". The output is `<table stem>__morphocoverage` next to the table, with the same report, settings and run record as for a feature output; its identity is the SHA-256 of each file read with the settings, so a moved table is reused and a changed one is refused. `entry.object_set` is refused with a table (a table is one object set), and the table's keys with a feature output.

From Python, `morphocoverage.check_table("features.csv", "settings.toml")` returns every problem with its fix (a `DataCheck`; `run_folder("features.csv", settings=..., check=True)` returns the same one in its result's `check`), and `morphocoverage.load_table(...)` returns the tables, ready for `report` and the other workflows (a `LoadedTable`: the observation and FOV tables, the feature columns, the SHA-256 of each file, and what was mapped, selected and dropped), or refuses them with every problem (`coverage_tables_refused`). A file that cannot be read is `coverage_table_unreadable`. Both apply the rules of `check_tables` and add none.

## Development

Python 3.11 to 3.14 is required. Runtime dependencies: `morphobricks-preprocessing` (pinned to the commit of its alpha v0.13.0a1; its entry machinery, loaded only by the entry: `run_folder` and the `morphocoverage` command; it brings normalization, pyarrow, tifffile, imagecodecs and NumPy 2), `numpy`, `pandas`, `scipy`, `matplotlib` (only for the figures of `morphocoverage.plots`, `plots_embedding` and `workflows.plots`; importing `morphocoverage.workflows` loads it, the core, `retrospective` and `sampling_unit` do not) and `umap-learn` (the UMAP of `workflows.embedding_plots`, loaded only when one is drawn; it brings scikit-learn and numba).

```bash
git clone https://github.com/CellMigrationLab/MorphoCoverage.git
cd MorphoCoverage
python -m pip install -e ".[dev]"
pytest            # on every CPU (pytest-xdist); pytest -n 0 runs serially
ruff check src tests data
ruff format --check src tests data
```

Run the whole suite before every push: a pull request on GitHub, and the merge into `main`, run only the minimal checks (AGENTS.md section 13).
The whole suite also runs on GitHub weekly (Mondays 04:11 UTC) and on demand:
Actions > tests > Run workflow, or `gh workflow run tests.yml --ref <branch>`.
