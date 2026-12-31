# How to use MorphoCoverage

This guide takes you from installation to the report on a first feature table, in Python, and shows how to
check the result. The command line, the settings file, the three workflows and the full references are
listed in the [advanced documentation](advanced/README.md).

## Before you start

You need Python 3.11 to 3.14 and Git. On a Mac, you need an Apple chip (M1 or later): a
package MorphoCoverage uses has no ready-made version for Intel Macs. MorphoCoverage does not read images or
masks and does not measure features: it reads the features another tool measured (fiberfeatures,
MorphoObjects, MorphoFeature, CellProfiler or any other), one row per observation, with the field of view
(FOV) each row came from. The microscope samples FOVs: the FOV is the sampling unit, and the cell or object
is the observation unit (the FOV itself, for FOV-level measurements).

Decide these before the first run, because MorphoCoverage never guesses them: the feature columns to
analyse, the readout (the one feature of the main comparison), what one row is (`cell`, `nucleus`,
`patch`, ...), and the control condition. Each cell is counted once, as its own measurement, and
comparing cells describes the cells imaged. Only the claim that a difference is reproducible needs
biological repeats: the paired test on the repeat means needs 3 repeats or more.

## Installation

Install the latest release, v0.5.1, into a new virtual environment:

```bash
python -m pip install "morphocoverage @ git+https://github.com/CellMigrationLab/MorphoCoverage.git@v0.5.1"
```

## Prepare your inputs

MorphoCoverage reads two linked tables:

1. **The feature table**, for example `features.csv`: one row per observation, with a field identifier
   (`position_id`, `image_file` or `fov_id`), `condition`, `biological_repeat`, `repeat_group` (which
   biological repeat of the control each repeat is paired with) and the feature columns.
2. **The FOV table**, for example `fovs.csv`: one row per acquired field, the fields with no observation
   included, with the same identifier and group columns.

```text
features.csv                                                     fovs.csv
image_file,condition,biological_repeat,repeat_group,area,...    image_file,condition,biological_repeat,repeat_group
control_rep1_field01.tif,control,rep1,rep1,312.5,...            control_rep1_field01.tif,control,rep1,rep1
```

Every column, mandatory and optional, is in the [data format](common/data_format.md). A table whose
columns carry other names is mapped in the settings, never guessed
([Run on a feature table from any brick](advanced/workflow.md#run-on-a-feature-table-from-any-brick)).
Without the FOV table, fields with no observation are missing, so the imaging effort is undercounted and
every sampling answer is optimistic.

Then write the settings file, `settings.toml`, next to the tables. Replace the feature names, the readout
and the control with yours:

<!-- usage: settings -->
```toml
[entry]
aim = "population"
features = ["area", "circularity", "mean_intensity"]
readout = "area"
observation_unit = "cell"
control = {condition = "control"}
fovs = "fovs.csv"
```

`aim = "population"` asks whether the fields preserve the mean of the readout. The output of a MorphoBricks
pipeline, MorphoFeature's run folder with its MorphoCoverage export, is read the same way, without a
`fovs` line ([Run on a feature output](advanced/workflow.md#run-on-a-feature-output)).

## Choose your main measurements before you look

Before you open a report, write down the few measurements your question is about, and name them in
`features`. Every feature you list is one more test, and the p-values are not corrected for their
number: among many features, some candidates arise by chance, more when the averages change between
repeats. Reproducible is stricter: the difference must also hold across the repeats.

Look at the rest afterwards, in another output folder. On a feature output, `features = "all"` takes every
measurement except the positions and identifiers, and the report says how many columns it left out. What
such a report finds is exploratory: a candidate for your next experiment. Do not choose your main
measurements from it.

Plan at least 5 fields a side, for the condition and for its control, in each biological repeat. With fewer,
"Did I image enough?" says "not assessable"; `morphocoverage check` says so before the run. How precise
each well's own mean is needs 6 fields per well.

## Your first analysis

**No table yet?** Two small tables with their settings, with made-up values, are in the folder
[`data/morphobricks`](../data/morphobricks/README.md) of the repository: download `made_up_patches.csv`,
`made_up_fovs.csv` and `made_up_settings.toml` into one folder, and put their names in the example below.

This example checks the tables, then writes the report. Run it in the folder that holds `features.csv`,
`fovs.csv` and `settings.toml`:

<!-- usage: first-analysis -->
```python
from morphocoverage import check_table, run_folder

check = check_table("features.csv", "settings.toml")  # every problem with its fix, nothing written
print(check.summary())
result = run_folder("features.csv", settings="settings.toml")
print(result.output)
```

`check_table` reports every problem of the tables with where it is and how to fix it, and writes nothing.
`run_folder` refuses the same tables before anything is computed or written; otherwise it writes the
report into `features__morphocoverage` next to the table. On one process, a table of
1,878 cells in 24 fields and 2 conditions took 35 seconds with 11 measurements and 2 minutes with 161; a busy
computer can take several times longer. The run says on the error output what it is doing and, in the
long steps, how far it is ("measurement 40 of 161"). For your own table, see
[Before a run, roughly](advanced/report/running_a_report.md#run-time-on-real-data). The command line runs the same
analysis (`morphocoverage check`, then `morphocoverage run`;
[workflow](advanced/workflow.md#run-on-a-feature-table-from-any-brick)).

The notebook [MorphoCoverage_Workflows_Example.ipynb](../notebooks/MorphoCoverage_Workflows_Example/MorphoCoverage_Workflows_Example.ipynb)
runs the three workflows, REPORT, OPTIMISE and LIVE, on the example dataset or your own tables, in
JupyterLab or on Google Colab. It needs Git and internet access the first time: its first cell installs
MorphoCoverage and `ipywidgets` when they are missing, and its second cell downloads the example tables
(2 MB) unless the notebook is in a copy of the repository.

## Western blots and other single values

A western blot has no field of view and gives one value per condition and repeat. Give one row per value
and no `fovs` line:

<!-- usage: blot-table -->
```text
condition,biological_repeat,repeat_group,band_intensity
control,rep1,rep1,1.00
control,rep2,rep2,1.30
control,rep3,rep3,0.85
drugA,rep1,rep1,1.82
drugA,rep2,rep2,2.45
drugA,rep3,rep3,1.60
```

<!-- usage: blot-settings -->
```toml
[entry]
aim = "population"
features = ["band_intensity"]
readout = "band_intensity"
observation_unit = "blot"
control = {condition = "control"}
```

- **Unit:** write `blot` (or `band`, `lane`, `gel`, `lysate`, `sample`, `animal`, `mouse`, `donor`,
  `patient`). With any other unit, or none, the report keeps its notes on fields and on lost rows.
- **Columns:** `biological_repeat` names the independent experiment. `repeat_group` says which control each
  value is compared with: usually the same names again.
- **Technical repeats:** when one sample was loaded or read twice, give each reading its own row and number
  the readings of a sample in a column `technical_repeat` (`1`, `2`). They are averaged first, so each blot
  counts once, and the report says how many readings and blots there were. Without that column, write the
  mean of the readings in one row: two rows would be read as two separate blots. Cells are never averaged.
- **Gels:** when the lanes of one repeat are on several gels, name the gel of each value in a column `gel`
  (`gel1`, `gel2`), and put the control on every gel. Gels are compared within a repeat, so the same names
  can come back in the next one. When no gel of a repeat holds both a condition and its control, their
  difference can come from the gel, and the report names the condition and the repeat in a warning. If this
  is so in every repeat, the difference is shown and never called reproducible. If it is so in some repeats
  only, all repeats are used and the answers stay the same.
  Without the column, the report assumes that each gel has its own control lane.
- **Two proteins:** give each protein its own column of values. With both in one column, and their names in
  a column `protein`, `antibody` or `target`, the values are averaged together, and the report warns.
- **Saturated bands:** mark them in a column `saturated` (`true` or `false`). The report names them in a
  warning and keeps their values in the test.
- **Normalised values:** divide by the loading control before. Values already divided by the control (the
  control is 1 or 100 in every repeat) are read too; the report then says that the control has no spread.
- **Decimal point:** write `1.25`, with `,` between the columns. Where Excel writes `1,25`, it puts `;`
  between the columns, and the file is refused. Choose the point as Excel's decimal separator, save the
  sheet as CSV again, and open it in a text editor: it should look like the table above.

## Change the settings

One settings file (TOML) drives every route. `[entry]` holds the declaration: `aim`, `features`,
`readout`, `observation_unit`, the controls, and how to read a feature table (`fovs`, its FOV table,
`select` to keep the rows of one channel, `[entry.columns]` to map other column names). `[objective]`,
`[rare]` and `[calibration]` are off unless given. `[stopping]` changes the stopping rules
([Swap the stopping rule](advanced/live/live_session.md#swap-the-stopping-rule)). From Python, `morphocoverage.settings` has
`load_settings`, `update_settings` and `save_settings`; `morphocoverage settings -o settings.toml` writes a
file to fill.

[Workflow: the entry, its settings and development](advanced/workflow.md) explains every section, and
[the setup](common/setup.md) what each declaration switches on. A changed setting gives a different output:
run it into a new output folder (`run_folder(table, output, settings=...)`).

## Check that it worked

The example prints the data check and the output folder. `check.summary()` opens with the number of errors
and warnings and says what was understood: the observations, how a field is identified, the analysis groups
and the feature columns. The output folder holds `report.html` (the report as one page), `report_short.txt`
and `report_full.txt` (the report in sentences), `scan.txt` (the design scan), `figures/`, the answers the
report was run with (`morphocoverage_answers.json`), the settings used (`settings_used.toml`) and the run's
record (`morphobricks_entry.json`).

Open `report_short.txt` or `report.html`. The report opens with a verdict per question ("In short"),
each with its marker: ✅ fine, ⚠️ look at this, ❌ a problem that changes how to read the answers,
➖ not assessed. Then it says what is in the dataset: the numbers of cells, fields, conditions and
biological repeats. Check that the
conditions, repeats and fields are the ones you acquired. In "Do the features differ between conditions?", a difference is
reproducible only when it holds across the biological repeats; the cell-level screen is exploratory: its
p-values only check the distribution of the data. Every answer is explained in
[the report's questions](advanced/report/questions.md).

The number of cells (or other outlined objects) per field is shown, never tested. A condition's answer
gives it when its average over the fields of the biological repeats that hold both is at least 2-fold
higher or lower than the control's, and it is on the same side in every one of these repeats. It can be
an effect of the condition, or cells without an outline: look at the images with their outlines before
you read the other differences.

## If something does not work

- **`ImportError: cannot import name 'check_table'`**: v0.2.0 or older is installed; install v0.5.1
  ([Installation](#installation)).
- **The data check has errors** (`coverage_tables_refused`): each problem says where it is and how to fix it;
  `check.summary(detail="full")` shows example rows.
- **`coverage_table_unreadable`**: the file cannot be read: an unknown extension (save an Excel sheet as
  CSV), a CSV with `;` between its columns
  ([Western blots and other single values](#western-blots-and-other-single-values)), Parquet whose `pyarrow` cannot be imported, or a column named in `[entry.columns]` or
  `select` that is not there (a missing feature column is reported by the data check).
- **`coverage_input_missing`**: the path is neither a feature table nor a feature output.
- **`ENTRY_SETTING_MISSING` or `ENTRY_SETTING_INVALID`**: a setting without a default (`entry.aim`,
  `entry.features`) is not given, or a setting is outside its choices; the message names it.
- **`ENTRY_OUTPUT_EXISTS`**: the output folder holds a report computed with other inputs; give a new output
  folder.
- **The paired test across repeats is skipped** (`repeat_group_absent`): the table has no valid
  `repeat_group`; only the exploratory screen can run.

The [data format](common/data_format.md), [Run on a feature table from any brick](advanced/workflow.md#run-on-a-feature-table-from-any-brick)
and [Running a report](advanced/report/running_a_report.md) give more detail.
