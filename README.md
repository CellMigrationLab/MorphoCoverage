# MorphoCoverage

MorphoCoverage is a feature-agnostic Python project for studying whether microscopy experiments have sampled a declared phenotypic representation adequately. It treats **fields of view (FOVs), defined as independently selected spatial acquisition positions, rather than individual observations/cells or z-planes, as the primary operational acquisition units** and asks whether additional representative imaging is likely to provide useful new phenotypic information.

## What it does

MorphoCoverage reads the features another tool measured, one row per observation (a cell, a nucleus,
a patch or a whole field), together with the field of view (FOV) each observation came from, and writes
a report for the microscopist. The microscope samples FOVs: the FOV is the sampling unit, and the cell
or object is the observation unit (the FOV itself, for FOV-level measurements).

For a completed experiment, the aim is to tell a microscopist whether the imaging effort was sufficient, what the additional FOVs actually bought, and how to spend the imaging budget in the next experiment. Every answer depends on the declared phenotype representation (the features and the definition of "new") and is stated with the criterion behind it.

```text
feature table (+ FOV table) or MorphoFeature output
  → check_table(...) or run_folder(..., check=True)   every check, nothing written
  → run_folder(...)                                    <input name>__morphocoverage/: the report
```

Python (`run_folder`, `check_table`) and the command line (`morphocoverage check`, `morphocoverage run`)
take the same steps with the same settings file. The example notebook sets the same choices in a form.

## What can you use it for?

MorphoCoverage has three workflows, one per moment of use:

- **REPORT**, after imaging: did I image enough fields for what I declared, do the conditions differ
  across the biological repeats, which fields should I reopen, and what can these data not tell me?
- **OPTIMISE**, before the next experiment: how many fields, wells or biological repeats to plan, and
  how often a stopping rule would have stopped too early, judged on held-back fields.
- **LIVE**, on the microscope: after each field, continue or stop, using only the fields acquired so far.

![A MorphoCoverage REPORT figure on JUMP Target2: cell area of DMSO and BI-2536 cells, each biological repeat side by side, with each repeat's median and its 95% interval from resampling fields](docs/images/morphocoverage_report_cells_area.png)

Real data: panel A of the figure the REPORT wrote for its readout, cell area (µm²), on a
MorphoFeature run over JUMP Target2 (cpg0016-jump, source_4): DMSO (well E08, the control) and
BI-2536 (well D07), fields f01 and f02 of plates BR00121438, BR00121430 and BR00121427, the
biological repeats 2021_04_26, 2021_06_07 and 2021_07_26; 12 fields, 916 cells. Each point is
one cell, an individual, not a replicate. The interval resamples fields, the unit the
microscope samples, and the comparison of conditions uses the biological repeats' means,
which are what make a difference reproducible. The report's tables beside it (panels B and C)
are left out. Cropped by `tools/figures/readme_figure.py`.

## Supported inputs

- **A feature table** from any tool (fiberfeatures, MorphoObjects, CellProfiler, ...): one CSV, TSV or
  Parquet file with a row per observation, and, beside it, the FOV table that lists every acquired field,
  the empty ones included. The columns are those of the [data format](docs/common/data_format.md): a field
  identifier (`position_id`, `image_file` or `fov_id`), `condition`, `biological_repeat`, the feature
  columns you name, and `repeat_group` whenever a control is declared. Other column names are mapped in
  the settings, never guessed.
- **A feature output**: MorphoFeature's run folder with its MorphoCoverage export, never a preprocessing
  run folder.
- **Two tables in memory** (pandas DataFrames), for the Python workflows `report`, `optimise`,
  `live_session` and `benchmark`.

## What you get

The output folder, by default `<input name>__morphocoverage` next to the input, holds:

| File | What it holds |
|---|---|
| `report.html` | The report as one page: every answer, the figures and a glossary of every test |
| `report_short.txt`, `report_full.txt` | The report in sentences, short and in full |
| `scan.txt` | The design scan: what the dataset is and whether it was loaded correctly |
| `figures/` | The figures and the tables they are drawn from |
| `morphocoverage_answers.json` | The answers the report was run with |
| `settings_used.toml` | The settings the run used |
| `morphobricks_entry.json` | The run's record for the other MorphoBricks bricks |

A second run with the same tables, code and settings reuses that output; anything else is refused, never
overwritten.

## Get started

[Read the entry guide, How to use MorphoCoverage](docs/usage.md): install MorphoCoverage, report on a
feature table in Python and check the result. The command line, the settings file and a development
installation are in [Workflow: the entry, its settings and development](docs/advanced/workflow.md).

The notebook [`notebooks/MorphoCoverage_Workflows_Example`](notebooks/MorphoCoverage_Workflows_Example/MorphoCoverage_Workflows_Example.ipynb)
runs the three workflows in turn, REPORT, OPTIMISE with its benchmark, and LIVE, on the example dataset
or your own tables, locally or on Google Colab.

## Limitations

It does **not**:

- read microscopy images or segmentation masks;
- extract morphometric, texture, intensity, or deep-learning features;
- depend on CellPatcher, Nyxus, DINO, Torch, or another feature extractor;
- replace the user's biological inference across independent repeats;
- control a microscope.

Keep in mind:

- Each cell is a unique individual, not a replicate of the other cells. A difference is shown to be
  reproducible only across biological repeats: the paired test on the repeat means needs 3 repeats or
  more. Cell-level p and q values only check the distribution of the data; they do not make a result
  reproducible.
- Without the FOV table, fields with no observation are missing, so the imaging effort is undercounted
  and every sampling answer is optimistic; the report says so first.
- A completed dataset tells what its own fields support, not how many fields a new experiment needs:
  retrospective representability is not the prospective sampling requirement.
- MorphoCoverage is a strategy-comparison framework. No default coverage estimator has been chosen.

## Documentation

The [documentation map](docs/advanced/README.md) lists every detailed page: the three workflows, the data
format, the setup, the tests behind each answer, and the developer pages.

- [How to use MorphoCoverage](docs/usage.md), the entry guide
- [Documentation map](docs/advanced/README.md)
- [Workflow: the entry, its settings and development](docs/advanced/workflow.md)
- [How MorphoCoverage works](docs/advanced/how-it-works.md): the questions, the modes, the project
  boundary, why fields matter, the report, the current status and the planned development
- [Data format](docs/common/data_format.md) and [the setup](docs/common/setup.md)
- [Running a report](docs/advanced/report/running_a_report.md), [the report's questions](docs/advanced/report/questions.md)
  and [Do the conditions differ?](docs/advanced/report/conditions.md)
- [What happens for what you provide](docs/advanced/common/what_happens.md) and the [glossary](docs/advanced/common/glossary.md)
- [Optimise](docs/advanced/optimise/optimise.md), [the live session](docs/advanced/live/live_session.md) and
  [benchmarking](docs/advanced/optimise/benchmarking.md)
- Developer pages: [architecture](docs/developer/common/architecture.md), [roadmap](docs/developer/common/roadmap.md),
  [open work](docs/developer/common/open_work.md) and [`AGENTS.md`](AGENTS.md)

## License

MIT. See [`LICENSE`](LICENSE).
