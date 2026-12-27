- **Tables without a field of view**, such as a western blot or one value per mouse: `morphocoverage run`, `report`,
  `html_report` and the figures take the column you name (`Setup(fov_col="well")`), else each row, as the unit sampled, and
  say which. The sampling questions then read "not assessed: no field recorded", and the plan is for biological repeats only.
  Readings of a `technical_repeat` are averaged first. The guide has a section with a table and settings to copy.
  `morphocoverage.workflows.measurements` plots and compares any such table from Python.
- **`features = "all"`** names every feature of a feature output except positions, identifiers, labels and the image size;
  the report names what it left out. A feature name that is not there is refused with the closest names.
- **Live sessions:**
  - `[stopping] planned_repeats = 3` says how many biological repeats you plan: "stop" comes only once all are in;
  - `[stopping] rules` and `watched` choose the rules that decide and those only shown. A rule that counts cells may be
    watched but not decide, because the microscope samples fields;
  - `decisions.csv` keeps every answer, for the well and for its biological repeat; `sampling_plan(setup)` freezes the
    columns, features, rules and objective in one file for `live_session`;
  - `attach_feature_tables(..., one_field=True)` joins the tables of one field.
- **"Before you compare".** When a feature output or a table passes on what preprocessing found (`report_findings.json`),
  the report opens with what to solve first, and a condition named there reads "Differs, but check first". The report also
  names the images that failed and the cells left out before the analysis, with the reasons.
- **Values marked as not measured are left out and counted.** `applicability.measured_only` does it for your own tables.
- **A condition that shares no biological repeat with its control** is compared with it on the observations, labelled
  exploratory, with its own correction. It had no result before.
- `optimise` with a control says how many fields a side keep the difference from the control.
- `workflows.plan_entry.plan_folder` plans the next experiment from a table or a feature output in one call.
- From Python: `workflows.population_shares` (each group of cells and its share per condition and repeat),
  `sampling_unit.class_contrast` (two classes of cells inside each field), `field_summary.summarise_fields` (one row per image)
  and `retrospective.sampling_frame` (were the imaged fields a fair choice of those possible?).
- **Maps of the report page:** a *Highlight* control, points drawn around can be saved as a CSV, the technical repeat is
  named, and `embedding_figures(..., groups=...)` colours the maps by group.
- `run` says on the error output what it is doing and how far it is.
- Every report and plan names the MorphoCoverage that made it. Every problem of the data check has a `code`.
- The data check warns when the values of a feature equal the output of a random number generator (placeholder values), and
  when outlined cells per field differ at least 2-fold from the control in every shared repeat.
- The documentation has new benchmarks: fixed numbers of fields, tissue, wrongly labelled cells, and the scores of a
  parameter search.
