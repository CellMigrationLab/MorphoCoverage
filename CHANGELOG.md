# Changelog

## 0.5.1 - 2026-12-30

### Added

- **Named features beside an image model.** With both, each section of the report says which tables it reads. The points drawn around on a map, and the groups that only the image model found, list the named features that differ most in them (in SD on the map, Cohen's d for the groups). Under the PCA of an image model stand the named features that go with each axis (rank correlation within each repeat). They describe; they are not tests.
- **Each embedding against the control.** A figure of how far each embedding lies from the control. Where the columns name one channel each (`DNA__Cells__model_000`), each channel alone is tested too, across the repeats, so the figure says where the difference is seen. A model for RGB images, or one that reads the channels together, has one row. The answers and the count of reproducible results are unchanged.
- **How should I plan the next experiment?** The answer says what you need for each aim, a line for each.
- **One choice of feature table.** "Do the conditions look different overall?", "Are there distinct groups?" and "Which conditions are more similar to each other?" have the buttons of the map: all the tables together, the named features alone, or each other table alone. The similarity is calculated for each; its CSV says for which (`features`).

### Changed

- **Several image models beside the named features.** In “Combined”, the named features now count for one half and all the other tables together for the other half, whatever their number; before, each table had the same weight, so two models counted twice as much as the named features. This holds for the maps, the closest neighbours, the groups and the similarity of the conditions. Results change with two or more image models, or with several tables of named features beside an image model. With one of each, or with tables of one kind only, the numbers are the same.
- **One name: "Named features".** The report said "explainable features" in some places and "named features" in others. Its buttons, figures, legends and texts now all say "named features". Values in the data files changed with it: `Named features` for `Explainable` (`space` in `separation.csv`, `features` in `condition_similarity.csv`), `named features` for `explainable` (`found_in` of the populations), and the names of the map files. The tags of the Python interface stay `"explainable"` and `"non-explainable"`. "Named features" is now a reserved table name.
- The example notebook installs MorphoCoverage 0.5.0.
- **Pixel sizes: the warning stands beside the numbers.** When preprocessing found that the pixel sizes of the images differ, or that some are missing, the report now also says so above the differences between conditions, in the plan, and under the figure of each feature measured in µm or pixels. No number changes.
- **Live: what the 5% rule means.** The report's page and a live stop now say that 5% is a limit on the standard error, not the chance of being wrong, that looking after every field gives more chances to stop too early, and how often this happened in simulated wells (16%; 5 to 20%, by the kind of well). They advise to spread the fields over the whole well. The rule itself is unchanged.

### Fixed

- The heatmap of “Do the features differ between conditions?” always shows the control, as a grey
  column with its name. Before, only the clustered order showed it, and only with three conditions
  or more, so a report with one condition and its control seemed to lack the control.
- **Colour scale of the combined map and of the maps of other tables.** The values of a feature were labelled SD but were multiplied by the weight of its table, on the page and in the points CSV. They are now in SD. The colours, maps, groups and tests are unchanged.

## 0.5.0 - 2026-12-30

### Added

- The report holds one answer for each feature (or whole feature table) and condition, `report.results["answers"]`: how far the difference from the control moves with other fields of the same wells and whether that is little enough (0.2 SD or 20% of the difference), what each repeat shows, what the repeats show together, what to add, and what the next experiment needs. One path for features, embeddings and tables without images; existing tests and tables are unchanged.
- `workflows.open_entry.open_folder` opens the tables and the setup of a report's folder in Python; the page's code examples start with it.
- The report shows how alike the cells of each condition are, against chance, in a figure of its own and in "In short". `Separation.conditions` holds the numbers.
- The report answers "Which conditions are more similar to each other?" under the maps: the distance between every two conditions over all the features with a tree, an exploratory p and a reproducible p (`condition_similarity.csv`).
- The heatmap of every feature can be ordered by similarity ("Clustered").
- A simulation that follows the report's own advice against a known truth (`data/simulations/does_the_advice_hold.py`): "enough", the fields and the repeats advised, "candidate", "reproducible" and the live stop. What it found is in `docs/developer/proposals/does-the-advice-hold.md`. No result of the program changes.
- **Tables without a field of view**, such as a western blot or one value per mouse: `morphocoverage run`, `report`,
  `html_report` and the figures take the column you name (`Setup(fov_col="well")`), else each row, as the unit sampled, and
  say which. The questions about fields are then not answered, and the plan is for biological repeats only.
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
  the report lists it in "Any issues with your images?" and counts it in "In short" ("To check first"). The report also
  names the images that failed and the cells left out before the analysis, with the reasons.
- **Values marked as not measured are left out and counted.** `applicability.measured_only` does it for your own tables.
- **A condition that shares no biological repeat with its control** is compared with it on the observations, labelled
  exploratory. It had no result before.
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

### Changed

- Data with one value for each repeat (blots) say how many repeats are needed, from 3 repeats on: the spread of the ratios to the control gives the number, as for other data (80% power, p 0.05). The text was "not known".
- "The repeats disagree" is now "The repeats go in different directions", and is said only then. When the size changes from repeat to repeat, the answer is "The size differs between repeats", with what to add.
- The advice says what the data show and what you can do; it does not decide. "Nothing to add" is "Shown with the data you have", "Low priority" is "Almost no difference so far", and a ruled-out large difference says how to look for a smaller one.
- "What to add" gives how many fields and repeats, and names the clearest results so far with one repeat too.
- **One comparison has one d and one p.** The panels under a feature figure, the heatmap, the
  tables and the figure legends show the same numbers: those of the report's table, normalised to
  the control and with the same number of observations from each repeat. The panels no longer change
  between raw and normalised values, and every pair of conditions is compared, also with several
  controls. `d_all` and `p_all` in the pairs CSV pool every raw value.
- **A very small repeat is no longer left out of the exploratory test.** Every observation is used,
  and a warning beside the result names the repeat and says what can be done. A condition whose
  repeats hold only part of the control's is compared with the control of its own repeats, where it
  had no test before.
- **Groups of cells**: a result with fewer than 5 cells found and fewer than 5 expected keeps its p,
  with the warning "too few cells". The shares shown are those of the repeat in the middle, so they
  go the way of most repeats.
- The heatmap sorts the features that are not candidates by the size of their d. A field is not
  flagged as unusual for a difference of one step of the data. The change of the median is left out
  where each repeat holds one value.
- `class_contrast` keeps a very small repeat too, so its d and p change where there is one.
  `measurement_figures(discovery=...)` shows the d and p of `compare_measurements`.
- `<feature>_pairs.csv` has one row for each pair, without the column `values` (raw or normalised).
  `pairwise_contrasts` has no `references` any more, and `APART`, `APART_MARK` and
  `PAIR_NOTE_SEVERAL` are gone: every pair is compared in the repeats it shares.
- `DatasetOverview.value_checks` holds each check as its name and its sentence, `(name, sentence)`, in place of one text. The report says the same.
- **More repeats are advised:** 1.5 times the fewest that a calculation from your data gives. With the fewest alone, a true
  difference was found in 70 % of simulated experiments, not in 80 %; with the margin in 83 %.
- The plan says that testing again after each new repeat finds a few more differences that do not exist, and that the fields for a
  precise mean were enough about 4 times in 10 in simulated data.
- **Fields to check:** those that differ in most features come first, and the answer counts the fields that differ in 10 features or
  more. No field is left out.
- With one value for each condition and repeat (a blot), "What limits my sampling?" is left out: it was never assessed there.
- The search for unusual objects uses the processor cores of the report (`n_jobs`). The results are the same with any number.
- "Find out why the repeats differ" is advised only when the range of one repeat is apart from all the others. `±` is explained as
  how much the result would change with other fields of the same wells.
- **Copies of fields have a table of their own** in "Any issues with your measurements?", and one count everywhere: "6 copies of
  fields and 4 of 133 fields". The text report gives the same lists as the page.
- **One d and one p in the short report and in `results_and_advice.csv`: those of the page.** The CSV has a new column `d`, and
  its column `difference` is now called `mean_of_the_d_of_each_repeat`. The other versions of the tests are in the full report.
- **What to add says what comes first and why**: first find out why the repeats differ, then the fields and the wells, then the
  repeats. "More wells" gives its reason. "In short", the advice and "Next experiment" use the same number of repeats, with
  how many results are reproducible now and with that number.
- **A report of one feature is made like every other one**: it has the heatmap and the tables across repeats too, and its
  exploratory p comes from the same test, with other random draws: its d changes by about 0.01 at most in the
  example data. The reproducible p is the same. `workflows.plots` takes `ranking=result.discovery` for one feature too, no
  longer the contrast.
- "In short": "What should I add?" gives a short line for each advice, with its number of features. The reasons are in "Is the difference from the control seen, and what should I add?".
- **"New" kinds are looked for only when asked for**: `new_kinds = true` under `[entry]`, or `Setup(novelty=...)`. A positive
  control or the whole distribution no longer turns it on, and a positive control no longer needs `novelty`: without it, "Would
  I see a known effect?" is answered from its own results, and the check of how often its fields are named new is not run.
- **The legends of the page are closed at first**, with one line in sight under the heatmap on its marks. The legend of the
  heatmap says how the clustered order is made.
- "Do the features differ between conditions?" starts with a count for each condition; how to read it and the line of each condition are in
  Details. The Details of the groups and of the maps no longer repeat what the page shows above them.
- The features named for a condition are those with the largest d first (without a d: the largest fold change).
- **"In short" is shorter**: for each condition, how many features and at most two things to add. The names, every advice and
  the reasons are in its Details. "Any issues with your measurements?" says how many fields to check; the lists are in Details.
- **"Your dataset at a glance"** has three questions, each with its answer above its figure and its own Details: "Do the
  conditions look different overall?" (the closest neighbours, now before the maps), "Which cells are alike?" (the maps, with the
  groups in Details) and "Which conditions are more similar to each other?".
- **"Do the conditions differ?" is now "Do the features differ between conditions?"**, on the page and in the text report.
- **Every figure has the text for a figure legend and its static figure (PNG and PDF)**: also the neighbours, the maps, the
  similarity of the conditions, the heatmap in both orders and "Did I image enough?". The type of clustering is named.
- **The static PCA and UMAP show the same part as the page**: the middle 99% of the points, with how many lie outside. A few far
  points no longer squeeze the others. The arrows end inside the frame.
- The map no longer says how many PCs hold 90% "of it": that number belongs to the values the groups are judged on, and Details
  now says so. With few points, the UMAP's number of neighbours is the one used.
- The figure legend of a blot no longer describes a median and quartiles that are not drawn, and a figure without a comparison
  has a text for its legend too.
- **Western blots: the optional column `gel` is read.** Before, a drug that does nothing was called "reproducible" when
  its gel had no control lane. Now the data check names each condition and repeat without a gel that holds both the
  condition and its control. When no repeat has one, the difference is never called reproducible. When some have one,
  the answers stay and a sentence names the others. Every value, change and p stays. Without the column, the page says
  that it assumes a control lane on each gel. Tables of cells or fields are read as before.
- **Two proteins in one column of a blot table** (a column `protein`, `antibody` or `target`) give a warning: their values
  are averaged now, and each protein needs its own column.
- **Bands marked as saturated** (a true/false column `saturated`) are named in a warning; their values stay in the test.
- "Are there distinct groups of cells?" says "No group stands clearly apart" when the cells may be one cloud **and** no group's share
  differs from the control (p ≤ 0.05 in the test the report already makes across the repeats). When a share was not tested (no
  control, fewer than 3 repeats), the answer counts the groups as before. The table stays on the page. No group, share, p or
  CSV file changes.
- **The test across the repeats alone decides what is "reproducible".** Before, one repeat in the other direction forbade it,
  so with more repeats a true difference was missed more often. The page says in how many repeats the direction is the same
  ("Reproducible, in 6 of 7 repeats"); `results_and_advice.csv` has it in the new column `same_way`.
- The short text report names the conditions with the same answer together, and gives the cells per field of all conditions in
  one sentence. The page keeps a line for each condition.
- The search for unusual objects is faster with many wells or fields: one search tree serves all of them, and the control's
  fields are read and sorted once. Every score is the same.
- **The repeats needed are planned for one feature**, at p 0.05, as the test itself: the column for all features tested together is gone, so the advice asks for fewer repeats than before with several features.
- **The share of declared rare cells is "reproducible"** by the same rule as a feature.
- **Rare cells count as found in 2 fields everywhere**: the answer, the plan and the example code gave 2 or 3.
- The check of the acquisition order holds each of its two tests (trend, neighbouring fields) to 0.05, not corrected for the other; before, 0.025 each when both ran.
- **The same number of shuffles in every report**: small p-values are no longer computed again with more shuffles when there are many features. A table of 1000 features is faster, and small p-values can differ slightly.
- `contrast.cells` has a column `withheld`: a test whose control comes from repeats the condition was not imaged in. Its p stays in the table and is never reported.
- For unpaired designs, the column `q_unpaired` is now `p_unpaired`.
- A refusal on the command line is first printed as text: what is wrong, then how to fix it. The JSON object is
  unchanged and stays the last line on stderr, for scripts. Needs the preprocessing with `refusal_text`.
- `run` ends by naming the file to open first, on stderr: `report.html`.
- The data check gives the web address of the page that describes the format.
- The report page answers in short sentences, the same way for every kind of data: the question, the answer, a figure or a table with its legend, and what the answer assumes; tests and full tables are in Details. Each result says whether you imaged enough fields, whether the repeats agree and what to add. A page of embeddings compares whole feature tables and shows no single feature. A section without content is left out.
- The report's questions have no numbers any more, on the page and in the text reports; a text that pointed to a number now gives the question's title.
- `feature_discovery.csv` and `contrasts.csv` are saved in the report's `figures` folder; before, only the page carried them.
- **Groups of cells are exploratory**: no group is rejected any more. Each says how far it stands apart, and they are looked for on the first 30 principal components, which finds small groups in embeddings.
- **One p, not corrected for the number of tests**: the exploratory and the reproducible test stay; the report says that among many features some candidates arise by chance, and that reproducible is stricter. The columns with an adjusted p leave the tables.
- **Three heatmaps under each figure**: Cohen's d, the exploratory p and the reproducible p, each pair once, every condition as a row and a column.
- **Images and measurements apart**: "Any issues with your images?" holds only what preprocessing found, or how to run it; "Any issues with your measurements?" holds the checks of the tables and the unusual fields.
- **What was imaged, as a table**: the Details of "What did I image?" count the fields, wells and cells of each condition (rows) and repeat (columns).
- "Did I image enough?" draws a line under which a result is stable, from 1 field on.
- The words of the page follow what was measured: cells, nuclei, tracks, patches or lanes, also in the titles and the glossary.
- Text report: "Did I image enough?" has the answers of the page, one row for each feature and condition, in the order of the page. The older table and its sentences are gone.
- Text report: "Did I image enough?" also says what the next experiment needs, as the page does; its title is "Did I measure enough?" for a table without images, and the features have the order of the page.
- `results_and_advice.csv` has the p across repeats (`p`) and whether the randomization test makes the result a candidate (`candidate`). With several controls, a condition has one name in every table ("a1 vs cA"), also for an embedding.
- When a well needs more than 1000 fields for a precise mean, the plan of the next experiment says "more than 1000" everywhere; before, it named the largest number of the other wells.
- How similar the conditions are is part of the report (`report.results["similarity"]`), and the text report says it too.
- **The sentences of the report are in text files**, one for each section (`report_text/*.toml`), no longer in the Python code, and
  three whole reports of made-up data can be read as text (`report_text/examples/`).
- **The texts for a figure legend are written as in a paper**: a title, each panel, the number of cells apart from n (the
  biological repeats), each test in full, and one legend for each map; no advice.
- Corrected sentences: the fold change is the geometric mean of the repeats; the next experiment and the glossary of a blot name no
  wells and no fields; one feature is no longer counted as "1 of 1".
- **When updating:** outputs of 0.4.0 are not reused, so give a new output folder; answers saved by the guided session are
  asked again. Compare numbers with an older report only after running both on this version.
- Requires morphobricks-preprocessing 0.12.0. Python 3.11 to 3.14 is supported.
- **"Did I image enough?" asks another question.** If you had imaged other fields of the same samples, would the result stay almost
  the same? A result is stable when it moves by 0.2 SD or less, or by a fifth of the difference or less. The fields needed are
  given for each result.
- **No rule of a live session says "enough" before 5 fields**, unless you change `[stopping] min_fovs`. The precision of
  each well's mean is answered per field and needs 6 fields with cells, also in `optimise` and `benchmark`. "The rule needs
  about N fields in all" is given from 5 fields with cells on, and counts fields without cells.
- **The exploratory test needs at least 2 values in a typical repeat and 5 in total**, for the condition and for its
  control. Below that, the reproducibility test decides alone from 3 biological repeats; before, such a feature was
  "not a candidate".
- **Features reproducible across repeats come first in the ranking**, named with a condition where they are.
- **What the cell-level test says.** It compares the cells themselves; it does not show that the difference is reproducible.
  A difference that is not reproducible is not evidence of no effect. Image patches and tiles are called pieces of the images, not individuals.
- **A feature with no value for more than 1% of the observations** is left out of the maps, the populations, the separation,
  the unusual observations and the whole-table tests, and the observations stay. Before, the observations were left out. A
  feature you name is always read. The notes name what was left out.
- **A feature with one value in every cell no longer stops the report** or changes how the populations are read, with
  `normalize="control_mean"` or several controls. A readout without any variation is still refused.
- In the populations, a repeat in which every cell of both sides is in the group counts as no change. A group found in one
  image only is marked.
- Empty fields after a pilot no longer count as gained precision. The fingerprint is ✅ only when every well was judged.
- Two-group splits of a feature are read on its own scale, the log for positive features. Every fingerprint criterion is
  judged on the same random halves, so errors and verdicts of the second and later criteria change. Tied neighbours no longer
  depend on the row order.
- **Figures** show every observation with the median and quartiles, no 95% interval. `plots` and `plots_of_data` have no `summary`, `confidence` or `n_boot`.
- **Columns:** the contrast table has `small` and `beyond` in place of `too_small`; `feature_discovery.csv` has `fields_sd`
  in place of `family_sd`, and `median_change`; `<feature>_repeats.csv` has `median`, `quartile_low` and `quartile_high`.
- **A report uses several processors by default**, all but one at most (`n_jobs = 0`), and one process for a small table: fewer
  than 10,000 values, or 30,000 on Windows. `n_jobs=1` gives the former behaviour. The results are the same.
- **Faster, with the same results:** reports on many features, wide tables or many cells, `optimise`, the benchmarks and the
  maps.
- A positive control is answered by the features first; the check for new kinds of cells comes after, marked exploratory.
- A table that mixes several stain settings of RGB images is refused: keep the rows of one setting.
- The resampling stopping rules need at least 100 resamples.
- `embed` and `distribution_contrast` refuse one string as `features`: give a list.
- `morphocoverage check` prints text on a terminal and JSON when piped. It says when a condition has fewer than 5 fields in a
  biological repeat, and lists the settings left at their default. `--set` refuses a key given twice.
- Saving settings refuses an unknown name, as loading does.
- **A feature with negative values (a deep feature, a signed speed) has its Cohen's d and exploratory p calculated on its raw
  values**, as its paired test already was. Before, its values were divided by the control mean when that mean was positive,
  which changed d. The numbers of such features change; the others do not.
- **The text for a figure legend is written as in a manuscript**, in full sentences, and is at the end of the figure's own
  legend. A figure without a comparison and an unpaired design have theirs too; of more than 6 conditions, n is given as a range.
- **One row of buttons under every figure** saves it (PDF, PNG) and its data; the page no longer shows each figure twice.
- The table with the results of one feature is in Details.
- **The PDF and PNG figures are made for a page of a paper**: the panels with d and p stand side by side, the plot and the maps are
  smaller, at 300 dpi, and the words under the figure are left to the page. The static figures of `plots` have the same layout.
- "In short" marks each "yes" with a green tick, and "Would I see a known effect?" has its mark again.
- "How should I plan the next experiment?" says that small differences are found less often than the 4 in 5 planned, about 6 in 10, and that an idea from
  these repeats is to be tested on new repeats only.
- "Are there distinct groups of cells?": a group stands clearly apart when 96% or more of its cells' nearest neighbours are in it (before, 91%). Features that repeat one another gave clear groups in data without any. No group, share or p changes; a real group that overlaps the rest is still listed, but less often called clear.
- The words of "Did I image enough?", "Would I see a known effect?" and the glossary: "not known" is no longer said beside "0 of n", the number of fields needed is said as needed, a report without a control asks how precise each mean is and has a badge, no code name is shown, and each glossary entry says what is calculated ("Fingerprint" is new).
- The simulation that follows the report's advice against a known truth was run again on 0.5.0a5 (`docs/developer/proposals/does-the-advice-hold.md`): with the repeats advised, a true difference is now found in 84 of 100 new experiments, not in 51. No result of the program changes.

### Fixed

- "In short", "Did I image enough?", "What to add" and "Next experiment" take each number from one place: with 4 or 5 repeats no section asks for "at least 3 in all", and a number of fields that is met gives the number needed, not the number that you have.
- One well for a condition is said beside "Yes" in "Did I image enough?", and 2 wells are advised in "Next experiment" too.
- More repeats never read as a weaker answer: "Even with 12 repeats, no more reproducible results are expected."
- An embedding with 1 repeat says which fields and wells are missing.
- A change that rounds to ×1.00 is shown with three decimals, and the legend explains × and +/-.
- The number of fields or repeats advised for several features says for how many of them it is not
  enough or not known.
- The heatmap's legend no longer describes a comparison inside each repeat when no repeat holds both
  conditions. The warning of very small repeats is said once in Details.
- The report prints a sentence about a figure, a table or a button only where that item is drawn: no "The curve shows…" without a curve, no "The first table lists…" without a table, no "Highlight" without its menu.
- The groups of cells: the front table marks the groups that are all in one image and says that P1 is the rest and not a group; "one cell can be in more than one group" is printed only with several feature tables; a share of 1e-14% reads 0%.
- "In short" repeats the warning on conditions with fewer cells for each field than the control.
- The glossary has no internal notes, and explains the likely range, log ratios, own controls, explainable features, DINOv2, HDBSCAN, the Jaccard index and the shape features.
- Figures: the toolbar stands beside the plot; long names of repeats, arrows and axes are shortened to what differs or wrapped; every panel has its row names; the rings of the groups are off until the reader asks for them; numbers are white on strong colours; the curves reach the advised number of fields and their axis has a title.
- What is wider than the page says that it scrolls sideways, and long file names wrap.
- Two condition colours that were close to others are now dark red and light blue.
- "Did I image enough?" and "Next experiment" count the same repeats: those that can be judged.
- A group of cells is planned for only when it has a rule, and the clearest group with one is taken. The page is written when a group's rule cannot be read without repeats.
- A table without fields says again how to name its field, well or animal column.
- **No false alarm of copied data with one or two features.** An area in whole pixels and the diameter calculated from it can
  be equal in two cells by chance. With fewer than 3 continuous features, equal cells count as copies only when they are
  half of a field or a run in the same order.
- **The columns that nothing uses are named**, in `check`, in the text report and under "About the input" on the page: for
  example `saturated` or `loading_control`. Every row still counts.
- **Several lanes for one condition and repeat** give a warning of their own, in `check` and in the report: number the readings
  of one sample in a column `technical_repeat` to use their mean. Before, `check` asked for a list of fields, and the report
  said "no warning".
- **"Are there distinct groups?"**: the table and the Details name the same conditions, the most different one and every one
  with p ≤ 0.05, and the repeat that the shares come from.
- A feature table kept in a folder of its own inside a program's output (`objects/cells.parquet`) brings what
  preprocessing found in the images, as a table beside the record does. Before, the report said that preprocessing was not run.
- Blots: the report no longer speaks of a microscope, stage positions, an acquisition order or "one lane per lane". The warning on a small control that several conditions share says in one sentence that they are compared with the same control lane of each repeat. A table of cells without fields keeps every note. The PDF and PNG figures leave out the two empty heatmaps, so their letters are those of the page. The page writes the name of the repeat above each point.
- "Which conditions are more similar to each other?" says that a small p does not show the same difference in each repeat. A square without a test has a "–", and "closest" and "furthest" name the pairs that share a repeat.
- "?" for a repeat has the direction of its difference (?↑, ?↓), and a reproducible result that no repeat shows alone says "Together, the repeats agree".
- When more repeats are not expected to add a reproducible result, "Next experiment" says so.
- p-values of 0.001 or less are always written "≤ 0.001": 0.001 is the smallest that 999 shuffles can give, and "< 0.001" beside it read as a stronger result.
- The Details of "Would I see a known effect?" say that the check of new kinds asks another question.
- `check` counts the rows from 1, and names the values of exactly 0 in a table of blots.
- Report, "Do the features differ between conditions?": a difference is reproducible across repeats when the paired
  test and the cell-level screen both give p ≤ 0.05, everywhere. The text report's reading and
  the plan of the next experiment used the paired test alone, so one report could call the same
  feature reproducible and not reproducible; a report of one feature did the same on its page. When
  only the paired test passes, the reading now says "p ≤ 0.05, but not a candidate" and why.
- The report: the feature said to need the most fields is the one with the largest
  number in the report's own table; when no well holds enough fields to judge its own mean, it
  says so and how many fields that takes, instead of "met for none of the features".
- Report: no number of fields beyond 4 times those acquired is printed for "4 of 5" either, in
  the table, the comparisons, the headline and the page.
- Report, "Do the features differ between conditions?": the reason for no test within a repeat gives the true
  numbers of wells a side, and "enough" of each well is told apart from that of the comparisons.
- Report page: long file names wrap in "Fields to check"; the badge above it agrees with the
  text; the error of the mean is said with the same measure everywhere, and beside the 5% rule
  it is said that the rule uses the upper limit of the error.
- **A group's rule is applied to the values it was fitted on.** With normalised values, the shares of cells and fields in
  "Plan the next experiment", and the code to label the cells, could be wrong. The code also writes thresholds in full.
- **Two different stains are no longer compared when the channel order differs between images:** `planes_as_features` can
  split by `channel_id`, and a split by channel number is refused when one number is several channels.
- Windows with Python 3.13 or 3.14: unchanged tables are read again; they were refused with "changed while it was read".
- A feature table with several controls and their conditions is checked and run; it was refused. A condition listed under none of
  them is named as described, not compared.
- **Values that change in special cases:** the smallest possible p with more than 16 repeats, energy distance and MMD of
  very large groups, the p-values of the clustering test, a condition whose values are all equal (no longer "differs in
  spread"), conditions named by numbers beside text, and names such as `1` and `"1"`, which are never merged. A control group
  that spans several repeats gives each repeat its own mean. `sign_flip_test` of an empty list returns NaN, not p = 0.
- "Whole fields took", the fields to image for a number of cells, counts the fields of wells without any cell.
- A green mark no longer hides what was not judged: the answers say which wells, features or repeats could not be assessed.
- `html_report` no longer stops when fewer than 3 features vary: the page has no maps and says why. It refuses tables other than
  those the report was run on: after reading a table again, run `report()` again.
- Names that hold HTML are shown as text. Features whose names give one file name get two files.
- Out-of-memory and index errors: the covariance rules on wide tables, and `optimise` on a condition with cells in only one
  or two fields.
- **Live:** a corrected field is no longer lost, a changed value of a field already judged is refused, notes of several lines
  are read, a manifest line cut short is named, and any column can be `fov_col`.
- The guided session keeps a phenotype column out of the features, and asks for the conditions of each control instead of
  guessing them from names.
- The benchmark scores a rule on every run, and refuses missing evidence and mixed runs.
- A stopped run leaves the earlier page and zip whole. CSV files have the same line ends on every system. On Windows,
  `print(check.summary())` works when the output goes to a file.
- Slices saved as separate files (`f1_z00`, `f1_z01`) give a warning also when their names are the `position_id`. A feature
  output of a time series is refused with the reason.
- A CSV with `;` between its columns is refused with how to save it.
- The example notebook starts in a fresh environment.
- Many sentences of the report that were untrue, unclear or contradicted each other.
- Report page: clearer and more exact sentences on the dataset, the fields, the maps and the groups.
  The legend of the closest neighbours gives the number of neighbours that was used, a UMAP of a
  sample says so, “new kinds” is “Not known” when no group had enough fields, and the badge of a
  positive control seen in too few repeats is “Not known”. No value and no CSV file changed.
- 220 reports of our test data sets were read again and the page, its legends and its figures corrected: every
  mark of the heatmaps is drawn; a figure legend names only the panels, repeats and marks that its
  figure shows; a condition has one colour in every figure; "Did I image enough?" says "No" when
  no result has enough fields, and says what could not be judged; designs with different donors
  are never called reproducible; advice shared by several results is said once; a table with one
  row per field is described in fields. No statistic changed.
- With different donors in each condition, `results_and_advice.csv` no longer says `reproducible`: its `result` is
  `differs between these biological repeats` or `not shown to differ`.
- The figures and their legends say all that they show: a distance calculated through the control has its † in the PNG, the PDF and
  the figure legend, green is explained, and a heatmap legend names only the marks drawn and gives the right reason when
  no test was made across repeats.

### Removed

- The columns with a corrected p (`q_...`, `q`, `repeats_needed_all`) of the result tables: they held the p itself since p-values are no longer corrected. The ranking and `heatmap_d.csv` give `p_cells` and `p_paired` in their place.
- `Setup.experiment`, its question in the guided session and the setting `[entry.experiment]`: they only chose which tests were corrected together.
- **The setting names of 0.3 and earlier are no longer explained:** a key under `[common]` or `[table]` is refused as
  unknown, and an output of 0.3 cannot be given as settings. Write a new file with `morphocoverage settings -o FILE`.
- Public names that nothing used: `transforms.ColumnWeights`, `calibration.pool_calibration`,
  `workflows.benchmarks.grid_warnings` (use `Benchmark.summary`), `strategies.scalar_precision.required_fovs`,
  `statistics.first_detection_fovs` (use `fovs_to_detect(..., 1)`), `StrategyResult.runtime_seconds` (use
  `compute_seconds`), `integrity.CHECKS`, `metadata.OPTIONAL_GROUP_COLUMNS`, `retrospective.report.SHORT_QUESTIONS`, the
  benchmark scores `FrechetError`, `EnergyError` and `MMDError`, `distances.frechet_distance` and `distances.mmd_squared`.
- The module `moved_settings`, and `tools/compare_statistics_0_2_0.py` with its records.

## 0.4.0 - 2026-12-22

A test for conditions imaged in different biological repeats, scores for parameter searches, and
one entry shared with the other MorphoBricks packages. Settings files must be updated. When the
biological repeats pair a condition with its control, every test, p-value and effect size that
compares conditions is that of 0.3.0.

### What to do when updating

- **Install into a new environment, or let pip update NumPy**: NumPy 2.0 or later is now needed
  (1.24 before).
- **Move your settings under `[entry]`**: put every line of `[common]` and `[table]` there,
  unchanged (`[table.columns]` becomes `[entry.columns]`; `--set common.aim=...` becomes
  `--set entry.aim=...`). An old file is refused, with the line to write for each key.
- **Give a new output folder**: an output written by 0.3.0 is never reused or overwritten.
- **Different patients per condition?** Declare `design = "unpaired"` under `[entry]`, or
  `Setup(design="unpaired")`, to have the biological repeats compared.
- **Wells of 4 to 8 fields?** Read the acquisition-order caution of an earlier report again.

### Results that change for the same tables

- **The acquisition-order caution, for wells of 4 to 8 fields.** Its p-value is now exact; the
  approximation used before was far too small for few fields, and flagged 8.3% of random wells of 4
  or 5 fields at 5%. At least 5 fields are needed to raise the caution (4 before), and with fewer the
  report says "not enough fields to assess". Most cautions on such wells therefore disappear.
  Question 2's ⚠️ follows the caution. No stopping rule changes its decision.
- **The same caution at any number of fields, when only one of its two tests can run** (fewer than 5
  fields with a stage position, or an order that is constant or missing): the test that runs keeps
  the whole 5%, so a caution can newly appear.
- **Tables where no biological repeat holds both a condition and its control.** The report now runs
  the exploratory screen, which describes these data and confirms nothing; before, it compared
  nothing. Question 2 then compares over the whole table, question 6 weighs the fields on the overall
  mean, and the figures no longer give a Cohen's d between conditions of different repeats.
- **The fields question 6 lists for influence, when a condition is paired with its control in one
  biological repeat.** That condition's fields are no longer judged, since there is no result across
  repeats to sway; the report names the condition. Question 6 then reads ⚠️ instead of ✅, also when
  the whole experiment has one paired repeat, as in a pilot.
- **"Influence checked" in question 6** is said only when at least one group could be tested; with
  fewer than 4 fields in every group it now reads "not checked".
- **Question 6 turns from ✅ to ⚠️ when a group has no control, or no condition, beside it in its
  biological repeat**: influence could not be judged there, and the report names the group.
- **The number of fields another order would have saved** is counted from the order you recorded.
  Before, it was the gap between the slowest and the fastest of all orders, so it could be too large.
- **The count of fields without observations is blank, not 0, when no FOV table is given** to
  `dataset_overview`: it cannot be known from the observations alone.
- **`dataset_overview` lists only the groups you acquired**, also when the condition or repeat columns
  are categorical. With pandas 2, combinations of labels that were never acquired appeared as rows of
  0 fields.
- **`n_jobs=-1` uses the CPUs the process may run on**, not all those of the machine. Results do not
  depend on it.

### Refusals that change

- **Refused now**: settings in `[common]` or `[table]`; a group column that has the name of a result
  column (`objects`, `empty_fields`, `fovs_from_observations`, `acquisition_scope`, ...), whose labels
  were overwritten; a column named `repeat_folder` in tables that pair nothing; an input file
  replaced by a named pipe after its check (the entry waited forever).
- **Accepted now**: a report on tables with repeated row labels, or whose biological repeats are
  dates (its page stopped when it listed a field); `sufficiency_report` without a FOV table; a
  direct analysis of an observation table without the condition column, when one repeat name belongs
  to several repeat groups; Parquet everywhere, since `pyarrow` is always installed.
- **Other words, same refusal**: an output folder inside the feature output "is inside the run
  folder"; the advice for observations of a field missing from the FOV table names both remedies.
- **Running the entry from a source tree that is not installed** raises `PackageNotFoundError`.

### Added

- **The unpaired design**: for conditions that come from different patients or animals, question 9
  opens with Welch's t-test on the biological-repeat means, with the fold change and its 95%
  interval. It needs 3 biological repeats a side and the `repeat_group` column. More cells or fields
  of one patient never count as more repeats. The default stays `"paired"`. From Python:
  `morphocoverage.sampling_unit.unpaired_contrast`. The figure does not draw the interval yet, and
  the plan does not give the test's power.
- **`score_parameter_trial`**: one number for how well a segmentation or feature-extraction setting
  separates the conditions within the biological repeats, to compare the trials of a parameter
  search (`neighbour`, `energy` or `whole_table`). It names the repeats it left out; a trial that
  lost a field, or has nothing to compare, gets a status and no score.
- **`max_over_trials_reference`**: the best trial of a search against the best score of the same
  search with the conditions shuffled within each repeat, so that the best of many trials is not
  read as an effect. Both are in `morphocoverage.sampling_unit`; see
  [parameter-search scores](docs/advanced/optimise/parameter_search_scores.md).
- **`test_across_repeats`**, a last column of `tests_cell_level.csv` and `heatmap_d.csv` when no
  paired test was run, says which test was, so `False` is not read as a negative test.
- **`fovs_from_observations` and `acquisition_scope`**, the last columns of the tables that count
  fields without observations, say what a blank count means.

### Changed

- **One entry code for all MorphoBricks packages**: MorphoCoverage now installs
  `morphobricks-preprocessing` v0.11.3 and uses its run record and output checks. It is required by
  its commit, as in the other packages, so that pip can install them together.
- **For scripts that read `morphobricks_entry.json`**: the settings are recorded under
  `settings.entry` (`settings.common` before), and the number of threads under `brick.threads`
  (`execution.threads` before).
- **An output written by an editable install** warns that it will never be reused.
- **The report says when a feature's cell-level screen and its repeat means point in opposite
  directions**, for example when one repeat holds most of the cells (also in `evidence_note` of
  `feature_discovery.csv`).
- **The report says when several folders belong to one individual** and are not independent.
- **The report names an unpaired design** and says what may be reported from it.
- **A missing condition or biological repeat column** is said to be read as one level, so that no row
  reads as a replicate; an embedding-only report's text says this too, and how the folders were
  paired.
- **The column-name check is faster**, which halves the time of a trial of a parameter search.

### Fixed

- **Maps of a second feature table drew each observation several times**, in the colours of other
  rows, when row labels repeated.
- **A report's page no longer lists files an earlier report left in the same folder.** Those files
  are not deleted, and `zip_results` without `since` still includes them.
- **Worker processes no longer change the environment variables of your session** beyond their own
  start.
- **Warnings of other libraries are no longer hidden** by the design scan, or reported by
  `check_tables` as planes counted as fields.
- **An unreadable `morphobricks_entry.json` in a feature output is recorded as unreadable**, not as
  absent.
- **Coded refusals and a described `Setup` can be sent to worker processes** without losing their
  code or fields.
- **The example notebook installs one fixed commit on Colab**, not whatever `main` holds.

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
