# Figures: every observation a point, the median and the quartiles

The figures show every observation, grouped by condition and biological repeat, with
each repeat's median and the range that holds the middle half of the observations. This page
is `plots`, the figures of the HTML page, and the data each figure carries. The PCA and
UMAP are in [Feature tables and maps](feature_tables_and_maps.md).

## `plots`

```python
from morphocoverage.workflows import plots

figures = plots(objects, fovs, setup, folder="figures")   # the readout by default
figures = plots(objects, fovs, setup, features=["YAPTAZ_Ratio", "Nuclei_Area"])
```

PlotsOfData-style figures (`morphocoverage.plots`), one per feature:
within each condition the biological repeats sit side by side (the `biological_repeat`
column, or the canonical `repeat_group` when the analysis groups name it, as MorphoFeature's
`("condition", "repeat_group")` do: the repeats are then labelled by their repeat groups,
never by folder label, and the pairwise matrix pairs them by repeat group; `group_cols`
naming both columns are refused, since a figure has one repeat level), labelled above their
cluster, so that a difference between
conditions can be read against the spread between repeats; each condition is
only as wide as the repeats it holds, so repeats imaged for other conditions
take no room. The figure's title is the feature; what it shows is its legend, at
the bottom. Under the plot (panel A), with two or more conditions, the matrices of
every pair of conditions, as Plot&Stats draws them (`plots(..., pairwise=False)`
leaves them out), side by side when the figure is wide enough, else one under the
other, the legend then lettered (A) to (C), the repeats before the observations (owner, 25
December 2026). Panel B: the paired t-test on the repeats' means, its uncorrected p
(`p_paired`) below the diagonal and above it `q_paired`, the adjusted p of the report's table
across repeats, for each condition against its control: one comparison has one adjusted p. An
empty square has none: a pair of two treatments, or a figure drawn without the report
(`ranking=result.discovery`, or with one feature `ranking=result.results["contrast"]`). The
test needs 3 repeats that imaged both: "–" with fewer, "=" not assessed when the difference is
the same in every repeat imaged both, so the test has no variance to test with, never read as
not significant (#90). Panel C: Cohen's d on the observations below the diagonal, the row's
condition minus the column's (signed, blue lower, red higher), and above it the randomization
test on d (the condition labels shuffled over every observation of the two conditions, pooled
over the repeats, 1999 shuffles seeded from `random_state`), Benjamini-Hochberg corrected over
the pairs of the figure (q, green and bold at 0.05). It compares the observations themselves; it
does not show that the difference is reproducible. When the repeats differ it passes more often
than 5% without an effect. A pair imaged in different repeats is marked †, since the
difference between batches is in it; when no condition shares a repeat with its control
(an unpaired design, “Do the conditions differ?” "nothing compared"), such pairs are left out of the
matrix and of `<feature>_pairs.csv` instead, and with no pair left the figure has no
panels B and C and no pairs table (`plots_pairwise.pairwise_contrasts` gives
the table, and each figure carries it as `figure.pairwise`). Every object is a
jittered point in its condition's colour (the HTML report's colours), shaped by
technical repeat (`technical_col`, by default
the MorphoBricks `technical_repeat` column; another column, such as a `well`
group column, is used only when named, `plots(..., technical_col="well")`,
and an analysis-group column the figure does not place raises: a well is a
technical repeat, never a biological one), and each
biological repeat has its median (a thick line) and the range that holds the middle half of
its observations, the quartiles (a thin line). They show how the observations spread, not how
sure the median is, and the legend says so: no box and no 95% interval is drawn, since with 2 or
3 wells no interval is reliable (owner, 25 December 2026). Under each condition's name is its n:
the observations drawn, the fields imaged (left out when each holds one observation) and the
biological repeats. The value axis names the unit where the feature output gives it ("Nuclei
area (µm²)" for `Nuclei__area`); the title keeps the feature's own name. More than 12 conditions
are split over several figures, more than 8 biological repeats are pooled
into one cluster per condition and the legend says so, more than 8
technical repeats are drawn as small dots with a note, and more than 24 features
raise so that you choose; all four are arguments (`max_conditions`,
`max_repeats`, `max_technical`, `max_features`), and `max_technical` above 8,
the shapes that can be told apart, raises. The features must be
declared in the setup, and the plots use the same normalised values as the
report when `normalize` is set; the value axis then says "relative to
control" (`plots_of_data(..., value_note=...)` adds any such note). With `folder`, each figure is saved as a PNG.
Without `features`, the readout is plotted; given the report's
discovery (`plots(objects, fovs, setup, ranking=result.discovery)`), the five
best-ranked features are plotted instead (`top=`): those that pass the cell-level
gate, those reproducible across repeats first, then the largest |d|, as [“Do the conditions differ?”](conditions.md#many-features) describes, the readout among them
only when it ranks (and alone when none does: the report is neutral) (`ranking=result.ranking`
takes the ranking over whole technical repeats instead).

## Raw values, and the report's result beside them

Panel C always uses the values the plot draws, and says so: "statistics on raw values", or "on
normalised values". Panel B compares the log ratios of the repeat means when every value of
the feature is positive. Dividing a repeat by its control does not change those ratios, so its p is the same
in both views, and the panel says so; otherwise it compares the differences of the values
drawn. For the share of a rare state, the plot draws one point per field while panel C uses
the cells. The report's findings do not depend on what is plotted: "Do the conditions differ?" reads each feature normalised to its control
([Normalised values](conditions.md#normalised-values)). So under a plot of **raw** values a
small table gives the report's result for that feature beside them (owner, 2026-12-22):

- one row per condition against its control: Cohen's d and the adjusted p of the exploratory
  screen, the change, and the adjusted p on the repeat means when at least 3 biological repeats
  hold both. With fewer, one sentence says so. Both adjusted p are over every feature and
  condition of the sub-experiment, panel B's are the same, those of panel C over the pairs of the figure only;
- every number is the one of `feature_discovery.csv`, read and not computed again. It differs
  from panel C because the values are normalised, because the p is adjusted over other tests,
  and because the screen draws as many observations from each repeat when the
  repeats are unequal;
- a pair without the control has no such result, so it has no row. With several controls, each
  row names its comparison (`siA vs ctrl`);
- a feature whose control mean is zero, negative or undefined in a repeat cannot be normalised:
  the report then used raw values too, and the table says so with the reason, for the
  conditions concerned. A condition without an exploratory test is named with its reason, and
  no values are given for it;
- with one feature the report makes no such table: a sentence points to its result in "Do the
  conditions differ?".

A plot of normalised values gets the labels only. `figure.report_result` holds the table of a
figure made with `ranking=result.discovery` (`None` without it, or on normalised values). In
`<feature>_pairs.csv` the column `values` says which values each pair was compared on.

## On the page

The feature figures and the PCA and UMAP are interactive, drawn by plotly.js,
which the page carries (about 1.5 MB, MIT licence), so they work offline. A
feature figure shows every observation in its condition's colour, the biological
repeats side by side (each condition only as wide as the repeats it holds), and
each repeat's median and quartiles: the numbers of the static figure; the
technical repeats of a biological repeat differ by shape. With a control
declared, "Raw" and "Normalised" switch the figure between the values as measured
and the values divided by each repeat's control mean (it opens on the values the
setup declares, and the caption and axis say which). Hover a point for its
repeat, technical repeat and field, or a median for its quartiles; zoom by
dragging; "Enlarge" fills the window. Beyond 4000 observations a figure
draws a seeded sample of each cluster, and says so (the summaries and tests use
every observation). Under it, as in Plot&Stats, the matrix of every pair of
conditions in two panels: (B) the paired t-test on the repeats' means, its uncorrected p below
the diagonal and above it the adjusted p of the report's table, against the control only (with 3
repeats that imaged both; it holds its false-positive rate but has little power on three); (C)
Cohen's d below the diagonal (the row's condition minus the column's) and above it the
randomization test on d, every observation of the two conditions shuffled as Plot&Stats does,
Benjamini-Hochberg corrected over the pairs of that figure (a split figure tests its own
conditions). A pair imaged in
different repeats is marked †, since the batch is in its difference
(`plots_pairwise`), and left out when no condition shares a repeat with its control. With several controls the normalised values divide each condition by
its own control, so there only two conditions normalised to the same control are compared:
every other pair is marked ≠, "different references: not compared", with no d and no test,
and the raw values compare it; the legend reads "the pair of a condition and its own control
answers the question" instead of "the row and the column of the control" (owner,
2026-10-05). The words are a legend under the panels, "(A)", "(B)", "(C)",
as in a paper. The static figure (PNG and PDF, for papers) is folded
under each, with the same matrix under the plot.

Up to 12 conditions, every condition, the control included, has a colour of its own (no
grey, hard to see);
past 12, the control and the conditions reproducible across repeats (else the
cell-level screen's best-ranked candidates), at most 11, keep a colour and the
others are grey, which the caption says, and "Find a condition" highlights any
one (each part of a split feature figure colours its own conditions, the control
always blue). Long names are cut with an ellipsis in the matrices, the heatmap
and the legends, whole on hover and in the CSV; the heatmap keeps its cells
readable and scrolls sideways, its rows the conditions when they outnumber the
features.

Every figure carries the data it draws as CSV, beside its PNG and PDF (in
`figures/` and inside the page), to draw it again outside: per
feature figure `<feature>_data.csv` (every observation, raw and normalised, with
its condition, `biological_repeat`, `technical_repeat` and field), `<feature>_repeats.csv`
(each biological repeat's `median`, `quartile_low` and `quartile_high`, under
`biological_repeat`) and `<feature>_pairs.csv` (every pair of
conditions, none imaged in different repeats when nothing is paired, and no file when no
pair is left); for the maps `embedding_<values>.csv` (the PCA and UMAP coordinates
of every point, with its condition, repeat, field and `technical_repeat`, `observation` (its index in the
observation table), `label_id` when the table has one, population and standardised
features) and `pca_loadings_<values>.csv` (with other feature tables
`embedding_<values>_<table>.csv`, the combined space's table named `Combined`), and
`separation.csv` (each space's share of neighbours sharing the condition, per biological
repeat); for the heatmap `heatmap_d.csv`. When the repeats were not paired, `heatmap_d.csv` and
`tests_cell_level.csv` end with `test_across_repeats`, which names the test across repeats and,
when it was not run, why.
