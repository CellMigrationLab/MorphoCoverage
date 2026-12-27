- **When updating:** outputs of 0.4.0 are not reused, so give a new output folder; answers saved by the guided session are
  asked again. Compare numbers with an older report only after running both on this version.
- Requires morphobricks-preprocessing 0.12.0. Python 3.11 to 3.14 is supported.
- **"Did I image enough?" is now "Did I sample enough?", and answers from the interval.** A comparison is enough when the
  95% interval of d excludes 0, or lies between -0.2 and +0.2 ("any difference is small (below 0.2 SD)"). Everything else is
  "not settled". With several cells per field, the interval is widened for few fields: without any difference it now says
  "shown" in 4 to 7% of simulated comparisons with 5 fields a side, before in 10 to 12%. A signal seen in one field only is
  no longer "shown". The fields needed are given as two rounded ranges, and count sides of unequal size.
- **No rule of a live session says "enough" before 5 fields**, unless you change `[stopping] min_fovs`. The precision of
  each well's mean is answered per field and needs 6 fields with cells, also in `optimise` and `benchmark`. "The rule needs
  about N fields in all" is given from 5 fields with cells on, and counts fields without cells.
- **The exploratory test needs at least 2 values in a typical repeat and 5 in total**, for the condition and for its
  control. Below that, the reproducibility test decides alone from 3 biological repeats; before, such a feature was
  "not a candidate".
- **Features reproducible across repeats come first in the ranking**, named with a condition where they are.
- **What the cell-level test says.** It compares the cells themselves; it does not show that the difference is reproducible.
  A difference that is not reproducible reads "not shown yet with 3 repeats" and "This is not evidence of no effect". Image
  patches and tiles are called pieces of the images, not individuals.
- **A feature with no value for more than 1% of the observations** is left out of the maps, the populations, the separation,
  the unusual observations and the whole-table tests, and the observations stay. Before, the observations were left out. A
  feature you name is always read. The notes name what was left out.
- **A feature with one value in every cell no longer stops the report** or changes how the populations are read, with
  `normalize="control_mean"` or several controls. A readout without any variation is still refused.
- In the populations, a repeat in which every cell of both sides is in the group counts as no change. A group found in one
  image only is "not a result".
- The plan of the next experiment corrects over the declared experiment, as the test does, and gives the repeats needed for
  one feature and for all together.
- Empty fields after a pilot no longer count as gained precision. The fingerprint is ✅ only when every well was judged.
- Two-group splits of a feature are read on its own scale, the log for positive features. Every fingerprint criterion is
  judged on the same random halves, so errors and verdicts of the second and later criteria change. Tied neighbours no longer
  depend on the row order.
- **Figures** show every observation with the median and quartiles, no 95% interval; panel B is the paired t-test on the
  repeat means and panel C the cell-level test. `plots` and `plots_of_data` have no `summary`, `confidence` or `n_boot`.
- **Columns:** the contrast table has `small` and `beyond` in place of `too_small`; `feature_discovery.csv` has `fields_sd`
  in place of `family_sd`, and `median_change`; `<feature>_repeats.csv` has `median`, `quartile_low` and `quartile_high`.
- **A report uses several processors by default**, all but one at most (`n_jobs = 0`), and one process for a small table: fewer
  than 10,000 values, or 30,000 on Windows. `n_jobs=1` gives the former behaviour. The results are the same.
- **Faster, with the same results:** reports on many features, wide tables or many cells, `optimise`, the benchmarks and the
  maps.
- A positive control is answered by the features first; the check for new kinds of cells comes after, marked exploratory.
  When most of the very small objects have no nucleus, the report opens with "Look at the masks first".
- A table that mixes several stain settings of RGB images is refused: keep the rows of one setting.
- The resampling stopping rules need at least 100 resamples.
- `embed` and `distribution_contrast` refuse one string as `features`: give a list.
- `morphocoverage check` prints text on a terminal and JSON when piped. It says when a condition has fewer than 5 fields in a
  biological repeat, and lists the settings left at their default. `--set` refuses a key given twice.
- Saving settings refuses an unknown name, as loading does.
