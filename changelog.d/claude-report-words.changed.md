- The report page says what a difference that is not reproducible is (owner, 25 December 2026):
  "not shown yet with 3 repeats", its largest change with its direction, and "This is not evidence
  of no effect"; the chip reads "Not shown across repeats" instead of "No consistent difference".
- "Shown" reads "yes, in these wells", and once under the table that other wells of the same
  conditions may differ. Where the wells differ too much to tell, the advice is more wells in the
  same repeat (more biological repeats answer another question); from |d| 0.2 on a difference is
  "not settled", never "too small", and below 0.1 "very small".
- The chance of p ≤ 0.05 without an effect reads "at least 5%", since differences between fields are
  not counted in it, and stands beside the candidates of a single repeat. "Never" in the fields
  needed reads "not within the 7 fields imaged".
- The feature figures show every observation, the median and the middle half of the observations
  (quartiles), no 95% interval; under each condition the number of cells, fields and repeats, and
  on the axis the unit the feature output gives. The panels are in another order: B the paired
  t-test on the repeat means, C the cell-level test. Panel B shows the adjusted p of the report's
  table, for comparisons with the control only.
- `plots`, `plots_of_data` and `measurement_figures` have no `summary`, `confidence` or `n_boot`;
  `<feature>_repeats.csv` holds `median`, `quartile_low` and `quartile_high`, and `q_paired` in
  `<feature>_pairs.csv` is the report's, empty for a pair of two treatments. No p value of a
  report's table and no verdict changes.
