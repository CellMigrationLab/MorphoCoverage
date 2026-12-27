- **A group's rule is applied to the values it was fitted on.** With normalised values, the shares of cells and fields in
  "Plan the next experiment", and the code to label the cells, could be wrong. The code also writes thresholds in full.
- **Two different stains are no longer compared when the channel order differs between images:** `planes_as_features` can
  split by `channel_id`, and a split by channel number is refused when one number is several channels.
- Windows with Python 3.13 or 3.14: unchanged tables are read again; they were refused with "changed while it was read".
- A feature table with several controls and their conditions is checked and run; it was refused. A condition listed under none of
  them is named as described, not compared.
- **Values that change in special cases:** the smallest possible p with more than 16 repeats, energy distance and MMD of
  very large groups, the q-values of the clustering test, a condition whose values are all equal (no longer "differs in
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
