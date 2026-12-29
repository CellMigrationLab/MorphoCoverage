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
