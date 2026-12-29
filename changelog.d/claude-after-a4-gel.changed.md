- **Western blots: the optional column `gel` is read.** Before, a drug that does nothing was called "reproducible" when
  its gel had no control lane. Now, when no gel of a repeat holds both a condition and its control, the data check warns
  and names the repeats, and the difference is never called reproducible. Every value, change and p stays. Without the
  column, the page says that it assumes a control lane on each gel. Tables of cells or fields are read as before.
- **Two proteins in one column of a blot table** (a column `protein`, `antibody` or `target`) give a warning: their values
  are averaged now, and each protein needs its own column.
- **Bands marked as saturated** (a true/false column `saturated`) are named in a warning; their values stay in the test.
