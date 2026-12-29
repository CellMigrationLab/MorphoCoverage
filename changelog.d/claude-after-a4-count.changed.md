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
- "Do some fields hold a new kind of cell?" is in the report only when asked for: `new_kinds = true` under `[entry]`, or `Setup(new_kinds=True)`. A positive control no longer adds it.
