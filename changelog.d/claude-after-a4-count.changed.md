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
