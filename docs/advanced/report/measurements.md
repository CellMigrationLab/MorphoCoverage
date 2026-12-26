# Tables without fields of view

MorphoCoverage's questions about sampling need fields of view. A table without them (mice
weighed, wells read, samples assayed, or cells whose field was not recorded) can still be
plotted and compared, with `morphocoverage.workflows.measurements`. You say what one row is and
how the rows were replicated; nothing is guessed.

```python
import pandas as pd
from morphocoverage.workflows.measurements import (
    compare_measurements, measurement_figures, measurement_tables, normalize_measurements,
)

mice = measurement_tables(
    pd.read_csv("weights.csv"),
    features=["weight", "score"],
    condition="treatment",
    repeat="cohort",
    design="paired",
    unit="mouse",
)
result = compare_measurements(mice, "vehicle")
figures = measurement_figures(mice, control="vehicle", discovery=result.discovery)
result.tests                # the result to report
result.discovery.summary()  # the report's sentences, with the exploratory test on the rows
```

## Choose the design

| Design | Use it when | Test reported |
|---|---|---|
| `paired` | each repeat (day, donor, batch) holds several conditions | paired t-test on the repeat means |
| `unpaired` | each repeat has one condition; repeat 1 of two conditions is two replicates | Welch's t-test on the repeat means |
| `independent` | you declare each row an independent sample, such as a mouse or a well; no `repeat` | Welch's t-test on the rows |
| none (leave `design` out) | no biological repeat is declared, such as the cells of one day | the cell-level comparison: Cohen's d and a randomization test, exploratory |

`independent` is your declaration, whatever the rows are called; the figure's legend says so. For
cells, neurons or patches, give the repeats they come from, or leave the design out. The same goes
for several mice of one cage: name the cage as `repeat`.

With repeats, or without a design, the comparison is the one of the [report](conditions.md), with
the same d, p, q, interval and evidence label (`evidence_level`, `evidence_note`). Without a
declared repeat, the table is read as one biological repeat: the comparison describes the cells
measured, and whether a difference is reproducible needs biological repeats, at least 3.

## Read the result

- The t-tests need at least 3 repeats, or independent samples, on each side; below that,
  `status` says so and only the effect is given.
- With `paired` repeats, a condition that shares no repeat with the control is compared over every
  repeat, as in the report: its row says `test` "randomization test on Cohen's d" and is
  exploratory. The difference between the repeats is part of these numbers.
  Beside conditions that are paired, such a row has d, p and q but no `effect`, as in the report.
- A feature without a value in a condition keeps its row; `status` says why it has no p.
- `effect` is a fold change when every value of the feature is positive, else a difference of
  means. Declare it in `measurement_tables` with `scales={"score": "difference"}`; the table and
  the figure then both use it.
- `q` is adjusted as in the report, over every feature and condition compared with the same
  control in the same repeats (Benjamini-Hochberg); for `independent`, over the whole table. The
  cell-level matrix under a figure adjusts over that figure's pairs only, so its values differ;
  the paired matrix shows the `q` of `result.tests` when `measurement_figures` is given
  `result.discovery`, else p alone.
- `result.discovery.tests` also holds the exploratory test on the rows (`p_cells`, `q_cells`). It
  finds candidates; it does not show that an effect repeats: the mice of one repeat share that
  repeat's conditions. `independent` has no such test.
- `normalize_measurements(mice, "vehicle")` divides each value by the control mean, of the same
  repeat when the design is paired.

`mice.common` holds the column arguments for the package's other functions, for example
`embed(mice.objects, mice.fovs, features=mice.features, **mice.common)`.

`plots_embedding.embedding_figures(embedding, groups=populations.labels)` colours the PCA and the
UMAP by group, with `populations` from
`sampling_unit.find_populations(mice.objects, mice.fovs, features=mice.features, **mice.common)`.

For the whole report of such a table, see
[Tables without a field of view](../../common/data_format.md#tables-without-a-field-of-view).
Whether enough was sampled, the stopping rules and the live session need the
[microscopy tables](../../common/data_format.md).
