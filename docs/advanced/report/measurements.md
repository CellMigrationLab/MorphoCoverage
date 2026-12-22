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
figures = measurement_figures(mice, control="vehicle")
result = compare_measurements(mice, "vehicle")
result.tests      # the result to report
result.row_tests  # exploratory
```

## Choose the design

| Design | Use it when | Test reported |
|---|---|---|
| `paired` | each repeat (day, donor, batch) holds several conditions | paired t-test on the repeat means |
| `unpaired` | each repeat has one condition; repeat 1 of two conditions is two replicates | Welch's t-test on the repeat means |
| `independent` | you declare each row an independent sample, such as a mouse or a well; no `repeat` | Welch's t-test on the rows |
| none (leave `design` out) | no biological repeat is declared, such as the cells of one day | the cell-level comparison: Cohen's d and a randomization test, exploratory |

Rows measured inside an image (cells, neurons, patches) are never declared `independent`: give the
repeats they come from, or leave the design out. The same goes for several mice of one cage: name
the cage as `repeat`.

Without a declared repeat, the table is read as MorphoCoverage reads any table without a repeat
column: as one biological repeat. The comparison is the one of the report (`feature_discovery`),
with the same d, p and q. It describes the cells measured; whether a difference is reproducible
needs biological repeats, at least 3. `tests` then also holds `evidence_level` and
`evidence_note`, and `result.discovery.summary()` gives the report's sentences.

## Read the result

- The t-tests need at least 3 repeats, or independent samples, on each side; below that,
  `status` says so and only the effect is given.
- `effect` is a fold change when every value of the feature is positive, else a difference of
  means. Declare it with `scales={"score": "difference"}`.
- `q` is adjusted over every feature and condition of the table (Benjamini-Hochberg). The matrix
  under a figure adjusts over that figure's pairs only, so its values differ.
- `row_tests` (paired designs) shuffles the labels over the rows, and balances the repeats when
  they hold different numbers. It counts every row as a replicate: it finds candidates, and does
  not show that an effect repeats.
- `normalize_measurements(mice, "vehicle")` divides each value by the control mean, of the same
  repeat when the design is paired.

`mice.common` holds the column arguments for the package's other functions, for example
`embed(mice.objects, mice.fovs, features=mice.features, **mice.common)`.

Whether enough fields were imaged, the stopping rules and the live session need the
[microscopy tables](../../common/data_format.md).
