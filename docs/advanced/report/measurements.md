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
| `replicates` | every row is itself one independent replicate; no `repeat` | Welch's t-test on the rows |

`replicates` is only right when the rows share nothing. Several cells of one mouse, or several
mice of one cage, are not independent replicates: name what they share as `repeat`.

Cells, nuclei and objects are never replicates of an experiment. Declared as `replicates`, they
are plotted and described, but `tests` gives no p and no interval, with the status "not tested: no
biological repeats declared"; the test on the cells is in `row_tests`, as exploratory. Whether a
difference is reproducible can only be shown with biological repeats.

## Read the result

- Every test needs at least 3 replicates on each side; below that, `status` says so and only the
  effect is given.
- `effect` is a fold change when every value of the feature is positive, else a difference of
  means. Declare it with `scales={"score": "difference"}`.
- `q` is adjusted over every feature and condition of the table (Benjamini-Hochberg). The matrix
  under a figure adjusts over that figure's pairs only, so its values differ.
- `row_tests` (paired designs, and cells without repeats) shuffles the labels over the rows, and balances the repeats when
  they hold different numbers. It counts every row as a replicate: it finds candidates, and does
  not show that an effect repeats.
- `normalize_measurements(mice, "vehicle")` divides each value by the control mean, of the same
  repeat when the design is paired.

`mice.common` holds the column arguments for the package's other functions, for example
`embed(mice.objects, mice.fovs, features=mice.features, **mice.common)`.

Whether enough fields were imaged, the stopping rules and the live session need the
[microscopy tables](../../common/data_format.md).
