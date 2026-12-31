# Online microscope use

MorphoCoverage can run prospectively without a completed acquisition. This page is the
contract underneath the [live session](live_session.md): read it when you drive
`OnlineSession` from your own acquisition loop, or need to know what one update may hold.

`OnlineSession` receives exactly one newly acquired spatial FOV/position at a
time. It uses the same `SamplingStrategy`, estimators, evidence and decision
policies as retrospective replay.

## Minimal pattern

```python
from morphocoverage import (
    FixedFOVStrategy,
    ObjectiveConfig,
    OnlineSession,
    SamplingObjective,
)

session = OnlineSession(
    strategies=[FixedFOVStrategy(10)],
    feature_cols=["feature_a", "feature_b"],
    objective=ObjectiveConfig(SamplingObjective.POPULATION),
    fov_col="position_id",
    group_cols=["condition", "biological_repeat"],
    observation_unit="cell",
)

results = session.add_fov(
    observations=current_features,
    fov_metadata={
        "condition": "control",
        "biological_repeat": "R1",
        "position_id": "P017",
    },
)
```

The session does not know how many future positions will be acquired and never
receives their identifiers or features.

## What one update means

One call to `add_fov` is one independently selected XY acquisition position.

All observations belonging to that position are supplied together. If features
were computed slice-by-slice, channel-by-channel or frame-by-frame, the rows
may carry z/c/t metadata but must share the same FOV/position identity.
The session resolves the FOV identifier and the group columns as
`validate_input_tables` does, with the same resolvers, over the new field's
observations and its `fov_metadata` row: a MorphoBricks column (`condition`,
`position_id`, ...) in the observations but not in the row is refused, and
identity values given only in the row are copied onto the observations, which
all belong to that field. When the
FOV column was chosen automatically as `image_file` or `fov_id`, the session
keeps each field's z/c/t values (from the observations, or from the row) and
applies the validator's plane-as-field rule to every field so far, so
z-planes sent as separate files raise instead of counting as fields (with one
observation per field, a warning). `add_fov` is atomic: a field refused by
validation or by any estimator leaves the session as it was, and can be added
again once corrected.

A zero-observation position is valid. Pass an empty DataFrame that still has
the declared feature columns.

## Several feature tables

A new field can come with its features in several tables, as MorphoFeature writes them. Join them with
the function that a report uses, then add the field:

```python
import pandas as pd

from morphocoverage import FixedFOVStrategy, OnlineSession
from morphocoverage.workflows import attach_feature_tables

field = {"condition": "control", "biological_repeat": "R1", "position_id": "P018"}
cells = pd.DataFrame([{**field, "label_id": label} for label in (1, 2, 3)])
shape = cells.assign(area=[210.0, 250.0, 190.0], length=float("nan"))
dino = cells.assign(f0=[0.1, 0.4, 0.2], f1=[1.2, 0.9, 1.1])

joined = attach_feature_tables(
    cells,
    pd.DataFrame([field]),
    {"shape": (shape, "explainable"), "DINOv2": dino},
    one_field=True,
)
session = OnlineSession(
    strategies=[FixedFOVStrategy(10)],
    feature_cols=["area", "length", "f0", "f1"],
    observation_unit="cell",
)
results = session.add_fov(joined.objects, field)
print(results[0].n_fovs, results[0].decision.value)
```

```text
1 continue
```

- `one_field=True` lets a feature have no value in this field (`length` above). Without it such a
  column is refused, as it should be for a whole experiment. The values stay missing, and `lines()` names
  the features without any value. Cells of another field than the one row of the FOV table are refused.
- The cells are matched by field and `label_id`, never by row order. Cells of two segmentations, or cells
  and patches, are two sessions.
- Column names must be the same for every field. The session's `feature_cols` are fixed before the
  first field.
- In the combined maps of a report, the named features count for one half and the other tables together for the
  other half. A live session does **not** weigh the tables: a rule reads the columns it is given. To weigh the tables in the definition of "new", give that rule the transform
  `morphocoverage.transforms.BlockWeights` with the columns of each table.

## Conditions and repeats

The same session can receive FOVs from several analysis groups. With the
MorphoBricks defaults, `condition`, `biological_repeat` and, when present,
`technical_repeat` are resolved automatically as the analysis groups, and
each group has independent estimator state.

No evidence is shared between groups unless the caller deliberately chooses a
different grouping contract.

A field whose observations or `fov_metadata` name the biological repeat `repeat`
(its former name) is refused with an error that names `biological_repeat`, and the session is left as it was
(`docs/common/data_format.md`).

## Incremental versus recomputed methods

An estimator may implement:

```text
Estimator.start(...)
    -> EstimatorState

EstimatorState.update(new_fov)
    -> Evidence
```

Such methods update only from the newly acquired FOV.

Estimators without incremental support remain usable online. The session
recomputes them on the observations accumulated so far. This keeps one
scientific implementation for offline and online use; incremental code is a
performance optimization, not a second estimator.

Contract tests require incremental replay to agree with full recomputation.

## Timing

Every result contains `Timing`:

- estimator recomputation time;
- incremental update time;
- initial fitting/warm-up time;
- framework overhead;
- total MorphoCoverage decision latency.

These times exclude upstream feature extraction and microscope-control latency.
Measured on 30 standardized features, the leave-one-FOV-out support-novelty
estimator took 0.16 s per decision at 30 FOVs of 100 cells, 0.64 s at 60 FOVs
of 100 cells and 5.9 s at 60 FOVs of 300 cells (it refits the transform once
per visible FOV and compares every pair); the FOV bootstrap took 0.03 s.
Compare the measured latency with the time available before the next
acquisition.
End-to-end deployment should therefore measure:

```text
feature extraction
+ MorphoCoverage decision
+ microscope control
```

against the time available before the next acquisition decision.

## Missing feature values

The input layer permits NaN because real feature tables frequently contain
undefined measurements. MorphoCoverage never silently imputes or removes
them.

Each estimator or transform must define its own missing-data behavior.
Packaged scalar/stabilization baselines currently report their affected
evidence as not applicable; Standardize/PCA refuse to fit and return an
explicit reason.

## Scope

The first online question is only:

> Should another representative FOV be acquired?

Choosing where to image next is a later targeted-acquisition problem. It
changes the sampling distribution and must not be silently mixed into the
representative stopping stream.


## Stable live metadata contract

The first FOV fixes the session's automatically resolved spatial identifier
and grouping columns. This identity/grouping contract is immutable for the session. Later FOVs may not silently introduce a higher-priority
identifier (for example `position_id` after the session began with
`image_file`) or change the automatically resolved condition/repeat grouping.
Start a new session, or specify `fov_col` and `group_cols` explicitly, when
the acquisition contract differs.

## Online equivalence

`OnlineSession` is the deployment counterpart of incremental replay. It receives one FOV at a time and knows nothing about future acquisition. Contract tests compare live session outputs with `evaluate_acquisition_prefixes(..., incremental=True)` on the same revealed sequence. Scientific evidence and decisions must match; only timing context may differ.

Methods without an incremental `EstimatorState` remain deployable because the session can recompute them from accumulated visible observations. Benchmarking determines whether that latency is acceptable.
