# Parameter-search scores

A parameter search tries several settings of a segmentation or feature extraction on the same
fields and keeps the best. "Best" needs one number per trial: how well the trial's features
separate the conditions. `morphocoverage.sampling_unit.score_parameter_trial` gives it.

```python
from morphocoverage.sampling_unit import TrialScoreOptions, score_parameter_trial

found = score_parameter_trial(
    objects, fovs, features=columns, method="neighbour", control="ctrl",
    weights=None, options=TrialScoreOptions(aggregate="worst"),
)
found.score, found.status, found.reason, found.limitation, found.batch_flag
found.pairs     # one row per pair of conditions: shared repeats, score, status, batch
found.repeats   # per pair and biological repeat (every method but `whole_table`; for `both`, those of its two parts)
```

The scores were tried in fiberfeatures' optimizer study (draft PR #363) and are ported here
with one change: the field is the sampling unit, so the neighbour score weighs fields equally
and the energy score reads field means.

## The six scores

Every score is read **within a biological repeat**, so a batch between repeats never passes for
a separation; a pair's score is the median over the repeats it shares, and the trial's the worst
pair's (`aggregate="worst"`, the default) or their mean (`"mean"`).

| `method` | What it reads | Weights |
|---|---|---|
| `neighbour` (A, default) | The features robustly standardised over the compared observations; per repeat, the share of each observation's `k` nearest neighbours (none from its own field or well) with its condition, against chance, as `separation` reads it. Shares and chances are averaged per field, then over fields; the lift `(share - chance) / (1 - chance)` is 0 at chance and 1 when perfect. | applied after standardisation |
| `neighbour_all` (E) | As `neighbour`, for each condition alone, its neighbours searched among every compared condition: two conditions that look the same lower it even when both differ from the control. `found.pairs` holds a row per condition. | applied after standardisation |
| `energy` (B) | Each field's mean, robustly standardised over the compared fields; per repeat, the energy distance between the two conditions' fields (two fields a side at least). | applied after standardisation |
| `whole_table` (C) | The [whole-table test](../report/questions.md)'s mean projection of each repeat's shift on the other repeats' shift (`whole_table_tests`, one permutation). Needs two shared repeats. | not applied: its scaling by the within-group residuals would cancel them |
| `distance` (D) | Each field's mean, robustly standardised over the compared fields; per repeat, Cohen's d between the two conditions' fields along the direction of their shift in the other repeats. In SD, no upper limit, about 0 when the repeats share no shift. Two fields a side and two shared repeats at least. | applied after standardisation |
| `both` (F) | Made from E and D: log2(1 + s × d) of each pair, `s` the mean of E for its two conditions (0 when below chance) and `d` its D, each already the median of its repeats. As much below 0 when `d` is below 0. | as E and D |

## Which score when

The report ranks the sets of features by two questions, then by both together, each the mean over the conditions or
over every two of them (`control=None`):

- *Is each condition like itself?* `method="neighbour_all"`.
- *Are the conditions different from each other?* `method="distance"`.
- *Both together*: `method="both"`, log2(1 + s × d), with s the mean like-itself score
  of the two conditions and d their distance in SD.

```python
from morphocoverage.sampling_unit import TrialScoreOptions, score_parameter_trial

options = TrialScoreOptions(aggregate="mean")
objective = score_parameter_trial(objects, fovs, features=columns, method="both", options=options).score
```

The report's scores are these, with `aggregate="mean"` (the default of a search is `"worst"`) and only the pairs that
share two repeats with two fields a side; a search with a pair that cannot be scored is `not_assessed`. "Combined"
also needs the report's `weights=` (one per column): each table is divided by its first singular value, then the
named features count for one half and the image models for the other. Without them the score of all tables together
differs from the report's.

**How the two parts share the influence.** Relative changes count the same: when the conditions are hardly like
themselves (s from 0.2 to 0.3, +50 %), it moves the score as much as a distance going from 4 to 6 SD; once they are
like themselves (0.8 to 0.9, +12 %), as much as from 8 to 9 SD. So `s` leads when it is weak and the distance leads
afterwards. At or below chance the score is 0, whatever the distance. When the repeats do not shift the same way the
distance, and the score, are below 0.

On the log scale a pair adds less and less as it moves further apart, but an easy pair still raises the mean.
The value depends on the conditions included, because the neighbours are searched among all of them: compare
scores only on the same conditions and fields. Whether settings chosen with `both` also work on new repeats has not been tested
yet. A technical effect that is the same in every repeat (a condition always in the same wells) counts as a
difference in every one of these scores: check the chosen settings on new repeats.

`neighbour` is the default. In a [simulated and real-plate comparison](../../../data/simulations/settings_search/REPORT.md)
of five scores, none was clearly better at finding the best settings, for named features or for
embeddings.

- `neighbour` reads any difference in the distribution, not only a shift of the centre, and is
  bounded (0 at chance, 1 when perfect), so trials compare on one scale; it saturates at 1 when
  the conditions are far apart.
- `distance` keeps rising then: twice the difference gives twice the score. Copies of a column do not
  change it; new columns that differ raise it and columns of noise lower it. On one plate-based data set (3 compounds, 3
  repeats, 18 fields a condition) a difference 25% larger raised it by about 3 times its own spread, one 10%
  larger by 1.2 to 1.5 times: small gains need more fields. It reads the field means and a shift
  the repeats share, not a change within the fields.
- `energy` reads the field means: it sees a shift of whole fields, not a change within them. It
  chose worse settings than `neighbour` with named features.
- `whole_table` rewards a shift that repeats the same way in every repeat, the question the
  report asks; it says nothing with one repeat, and ignores feature weights. It did as well as
  `neighbour` in the simulations.

**Mean or worst condition?** The default, `aggregate="worst"`, protects one hard condition among easy
ones, but it is noisier: over a whole search the mean over the conditions found better settings
(error 0.42 against 0.50; 0 is the best setting, 1 is no better than picking at random). Read both.

**Many conditions** cost little more, since each is compared with the control only. `found.pairs` gives each
condition's own score, so one that does not differ is not hidden by the others.

**No score sees through a bad layout.** When each condition sits on its own plate, every score rewards
the plate. Check the winning setting on fields the search never saw, against your default setting.

## Other weights of the feature tables

In "Combined" the named features count for one half and the image models for the other
([the rule](../report/feature_tables_and_maps.md)). `try_table_weights` asks whether other weights would separate the
conditions better in your data. It takes the tables as `report` does:

```python
from morphocoverage.workflows import try_table_weights

found = try_table_weights(objects, fovs, setup, feature_tables={"DINOv2": dino, "Cell-DINO": cell_dino})
print(found.summary())
found.table     # the score on the repeats left out: chosen weights, present weights, each table alone
found.chosen    # the shares chosen without each repeat, then with all of them
found.shares    # the shares chosen with all the repeats
```

- **What is tried.** Each table's share of "Combined", in equal steps from 0 to 100%: tenths with 2 tables, fifths with
  3, thirds with 4, larger steps with more, at most 21 sets of shares and always the present rule.
  `shares=[{"DINOv2": 3, "Cell-DINO": 1}, ...]` tries your own instead.
- **How they are chosen.** By the score `both` above, its mean over every two conditions, on all the biological
  repeats but one. When two sets score the same, the closest to the present rule is kept.
- **How they are judged.** On the repeat left out: its own neighbours, and the distance between its fields along the
  direction that the other repeats show. Each repeat is left out in turn.
- **Which score to expect.** Only the one in `found.table`. The best of many scores is too high on the repeats that
  chose it, so that score is not given, and `found.shares` comes without one: the table judges this way of choosing, not
  that exact set.

On a public JUMP subset (4 conditions, 3 repeats, 216 fields, one row a field; named features, DINOv2 and Cell-DINO) the chosen
weights scored 3.10 on the repeats left out, the present ones 2.89 and DINOv2 alone 3.05. The chosen share of the
named features went from 0 to 20% with the repeat left out.

**This assumes** that the repeats left out are like the ones you will image next. The scores have no test: with 3
repeats, a higher score in 3 of 3 is still little evidence. When the tables are equally good, choosing gains nothing and can
cost a little. A table alone with the highest score was not chosen on other repeats, so read it as a description. The scale of the
columns is measured on all the repeats, without reading their conditions. The scores differ from those of
the ranking in the report, which takes the median over the repeats.

It needs 3 repeats that hold the same two conditions with 2 fields of each; with fewer it says that nothing can be judged.
The report keeps its own weights, and has no setting for others.

## Pairs

- With `control`: each condition against it.
- Without a control, or when a condition shares no biological repeat with the control (an
  unpaired design): every pair of conditions that share at least one repeat (`design` is
  `all_pairs`). Pairs sharing none are listed with status `not_paired`, not scored, and named in
  `limitation`.
- `pairs=[(condition, reference), ...]` names them; a named pair sharing no repeat is not
  assessed. An empty list, a condition paired with itself and a pair named twice are refused.

Repeats are paired by `repeat_group`, as every paired analysis pairs them.

## Statuses, never a silent 0

`score` is NaN unless `status` is `scored`; `reason` says why.

- `scored`: every paired pair was scored. With one shared repeat the value is kept and
  `limitation` says it reads the separation within that repeat only, not its reproducibility:
  reproducibility needs biological repeats.
- `not_assessed`: no pair shares a biological repeat, no feature varies, or a pair could not be
  scored (too few fields or neighbours, or `whole_table` with one repeat).
- `not_comparable`: a feature column is absent, a field of the FOV table has no row in the
  observation table, or a compared field holds no observation with every feature; `reason` names
  the fields. The trials of a search must score the same fields, so a trial that loses a
  field is not ranked among the others: dropping it could raise the score. Every field listed
  counts, compared or not; a field that is empty in every trial (no cell in the image) must be
  left out of the FOV table given to all of them. Observations missing a value in a field that keeps
  others are left out and counted (`settings["left_out"]`).

### Repeats that cannot be scored

`energy`, `distance` and `both` need two fields a side in a repeat (the last two also two shared repeats), and `neighbour` a possible neighbour outside an
observation's own field or well. A shared repeat without them has no value (NaN in
`found.repeats`) and the pair's median leaves it out, which can move the score a lot when the
repeats differ. The trial stays `scored`, and `limitation` and the pair's `reason` name the
repeats left out ("drug vs ctrl: too few fields or neighbours to score r1"). It is not
`not_comparable`, because this depends on the fields imaged: trials of the same fields leave out
the same repeats, except that a `neighbour` score capped by `max_points` can miss a field with very
few observations. Compare `limitation` first: trials that name different repeats must not be
compared.

## Batch

When the FOV table has a batch column (`TrialScoreOptions.batch_col`, `batch` by default), a pair
whose two conditions hold no batch in common within a shared repeat is named in `pairs["batch"]`
(`split in r1`) and `batch_flag` is true; otherwise `pairs["batch"]` reads `none`, or `not checked`
when the FOV table has no batch column. A shared repeat where every field of a condition has an
empty batch reads `not assessed in r1`, never `none`: a batch that was not recorded is not a
clean one. The score is not changed: the batch is reported, not
penalised.

## The best trial against chance

A search keeps its best trial, and the best of many scores is high even when the conditions do not
differ (the winner's curse). `max_over_trials_reference` repeats the search's choice on shuffled
conditions: for each shuffle, every scored trial is scored again under the same assignment and the
best score is kept; the observed best is read against those. Its scoring arguments are
`score_parameter_trial`'s, the same for every trial.

```python
from morphocoverage.sampling_unit import TrialScoreOptions, max_over_trials_reference

found = max_over_trials_reference(
    tables, fovs,             # tables: each trial's key and its observation table
    n_shuffles=200, unit_col="well",
    features=columns, method="neighbour", control="ctrl", weights=None,
    options=TrialScoreOptions(random_state=0),
)
found.p, found.share, found.status, found.limitation
found.best, found.observed    # the best trial's key and its score
found.maxima                  # the best score over the trials, per shuffle
found.trials                  # each trial's own score, status and reason
```

- **What is shuffled.** The conditions, among the compared units of each biological repeat, so every
  repeat keeps its number of units of each condition. The unit is the technical repeat when the
  tables name one, else the extra columns of `group_cols`, else the field; `unit_col` names another
  column of the FOV table. A well moves whole, never split; `found.shuffled` says which unit moved.
  When the wells of a repeat differ and are not named, shuffling fields finds differences that are
  only the wells': the p is then too small. `limitation` says so whenever fields are shuffled, since
  wells that were not named cannot be told from the tables.
- **What the p is against.** With more than two compared conditions the p is against no difference
  between any of them; a low p does not say that the worst pair, or every pair, differs. For one
  pair, give `pairs=[(condition, control)]`. `limitation` repeats this when it applies.
- **The p.** With at most `n_shuffles` distinct assignments every one is scored, and the share of
  them whose best score is at least the observed one is exact (the observed assignment is among
  them); otherwise it is `(extreme + 1) / (n_shuffles + 1)` over random ones. Scores tie within
  `1e-12 * max(observed, 1)`. `found.exact` and `found.assignments` say which.
- **Too few assignments.** Below `MIN_ASSIGNMENTS` (40, exported beside it) distinct assignments,
  `p` is NaN and `status` is `unresolved`; `share` keeps the number. Three fields against three in
  one repeat have 20 assignments: perfectly apart they give a `share` of 2/20, and no `p`.
- **Enough assignments, no low p.** `MIN_ASSIGNMENTS` is necessary, not sufficient: when many
  assignments score alike, `limitation` gives the smallest p they allow when it is above 0.05. One
  well a side in each of 6 repeats has 64 assignments that all score the same, so `p` is 1.
  With fewer than 19 random shuffles no p of 0.05 is possible either: `limitation` then says to
  raise `n_shuffles`.
- **A shuffle that leaves a trial without a score** (wells of unequal numbers of fields) counts as at
  least the observed best, is NaN in `maxima` and is counted in `limitation`.
- **Trials that are not `scored`** are listed and take no part; with none scored, `status` is
  `not_assessed`.

It is a reading of the search, not a test that the effect repeats: that is the biological repeats'
to say (the paired test of [“Do the features differ between conditions?”](../report/conditions.md)). Its cost is the number of
shuffles times the number of trials times one score.

## Settings

`TrialScoreOptions`: `aggregate`, `k` and `max_points` (as `separation`), `random_state`, the
validator's `fov_col`, `group_cols` and `observation_unit`, and `batch_col`. The rows are put in
a canonical order (field, then values) before any draw, so the row order of the tables never
changes a score. Without a control the pairs are taken in the natural order of their condition
names, as a pair's name seeds which observations a capped score (`max_points`) reads.

`k` (at least 1), `max_points` (at least 2), `random_state` and `batch_col` are checked when the
options are made. `weights` must name declared features, be finite and not negative, and leave one
feature above 0; a feature it does not name keeps weight 1.
