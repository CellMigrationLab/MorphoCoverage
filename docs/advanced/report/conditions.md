# Do the conditions differ? The tests of “Do the conditions differ?”, their assumptions and limitations

> **No correction for the number of tests** (owner, 28 December 2026). Every p-value is the test's own and is read against 0.05; the exploratory and the reproducible test are kept. With no real difference, about 1 test in 20 still gives p ≤ 0.05, and the report says so. Where a text below still names a Benjamini-Hochberg or Bonferroni family, a q or an adjusted p of a comparison of conditions, read p.

“Do the conditions differ?” of the report compares each condition with the declared control. It
gives three things, each on raw and on normalised values:

1. **Cohen's d** on the observations (cells, tracks), per repeat and pooled;
2. **the randomization test** on Cohen's d over the observations, as the lab's
   Plot&Stats notebook runs it (the cell-level test);
3. **the paired t-test on the repeat averages**, the biological repeat as the
   replicate (as in SuperPlots).

The code is `morphocoverage.sampling_unit`: `contrast_repeats` (the
across-repeat table and the paired t), `contrast_cells` (the cell-level test,
the balance check and the normalisation), and their words in `repeats_text`
and `cells_text`. The evidence for every number below is the simulation
`data/simulations/test_choice.py` (results in
`data/simulations/results/test_choice.csv`, summary in
`docs/developer/preliminary_findings.md`, entry 11). The runs on the lab datasets are in
`data/lab/FINDINGS.md`.

## Normalised values

A value is normalised by dividing it by the mean of the control **of its own
repeat**. The control's values are divided by their own repeat's mean too. This
is "normalised to the control", a fold change. It removes a change of scale
that both wells of a repeat share (laser power, camera gain, a staining batch),
and it pairs every condition with its own repeat's control even when the
control is pooled from more repeats. Within one repeat it leaves Cohen's d
unchanged; pooled over repeats it does not. The paired t on normalised values
is run on the log of each repeat's ratio of the condition's mean to the
control's.

The findings of the report use normalised values whichever values a figure shows. Under a plot
of raw values the exploratory statistics use raw values, and the report's result is written beside them
([Raw values, and the report's result beside them](figures.md#raw-values-and-the-reports-result-beside-them)).

## Several controls

One control is declared as `control={"condition": "siCTRL"}`, and every condition is
compared with it within each biological repeat, as always. A dataset of several experiments,
each with its own control, declares the controls, each mapping a treatment key to its
condition (a plain list of conditions is accepted too, with no keys), and optionally the
parents of the controls (any condition, with an optional treatment key) and a master control
(owner, 2026-10-05):

```python
setup = Setup(
    readout="Order",
    control={
        "condition": {
            "VEC_SiNC": {"SiCol6a1": "VEC_SiCol6a1", "SiFBN2": "VEC_SiFBN2"},
            "THBS5_SiNC": {"SiCol6a1": "THBS5_SiCol6a1", "SiFBN2": "THBS5_SiFBN2"},
            "VEC": {"THBS5": "THBS5"},
        }
    },
    control_parents={"VEC_SiNC": ("VEC", "transfection"), "THBS5_SiNC": ("THBS5", "transfection")},
    master_control="VEC_SiNC",
)
```

A condition belongs to one control at most, a treatment key names one condition of a
control, a parent may be any condition (a member of another control included) but the links
may not form a cycle, and every condition named must be in the data; each is refused with a
message otherwise. One control declared this way, as a list, a keyed dict or with itself as
the master, and without parents, is `{"condition": control}`: the output is identical, every
other condition compared with it (owner, 2026-10-05). The declaration gives the **contrast table** (`Setup.contrast_table`), one
row per test, shown in the report and saved as `contrasts.csv`:

- `own_control`, **the main verdicts**: each condition against its own control, and each
  control against its parent, raw and normalised, paired per biological repeat, exactly as
  with one control (the paired test across repeats, the cell-level screen, the per-repeat d,
  "Did I image enough?", the feature discovery and the heatmap use these rows only),
  Benjamini-Hochberg within each sub-experiment as before. A row reads
  `THBS5_SiCol6a1 vs THBS5_SiNC`.
- `across_normalised`: two links with the same treatment key under different controls (or
  parents): the two conditions each normalised to its own control, in every repeat holding all
  four the difference of their log ratios, paired across those repeats
  (`SiCol6a1 effect: THBS5_SiCol6a1/THBS5_SiNC vs VEC_SiCol6a1/VEC_SiNC`); a list of
  conditions gives no such row. One Benjamini-Hochberg family over every feature's rows.
- `vs_master_raw`, only with a master: each other control against it on the raw values, in
  the repeats holding both, unless a parent link joins them already
  (`THBS5_SiNC vs VEC_SiNC (raw)`). The report gives the master's repeats once and says that
  raw comparisons across experiments assume the experiments were imaged and processed alike.
  One Benjamini-Hochberg family over every feature's rows.

For the ECM design above that is 7 + 3 + 1 = 11 rows per feature. The secondary rows are
tested on the repeat means, with no cell-level test, for every explainable feature (owner,
2026-10-05): each family is corrected over every feature and its rows, as the main verdicts
are corrected over the features and conditions of their sub-experiment, and the discovery
and the heatmap still read the main verdicts only. "Compared across experiments" gives the
readout's rows first, each with the biological repeats it used and, for an
`across_normalised` row, which of the two ratios (differences, for a feature tested as
differences) is the larger in how many repeats; then the
other features' rows at q ≤ 0.05 and a count of them all, and "In short" adds
"across experiments: 1 of 8 significant" when any is. Every row is saved, with its kind,
label, feature, repeats, change, p and q, as `tests_across_experiments.csv`, with a CSV
button under the block on the page. A row held in fewer than 3 repeats is named once as not
compared, and for a feature with a value that is not positive (a signed feature) the raw
differences are compared instead of log ratios, the scale of its main test, and the table
says so for that feature.
`Setup(contrasts=table)` takes a table of the same columns (`kind`, `condition`,
`reference`, `condition_control`, `reference_control`, `family`, `label`) in place of the
generated one. A condition has one `own_control` row: a table giving it two is refused, and
with declared controls its own control comes from the declaration, so a table giving it
another one is refused too (owner, 2026-10-05). The "Controls:" line and every analysis then
read the same own controls.

Only the statistics read the controls: the figures, the PCA and UMAP, the population
detection and the SuperPlots show every condition under its own name. With `normalize`, the
normalised views show each condition divided by its own control's mean in its repeat, a
control by its parent's (else its own, so 1); a condition held in a repeat without its own
control is left out there, and the report names it once. Levels across experiments are read
on the raw values. The tests read the raw values and each normalises to its own control;
with one control too, so their raw columns hold raw values (owner, 2026-10-05; before, with
`normalize`, the contrast read the normalised values and its "raw" d and paired t were the
normalised ones). Unusual observations and the population enrichment take each condition's
own control as the reference ("each against its own control"); the object rules, clustering
and a positive control take every control pooled. A contrast table alone gives own controls
too, so the declaration says unusual observations are assessed against them.

**Controls apart in intensity** (owner, 2026-10-05). Raw comparisons across experiments, and
maps on raw values, assume the experiments were imaged and processed alike. So the controls
are compared with each other on every declared column whose name contains "intensity" (any
case) and on those listed in `Setup(intensity_features=...)`: when two controls' medians, over
all their observations, differ 2-fold or more (`_acquisition_gap.GAP_FOLD`), the report says
so once, with one ⚠️ caution in the acquisition block of "What is in the dataset" ("Controls
apart in intensity: VEC_SiNC and VEC differ 13-fold in median Intensity (mean); ... 2-fold is an
engineering threshold for quality control, not a test."); "Do the conditions differ?" points to
it in one ⚠️ line (audit 10, owner, 2026-10-06), and names each `across_normalised` or `vs_master_raw` row that joins two such controls under
its table, and each main verdict that does, a control against its parent, under the
readings (owner, 2026-10-05): a ⚠️ caution under the raw rows, `vs_master_raw` and a
control against its parent, and a softer note under the `across_normalised` rows, whose
sides are each normalised to their own control, which takes out a gap that scales every
value of an experiment alike but not one that differs between conditions (owner, 2026-10-06,
audit 10). Centring the other tables per repeat leaves the gap between experiments within a
repeat, so the caution names the maps on raw values or centred per repeat, the separation of
the conditions and the populations too, and the page says so under the maps. The 2-fold
mark is an engineering threshold for quality
control, not a statistical test: it has no error rate, and a smaller gap is not evidence
that the experiments were imaged alike (plan v2, owner, 2026-10-06). With one control nothing is compared.

A condition in no test across repeats, no repeat holding both it and its own control, is
named once, its comparison's own reference in the label: "Not tested across repeats:
THBS5_SiFBN2 vs THBS5_SiNC (no biological repeat holds both)." When other conditions do share
a repeat with their control, it is still compared on the cells, under **Compared without a
shared repeat (exploratory)** (owner, 2026-12-23): Cohen's d and the randomization test
against its own control over every repeat of either, corrected with Benjamini-Hochberg over
these tests alone, so the q of the other conditions do not move. The repeats differ too, and
these numbers cannot tell that difference from the effect of the condition, so they give
candidates only, never a reproducible difference, and never enter the answer at a glance.
The page saves every row as `tests_without_shared_repeats.csv`. The readings name every control, never one hidden behind
"and 1 more" (owner, 2026-10-05). In the table within each repeat such a row reads "no own
control in this repeat", never "0 vs 0" fields; when no repeat holds any condition with its
control, the answer is ➖ "nothing compared" with that reason, on the page "Nothing
compared", never "Not shown across repeats", and the discovery adds no sentence of its own
(audit 10, owner, 2026-10-06). A control is named by its label, never as a Python
dictionary.

### The tests of the secondary rows

The main verdicts (`own_control`) are the three answers below, per row, labelled
`condition vs control` and corrected within each sub-experiment as with one control. The
secondary rows:

- **`across_normalised`**: the same treatment in two experiments, each condition normalised to
  its own control: the paired t-test on each repeat's
  `log(mean(a) / mean(control of a)) - log(mean(b) / mean(control of b))`, in the repeats
  holding all four (raw differences of differences where a value is not positive or the feature's declared
  scale is the difference). Shifts the
  four conditions of a repeat share cancel, so without a difference of effects it gives
  p <= 0.05 in about 5% of experiments (`tests/test_comparisons.py` simulates it).
- **`vs_master_raw`**: a control against the master control, not normalised, the paired
  t-test on each repeat's log ratio of the means, on the feature's scale as every test (the
  difference of the means for a feature read on differences), in the repeats holding both,
  so the fold change printed beside it is what it tests (audit 10, owner, 2026-10-06; before,
  the difference was tested beside a fold change). In a report with other tables, these
  rows are tested feature by feature only, each kind with its reason: a difference of log
  ratios has no meaning in an embedding; the whole-table test compares each condition with
  its own control, not the controls with the master.

The sign-flip test is given where it can reach 0.05 once corrected (`_reach`). The code is
`sampling_unit.contrast_across`, its words `across_text`, and the table `_control`.

## The three answers

| | What it asks | What it counts | Responds with |
| --- | --- | --- | --- |
| Cohen's d, per repeat | How far apart are the two wells, in observation SDs? | – (an effect size, not a test) | 1 repeat |
| Cell-level randomization test | Do the cells imaged in these wells differ? | each observation | 1 repeat |
| Paired t on repeat averages | Is the difference reproducible? | each biological repeat | 3 repeats |

**Two roles (owner decisions 67 and 69).** The cell-level screen, and the randomization tests
within one repeat (over wells, technical repeats or, with `Setup(fields_independent=True)`,
whole fields), are **exploratory**: they describe the cells imaged and are good for finding
candidates, with one or two biological repeats too. They give more false positives when the
averages change between repeats. The paired t-test on the repeat averages **assesses whether the difference is
reproducible across biological repeats**: it counts each repeat once and needs 3 repeats.

**Comparing cells.** Each cell is a unique individual, and a cell-level
comparison describes the cells imaged. The cells of one field, and the fields of one well or
repeat, share that repeat's culture, staining and imaging, so they are not biological
repeats. A cell-level test is good for finding candidates. It gives more false positives when
the averages change between repeats. Whether a difference is reproducible is tested on the
biological repeats: the p and q values of a cell-level test check the data distribution, not reproducibility. This is why the screen is exploratory, whatever a benchmark
later finds (the label is the test's role, not a pending validation; see
[validation.md](../../common/validation.md#minimum-si-and-exploratory-labels)). MorphoCoverage
also guides acquisition field by field (sufficiency, the next field, optimise and acquire),
so its tests account for the field (FOV): a test within a repeat shuffles whole wells or
whole fields, never single cells, and the cell-level screen is read beside the field-level
effect sizes and the repeat-level test.

`feature_discovery.csv` labels each feature and condition in its column `evidence_level`:
`reproducible` (the screen and the paired t-test both give q ≤ 0.05, or the paired t-test alone
where [too few values](#too-few-values-for-the-exploratory-test) left the screen not run),
`exploratory` (the
screen only) or `not a candidate`. Where the screen was not run and the feature is not
reproducible, the label is `not reproducible (exploratory test not run)` from 3 biological
repeats that hold both sides, and `described only` with fewer (owner, 23 December 2026). Beside it, `evidence_note` is short and
machine-readable: `t test not assessed: few_repeats` (fewer than 3 repeats hold both sides) or
`t test not assessed: no_variance` (the paired test has no variance to test with), `t test
not significant`, or, for a reproducible test on 3 near-identical repeats, `near-identical
repeats`, or, when both tests pass but the screen's d and the change across repeats have opposite
signs, `screen and repeat means in opposite directions` (the report then gives a caution: the
test on the repeat means counts each biological repeat once, so read its direction); empty
otherwise. A test whose screen was not run opens with `exploratory test not run:
too_few_values`, then says why it is not reproducible, if it is not. The column `repeats` gives the number of repeats. The words come from one place
(`morphocoverage._statistics_roles`), shared by the report, the page, the CSV and the
notebook.

### Too few values for the exploratory test

The exploratory test runs only when it can mean something (owner, 2026-12-22, #788): for each
feature and condition against its control, on the condition's side **and** on the control's, at
least

- **2 values in a typical repeat**, the median over the repeats compared, those where the
  condition and its control both hold a value of the feature: with one value per
  repeat, as a western blot gives, every control value normalised to its repeat's control is
  exactly 1, so Cohen's d means nothing (one example gave -21);
- **5 values in total**: with 3 values a side, p cannot reach 0.05.

Below either limit there is no exploratory d, p or q. The test leaves its correction family, as
every test that is not run does, and the report, the page and the tables say "not run: too few
values" (`too_few_values` in `contrast.cells`, the `status` of `feature_discovery.csv` and of a
figure's pairs table). The same rule leaves out the d of a pair in panel C and the d per repeat.

- **From 3 biological repeats** the reproducibility test alone gives the label: `reproducible`
  at q ≤ 0.05, else `not reproducible (exploratory test not run)`. A feature is never held back for lacking the
  exploratory test.
- **With 1 or 2 repeats** the values are described (`described only`), and the report says that 3 biological
  repeats allow a test on the repeat means.
- **One small repeat among larger ones** still counts: that is why the first limit is on the
  median.
- **Ranking.** The features reproducible across repeats come first (owner, 23 December 2026), so
  none falls off the page: by |d|, then those without a d, by the q of the test across repeats,
  then its p. The other candidates follow, by |d|. The report says so.
  A feature's place follows its largest |d|; its row names its strongest comparison, among the
  reproducible ones when there are any.
- **Unpaired designs.** The comparison is over the whole table, and the values are counted per
  biological repeat (or repeat folder) of each side. One animal per row is one value per repeat,
  so the exploratory test is not run: under `design = "unpaired"` Welch's t-test decides alone,
  and without the declaration the values are described only. The randomization test over whole
  repeat folders still runs then, because it shuffles whole repeat folders, not cells; the report
  says so, and that it is exploratory.

The limits are `MIN_PER_REPEAT` and `MIN_VALUES`, and the rule is `too_few_values`, in
`_too_few.py`; every reader follows it. The benchmark may refine them.

**Balance check.** Before the cell-level test the report checks whether the
repeats weigh the same. The data count as unbalanced when one repeat holds more
than 25% more observations than another, on the condition's side or the
control's. They also count as unbalanced when the control is pooled from
repeats the condition was not imaged in. Unbalanced data get the cell-level
test twice. The first is as provided. The second is balanced: each condition
against the control of its own repeats, as one permutation test (owner,
2026-10-05; before, the median d and median p over 100 draws). Its d is the
median Cohen's d over 100 draws, each with the same number of observations
drawn from every repeat; across the draws every observation is used, each
repeat weighing the same in each. Its p shuffles the condition and control
labels within each repeat, 999 times, and computes the same median d, on the
same draws, for each shuffle: `p = (extreme + 1) / (B + 1)`. Without an
effect it gives p ≤ 0.05 in 5% of experiments, within Monte Carlo error, raw
and normalised (`tests/test_contrast_cells.py`). Normalised, each shuffle divides a repeat by
the mean of its control as shuffled. This p is corrected like the others.
When the control is pooled from other repeats, the test as provided is not
reported for that condition, and when no balanced test can be formed either
(every repeat of the condition too small), the condition gets no cell-level number.
A test not reported leaves the Benjamini-Hochberg family of its sub-experiment:
the q-values are corrected over the tests reported only (owner, 2026-10-05).

**Permutations.** The randomization p is `(extreme + 1) / (B + 1)` over `B`
shuffles: 2000 for the readout's test as provided, 9999 in the feature screen,
999 for the balanced test. It cannot fall below `1 / (B + 1)`, so with `K`
tests in a correction family Benjamini-Hochberg cannot give a q below
`K / (B + 1)`: 210 tests at the balanced test's 999 shuffles gave q 0.07 for
three clear differences, never 0.05. Every test at p ≤ 0.05 after the first
pass is therefore rerun with `B = max(default, ceil(20 K))` shuffles, `K` the
tests of its sub-experiment, so the smallest q, `K / (B + 1)`, is below 0.05
(owner, 2026-10-02: "More permutations"). Only those: a test above 0.05 cannot
pass at any rank, and a smaller p moving never changes the q of a larger one.
The rerun is seeded from the test's own identity, so the result does not
depend on the order of the tests. The balanced test is rerun with `B` new
shuffles, its observed median d kept. The report states the shuffles rerun beside the screen's
family. The pairwise heatmaps (1999 shuffles) correct over the pairs of one
figure and are not rerun: their smallest q, pairs / 2000, is below 0.05 up to
100 pairs (14 conditions); a figure of more conditions is floored.

**Very small repeats.** Balancing down to a repeat that holds very few
observations would keep only that many of every other repeat in each draw. A
repeat holding under a quarter of the median repeat on its side, or fewer than
5 observations, is therefore named in the report, as worth checking first. It is
kept in the test as provided and left out of the balanced one, which balances
the other repeats. A small control repeat is left out of both sides, so each
condition stays paired with its own repeats' control. When every repeat is that
small, or all but one, nothing is balanced and only the test as provided is given: one
repeat alone is not balanced over the repeats, and the reading reads the test as provided,
never a "balanced" test of one repeat. The balance sentence then says that no balanced test
could be drawn instead of "also given balanced", names no repeat as very small when every
repeat is, and a condition with neither test is said to have no cell-level test, with why
(audit 10, owner, 2026-10-06).

## Assumptions

- **Cohen's d** compares means in units of the pooled observation SD. It says
  nothing about a difference confined to a subpopulation or to the shape of the
  distribution (see the unusual objects and the rare label).
- **The cell-level test** compares the observations themselves; it does not show that the
  difference is reproducible. Its p is about these wells, not about the treatment: a well's own offset
  (its plating, its focus, the day) is shared by every observation in it.
- **The paired t** assumes the per-repeat differences (raw) or log ratios
  (normalised) are normally distributed and the repeats are independent. It
  pairs each condition with the control of the same repeat.
- **A shared control** enters every comparison with it, so a control mean off by chance in
  a repeat moves them all: the false-discovery rate holds, but the conditions' verdicts are
  not independent. When two or more conditions are significant the same way against a
  control imaged in fewer than 3 fields in a repeat, the section says so in one line
  ("Shared small control: on area, siA#1 and siA#2 against siCTRL, 1 field in a repeat";
  owner, 2026-10-06). Three fields is where the dependence levels off (audit 8, two
  conditions of 3 fields of 20 cells under no effect: their changes correlate at 0.82 with a
  control of one field of 4 cells, 0.66 with one field of 20, 0.56 with two, 0.37-0.39 with
  three or five).
- **Normalising** assumes a positive feature on a ratio scale. It is not
  computed when a control mean is 0 or below (a signed feature, a difference
  already).
- **Balancing** assumes the observations of a repeat are exchangeable, so any
  subset of them represents it.
- **An unpaired design that is not declared: the exploratory screen only.** (Declared with
  `design = "unpaired"`, it has [its own test](#when-each-condition-comes-from-different-biological-repeats).) When no biological repeat holds both
  a condition and its control, as when each condition comes from different patients (each
  patient a biological repeat, its cores the fields), the design is an **unpaired design**
  (`W_REFERENCE_UNPAIRED`). MorphoCoverage tests a condition across repeats only against the
  control of the same biological repeat, so the paired t-test cannot run. As when the repeats
  cannot be paired at all (below), the exploratory screen runs: each condition against the
  control over the whole table, labelled exploratory: it describes the observations imaged and
  is good for finding candidates. It gives more false positives when the averages change
  between repeats. Whether a difference is reproducible is tested on the biological repeats
  (owner decision of 12 December 2026). “Do the conditions differ?” reads "... candidates in the exploratory
  image-level screen ... (the paired test across repeats was not run: no biological repeat
  holds both a condition and its control, W_REFERENCE_UNPAIRED)", and its section ends with
  "Exploratory screen only (W_REFERENCE_UNPAIRED): ...", naming the design and what may be
  reported beside it (or "Described only (W_REFERENCE_UNPAIRED): ..." when too few values, as
  with one animal per row, left the screen not run): the values per biological repeat, descriptive only (with the
  HTML page, panel A of the readout's figure and its table, `figures/<readout>_repeats.csv`).
  `feature_discovery.csv` gives `t test not assessed: W_REFERENCE_UNPAIRED` in
  `evidence_note`, and the page's plan says that the paired test needs a condition and its
  control in the same biological repeat, never to declare `repeat_group`.
  - **Two kinds of d.** The readout's figure gives no Cohen's d between conditions imaged in
    different repeats: panel C and `figures/<readout>_pairs.csv` leave those pairs out, and
    when no pair is left (two conditions, for example) the figure is panel A alone and no
    pairs table is written. When some repeats are paired, such a pair keeps its d, marked †.
    The screen does give a whole-table d for each condition against the control (in question
    9, `figures/tests_cell_level.csv` and `figures/heatmap_d.csv`), labelled exploratory: the
    difference between the repeats is in it, so it describes these data and confirms nothing.
  - The cells and the fields are never counted as replicates to confirm a difference.
    `morphocoverage check` warns that the design pairs nothing and that only the exploratory
    screen can run. “Which fields have unusual measurements?” judges a field's influence on its group's field-weighted mean, as
    without biological repeats, since the screen has no result across repeats to sway.
  - When the screen does not run (a library call on the paired analyses alone), “Do the conditions differ?”
    reads "➖ nothing compared: no biological repeat holds both a condition and its control,
    an unpaired design (W_REFERENCE_UNPAIRED); ...", its chip "Nothing compared", never "Not
    shown across repeats" (audit 10, owner, 2026-10-06); its section says that no Cohen's d
    between conditions imaged in different repeats is given, and “Which fields have unusual measurements?” that the
    influence on the result was not assessed.
- **Benjamini-Hochberg** correction is applied within each sub-experiment
  (the conditions that share their biological repeats and their control, as
  when a screen runs target by target), each test separately: one part of a
  screen does not dilute another (owner, 2026-10-01). The tests within one
  repeat keep their Bonferroni correction. `Setup(experiment=...)`, a column of the FOV
  table or a mapping condition -> experiment, names the families instead: each declared
  experiment is one family, so an untransfected pair imaged in the same repeats as an siRNA
  set is not corrected with it, and a screen declared as one experiment is corrected as one
  (audit 10, owner, 2026-10-06); the design sentence then names the declared experiments,
  one of which may hold several controls, and the q-values are said corrected "within the
  condition's experiment" or "within each experiment", never "sub-experiment" (owner,
  2026-10-06; the populations' enrichment and the unusual observations' reference keep the
  sub-experiments, and say so; the plan's 0.05/m follows the declared experiments, as the
  test does, owner, 2026-12-22). When the tests against one control label fall into two or
  more families (a screen run target by target against one siCTRL), the screen-wide q, over
  every test against that label, is given beside each verdict ("screen-wide q 0.054"; the
  CSV's `q_screen`, `screen_wide_adjusted_p`). The guided session asks, with several
  controls, whether each control's conditions are a separate experiment, and with one
  control whose conditions fall into sets imaged in separate repeats, whether they are one
  screen; No, the default, keeps the design's families.

## Limitations

- **The cell-level test is not a 5% test once repeats differ.** When the
  treated-vs-control difference varies between repeats by *s* observation SDs,
  it gives p ≤ 0.05 without an effect in about
  `2·P(Z > 1.96/√(1 + n·s²/2))` of experiments, with *n* observations per well; when the condition and its control
  hold different numbers, *n* is `2·n1·n2/(n1 + n2)` (owner, 26 December 2026; their
  average, before, gave 82% where simulations give 77%, with 844 and 3,913 cells).
  The simulation matches this formula within a few points; the report shows it
  for every condition in the column "p ≤ 0.05 without an effect". At 30 cells a
  well this is 16% for *s* = 0.25 and 37% for *s* = 0.5. With 100 cells a well
  it is 34% and 59%: more observations make it worse, not better.
- **A stricter cutoff does not fix it.** At *s* = 0.5 and 30 cells a well,
  p ≤ 0.01 still gives 22% false positives and p ≤ 0.001 gives 12%. The cutoff
  that would give 5% depends on *s*, which one repeat cannot measure.
- **No statistic computed from one repeat can fix it.** With one well a side,
  the difference measured is the effect plus the wells' offsets, and the
  observations hold no information about those offsets. Only more wells or
  more repeats, or outside knowledge of *s*, can separate them.
- **Normalising does not fix it either.** It removes what both wells of a repeat
  share, not the part of the effect that differs between repeats. On raw
  values the cell-level test is at or below the formula, because the shared
  shifts add noise; normalised, it matches the formula, and it has more power.
- **The paired t has little power with few repeats.** With 3 repeats and 30
  cells a well, it finds d 1.5 in 98%, 90% and 63% of experiments as repeats
  differ by 0, 0.25 and 0.5 SD; d 1.0 in 85%, 67% and 39%; d 0.5 in 41%, 27%
  and 18%. It cannot run with fewer than 3 repeats, and the report then
  describes each condition by its direction in every repeat and its d.
- **The balanced p is calibrated for these wells only.** It is the p of one
  permutation test, whose null is that the observations of the condition and
  the control are exchangeable within each repeat (owner, 2026-10-05).
  Balancing removes the extra weight of the repeats holding more observations,
  not the independence assumption: when the difference varies between repeats
  it gives p ≤ 0.05 without an effect as often as the formula says at the
  observations per repeat it keeps.
- **Leaving out a very small repeat changes what is balanced.** The balanced
  test then describes the other repeats; whether the small repeat agrees is
  in the across-repeat table, where it counts as one repeat like the others.
- **A repeat with very few observations still counts in full** (owner, 2026-12-22). Its average
  weighs as much as those of the other repeats in the test across repeats and in the plan of
  repeats, although it is uncertain. The report counts it and says so in both places, by the
  same rule as above: "siCCT8#8 has 2 cells in biological repeat 3: its average there is
  uncertain, but counted in full, like every other repeat, in the test across repeats." In the
  plan, a repeat too small to give an interval counts in the change shown but not in the number
  of repeats needed: both the effect and the variation that number is computed from come from
  the repeats with an interval. The condition still counts among those the plan corrects over. A
  condition whose every repeat is that small (one value per repeat, such as one per mouse or
  per blot) gets no such sentence.
- **Alternatives were tried and not adopted.** A mixed model with a z test is
  inflated at 2-3 repeats, and with a t test it almost never rejects there. A
  hierarchical bootstrap is inflated with few repeats (22%, 12%, 5% at
  *s* = 0.5 over 2, 3, 4 repeats). The exact sign-flip test cannot reach 0.05
  below 6 repeats; the full report adds it from there.
- **Unbalanced repeats make the test as provided worse.** With one repeat
  holding 2, 4 or 8 times the cells of the others, its false-positive rate at
  *s* = 0.25 rises from 16% to 22%, 31% and 46% (normalised;
  `data/simulations/unbalanced.py`). The label follows it within 1-2 points,
  with the cells per well weighted by each repeat's share
  (`sum(n²) / sum(n)`). The balanced permutation test stays at 15-19%, about
  the 16% its label gives at the 30 cells a repeat it keeps (normalised, 500
  experiments a setting with that script's generator, 2026-10-05; the median p
  over draws it replaced gave 12-14%).
- **A control pooled from other repeats is the worst case on raw values.** The
  raw test as provided gives 46% false positives even when the repeats agree,
  because batch shifts between repeats no longer cancel. Normalising cuts it
  to 9%, and the balanced test, against the control of the condition's own
  repeats, to about 5%, its nominal rate (the median p over draws gave 2%).
  Read the balanced numbers whenever the balance line says the control comes
  from other repeats.
- **The simulations are one design.** They have one well per condition and
  repeat and normal cell noise.

## When each condition comes from different biological repeats

In a tissue microarray each condition comes from different patients. A patient is a biological
repeat and its cores are its fields of view, so no repeat holds both a condition and its
control, and the paired t-test has nothing to pair. The answer for this **unpaired design** is
Welch's t-test on the biological-repeat means (MorphoBricks-Spec ADR 0017, accepted by the owner
on 15 December 2026). Declare it before you look at the results: `design = "unpaired"` under
`[entry]` in the settings file, or `Setup(design="unpaired")` in Python.

Use it only when the repeats of the conditions are different individuals. It is your
declaration: nothing chooses it from the tables. Left out, the design is `"paired"`, and the
data check says so when the tables pair nothing. Declare one design and keep it: running both
and keeping the smaller p gives more false positives than 5%.

The opposite mistake is not seen: under the paired design, an identifier used again for a different
experiment or individual (`rep1` in every condition, but not the same experiment) looks like a
pair. No check can tell, so give each biological repeat its own `repeat_group`. Under the unpaired
design the data check warns when two names are nearly the same (`P1` and `p1`, a space, 1 and "1").

```python
setup = Setup("area", features=["area"], control={"condition": "healthy"},
              observation_unit="cell", design="unpaired")
result = report(objects, fovs, setup)
result.results["unpaired"].tests  # one row per feature and comparison
result.results["unpaired"].means  # the mean of each biological repeat, descriptive
```

(`morphocoverage.sampling_unit.unpaired_contrast` runs the test alone.)

- **What is compared.** One mean per biological repeat (the column `repeat_group`), over its
  observations, as in the paired test and on the same scale (the logs when every value of the
  feature is positive, else the values). `n_condition` and `n_control` count the biological
  repeats on each side. More cells or more fields of one patient never add to n.
- **What it gives.** The fold change (or the difference of the means) with its 95% interval,
  Welch's t, its degrees of freedom, p, and q. q is p corrected for testing several comparisons
  at once (Benjamini-Hochberg), over every feature and all the conditions that share a control or
  a biological repeat; the report names the comparisons corrected together. No Cohen's d.
- **One test.** It is the only test across biological repeats. The randomization over whole
  repeats, wells or fields is left out under this design, also when Welch's test is refused: no
  other p takes its place.
- **What it costs.** The differences between patients stay in the comparison, so it needs
  larger effects, or more repeats, than a paired test.

| `code` | When | What to do |
| --- | --- | --- |
| `few_repeats_per_arm` | fewer than 3 biological repeats on a side | not assessed: the repeat means are a description; add biological repeats, not fields |
| `no_variance` | the repeat means are all equal on both sides | not assessed, never "not significant"; the change is given as a description |
| `unpaired_repeat_in_both_arms` | a repeat holds the condition and its control | refused, the repeat named: use the paired design, or correct `repeat_group` |
| `needs_paired_design` | two conditions each normalised to its own control | not assessed: it needs the control of the same repeat |
| `repeat_group_merged` | one individual is in several folders | the whole test is refused: merge the folders of one individual (one `biological_repeat` value for its fields). A repeat group for each folder would count one individual several times |
| `unpaired_without_repeat_group` | the tables have no `repeat_group` | the whole test is refused: folder names are not read as biological repeats |

A p above 0.05 is not evidence that the conditions are the same; read the interval. A repeat
whose fields hold no cell has no mean and is not counted; the report names it beside n, because a
patient without cells may itself be a result.

**How often it is wrong, and what it can find.** Simulated experiments with 3 fields of 20 cells
per biological repeat, 10,000 per setting (`data/simulations/unpaired_welch.py`, every number in
`data/simulations/results/unpaired_welch.csv`). "Same spread": the repeats vary as much in both
conditions. "Unequal spread": they vary 4 to 5 times more in one. With no real difference, p ≤ 0.05
should come up in 5% of experiments:

| Biological repeats a side | Welch, same spread | Welch, unequal spread | counting fields as repeats | counting cells as repeats |
| --- | --- | --- | --- | --- |
| 3 | 3.4 to 4.0% | 5.1 to 6.0% | 16 to 35% | 39 to 85% |
| 4 | 3.8 to 4.3% | 5.7 to 6.1% | 15 to 33% | 38 to 85% |
| 5 | 4.1 to 4.8% | 5.6 to 5.8% | 15 to 32% | 38 to 84% |
| 6 | 4.3 to 4.9% | 5.2 to 5.3% | 16 to 30% | 39 to 83% |

(The fields and cells columns: same spread, where the repeats differ.)

- **Unequal numbers of repeats** (3 against 6 or 8) give 4.5 to 6.8%. The highest is 3 repeats of
  the more variable condition against 8 of the other. Balance the two sides when you can.
- **The 95% interval holds the true change** in 94.0 to 96.8% of experiments with 3 repeats a side
  (94.0 to 94.4% with unequal spread), and in 93.2 to 95.5% with unequal numbers of repeats. These
  come from the skewed (log-normal) values only.
- **Not tried.** Repeats that are themselves far from normal, such as a few patients very
  different from the others, were not simulated for the test on the logs.
- **What it can find.** For a change twice the spread between repeats, it gives p ≤ 0.05 in 35% of
  experiments with 3 repeats a side, 58% with 4, 75% with 5, 85% with 6 and 95% with 8. With 3 or
  4 a side, missing a real change is common. Testing several features or conditions lowers this
  further, as q is at least p.

**In the report.** “Do the conditions differ?” opens with this test: the biological repeats on each side, the
change with its 95% interval, t, its degrees of freedom, p and q. The page saves it as
`figures/tests_unpaired.csv`, the mean of each biological repeat as `figures/repeat_means.csv`,
and each figure's legend gives its result. The cell-level screen still runs, labelled exploratory.
A feature that the screen and this test both give q ≤ 0.05 *differs between these biological
repeats*. The report does not call it reproducible: the two sides are different individuals, each
measured once. In `feature_discovery.csv` its `evidence_level` keeps the value `reproducible`, so
that files read the same under both designs (`confirmed`, `q_unpaired` and the heatmap's ✓ say the
same); else `evidence_note` says `unpaired test not significant`, or `unpaired test not
assessed:` with the code. When both pass in opposite directions, the note and the report say so.
When one individual's images are in several folders (`repeat_group_merged`) the test is refused, and
wherever the report counts or resamples the folders it says that they are not independent.

These answers read the control of the same biological repeat, which this design does not have.
The report gives each as "not assessed under the unpaired design (needs_paired_design)":
normalisation to the control, unusual observations, the positive control, the enrichment of
“Are there distinct groups of cells?”, the influence of “Which fields have unusual measurements?”, and the spread and quantiles beyond the mean. The share of
a labelled phenotype is compared by the cell-level screen only. `optimise` refuses a design that needs them.

Not in this first version, to be added later: panel A of the figures does not draw the interval
of this test, and the planning of the next experiment does not give its power. The report, the
page, the legends and the CSV files give the interval.

## Classes of cells within the same fields

Many tables carry a class for each cell: a cell type, or a marker state such as Ki67-positive. Two
questions can be asked of them:

| Question | Function |
|---|---|
| Do the **conditions** differ in a feature? | `report`, or `feature_discovery` alone |
| Do the **classes you already have** differ in a feature? | `class_contrast`, below |

```python
from morphocoverage.sampling_unit import class_contrast

found = class_contrast(
    objects,
    fovs,
    features=["area"],
    class_col="object_class",
    class_reference="negative",
    defined_by=[],  # name here the features that the classes were made from
)
print(found.summary())
```

- **The classes are compared inside each field**, then the differences are averaged over the fields of a
  biological repeat. A field with few cells of a class counts less. So a class that is commoner in dense or
  bright fields is not called different for that reason.
- **A field that holds only one of the classes gives no difference.** The table counts these fields. Classes
  that never share a field are not compared.
- **The cells you imaged are compared first**, with Cohen's d inside the fields and an
  exploratory test that shuffles the classes inside each field only. This works with one or two biological repeats and shows which features are worth following.
- **Whether a difference is reproducible is asked across biological repeats.** In every repeat the mean
  of the class is compared with the mean of the reference class. The paired t-test needs at least 3
  repeats that hold both, and n is the number of repeats, never the number of cells.
- **Each condition is read alone**, so it also works when every condition comes from different patients.
- **The p-values of each test are corrected together** over every feature, class and condition you ask
  for.
- **The shares of the classes are shown, not tested.** A field without the class counts as zero.
- **A class defined by a marker differs in that marker by construction**, and in any channel its stain leaks
  into. Name these features in `defined_by`: they are shown, but not tested, and do not enter the
  correction of the others.
- **The size of the difference need not equal the one the report gives.** The report pools the cells of all
  fields of a repeat, so its difference also holds what differs between fields. In a made-up case where
  positive cells sit mostly in dense, brighter fields and the classes are alike inside every field,
  pooling called them different in most runs; comparing inside the fields did so in about 5%.
- **Inside a field, a class may still sit where the cells are crowded** or the light is uneven. Look at the
  images.

The class never enters the features, the fields or the groups, so the number of fields stays right.
To compare the *conditions* for one class, keep the rows of that class, keep the whole table of fields (a field
without that class is a real zero), and run the report. Not in this first version: whether the
difference between classes itself changes between conditions, and how many fields a rare class needs.
The report does not call this comparison.

## Within each repeat

When `control` names a condition and the FOV table holds other conditions,
the report also answers “Do the conditions differ?”, "Do the conditions differ, and how
confidently?": each condition against the control, per repeat, with Cohen's
d and the JCS effect size computed on objects (the numbers of the lab's
Plot&Stats notebook) and with the field as the unit, and a randomization test
that shuffles condition labels over whole units. The unit is the FOV table's `technical_repeat` column, whatever
`group_cols` says; without it, a group column beyond condition and repeat
(a `well` column in `group_cols`) when some condition of a repeat holds more
than one of its values. Over wells the p-value is coarser: with 2 wells a
side it cannot go below 1/3. A test that the design cannot make informative is
not run and not flagged: the randomization test runs only when its smallest p can
reach 0.05 after the Bonferroni correction over the contrasts, 4 units a side for
one contrast (`sampling_unit._reach`), so one well per condition and repeat, the
usual design, gets none. A side with a single unit gets no test, since
its fields cannot stand in for wells, and its effect sizes are still
reported. **Without a unit there is no p-value**, unless
`Setup(fields_independent=True)` declares the fields independent of each other;
whole fields are then shuffled and the section says the p-value treats them
so. When no contrast within a repeat has a test, the short form says why from their
statuses: the control has one well in each repeat, each condition and its control have one,
too few wells a side for the test to reach p ≤ 0.05 (with how many there are, when some sides
have one well and others more), or no well recorded, so treated as one
well per condition and repeat (audit 10, owner, 2026-10-06). A d on technical-repeat means is
computed only when each side holds 4
or more, since from fewer means a d can be very large by chance. The
whole-field draws of the JCS effect size take whole technical repeats with
replacement when both sides have them; otherwise they resample these fields
only, and their "same sign in X% of draws" is not a confidence in the effect.
Every test compares means, and the section says that a difference confined
to a subpopulation is not tested. It describes what these fields support;
generalizing needs independent repeats.

## Many features

With several declared features, `feature_discovery` asks which of them separate
the conditions (owner decision, 2026-10-01: the cell-level test for discovery,
the paired test kept as the second gate):

- **The discovery gate**: the cell-level test of every feature and condition, in
  the version the readings trust most (normalised, balanced when unbalanced),
  Benjamini-Hochberg over all of them within each sub-experiment, a feature passing at q ≤ 0.05; passing
  features are ranked by |d|, those reproducible across repeats first, and the plots draw the
  best-ranked.
- **The second gate**: the paired t on the repeat means (the scale declared in
  `Setup(scales=...)`, plan v2, owner, 2026-10-06; undeclared, log ratios when every
  observation of the feature is positive, else differences: the scale is chosen once per
  feature from all its observations, the same for every condition, and the test's
  description says so; owner, 2026-10-06, after audit 8 found that choosing it per
  condition from its means let an offset of the feature change the power, from 36% to
  50% for the same effect), Benjamini-Hochberg over every feature and condition of a
  sub-experiment with 3 or more repeats. A passing feature it also passes is *reproducible across
  repeats*.

The discovery gate inherits the cell-level test's assumption: with variation
between repeats it passes more features than 5% without an effect, so its list
is candidates; the paired gate holds 5% and, with 3 repeats, confirms only
large, consistent effects. The PCA and UMAP (`embedding_plots`) describe how the
conditions sit over all features at once and test nothing; on raw values a
separation can be a batch between repeats.

The table gives each feature's best contrast, both q-values and its direction in each
repeat; a passing feature that goes up in some repeats and down in others is flagged.

When there are wells to shuffle, the section also ranks the features within
each repeat (`sampling_unit.feature_ranking`), as fiberfeatures scores a
feature set: the same test for every feature and contrast, Benjamini-Hochberg
corrected together, a gate at q <= 0.05, and the passing features ordered by
the largest |d| on field means. It is headed "Ranking within repeats (wells as the
unit)", apart from the discovery's "Which features separate the conditions?", and the
discovery alone says what is plotted by default; both count a labelled share apart, "1 of 4
(3 features and the rare share)" (audit 10, owner, 2026-10-06). With few technical repeats a side the p-values have a floor, and
after the correction a lone contrast at the floor cannot pass: the section
gives the smallest q the tests can reach and how many must reach the floor
for one to pass.

## Beyond the mean, and a labelled share

Beyond the mean is exploratory (plan v2, owner, 2026-10-06): not yet validated by the
benchmark of [the validation protocol](../../common/validation.md); the report and the page say
so once where it answers.

The report compares a rare label's share between the
conditions like a feature (`"<label> share"`: the ranking, the heatmap, the
figures, which plot one point per field, its share of labelled cells, while the
tests keep the cells). The share stays in every family the features are corrected in (the
main rows and the rows across experiments), and every count names it apart from them: "0
of 4 features and the mitotic share are candidates", "over its 4 features, the mitotic share
and their conditions" (owner, 2026-10-06). With a fingerprint, the report also compares
beyond the mean the distribution of each explainable feature the fingerprint reads (none
for a fingerprint declared on a DINO table alone, which the section says once): per
biological repeat against its own control, the spread (the SD ratio) and the 10%, 50% and
90% quantiles (their shift beyond the shift of the mean, in control SDs), each on the
feature's scale, the log of its values when its tests read log ratios, and each tested
across the repeats (Benjamini-Hochberg within each sub-experiment, a family of its own). A
condition whose values do not vary in a repeat has no spread to compare: "no spread in 3 of
3 repeats, not tested". A condition that only moves its mean, or changes every value by one factor, shifts no
quantile beyond it (audit 10, owner, 2026-10-06; before, the quantile shifts held the mean's
and a pure shift read "differs beyond the mean"). A condition whose distribution differs
answers the question like a feature reproducible across repeats; nothing significant reads
"not significant", never "no difference"; the same direction in every repeat is a trend
only from 6 repeats, and with 2 repeats "lower (higher) in both repeats", not tested (audit
10, owner, 2026-10-06).

Both sides are read on **field-balanced subsamples** (owner, 2026-10-06): per repeat, the
same number of fields a side, the smaller side's, drawn at random among each side's fields
that hold cells (a field without cells has no distribution and is left out),
and the same number of cells in each field, the smallest field's of either side (at most
100), drawn at random; the statistics are averaged over 50 such draws, seeded as every
draw of the package (one draw when nothing is left out). On the cells pooled, the field
design read as an effect: a control of one field of 60 cells against three fields of 20
has no field-to-field variation in its spread. Null calibration
(`data/simulations/beyond_the_mean.py`, results in
`data/simulations/results/beyond_the_mean.csv`; 400 datasets per setting, 3 and 6 repeats,
5 features, field SD 0.5 or 1 cell SD, equal sides, a control of one field of 60 or of 6
cells, a condition that lost cells, and uneven random counts): each statistic gave
p ≤ 0.05 in 3.6-6.5% of tests, and any q ≤ 0.05 over the 20 tests in 3.0-7.0% of
datasets (rerun after the quantile shifts were taken beyond the mean's, on the feature's
scale, audit 10; before, 3.6-5.8% and 2.8-7.0%). The same tests on the pooled cells gave up to 56% for the spread and up to 13%
for the outer quantiles, and up to 31% of datasets with a q ≤ 0.05 (6 repeats, a control of
one field of 60 cells, field SD 1; audit 8 found 56% and 34% on its own design, now 4%
and 3%).

When a condition's cells may split into two groups on a feature where the control's do not (Sarle's
bimodality coefficient above 5/9 for the condition without a heavy tail, excess
kurtosis at most 2, since a skewed single-peaked feature reaches 5/9 too, and
below 5/9 for the control, in at least half of its repeats that can be assessed),
the summary says so and points to its figure: described, not tested, on every observation
pooled, on the feature's scale (the log of its values when its tests read log ratios), as
the spread and the quantiles. A repeat
whose coefficient is undefined, with fewer than 4 cells on a side or no spread,
leaves the denominator and is named ("1 repeat not assessed: 3 cells"), and a
condition with no repeat assessed is said not assessed (owner, 2026-10-05).

## The whole-table test: other feature tables

A feature table that is not read one column at a time, such as a DINO embedding, is tested
whole (owner, 2026-10-06; `sampling_unit.whole_table`, words in `workflows._whole_table`):
for each condition against its own control, does its centre in the table move away from the
control's, the same way in every biological repeat? It runs for every other feature table
of every report, beside the per-feature tests, and is the only test of this question in a
report without explainable features ([embedding-only
reports](../../common/setup.md#embedding-only-reports-no-explainable-features)). The comparisons
are the main rows of the contrast table (each condition against its own control, a control
against its parent); its rows across experiments are tested feature by feature only, as a
difference of log ratios has no meaning in an embedding, and the report says so once.

Each comparison scales the table's columns on its own two sides (owner, 2026-10-06): every
observation of the condition and of its control, in the repeats holding both, minus the
centre of its side in its repeat; each column is divided by the robust scale of these
within-group residuals, as the maps scale theirs (the MAD as an SD, the SD where the MAD is
under a quarter of it). Another condition's effect or a repeat's batch thus never changes
a comparison's scale: on all the observations, a condition shifted 4 SDs on one column cut
another comparison's power from 43% to 9% (audit 8); scaled on its own sides, it stays at 46%. A column that does not vary within
the groups is left out; a comparison whose sides hold one observation in every repeat has
no residual and is "not tested, one observation a side and repeat". The MFA weighting of
the combined space divides a whole table by one number, which changes none of the
statistics below.

- **Across repeats, the verdict.** The field is the sampling unit: each field's
  observations are averaged first (a field of one image is that image), and a side's
  centre in a repeat is the mean of its fields. Per repeat `r`, `Δ_r` = centre(condition) −
  centre(control); `u_−r`, the other repeats' mean shift, normalised; `s_r = Δ_r · u_−r`,
  positive when repeat `r` moves the way the others do ("shifted the same way in 4 of 5
  repeats" counts them). The test is one-sided, that the mean of the `s_r` is above 0, a
  paired t-test across repeats with its t **corrected for the repeats the projections
  share**: repeat `q` enters every `u_−r` but its own, so without an effect the `s_r` are
  positively correlated, by up to `1/(n − 1)` in a table of many effective dimensions, and
  the plain paired t rejected 8-20% of null datasets at 5% in the simulation below. The t is
  multiplied by `sqrt((n − 2) / (2 (n − 1)))`, its value at that largest correlation (`n −
  1` degrees of freedom). This is an asymptotic high-dimensional, low-sample-size (HDLSS)
  correlation correction, not an exact one: the correlation reaches `1/(n − 1)` only as the
  effective dimensions grow, so the test is close to calibrated in wide tables (7.5% at 3
  repeats in the simulation below) and conservative in narrow ones (plan v2, owner,
  2026-10-06). It needs 3
  repeats; with fewer, "not tested across repeats, 2 repeats". Beside each verdict (audit 10,
  owner, 2026-10-06): the smallest p an exact sign-flip test of its `n` repeats could give,
  `2^(1-n)` (0.25 with 3 repeats, 0.0625 with 5), so a smaller t-test p is read as resting
  on the projections' normality; and the repeats whose control holds fewer than 3 fields
  ("the control holds fewer than 3 fields in R6 (1)"), where one field can carry the
  repeat's shift (both in `tests_whole_table.csv`, `sign_floor` and `few_control`). Benjamini-Hochberg: the tests
  of one table form one family per sub-experiment, as the per-feature main rows do, never
  joining the per-feature families.
- **Shuffle test, exploratory** (owner, 2026-10-06): the distance between the condition's
  and the control's centres over the repeats holding both, against the labels of the units
  permuted within each repeat (999 permutations, all at once), `p = (extreme + 1) / (B +
  1)`, uncorrected. The unit is the highest one below the repeat the data name: the
  technical repeat (`technical_repeat`), else the analysis groups beyond the condition and
  the repeat (a `well` column in `group_cols`), else the field (the CSV's `shuffled`).
  Fewer than 40 distinct assignments, one well a side say, give no p. It is in
  `tests_whole_table.csv` only, never in the verdict or the answer: it asks whether these
  units differ, not whether the shift repeats, and shuffling fields counts any well effect
  the data do not name.
- **The effect size**: the length of the mean shift over the repeats in within-group SDs,
  on the comparison's scale: the root of the summed variances of the observations around their own group's centre (a
  side in a repeat), the typical distance of an observation from its group's centre. For one
  column it is a Cohen's d.

The text reads, per table and comparison: "DINO (384 columns): - THBS5_SiCol6a1 vs
THBS5_SiNC: shifted the same way in 4 of 5 repeats, p 0.03 (q 0.06) across repeats; the
centres 0.41 within-group SDs apart." A shift
reproducible across repeats is named in the answer's line, so "In short" mentions it,
and turns the marker to ✅. When none is, a comparison shifted the same way in every repeat
is named as a trend from 6 repeats only (owner, 2026-10-06): with fewer, the projections are
all positive without an effect too often (25% of null datasets with 3 repeats, 13-15% with
4, 7-9% with 5, 3-5% with 6; audit 8). The page shows the block under "Do the conditions differ?" and
saves the tests as `tests_whole_table.csv`. Observations missing a value of the table are
left out, counted. The cost is a few matrix products per comparison: under a second for the
ECM tables, little beside the per-feature work.

**Calibration** (`data/simulations/whole_table.py`, results in
`data/simulations/results/whole_table.csv`): 400 datasets per setting, 3, 4 and 6 repeats,
one image per field (6 a side and repeat) or 20 cells in each of 5 fields, 50 and 384
correlated columns, with and without a batch (a shift of each repeat and of each well),
even and uneven counts (2 to 10 fields a side and repeat), each comparison scaled on its own
two sides. Without an effect, the repeat-level test rejected 1.8-7.5% at 5% (mean 4.1%
without a batch, 4.4% with one; the highest, 7.5%, with 3 repeats, within two standard
errors of 5%); the plain paired t on the same projections 8-20%. The shuffle test, on fields
since the simulated wells are not named, rejected 3.0-8.3% without a batch, and with one it
is **anti-conservative**, as the cell-level screen is: 17-29% with one image per field and
38-62% with 20 cells per field, since a well's own shift counts for it; hence wells shuffled
when named, and never a verdict. Power, a shift of 0.3 within-group SDs in every repeat: 60%
with 3 repeats, 81% with 4, 98% with 6 (36%, 59% and 87% with a batch); a shift of 0.6: 96%
with 3 repeats (86% with a batch) and at least 99% from 4 (scaled on every observation of
the table, before audit 8: 2.3-7.5% without an effect, and 58%, 79% and 97% power).
In narrow tables the test is conservative, as its correction is set for the largest
correlation of the projections, reached in wide tables (audit 8, 400 null datasets each,
cells in fields): one column 2.8% at 5% with 3 or 4 repeats and 1.8% with 6, two columns
4.5% with 3 repeats, against 4.5% with 200 columns; and with very uneven fields (100 cells a
field in one repeat, 3 in the others) 0.8%.

## Reading them together

With three or more repeats, the paired t answers whether the effect repeats,
at a real 5%. The cell-level test, labelled with its false-positive chance,
says whether these wells differ, and the per-repeat d says by how much. In a
pilot with one or two repeats, only the cell-level test responds. Its label
says how much a positive p can be trusted, and the plan says what the next
repeat should change.

**When the repeats cannot be paired** (a `biological_repeat` column without a valid
`repeat_group`; owner decision 68). The report does not know which folder of a condition is
the same biological repeat as which folder of the control, and it never pairs them by their
folder names. It still runs the exploratory route: each condition against the control over
the whole table, with the cell-level randomization test (every observation an independent
draw, its false-positive chance beside it) and, where it can reach 0.05, the randomization
over whole units: the technical repeats (wells) when the table has them, else each repeat
folder as a unit of its own, called a "repeat folder" in every text (never a technical
repeat or a well: it is a whole repeat's folder). The verdict of each condition reads
"no repeats paired", and “Do the conditions differ?” is marked ➖ "No conclusion", whatever the screen finds:
no test across biological repeats ran. The paired t across repeats, the test of whether the effect is
reproducible, is skipped, and “Do the conditions differ?” says why, with the code (for example
`repeat_group_absent`) and the correction; `feature_discovery.csv` gives it in
`evidence_note` (`t test not assessed: repeat_group_absent`), and the page's plan says to
declare `repeat_group`, never to "plan at least 3 repeats". Nothing is normalised to the control of its own
repeat (the screen's normalised version divides by the control's mean over the whole table)
and no balanced test is made, since both need the pairing. `check` gives the same
reason as a warning. To get the paired test, add `repeat_group` to the FOV table, or declare
in the entry's settings that the folder labels are the repeats (`repeat_group = "<the
biological repeat's column>"` in `[entry.columns]`).

The plan powers the test that assesses whether the difference is reproducible across
biological repeats: the paired t-test on each repeat's log ratio of
the condition's mean to the control's (the difference of the means where a value is not
positive or the declared scale is the difference), with the spread of those values between the repeats and their sampling error
within one (a bootstrap of the fields as acquired, which also gives each repeat's
interval of d). The table gives the change it plans on (the geometric mean of the repeats' fold changes, or the mean of
their differences) beside
the mean d.

The plan is made at the design the user ran (a dataset is one experiment, pooled as
provided; a pilot of 1 or 2 repeats included): per condition, the fields a side each repeat
needs to resolve the difference (projected from its interval: fewer than acquired where it
is resolved), led by the repeats a paired test needs for 80% power at 0.05/m, m the
conditions of the sub-experiment, or of the declared experiment with
`Setup(experiment=...)` (what Benjamini-Hochberg asks at most), with the fields per
repeat as now and twice as many (`sampling_unit.repeat_plan`). The count starts at 3, the
paired test's minimum, never 2 (audit 10, owner, 2026-10-06). No verdict on what limits it
is printed (owner, 2026-10-02): from 3 repeats it contradicted the readings, and telling the
variation between repeats from the sampling within them is P10's question, which needs 5 or
more units.

**Same direction in every repeat, not significant.** A condition whose paired t is not
significant but whose repeats all went the same way is named as a trend only from 6 repeats
(`TREND_REPEATS`; owner, 2026-10-06, audit 8). Without an effect each repeat's sign is a coin
toss, so the exact chance that all `n` repeats go the same way is `2^(1-n)`: 25% at 3
repeats, 12.5% at 4, 6.25% at 5 and 3.1% at 6, half of that when the direction is stated in
advance (plan v2, owner, 2026-10-06). 6 is the first number of repeats where this chance is
below 5%. With fewer the fact is still shown, the direction in each repeat, never as
evidence. From 6 repeats "In short" names such a trend beside the significant features
("trend: b higher in every repeat (area), not significant"; audit 10, owner, 2026-10-06). The reading's opening explains only what applies to the repeats held (audit 10,
owner, 2026-10-06): the trend from 6 repeats, "with 3 repeats only large, consistent effects
reach it" at 3, and with 1 or 2 repeats only that the paired test needs 3.

**Three repeats** (plan v2, owner, 2026-10-06). With exactly 3 biological repeats, the
fewest the paired t-test needs, each verdict gives the change in each repeat, the change
overall and its 95% t interval (2 degrees of freedom; for a fold change the interval of the
mean log ratio, back-transformed): in the readings ("change ×0.65, ×0.45 and ×0.61 in the 3
repeats, ×0.56 overall, 95% t interval ×0.35 to ×0.917"), in the text's table of ranked
features and in the page's table across repeats. The section says once: "With 3 biological
repeats, very limited biological replication: each verdict gives the change in each repeat
and the 95% t interval of the change, which is wide; a change that is not significant is not
evidence of no change." The paired t-test itself is unchanged. `tests_across_repeats.csv`
and `feature_discovery.csv` carry each repeat's change (`repeat_contrasts`, `R1: 0.6463;
...`) and the interval (`ci_low`, `ci_high`) at any number of repeats.

**Three near-identical repeats** (audit 10, owner, 2026-10-06; judged against the scatter of
the fields since 26 December 2026). A paired t-test on 3 repeats divides by their own SD, so 3
repeats that happen to agree almost exactly give a tiny p. How closely can 3 repeats agree? At
best as closely as the scatter of their own fields allows: each repeat's change is known only to
the error of its fields (`fields_sd`, from how much whole fields differ within each well). A
verdict reproducible across repeats on exactly 3 repeats is said to rest on near-identical
repeats when their SD (`repeat_sd`) is so far below `fields_sd` that chance alone gives it at
most 1 time in 100 (chi-square of the variance with 2 degrees of freedom: under a tenth of
`fields_sd`). It is ⚠️ in the ranked features' cautions ("Rests on 3 near-identical repeats:
tortuosity for KD (SD 0.0018, fields alone 0.1)") and in the headline, whose marker is ⚠️ when
every verdict rests on such repeats (`feature_discovery.csv`: `repeat_sd`, `fields_sd`,
`near_identical`). The limit follows each feature's own fields: before, it was a fifth of the
median over the family, and a feature that hardly varies, such as solidity, fell under it
without agreeing more than its fields allow. With one field a side in a repeat the fields
cannot tell, and nothing is flagged. The test itself is unchanged; a moderated paired t borrowing the family's variance (limma-style
empirical Bayes) is one of the methods module P1 of the [validation protocol](../../common/validation.md) compares.

**The median beside the mean** (owner, 26 December 2026). The tables of the changes also give
the change of the median, in the same terms (`median_change`: each repeat's median against its
control's, over the repeats as the change is). The tests compare the means. When the two differ
much, a few very high or very low values move the mean: a mean 1.14 times higher with a median
0.96 times lower is a few very bright cells, not a brighter population.

**The repeats needed, for one feature and for all** (owner, 26 December 2026). The plan gives
the repeats when this feature alone is tested next time, and when every feature of the report is
tested together, which is how the verdicts here are corrected. So "3 alone, 5 together" with 3
repeats done and no verdict is no contradiction.

With a `target` column, the report also says whether the independent reagents of one
target (two siRNAs of one gene) are on the same side of the control in every repeat
(`contrast_repeats.reagent_agreement`; described, not tested).

## On the page

"Do the conditions differ?" opens with the features reproducible across repeats,
condition by condition, each with its direction, how many repeats agree, its q and
its d. With fewer than 3 biological repeats nothing can be called reproducible
(the paired test needs 3), and it says so: with 2 it gives the candidates of the
exploratory cell-level screen that go the same way in both repeats, with 1 every
candidate, said as exploratory. Then a heatmap of Cohen's d of every feature and
condition against the control (● passes the exploratory cell-level screen, ✓ also
reproducible across repeats, or reproducible alone where too few values left the screen not
run; hover a cell for its adjusted p-values), with the features
no condition makes a candidate named under it, then the best-ranked features (the
readout only when it ranks, or alone when none does), each with its text **for a
figure legend** folded under it: n biological repeats, wells per condition, cells a well
(with several controls, each condition counted in the repeats holding its own reference,
owner 2026-10-05; for a labelled state's share, the fields, one point each), what the points and bars show, the test and its correction family, and per condition
the change, the mean per-repeat d, the adjusted p and p, every number the one the
Across repeats tab gives for that feature and condition. Then the tests behind the
reading. These open with **the tests, in short**: the paired t-test on the biological
repeat means (it assesses whether the difference is reproducible across biological
repeats), the cell-level screen (exploratory: it compares the cells themselves; it does not show that the difference is reproducible), and, when they are on the page, beyond the mean and the reagents; what
Cohen's d is in each table (per repeat or on the cells); and what p and the adjusted p
are, with the family they allow for (the features and conditions, in each
sub-experiment). Then one table per test as tabs, each with p and the adjusted p
(Benjamini-Hochberg, the q-value) in their own columns and its data as CSV: across
repeats, every feature and condition with its direction in the repeats, its change
against the control (the condition's mean over the control's, a fold change; the
difference of the means where a mean is not positive, so a significant change can be
read for its size), the mean and range of the per-repeat d and its verdict (raw values
folded); the summary names the same change beside each significant feature; the
cell-level screen in the version the report trusts, with the balance of the repeats and
how often it gives p ≤ 0.05 with no effect for the readout (its other versions folded,
never one whose control comes from repeats the condition was not imaged in); beyond the
mean; reagents. The card's "Details" holds the section's assumptions only. The
readings condition by condition, the feature ranking, the tables within single repeats
and the plan for the next experiment are in the text report (`report_full.txt`), not on
this card (owner, 2026-10-02). The page calls the q-value the adjusted p throughout.

With several features, every test of "Do the conditions differ?" is corrected over
every feature and condition of a sub-experiment: the readout's paired t-test and its
cell-level screen take the feature discovery's p and q (`workflows._families`), so the
readout reads the same in its own table, the summary and the heatmap.
