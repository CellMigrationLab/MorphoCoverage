# The report's questions, in the order of the page

REPORT answers "I have finished imaging. What can I trust, and what can't I?" from every
acquired field of this dataset and the declared control groups. This page lists its
questions, R1 to R8 with the Foundation, then walks through the HTML page section by
section, in the order a reader meets them. How to run the report is in [Running a
report](running_a_report.md); what the codes and the status words mean is in [the
documentation's start page](../README.md#reading-the-question-tables). The text report
names each answer by its question. [optimise](../optimise/optimise.md) tests imaging plans.

## The questions

| # | Question | Answered by | Status |
|---|---|---|---|
| R1 | **Can my analysis detect the phenotype I care about?** Does the selected representation detect a declared positive control, and at what false-alarm rate? | `representation_control`: detection and false-alarm rates for declared controls, or "not assessed"; the unseen-state bound divided by the detection rate | done, for declared controls only |
| R2 | **Did I image enough?** With a control and other conditions, first: would the result stay almost the same with other fields of the same wells, and if not, about how many fields in each well would do; `sampling_unit.result_rules`, `workflows._answers` ([Did I image enough?](did_i_image_enough.md)). Then, separately, for the average or common phenotype, the phenotype distribution, and rare or minority phenotypes. | `sufficiency_report` (what each criterion says, by its own threshold), `adequacy_points` (when held-back FOVs confirmed it) | average: done. Distribution: partial (criteria exist; judged only through distribution distances, which are not zero-centred; the report estimates each well's fingerprint error from split halves of its fields, and compares the distributions between conditions beyond the mean in R7). Rare: with a label, the report says per well whether it was seen in `k` fields and the fields to see it from its observed field incidence; without one, partial (states seen in few FOVs and a planning line). **Benchmark** |
| R3 | **Would another representative FOV likely have shown something new?** What phenotype information might still be missing? | next-FOV novelty chance with its nominal bound, checked by `calibrate_next_fov_novelty`; what the FOVs rule out (about 3 / k) | done. **Benchmark** (calibration of a probability) |
| R4 | **What is limiting my sampling?** Too few FOVs, strong FOV heterogeneity, spatial correlation, rare-state clustering, or a poor representation? | the sampling profile of `microscopist_report`: design effect, variance components, redundancy distance, control detection, fields with new states; rare-state clustering by field (`sampling_unit.fov_clustering`, on labels from `unusual_objects`, which the report reads on values relative to each own control in its repeat and calls exploratory, plan v2, or any other source): field incidence against random objects, and the fields needed to see the state | done; clustering is only as good as its labels |
| R5 | **Which FOVs should I go back and inspect?** Unique states, strong influence, disagreement with neighbours, empty or unusual fields, copied fields. | `inspect_fovs`, one reason per line, no combined score, no FOV called an artifact; with `report(..., integrity=True)`, the fields the exact data-integrity checks name (`integrity_checks`: copied, reordered or scaled fields, shared or repeated observations, repeated summaries; [Data integrity](integrity.md)) are listed with them | done |
| R6 | **What can this dataset not tell me?** For example: too shallow to assess a 1% state, no positive control, no stage coordinates, only one biological repeat. | the closing section of `microscopist_report`, "What can this report not tell?": every limit in a line pointing to its section, which says what it needs (owner, 2026-10-06), then the notes to read the answers with (among them the fields the integrity checks name, which every answer still counts as independent fields); ceilings stay beside the curves they cap | done |
| R7 | **Do the features differ between conditions, and how confidently?** Each condition against its control: across the biological repeats first, the repeat as the replicate (SuperPlots): the direction in every repeat, the per-repeat d and from 3 repeats the paired t-test on the repeat means, raw and normalised; beside it, the lab's Plot&Stats cell-level test, labelled with its chance of p ≤ 0.05 without an effect, and balanced when the repeats are not; within each repeat, the tests over whole technical repeats; with a `target` column, the reagents of one target; with several features, which of them separate the conditions; and the plan of the next experiment at the design the user ran. The tests, their assumptions and limitations, and what the report and the page show: [Do the features differ between conditions?](conditions.md). | `sampling_unit.condition_contrast`, `sampling_unit.feature_discovery`, `sampling_unit.feature_ranking`; section 9 of `microscopist_report`; run by the `report` workflow whenever a control condition is declared and others exist | done, descriptive: what these fields support about a difference under this feature; generalizing needs independent repeats. Whether `k` fields a side preserve each repeat's difference from the control is `retrospective.effect_preservation` (standalone; in OPTIMISE once the multi-group outcome contract is settled, open work item 2) |
| R8 | **Are there groups of cells, and is a condition enriched in one?** Groups of cells that sit together on all the declared features, found on every condition pooled (a rare phenotype is one of them, whatever its condition), then each condition compared with the control on its share of cells in each, across the biological repeats. | `sampling_unit.find_populations` (HDBSCAN on a UMAP of the robustly standardised features, every cluster listed as an exploratory group, validated on the images, with the simplest feature rule that picks it out), the enrichment by `feature_discovery` on each population's 0/1 column (the paired test on the repeat shares); the PCA and UMAP ring them | done (owner, 2026-10-02) |

## Foundation: why count fields, and not only objects?

All three moments rest on one foundation, measured first, before any
question is answered. Published cell-number guidance answers a legitimate
question: given a representative sample of objects, how many are needed for
the quantity of interest? Zweifach (JCB 2024) asks how many cells to average
for a target averaging error and assumes a spatially uniform sample;
Marcotti et al. (JCS 2026) ask when the descriptors of a metric stabilise as
cells are subsampled at random from every imaged field of a well. Neither
paper is wrong under its assumption. A microscope, however, acquires
phenotype observations through spatial fields, not as an arbitrary random
sample of individual objects: every object of a field enters together, and a
microscope that stops early acquires whole fields, not the random cells the
JCS saving argument ("a few hundred cells is enough") draws after the whole
well was imaged.

Objects therefore remain the phenotype observations (what states exist, how
frequent they are), nested in fields (how those observations entered the
acquisition, and what another field would add), nested in samples and
repeats (what supports inference across conditions and experiments). We
count fields not because objects stop being meaningful, but because fields
describe how the object population was sampled.

Whether that matters for a given dataset is measured, not assumed, and it
depends on two things: how much of the variance lies between fields and how
many objects a field holds. The design effect of a mean from whole fields is
about `1 + (m - 1) * ICC` for `m` objects per field and between-field share
`ICC`, so a small between-field share with hundreds of objects per field
still makes an object count badly understate the sampling error, while
with a few dozen objects per field the error, though larger than random
objects give (about 1.5 times on idr0028, about 30 objects per field), can
stay small enough for the target. Fields are not assumed independent either: neighbouring fields can
be alike, and whole-field resampling is then itself optimistic. For
resampling and replay the rule stays absolute: the objects of one field
enter together and are never drawn, bootstrapped or revealed individually.

When every field holds one observation (one cell per image, as in manual
single-cell imaging), fields and observations coincide, and the field questions
run on the rows as fields (owner, 2026-10-06, replacing the earlier "not
applicable"): the Foundation gives the spread over fields (a design effect of 1
by construction), R4 the unusual images, R2 and R3 novelty across fields with the
field version of the definition of new (a field's observation is new when no
other field holds one within the radius: a state seen once, exploratory until
module P10 of the validation protocol; `support_novelty.per_field`, which the
estimator applies on such data, so `optimise`, `benchmark` and a live session
judge it alike), R1 the positive control judged by it, and R7 one d
(`workflows._one_per_field`). Only the ideas within a field are said not to apply,
once: unusual cells or a labelled state clustering in a few fields, and the
count rule checked with whole fields (random cells and whole fields are the same
draws).

The Foundation reports, per analysis group: objects per field; the
between-field share of variance, the design effect and the fields that
differ more than random objects would (`sampling_unit.fov_variability`); the
mean-precision rule and the JCS stabilisation, each run with random objects and with
whole fields (`object_rule_check`, `descriptor_spread_check`; also P5);
whether labelled rare or unusual states are spread over the fields or
clustered in a few (`fov_clustering`, reported under R4; a group whose smallest possible
permutation p, the share of shuffles reaching the fewest fields its objects could fill,
cannot reach 0.05 is left out and named, and a state not found clustered reads "no clustering
shown", never "spread like random"; a group where none was found reads "15 cells scored in
3 fields, none unusual", a technical repeat holds a state when one of its fields holds at
least the minimum count of it, and a group whose repeat holds no own control is "not
assessed: its own control is missing from the repeat", never said to lack values; owner, 2026-10-06,
audit 10); and, where stage
coordinates exist, the distance over which neighbouring fields are alike
(`redundancy_distance`, reported under P7; not yet run by the `report`
workflow). Whether the imaged positions were the right ones is a separate
question that needs a table of every candidate position (P9, `sampling_frame`). Its conclusion is
descriptive, in measured quantities, not a verdict: on this data, a mean from
whole fields has an error so many times that of one from as many random
objects (the error, not the variance; owner, 26 December 2026), and the published object count met or missed its own target when
its objects came as whole fields. It is the first section of
`microscopist_report`. The results on the committed data, in plain language,
are in [Objects or fields?](objects_or_fields.md).

## The page, section by section

The closing section, "What can this report not tell?", lists the same limits in the short
and the full forms, one line each ("not assessed (the reason is in that section)", "Answered in part: the reason
is in that section"), the reason stated only in the section; the page, which
leaves out the sections it cannot answer, keeps the reasons in its closing card (owner,
2026-10-06). The rules' provenance, such as "[fixed_fov (target_fovs=8)]" or a config id, is
printed in the full text report only, never in the short report or on the page (owner,
2026-10-06). A stratum where the positive control was not imaged says so, apart from
one where it was imaged empty, and a single reference group is named as the reference, the
groups it scores as scored (audit 10, owner, 2026-10-06).

Every prose line of the text report is wrapped at 100 columns, tables apart, and each
assumption is said once per section, so the "Shown" note of “Did I image enough?” comes once, not once
per feature; a field the inspection lists for a new state alone is not said to be "simply a
large field" (audit 10, owner, 2026-10-06).

`microscopist_report` assembles the answers in the order of the questions above, with
a sampling profile of measured quantities; a question without its analysis says "not
assessed" and what it needs. Every result records the acquisition it was computed on (the
digest of its typed FOV keys, `_acquisition`), `redundancy_distance`'s `RedundancyResult`
included: results of two acquisitions are refused together, and so is a result that records
none (rebuilt by hand or edited), alone or beside others; it is never assembled with a note
(owner, 2026-11-14, Q-MC-a). The HTML page orders the same answers by what a reader acts
on first.

Every section has one question as its title, then the answer, a general text (what is shown and how
to read it), a figure or a table, its legend (closed at first) and "This assumes". The rest is under **Details**.
Every answer is one of a fixed list: `workflows/answers` holds one module per section, with its
rules and all its possible answers. No answer interprets one case. The words follow what you
measured: cells, nuclei, tracks, patches or lanes. A section without content is left out,
for every kind of data by the same rule.

**In short** has one row for each condition: is there a reproducible difference, was enough imaged,
and what should you add. The numbers are those of `report.results["answers"]`, also saved in
`results_and_advice.csv`: its `d` and `p` are those of the page, and
`mean_of_the_d_of_each_repeat` is what "Did I image enough?" is judged on.
Below the table, one sentence says how many of the tested comparisons are reproducible, and how many
would be by chance if nothing differed ([how it is counted](conditions.md)).

### Any issues with your images?

This card lists what preprocessing found in the images and their outlines, and nothing else. Without
the results of preprocessing the answer is "Not known", and Details say how to run it. A table
without fields of view (a blot) has no such card.

### Any issues with your measurements?

This card opens with what the checks of the tables found: the data checks; the integrity checks,
whose fields are listed in this card; and three checks of the values:
**fields more alike than chance**, a feature whose field means agree more closely than
cells drawn at random would let them in at least half of the groups, a lower-tail
analysis of variance at p < 0.001, as values normalised per image, rounded or copied
make them; and **few distinct values**, a feature whose most common value holds 90% of
its observations, or that takes at most 25 values with the most common holding a third,
kept in the analysis but named; and **duplicated or derived features**, declared features
that repeat one measurement, one row per group: copies, exact affine relations such as
1 − x or a change of units, and near copies at |r| ≥ 0.999, so that one measurement counts
several times in each list of tests, and with several controls also within each
experiment, a relation found there only named with where it holds; nothing is dropped,
keep one of them, owner 2026-10-05); and the **acquisition anomalies**, as quality
control, never a biological verdict: the fields 5 SDs or more (an engineering QC threshold)
from the median of the other fields of their condition and repeat, in groups of 8 fields or
more (`sampling_unit.acquisition`). A feature is read on the scale its tests read: the log
of the field medians when every value is positive, else the medians, or the scale declared
in `Setup(scales=...)`; the SD is one robust scale per feature, pooled over the groups:
1.4826 times the median absolute deviation of every judged field's difference from the
median of its group's other fields, their SD only where that is 0 (most of them tied). Each
flag gives its relative difference (a fold from twice or half). The fields far on most features
come first and none is left out (owner, 29 December 2026); the line says how many
flags chance alone would give, were the differences Gaussian; with one observation per
field, that it reads single observations, a field it names then not listed again as a new
state in “Any issues with your measurements?” (owner, 2026-10-06, audit 10; before, raw values and the larger of the
robust SD and SD of the 7 other fields, which flagged about 5 of 174 null log-normal fields
and fields 1% apart). With several controls the controls apart
in intensity (owner, 2026-10-06, plan v2)
and a line naming what
was not declared and so not checked; the tables, what was checked (the
declaration in short lines) is under "Where are my results?".

Then the card lists the copies the integrity checks found, in a table of their own (a field and
the one it holds the data of; the answer counts them apart: "6 copies of fields and 4 of 133
fields"), and each other field to open with why: those far from the other fields of their condition and repeat (the
acquisition anomalies), then those that sway the result or have an unusual count. Its code
runs the report again without the fields the images show to be artefacts, every field
listed commented out, to uncomment: removing a field is opt-in. The fields that show a
state no other field shows are a card of their own ("Do some fields hold a new kind of cell?"), only when asked for
(`new_kinds = true` under `[entry]`; owner, 2026-12-29), to look at and never among the fields to remove (owner, 2026-10-06, audit
10; before, one card listed them with the others and its code removed every listed field
unless its line was deleted). A field sways the result when leaving it out moves its
condition's mean in its repeat, every cell weighing one as in the paired t-test, by
10% or more, and that change stands out from the other fields' of its group: more than
3 robust SDs (1.4826 times the median absolute deviation, their SD where that is 0, most
changes tied; owner, 2026-10-12) from the group's median leave-one-out change. With 3-5
fields a group, leaving almost any field out moves the mean by 10%, so the 10% alone listed noise; a group of fewer than 4 fields is not judged,
nor is a feature with a value in fewer than 4 of its fields,
and the groups are named once (owner, 2026-10-05). The reason gives the condition's
change against the control and the paired t-test's p with the field and without it (a
control field: the condition it moves most), on the values the test compares (raw with
several controls). A group that no comparison of its repeat holds (a condition without its
control in that repeat, or a control beside no condition) has no result to sway: it is named
as not judged (a comparison whose mean is missing on one side is named with that reason), and
when no repeat holds a condition and its control (an unpaired design) influence on the result
is never said to be checked: the report then screens the conditions over the whole table,
and influence is judged on the field-weighted mean, as without biological repeats (read
alone, the paired contrast's answer says that influence was not assessed, and why). With one
paired biological repeat (n = 1) the result is that repeat's change alone, with no test
across repeats, so influence is not assessed either: the answer reads "influence not
assessed: one paired biological repeat", and the groups of that repeat are named. This is
decided for each condition against its control: a condition paired with its control in one
biological repeat only is not judged, even when other conditions have three repeats or more,
and the answer names it ("influence not assessed for drugB: one paired biological repeat");
the control's fields are still judged against the conditions with more repeats. Without a
control, it is the field-weighted mean of its group, by the
same rule.

"Influence checked" means at least one group was weighed: a field left out and the result
recomputed (owner decision 13, 15 December 2026). When every group has fewer than 4 fields, or a
mean of 0, no field could be tested, and the report says that influence on the result was not
checked, with the reason ("no group could be tested by leaving one field out (fewer than 4 fields
in 6 groups)"), never that it was. With one group weighed, influence is checked and the groups
set aside are named. A pilot with 3 fields a group therefore reads "not checked": the field is
the sampling unit, and a group needs 4 of them before leaving one out says anything.

The new states are exploratory, said once in the section, and judged against the definition
of new's own null rate (`strategies.novelty_null`): the share of a homogeneous population's
fields it calls new at the group's size, the same fields and observation counts with
independent Gaussian features, through the same transform, simulated and cached. Above 20%
the group's new states are not listed: "not informative with 8 fields in 17 features" (17
features, one image per field and a radius of sqrt(17) called 81-99% of null fields new).
Beside the fields that hold new states, the count false alarms alone would give: from the
declared reference's false-alarm rate with a positive control, else from that null rate,
"new states come from 4 fields, with 23 cells in all; false alarms alone would give about 8, up to
25, ..., a number that can be far too low on real data". The report never says that they are more,
or no more, than chance: open the images.

`inspect_fovs` lists fields to reopen, one reason per line with its numbers: a new state (support novelty), influence on a declared FOV-weighted summary (mean or an interpolated quantile) that also stands out from the group's other fields (`influence_spread`, 3 robust SDs from the median change; groups of fewer than 4 fields not judged; owner, 2026-10-05), an observation count far from the median, or a difference from the nearest stage neighbours. `novelty_cols` names the features the new-state reason is judged on, so the other reasons can read the readout. There is no combined score and no FOV is called an artifact.

### Your dataset at a glance

Three questions, each with its answer, its figure and its own Details (owner, 29 December 2026).

**Do the conditions look different overall?** For each condition, the share of the closest
neighbours of its cells that come from the same condition, against chance.

**Which cells are alike?** The PCA and UMAP of every observation on all the features, one map per feature table:
[Feature tables and maps](feature_tables_and_maps.md). The groups below are in its Details.

**Which conditions are more similar to each other?** See the next section.

Every figure of the page has the text for a figure legend and its static figure (PNG and PDF)
folded under it.

### Which conditions are more similar to each other?

Under the maps, with 3 conditions or more (owner, 28 December 2026). Three small figures compare
every two conditions over all the features at once; "Enlarge" shows every name and number, and
`condition_similarity.csv` holds them. With several feature tables, the buttons above the figures
choose all of them together (“Combined”, shown first) or one alone; so do those of the closest
neighbours, the map and the groups.

- **A, how far apart?** In each repeat, the features are put on the control's scale (its mean
  and SD; without a control, the SD within the conditions). The distance is that between the
  mean cells of the two conditions, less what chance gives (the same distance when their fields
  are mixed), then the mean of the repeats. 0 means no further apart than chance.
  Mixing the fields of two very different conditions gives a larger chance distance, so with few
  fields a large difference reads smaller than it is (a shift of 2 SD reads about 1.5 with 8
  fields).
- **Features that say nearly the same count once.** Features whose rank correlation is about 0.7
  or more form a group, and each group has the same weight. No feature is dropped. With
  other feature tables, the named features count for one half and all the other tables
  together for the other half.
- **The tree** joins the closest conditions first. It is not a test: a tree always draws groups.
  A blue branch comes back in 80% or more of 1,000 trees made from fields drawn again.
- **B, exploratory p:** the fields of the two conditions are mixed at random within each repeat
  (1,999 times).
- **C, reproducible p:** a one-sided t-test over the biological repeats that the distance is
  larger than chance (on the log of their ratio), from 3 repeats. A small p says that the two are
  apart, not that the difference is the same in each repeat: other features can differ each time.
- **–** marks a square that was not tested; the legend says why.
- **†** marks two conditions that were never in the same repeat. Their distance goes through the
  control, can hold a difference between the repeats, and has no p.

When the repeats of the conditions cannot be paired, or the design is declared unpaired, nothing
is compared here and the page says why. A condition with fewer than 2 fields, or that shares no repeat with the others, is named and left
out. With more than 20 conditions, the control and the 19 furthest from it are drawn. Neither p is
corrected for the number of pairs. A large p does not show that two conditions are the same.

The same tree gives the heatmap of every feature a second order: "Clustered" puts similar
features, and similar conditions, next to each other: agglomerative hierarchical clustering with
average linkage, on 1 minus the Spearman rank correlation (whatever its sign) for the features, and
on the distance above for the conditions.

### Are there distinct groups of cells?

Population enrichment is exploratory (plan v2, owner, 2026-10-06): not yet validated by the
benchmark of [the validation protocol](../../common/validation.md), and the report and the page
say so once in this section.

“Are there distinct groups of cells?”, in every report, finds
groups of cells that sit together on all the declared features, from every
condition pooled. The candidates are the clusters of HDBSCAN (scikit-learn) on the
UMAP that the map shows (owner, 1 January 2027; a UMAP of 5 dimensions before), a
cluster holding at least 0.5% of the cells (and 15). The map is made of the robustly standardised
features, on their first 30 principal components when there are more. Look at it with the values
searched, which the page names: “Raw”, or with `normalize`
“Normalised”, and the values centred per repeat for other feature tables. With two features only, the page has no map. Every cluster is listed as a **group**
(`G1`, `G2`, ...), exploratory: none is rejected, since a group is where a hypothesis starts
(owner, 28 December 2026). HDBSCAN cuts data without any group into many pieces, so two values say
how far to trust the list:

- a group **stands clearly apart** when 96% or more of its cells' 10 nearest neighbours are in it
  too. On 2 features, or when the cells lie along a line, pieces of an even cloud can pass this limit too;
- the cells **may be one cloud** when no group reaches these 96% and HDBSCAN, allowed to answer "one
  group", finds no other.

The answer is "No group stands clearly apart" only when the cells may be one cloud **and** no group's
share differs from the control (p ≤ 0.05 in the test across the repeats, below; owner, 29 December
2026). Very large nuclei under a drug, for example, come in all sizes, so they do not stand apart, but
their share differs. When a share was not tested (no control, fewer than 3 repeats, a condition not
compared), the answer only counts the groups. The table of the groups is on the page in every case,
and a faint real group can be in it.

Whether a group is a separate state or the end of a
continuum (the most elongated cells of a gradient, say) is left to the images:
no test of a gap of low density, along the line between the centres or along a
held-out discriminant, told the two apart reliably at the sizes of an experiment
(owner, 2026-10-02). Each group comes with the simplest rule on the features that
picks out its cells (at most two thresholds from a balanced decision tree, in the
features' own units), fitted on all the cells, with the share of its cells it finds
and the share right of those it picks when the same procedure is refitted with whole
fields held out (5 folds of fields, scikit-learn's `StratifiedGroupKFold`, fewer
with fewer fields; the cells of one field held out for a group in one field: "within one field"):
these describe the procedure, not the exact thresholds shown (owner, 2026-10-05);
"What to do next" names a few
of its fields, to validate on the images, and gives the code that labels
it with the rule and declares it as the rare phenotype (see below for when). A cluster holding most
cells is the main population (`P1`), the rest of the cells. On constructed data
(`data/simulations/group_free.py`, 10 data sets of each kind, two conditions without any difference, 3
repeats) a separate blob is listed as a group its rule finds. Data without any group gave 1 to 39 groups on
average. The cells were said to be possibly one cloud in 7 to 10 of 10 runs of each kind of these data.
**The answer was "No group stands clearly apart" in 1 to 9 of 10 of these runs**: with
many groups, the share of one of them often differs by chance (1 test in 20 has p ≤ 0.05), and the answer then
counts the groups. The same answer can cover a real group: 5% of the cells moved by 2 SD, as many in both
conditions, were listed as a group in 9 of 10 runs, and in all 10 the answer was still that none stands clearly
apart. A planted group of 1% of the cells moved by 3 SD on four features was listed in every run; moved by 2 SD,
in 1 of 10.

The limit was 91% until 29 December 2026. **Features that repeat one another make a flat cloud, whose pieces
hold 91% to 95% of their neighbours.** How often a group stood clearly apart, in 10 runs each:

| Data | at 91% | at 96% |
| --- | --- | --- |
| no group: ten features that measure two things | 5 | 0 |
| no group: ten skewed features that measure two things | 6 | 0 |
| no group: twelve features that follow one size | 5 | 1 |
| no group: counts, 5 features | 4 | 0 |
| no group: 2 features | 10 | 3 |
| no group: a line, 3 features | 9 | 2 |
| a real group, 5 SD away in ten features that measure two things | 10 | 9 |
| a real state, one of five | 8 | 6 |
| a real group of 5%, moved by 2.5 SD on four features | 3 | 0 |

So a group below the limit can be real: open its images. Groups overlapping strongly on every feature are not told apart. Without a group the answer is "No group found.":
the clustering cut no cluster, which says nothing of a
continuum or of rare states (owner, 2026-10-05). With [other feature
tables](feature_tables_and_maps.md#other-feature-tables-embeddings), the groups are searched
in each space apart, the named features, each table and the weighted combined space,
and each distinct group is reported once, naming the spaces that found it (groups of two
spaces merged at a Jaccard index of 0.5 or more); a group the named features did not
find has no rule ("found in DINOv2 only; no rule in the named features describes it"),
and the enrichment tests run on the merged list (owner, 2026-10-06). With `normalize`, the
groups are searched on the normalised features; a cell whose condition has no own control
in its repeat has no normalised value, and those cells are named once, apart from the cells
with a missing value ("36 cells of b1 and b2 in R4 left out: no own control"; owner,
2026-10-06, audit 8). Each group is listed with its share, the
features that set it apart, its neighbours inside, its rule, the fields and
repeats it is seen in, and the share of its cells in its largest field (a group
living mostly in one field may be that image's artefact; the table, `Populations.table`,
also counts the technical repeats holding it, `largest_field` and `technical_repeats`;
owner, 2026-10-05); then each condition is compared with its own
control on its share of cells in it, per biological repeat, on the log odds of
the shares (a small share is as steady there as a large one), by the paired
test across repeats; the main
population is listed but not tested, and a population absent from a condition
and its control in every repeat is not compared (absent from both in some
repeats only, or holding every cell of both, it counts as no change there, a log odds ratio of 0, and the
repeat stays in n). A declared label is matched to the population that holds
it; a group 90% or more of whose cells carry the label is the label's own, and
is not tested a second time: its share is compared in "Do the conditions
differ?", and the card says so. The PCA and UMAP ring each population and group (click its legend
entry to hide it), can be coloured by condition, population or any feature, and,
around points drawn with the lasso, list the conditions and populations they
come from (no effect size: every Cohen's d of the report is computed in Python,
by `statistics.cohen_d`, as in the condition matrices; #656).

Read against the conditions (owner, 2026-10-06, audit 10): a condition more or less common
in a group across repeats is exploratory, never "reproducible"; the table names the condition
whose share differs most from the control; a group whose cells all lie in one image is "not a
result", is not counted among the groups to validate and is never the one suggested (owner, 26
December 2026); a group's defining features are its cells' d
against the cells of the control they are compared with (a group mostly of a control,
against every other cell), and with several controls and no `normalize` the groups are
found on the values normalised to each own control, as the experiments have their own
controls, so raw values pooled across experiments do not make a group "low area" while
“Do the features differ between conditions?” reads the condition higher; when a control mean is zero or negative there, the
groups are found on the values as given and the report says so ("Clustered on the values
as given, not normalised to each condition's own control: ...", audit 12). The most different condition is the one of the
largest difference of shares, then of the smallest p; a condition on one side in every repeat reads as a
trend only from 6 repeats, as for the features, and with fewer than 3 repeats "not tested"
("higher in both repeats, not tested"). A rule that thresholds a feature with few distinct
values says so. "What to do next" names a few of the group's fields with how many of its
cells they hold, and suggests declaring the group as the rare phenotype only when it holds
at most 10% of the cells, an engineering threshold, not a calibrated one, and is not mostly
one condition. Both defaults are kept: this 10% suggestion, and with several controls and
no `normalize` the groups found on values normalised to each own control (owner,
2026-10-06).

**Each group's share, without the report.** `workflows.population_shares(objects, fovs, setup)`
finds the same groups and gives, per group, condition and biological repeat, the number of cells
and the share in the group (`table`), the same exploratory test (`tests`) and a figure with one
point per biological repeat (`figure()`). With `folder="results"` it saves the figure and both
tables. A table without fields of view is read with `fovs=None`; without biological repeats the
shares are shown and nothing is tested.

**Against the 5 dimensions used before**, on 20 data sets of each of the 25 kinds (1 January 2027): without any
group, one stood clearly apart by mistake in 4% of the runs (8% before), and the answer was that none stands
clearly apart in 45% (21% before). A planted group was listed in 73% (76% before), with 4 groups listed on
average (10 before). What was lost is the faintest groups, mostly missed by both: 1% of the cells moved by
2 SD, in 1 of 20 runs (3 of 20 before), and 3% moved by 1.6 SD, in none (2 of 20 before).

**Would other fields have shown the same groups?** The report does not answer this apart, because in made-up
tissues the answer added nothing (`data/simulations/group_repeatability.py`, #397). Groups were found twice,
on two sets of 5, 10 or 20 fields with none in common. This was run before 28 December 2026, when only
clusters with 94% or more of their neighbours inside were listed; the report now lists every cluster:

- In these made-up tissues, nearly every group found was a real state, and came back in the other fields: in all cases from 20
  fields, less often for a state of 6% of the cells or one in a fifth of the fields.
- **A group can come back and still be an artefact.** Half of the fields stained otherwise gave a group
  every time, in both sets. This was the one kind of artefact tested that spreads over many fields. Here, coming back did not tell real groups from false ones. In how many
  fields a group lies, which the report prints, did better.
- An even cloud and a bent gradient gave no group. A single field shifted as a whole gave one nearly every time;
  it lay in that field only, as the report says of such a group.
- Finding no group does not show that there is none: with 10 fields, a state of 6% of the
  cells was missed by at least one of the two sets in about 45% of the runs.

So look at the images of a group, and check that it does not follow the staining, the plate or the day.

### Do the features differ between conditions?

“Do the features differ between conditions?”, each condition against its control: [Do the conditions
differ?](conditions.md), with the tests, the contrast table of several controls, and what
the page shows. A condition is compared only with the control of the same biological repeat:
when no repeat holds both (an unpaired design, as when each condition comes from different
patients), the paired test cannot run, and the exploratory screen runs instead, as when the
repeats cannot be paired at all: each condition against the control over the whole table,
labelled exploratory, the design named with its code (`W_REFERENCE_UNPAIRED`), and the values
per repeat descriptive only. The readout's figure gives no d between conditions imaged in
different repeats (panel C and the pairs table leave them out); the screen's whole-table d is
in the answer, labelled exploratory. The answer is then "Not known: no repeat holds both the condition and its control." Declare `design = "unpaired"` and “Do the features differ between conditions?”
opens with Welch's t-test on the biological-repeat means instead ([when each condition comes from
different biological repeats](conditions.md#when-each-condition-comes-from-different-biological-repeats)).

### Did I image enough?

“Did I image enough?”, R2 with the next-field question R3: [Did I image enough?](did_i_image_enough.md).

In its Details, how much the fields and the wells differ (R4 and the Foundation above). Their results
on the committed data, in plain language, are in [Objects or fields?](objects_or_fields.md).

### Is the difference from the control seen, and what should I add?

One table: each feature and condition, with a symbol for each repeat, the result over the repeats and
what to add (`report.results["answers"]`). Its Details show each repeat alone, one feature at a time.

### Would I see a known effect?

`representation_control` judges declared positive-control FOVs (and positive cells planted into reference FOVs) against random reference FOVs holding observations, paired within `pair_cols`: detection and false-alarm rates, "positive only" without a reference, "not assessed" without a control. It also measures both rates leaving one field out within the analysis groups of the inspection (`lofo_group_cols`), which the report's chance clause ("false alarms alone would give about 8, up to 25, of the 336 fields judged, so these are compatible with chance"; audit 10, owner, 2026-10-06) and its detection-adjusted bound read, pooled over the strata of `pair_cols` and said so ("pooled over all plates", owner, 2026-10-05).
A positive control recognized no more often than the reference's false alarms is "cannot
tell the positive control from the reference with this definition of new", not judged (➖),
and “Did I image enough?”, “How many fields should I image next time?” and “What did the extra fields buy?” say so: a definition that tells
nothing apart says nothing about the features (owner, 2026-10-06, audit 10).

**The features answer first** (owner, 26 December 2026). The check looks only for cells unlike
any cell of the reference, so a drug that shifts every cell a little can be plain in the
features and missed by it. The answer therefore reads the features compared for the
positive control: "Yes: 16 of 36 features are reproducible.", "Seen: ..." with fewer than 3 repeats,
"No: 0 of 36 features.", or "Not known" with the reason. The check for new kinds of cells is in
Details, exploratory; when it misses the positive control, the text report lowers its answers on
the number of fields.

With a label and no positive control, “Would I see a known effect?” is answered by the label: for each labelled cell, whether
the nearest cell of another field (on the declared features, robustly
standardized as the other spaces of named features are, the SD where the MAD is under a quarter of
it, each explainable table weighted by MFA when there are two or more; owner, 2026-10-06,
audit 8) and of the same condition is labelled too, against the share labelled within the
labelled cells' own conditions, with `minimum_detection` as for a positive control; the
features that separate it compare labelled and unlabelled cells of one condition, each
feature centred on its condition's unlabelled cells (owner, 2026-10-06, audit 10: a label
more common in a condition that shifts a feature was otherwise read through that shift). Every labelled cell is looked up
against its true nearest cell of another field, and the answer gives how many were
assessed. A declared label the check cannot assess (fewer than 5 labelled cells, no
unlabelled cell to compare, a missing feature value, or no labelled cell with a cell
of another field) is answered ➖ "declared, not assessable" with the reason, never
as if no label were declared (owner, 2026-10-05).

### What to do next

An answer that calls for a look at the images ends with **What to do next**: a
sentence, and the code to run it on `result`, `objects` and `fovs`, folded under
"Show the code". After "Any issues with your measurements?", once the images confirm that a field should
be excluded, the report again without it (the code lists every flagged field, the
integrity checks' included: delete the line of each one to keep); after a group, open
the images of its fields, then label it with its rule and declare it as the rare
phenotype (`RareTarget`, `rare_label`, its share of cells the rule's), so the report
says whether it was seen in enough fields.

### How should I plan the next experiment?

A table gives, for each goal, what you need and what you have: the differences that you see now,
smaller differences, a precise mean in every well, more reproducible differences and rare cells.
The Details have two lists to pick from, each choice with its code filled in from these data. That
code needs the tables in Python: `open_folder` (`morphocoverage.workflows.open_entry`) opens them
from the folder of a report.

- *Want to optimise your imaging?* What the next experiment should get right: the mean
  of a feature in every well (the readout first, then the features reproducible across
  repeats; with the readout, how the stopping rules did on these fields), a group of
  cells or the declared rare phenotype seen in at least 2 fields of every well (planned
  on the condition where it is rarest among those that show it, the conditions where it was
  not seen named and not planned for), the declared fingerprint: `optimise` on these
  data, with field counts that fit the wells once its reservoir is held back. A
  difference from the control is planned in biological repeats, not fields: for each
  condition not yet reproducible across repeats, the repeats the paired t-test would need
  for 80% power, times 1.5, with the cells as now and twice as many (with fewer than 3 repeats, how
  many to plan), and no code.
- *Want to focus on a specific phenotype on the microscope?* Stop each well once a group
  or the rare phenotype has been seen in 2 fields, or once enough fields without it show
  it rarer than where it is rarest here (`RareIncidenceStrategy`, with
  `live_session(..., objective=ObjectiveConfig("rare_discovery", rare=target))` so the
  stop does not wait for a mean), the acquisition labelling each field's cells as it
  writes them; or once the standard error of a
  feature's mean, as its stopping rules estimate it, is small enough, or the stopping rules
  declared in the Setup are met (the other declared targets
  cleared, so the stop does not wait for rules it does not run). Live decides when to
  stop imaging a well, not where to image.
