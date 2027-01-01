# MorphoCoverage report

**How to read this report**

Each card has a question, the answer, how to read what is shown, and what it assumes. “Details” has the tests and the full tables. Underlined words open the glossary.

A field (field of view, FOV) is one position that you imaged.

A repeat is one independent experiment.

Each cell is counted once, as its own measurement. A test on all cells describes the cells measured and finds candidates. To claim that a difference is reproducible, you need at least 3 biological repeats.

No p is corrected for the number of tests: among many tests, some p ≤ 0.05 arise by chance.

## What did I image?

270 cells in 54 fields, none empty. 3 conditions, 6 repeats. Control: ctrl.

This card counts what is in your tables. Details give the numbers for each condition and repeat.

This assumes: The names of conditions and repeats in your files are right.

**Details**

### Imaged, for each condition and repeat

condition | 2026_01_05 | 2026_01_12 | 2026_01_19 | 2026_01_26 | 2026_02_05 | 2026_02_12 | All repeats

ctrl | 3 fields15 cells | 3 fields15 cells | 3 fields15 cells | 3 fields15 cells | 3 fields15 cells | 3 fields15 cells | 18 fields90 cells

strong | 3 fields15 cells | 3 fields15 cells | 3 fields15 cells | 3 fields15 cells | 3 fields15 cells | 3 fields15 cells | 18 fields90 cells

vehicle | 3 fields15 cells | 3 fields15 cells | 3 fields15 cells | 3 fields15 cells | 3 fields15 cells | 3 fields15 cells | 18 fields90 cells

All conditions | 9 fields45 cells | 9 fields45 cells | 9 fields45 cells | 9 fields45 cells | 9 fields45 cells | 9 fields45 cells | 54 fields270 cells

## In short

Each answer is explained in its own section, the full table is in Details.

condition | Reproducible difference from ctrl? | Imaged enough? | What should I add?

strong | ✅ Yes, for 2 of 3 features. | Not known: at least 5 fields for each condition in each repeat are needed.

- At least 5 fields for each condition in each repeat: 1 feature.

vehicle | No (0 of 3 features). | Not known: at least 5 fields for each condition in each repeat are needed.

- At least 5 fields for each condition in each repeat.

strong, DINO1 | ✅ Yes. | Not known: at least 5 fields for each condition in each repeat are needed.

- Shown with the data you have.

vehicle, DINO1 | No. | Not known: at least 5 fields for each condition in each repeat are needed.

- At least 5 fields for each condition in each repeat.

3 of 8 tested comparisons are reproducible. If nothing differed, fewer than 1 would be on average, by chance.

Next experiment: Fields: at least 5 for each condition in each repeat, to know how many are enough. Repeats: up to 12 for each condition (you have 6) are not expected to make more results reproducible.

**Details**

“No” in the first column does not show that there is no effect. “Imaged enough” is about fields: you can have enough fields and still need more repeats. A feature can be counted more than once in the last column.

condition | Reproducible difference from ctrl? | Imaged enough? | What should I add?

strong | ✅ Yes, for 2 of 3 features: area and length. | Not known: at least 5 fields for each condition in each repeat are needed.

- At least 5 fields for each condition in each repeat: 1 feature.

vehicle | No (0 of 3 features). | Not known: at least 5 fields for each condition in each repeat are needed.

- At least 5 fields for each condition in each repeat.

strong, DINO1 | ✅ Yes. | Not known: at least 5 fields for each condition in each repeat are needed.

- Shown with the data you have.

vehicle, DINO1 | No. | Not known: at least 5 fields for each condition in each repeat are needed.

- At least 5 fields for each condition in each repeat.

Next experiment: Fields: at least 5 for each condition in each repeat, to know how many are enough. Repeats: up to 12 for each condition (you have 6) are not expected to make more results reproducible. Now: 3 of 8 results.

## ➖ Not known Any issues with your images?

Not known: preprocessing was not run, or its results were not found. Details say how to run it.

The preprocessing program checks the images and the outlines drawn on them. A problem here can create a false difference or hide a real one.

**Details**

### How to check the images

Run morphobricks-preprocessing on the images before you measure them:

morphobricks-preprocessing run EXPERIMENT --output OUTPUT

EXPERIMENT is your image folder, OUTPUT a new one. Measure OUTPUT, then make a new report.

Guide of morphobricks-preprocessing

## ➖ Not known Any issues with your measurements?

Unusual values: the named features only. Copied rows: every table.

Not known: too few fields in each repeat to compare them.

Each field is compared with the other fields of the same condition and repeat. Your tables are checked for errors.

This assumes: The other fields are good. Focus and outlines are not checked here.

**Details**

Not checked whether one field changes the result: fewer than 4 fields in 18 groups (ctrl · repeat 2026_01_05, strong · repeat 2026_01_05, vehicle · repeat 2026_01_05 and 15 more)

## Your dataset at a glance

### Do the conditions look different overall?

“Combined”: the named features and DINO1 together. The named features count for one half, DINO1 for the other half. The answer is for “Combined”. The figure shows it beside each table alone.

The bar is the share of a cell's closest neighbours that come from its own condition, in the same repeat. The line is the share that chance gives.

All conditions together (median of the repeats): 44% of a cell's closest neighbours are from its own condition. By chance: 25%.

condition | Combined | Named features | DINO1

strong | 56% | 72% | 36%

ctrl | 39% | 36% | 31%

vehicle | 35% | 36% | 29%

**Legend**

▬ The share (median of the repeats).

● One repeat.

┃ By chance.

For a figure legend

Similarity of cells within each condition. Bars show the percentage of the 10 nearest neighbours of a cell that belong to the same condition (median of n = 6 biological repeats; dots, individual repeats). Black lines, percentage expected by chance. Neighbours were searched over all features (Combined, and each table alone, normalised values; embeddings, values centred in each biological repeat), within the same biological repeat, excluding the same field. No statistical test was performed.

Which features separate the conditions best? A small dot is one condition, or two conditions compared. The large dot is the mean of the small dots. “Both together” is made from the two other scores.

Is each condition like itself?

Named features

0.32

Combined

0.24

DINO1

0.09

00.250.50.751

closest neighbours from the same condition (0: chance, 1: all)

Are the conditions different from each other?

Combined

5.4

Named features

5.0

DINO1

2.5

-20246810

distance between field means, in SD between fields (0: none; no upper limit)

Both together

Named features

1.30

Combined

1.12

DINO1

0.33

-0.500.511.522.5

log2(1 + like itself x distance) (0: none; no upper limit)

**The scores of the conditions and of every two conditions**

Is each condition like itself?

compared | Named features | Combined | DINO1

ctrl | 0.17 | 0.16 | 0.08

strong | 0.63 | 0.42 | 0.15

vehicle | 0.16 | 0.13 | 0.06

Are the conditions different from each other?

compared | Combined | Named features | DINO1

ctrl and strong | 8.8 | 8.0 | 3.6

ctrl and vehicle | -0.8 | -1.1 | -0.8

strong and vehicle | 8.2 | 7.9 | 4.6

Both together

compared | Named features | Combined | DINO1

ctrl and strong | 2.07 | 1.84 | 0.49

ctrl and vehicle | -0.23 | -0.17 | -0.07

strong and vehicle | 2.04 | 1.69 | 0.57

**Legend**

The mean of the small dots, written at the right.

One condition or two conditions compared. Point at it for its name.

For a figure legend

Separation of the conditions by each set of features, on the values as measured (n = 6 biological repeats). Large dots, mean of the small dots. Like itself (small dots, one condition, median of the repeats), share of the nearest neighbours of a cell that belong to the same condition, corrected for the share expected by chance (0, chance; 1, all). At most 10 neighbours are read, fewer when a condition has fewer cells to offer, among the cells of all conditions in the same biological repeat (at most 2,000 drawn at random), excluding the same field or technical repeat. Every field counts the same. Different from each other (small dots, two conditions, median of the repeats), Cohen's d between the field means of two conditions in one biological repeat, along the direction of their mean difference in the other repeats (features scaled by their median and MAD). Below 0: the repeats do not differ in the same direction. Both together (small dots, as for the distance), log2(1 + s x d), s being the mean like-itself score of the two conditions (0 when below chance) and d the distance between them, as shown in the two other graphs. When d is below 0, the score is as much below 0. No statistical test was performed.

The order is for these data and these conditions only. When two means are close, compare the small dots. When most neighbours are alike, only the distance and both together can still rise. “Side by side” reads normalised or centred values, this ranking the values as measured, so the two can differ. Test the chosen features on new repeats. A condition that is always in the same wells can also look separated.

**Details**

Compare a bar with its own line first, then with the other bars: a condition with few cells has a shorter bar, and a bar can pass its line because another condition is far away.

How far the conditions and the repeats separate in each feature table

feature table | columns | neighbours sharing the condition | by chance | repeats | sharing the repeat, within a condition | by chance

Named features | 3 | 49% | 25% | 6 | 13% | 12%

DINO1 | 8 | 33% | 25% | 6 | 11% | 12%

Combined: all the tables at once, not ranked | 11 | 43% | 25% | 6 | 11% | 12%

How it is counted: of each observation's 10 nearest neighbours among the other observations of its biological repeat, never from its own field (nor its own well, when its condition has another well in the repeat), the share that have its condition, against that condition's share of those it could have, which is what chance gives; the median over the repeats, so a batch between repeats cannot pass for a separation. Each median is calculated separately, so the value of all conditions together can be outside those of the conditions. Where a condition has fewer than 10 such observations in a repeat, the neighbours are as many as the fewest it has, so a perfect separation reads 100%. Within a condition, the same with the repeat, always on the raw values: how far the repeats separate, a batch effect. A description, not a test. The wells are not given, so a difference between the wells of the conditions reads here as a separation of the conditions.

### Which cells are alike?

“Combined” is made from the named features and DINO1. Its arrows are named features only, since one column of an embedding means nothing on its own.

One dot is one cell. Dots close together are similar in the two directions shown. A map is not a test. Use “Highlight” to see the repeats: if they separate, staining or imaging can be the reason.

“Combined” uses all 3 named features and 8 columns of the other table DINO1. First, every column is put on the same scale. Then the named features count for one half, DINO1 for the other half, however many columns each has. The other buttons show one table alone.

Map Values Method Colour by

Highlight Choose one or more. The other points are faded.

Click a name under the map to hide it. Double-click to show it alone.

**Legend**

One dot is one cell

For a figure legend

Principal component analysis (PCA) of 270 cells from 6 biological repeats, based on 3 named features and 8 columns of the table DINO1, standardised, one half of the weight on the named features and the other half on the other columns (Combined, raw values). Each dot is one cell, coloured by condition (ctrl, n = 90; strong, n = 90; vehicle, n = 90). PC1 and PC2 explain 23% and 13% of the variance. Arrows show the loadings of the features ranked first by their difference between the conditions. The view leaves out 1 cell.

UMAP of 270 cells from 6 biological repeats, based on 3 named features and 8 columns of the table DINO1, standardised, one half of the weight on the named features and the other half on the other columns (Combined, raw values). Each dot is one cell, coloured by condition (ctrl, n = 90; strong, n = 90; vehicle, n = 90). UMAP was calculated with n_neighbors = 15 and min_dist = 0.1.

Principal component analysis (PCA) of 270 cells from 6 biological repeats, based on 3 standardised features (Named features, raw values). Each dot is one cell, coloured by condition (ctrl, n = 90; strong, n = 90; vehicle, n = 90). PC1 and PC2 explain 67% and 19% of the variance. Arrows show the loadings of the features ranked first by their difference between the conditions. The view leaves out 1 cell.

UMAP of 270 cells from 6 biological repeats, based on 3 standardised features (Named features, raw values). Each dot is one cell, coloured by condition (ctrl, n = 90; strong, n = 90; vehicle, n = 90). UMAP was calculated with n_neighbors = 15 and min_dist = 0.1.

Principal component analysis (PCA) of 270 cells from 6 biological repeats, based on 8 standardised features (DINO1, raw values). Each dot is one cell, coloured by condition (ctrl, n = 90; strong, n = 90; vehicle, n = 90). PC1 and PC2 explain 18% and 16% of the variance. Arrows show the 5 largest loadings. The view leaves out 1 cell.

UMAP of 270 cells from 6 biological repeats, based on 8 standardised features (DINO1, raw values). Each dot is one cell, coloured by condition (ctrl, n = 90; strong, n = 90; vehicle, n = 90). UMAP was calculated with n_neighbors = 15 and min_dist = 0.1.

Principal component analysis (PCA) of 270 cells from 6 biological repeats, based on 3 named features and 8 columns of the table DINO1, standardised, one half of the weight on the named features and the other half on the other columns (Combined, normalised values). Each dot is one cell, coloured by condition (ctrl, n = 90; strong, n = 90; vehicle, n = 90). PC1 and PC2 explain 23% and 13% of the variance. Arrows show the loadings of the features ranked first by their difference between the conditions. The view leaves out 1 cell.

UMAP of 270 cells from 6 biological repeats, based on 3 named features and 8 columns of the table DINO1, standardised, one half of the weight on the named features and the other half on the other columns (Combined, normalised values). Each dot is one cell, coloured by condition (ctrl, n = 90; strong, n = 90; vehicle, n = 90). UMAP was calculated with n_neighbors = 15 and min_dist = 0.1.

Principal component analysis (PCA) of 270 cells from 6 biological repeats, based on 3 standardised features (Named features, normalised values). Each dot is one cell, coloured by condition (ctrl, n = 90; strong, n = 90; vehicle, n = 90). PC1 and PC2 explain 67% and 19% of the variance. Arrows show the loadings of the features ranked first by their difference between the conditions. The view leaves out 1 cell.

UMAP of 270 cells from 6 biological repeats, based on 3 standardised features (Named features, normalised values). Each dot is one cell, coloured by condition (ctrl, n = 90; strong, n = 90; vehicle, n = 90). UMAP was calculated with n_neighbors = 15 and min_dist = 0.1.

PCA, raw, Combined: UMAP, raw, Combined: PCA, raw, Named features: UMAP, raw, Named features: PCA, raw, DINO1: UMAP, raw, DINO1: PCA, normalised, Combined: UMAP, normalised, Combined: PCA, normalised, Named features: UMAP, normalised, Named features:

**Details**

Normalised: Each named feature divided by the mean of its control in the same biological repeat (a fold change); other feature tables are left as measured.

Raw: The values as measured, no correction.

Centred per repeat: Each column of another feature table (an embedding) minus a median of its biological repeat, which removes a shift shared by the whole repeat (batch) and keeps the differences within it; the named features are not shown in this view.

Batch: the other tables centred per biological repeat on the median of the per-condition medians of ctrl, strong and vehicle, the conditions in every repeat; the centred map reads them, never a test.

With raw values, a separation can come from a difference between repeats (batch). The normalised values remove it: each value is divided by the mean of the control in the same repeat.

#### The axes of the map shown above

Data behind the maps:

#### Are there distinct groups of cells?

Groups are searched separately in each table (the named features and DINO1), and in all of them together (“Combined”). Choose where a group was found with the buttons.

Cells that are alike are put in groups, whatever their condition. All groups are exploratory. The number of groups can change with more cells or more repeats. They are searched on a UMAP with up to 5 dimensions. The map shows 2, so a group can look split there, or lie over another.

4 groups (exploratory).

Each row is one group: its size, the features that define it, where it is, and the condition where its share differs most from the control, with any other one with p ≤ 0.05 (without a control: its share in each condition). No p is given when the difference is exactly the same in every repeat, for example 100% against 0%: the test needs some variation. P1, when it is there, is the rest of one search: not a group. A group can be a real state, the effect of a condition, or a technical difference (staining, imaging, handling). Compared with the control here: 4 groups, 7 comparisons in all. Where nothing differs, about 1 comparison in 20 still has p ≤ 0.05, by chance. The groups are searched in each feature table, so one cell can be in more than one group. For a group that the named features did not find, the ones that differ most in it are given with their d: near 0, the named features hardly see what sets it apart. When nearly all of the cells of a group come from one repeat, a technical difference can be the reason. Choose the repeat in “Highlight”, above the map. Open the images of a group before you use it. The shares are those of the repeat in the middle, which is named, or the mean of the two in the middle when the number of repeats is even.

group | cells | defined by | fields | repeats | in the largest repeat | most different share (vs ctrl) | fields to open

P1 (the rest, not a group) | 186 (69%) | – | 44 | 6 | 17% | – | ctrl · 2026_01_05 · field_01.tif (5); ctrl · 2026_01_05 · field_02.tif (5); ctrl · 2026_01_05 · field_03.tif (5)

G1 | 84 (31%) | high area (d +3.2), high length (d +1.9) | 20 | 6 | 19% | strong: higher in 6 of 6, 87% vs 0%, the mean of 2026_01_26 and 2026_02_12, p ≤ 0.001 | strong · 2026_01_05 · field_01.tif (5); strong · 2026_01_12 · field_01.tif (5); strong · 2026_01_12 · field_02.tif (5)

G2 | 60 (22%) | found in DINO1 only; named features that differ most: low area (d -0.2), low length (d -0.2) | 36 | 6 | 22% | strong: lower in 4 of 6, 10% vs 23%, the mean of 2026_01_12 and 2026_02_05, p 0.14; vehicle: higher in 5 of 6, 30% vs 17%, the mean of 2026_01_05 and 2026_02_12, p 0.011 | strong · 2026_01_05 · field_02.tif (3); ctrl · 2026_01_12 · field_02.tif (3); vehicle · 2026_01_12 · field_03.tif (3)

G3 | 48 (18%) | found in DINO1 only; named features that differ most: low area (d -0.4), low length (d -0.3) | 38 | 6 | 21% | strong: lower in 4 of 6, 13% vs 20%, the mean of 2026_01_26 and 2026_02_05, p 0.13 | strong · 2026_01_05 · field_03.tif (2); vehicle · 2026_01_12 · field_03.tif (2); ctrl · 2026_01_19 · field_02.tif (2)

G4 | 39 (14%) | found in DINO1 only; named features that differ most: high area (d +1.3), high length (d +0.9) | 21 | 6 | 23% | strong: higher in 6 of 6, 37% vs 0%, the mean of 2026_01_12 and 2026_01_19, p ≤ 0.001 | strong · 2026_01_05 · field_03.tif (3); strong · 2026_01_12 · field_03.tif (3); strong · 2026_01_19 · field_03.tif (3)

group | cells | defined by | fields | repeats | in the largest repeat | most different share (vs ctrl) | fields to open

P1 (the rest, not a group) | 186 (69%) | – | 44 | 6 | 17% | – | ctrl · 2026_01_05 · field_01.tif (5); ctrl · 2026_01_05 · field_02.tif (5); ctrl · 2026_01_05 · field_03.tif (5)

G1 | 84 (31%) | high area (d +3.2), high length (d +1.9) | 20 | 6 | 19% | strong: higher in 6 of 6, 87% vs 0%, the mean of 2026_01_26 and 2026_02_12, p ≤ 0.001 | strong · 2026_01_05 · field_01.tif (5); strong · 2026_01_12 · field_01.tif (5); strong · 2026_01_12 · field_02.tif (5)

group | cells | defined by | fields | repeats | in the largest repeat | most different share (vs ctrl) | fields to open

G2 | 60 (22%) | found in DINO1 only; named features that differ most: low area (d -0.2), low length (d -0.2) | 36 | 6 | 22% | strong: lower in 4 of 6, 10% vs 23%, the mean of 2026_01_12 and 2026_02_05, p 0.14; vehicle: higher in 5 of 6, 30% vs 17%, the mean of 2026_01_05 and 2026_02_12, p 0.011 | strong · 2026_01_05 · field_02.tif (3); ctrl · 2026_01_12 · field_02.tif (3); vehicle · 2026_01_12 · field_03.tif (3)

G3 | 48 (18%) | found in DINO1 only; named features that differ most: low area (d -0.4), low length (d -0.3) | 38 | 6 | 21% | strong: lower in 4 of 6, 13% vs 20%, the mean of 2026_01_26 and 2026_02_05, p 0.13 | strong · 2026_01_05 · field_03.tif (2); vehicle · 2026_01_12 · field_03.tif (2); ctrl · 2026_01_19 · field_02.tif (2)

G4 | 39 (14%) | found in DINO1 only; named features that differ most: high area (d +1.3), high length (d +0.9) | 21 | 6 | 23% | strong: higher in 6 of 6, 37% vs 0%, the mean of 2026_01_12 and 2026_01_19, p ≤ 0.001 | strong · 2026_01_05 · field_03.tif (3); strong · 2026_01_12 · field_03.tif (3); strong · 2026_01_19 · field_03.tif (3)

group | cells | defined by | fields | repeats | in the largest repeat | most different share (vs ctrl) | fields to open

P1 (the rest, not a group) | 186 (69%) | – | 44 | 6 | 17% | – | ctrl · 2026_01_05 · field_01.tif (5); ctrl · 2026_01_05 · field_02.tif (5); ctrl · 2026_01_05 · field_03.tif (5)

G1 | 84 (31%) | high area (d +3.2), high length (d +1.9) | 20 | 6 | 19% | strong: higher in 6 of 6, 87% vs 0%, the mean of 2026_01_26 and 2026_02_12, p ≤ 0.001 | strong · 2026_01_05 · field_01.tif (5); strong · 2026_01_12 · field_01.tif (5); strong · 2026_01_12 · field_02.tif (5)

**Details**

The measured features can tell such groups apart. Other features can give other groups.

Every condition pooled, clustered in each feature space apart: the 3 named features (270 cells), DINO1, 8 columns (270 cells) and the combined space of 3 named features and 8 columns of the other table DINO1 (270 cells); in each, HDBSCAN on a UMAP of the robust standardisation, each cluster then judged on all its features; groups found in two spaces are one when their cells overlap with a Jaccard index of 0.5 or more.

group | neighbours inside | in largest field | found in

P1 | – | 3% | the named features and the combined space

G1 | 95% | 6% | the named features and the combined space

G2 | 60% | 5% | DINO1

G3 | 69% | 4% | DINO1

G4 | 65% | 8% | DINO1

Defined by: each group's cells against those of the control they are compared with, a group mostly of a control against every other cell.

Not found on the named features alone, so no rule on them describes these groups: G2 (DINO1), G3 (DINO1) and G4 (DINO1).

G1: mostly strong, 98% of its cells: the difference between the conditions can be the reason. Picked by area > 15.9 and length > 4.94, a rule fitted on all the cells. Fitted again without some whole fields, such a rule finds 98% of the group's cells in them, and 96% of those it picks are in the group.

Assumptions The cells of every condition are clustered together, then each condition is compared with its own control on its share of cells in each, per biological repeat (paired t-test on the log odds of the repeat shares); the main population, holding most of them, is the rest, listed and not tested. Every other cluster on the UMAP is a group: exploratory, none is rejected. It stands clearly apart when 96% or more of the 10 nearest neighbours of its cells are in it too (neighbours inside); below, it can be a part of a continuum. The answer is that no group stands clearly apart only when none reaches this share, the clustering, allowed to answer one group, finds no other, and every group's share was tested against the control's, none with p ≤ 0.05. Whether a group is a separate state or the end of a continuum (the most extreme cells of a gradient) is not decided from the numbers: no test of a gap told the two apart reliably at these sizes, so open the images of its fields to validate it. Its rule is the simplest one on the features (at most two thresholds, a decision tree) that picks out its cells, fitted on all of them; the share of them it finds and the share right of those it picks describe that procedure refitted with whole fields held out (cells held out for a group in one field), not the exact thresholds shown. Groups that overlap strongly on every feature are not told apart. The clusters depend on the declared features and their standardisation; a group held by few fields, or most of whose cells are in one (in largest field), may be an artefact of those images.

The comparison of the groups between conditions is exploratory: the method is not validated yet.

### Which conditions are more similar to each other?

“Combined”: the named features and DINO1 together. The named features count for one half, DINO1 for the other half. The answer is for “Combined”. The other buttons show one table alone.

How far apart two conditions are over all the features together. The distance says how much. p says how often chance alone would give a distance this large.

Closest: ctrl and vehicle (0.01). Furthest: strong and vehicle (1.58). 2 of the 3 pairs with at least 3 repeats are further apart than chance across the repeats.

Named features alone. Closest: ctrl and vehicle (0.00). Furthest: ctrl and strong (2.22). 2 of the 3 pairs with at least 3 repeats are further apart than chance across the repeats.

DINO1 alone. Closest: ctrl and vehicle (0.02). Furthest: strong and vehicle (0.37). 2 of the 3 pairs with at least 3 repeats are further apart than chance across the repeats.

#### A How far apart?

Distance in SD. Dark: similar.

#### B Told apart?

Exploratory p.

#### C Reproducible?

p on the repeats.

**Legend**

Point at a square for its numbers. Enlarge a figure to read them all.

A The typical difference of one feature (root mean square over all of them), in the control's SD, less what chance gives, the mean of the repeats. 0: no further apart than when the fields of both are mixed. With few fields, a large difference reads smaller than it is. Features that say nearly the same count once (11 features in 11 groups). The named features count for one half, DINO1 for the other half.

Tree The closest conditions are joined first (agglomerative hierarchical clustering with average linkage). It is not a test: a tree always draws groups. Blue: the branch comes back in 80% or more when the fields are drawn again. Trust only these.

B Exploratory: the fields of both conditions are mixed at random in each repeat. Green: p of 0.05 or less. Fields of one well are alike, so p can be 0.05 or less without an effect. Read the map across the repeats (C).

C Reproducible: is the distance larger than chance across the repeats? A t-test on the repeats, on the log of the distance over that of chance. The features that differ can be others in each repeat. Green: p of 0.05 or less.

“Combined” reads all the feature tables together. The other buttons make the same figures from one table alone. Compare which conditions are close in each. The numbers of two tables are not on one scale, nor are the distances in SD of the other sections, which are calculated in other ways.

For a figure legend

Pairwise distances between conditions over all features (n = 6 biological repeats). (A) Root mean square difference between the means of two conditions per feature, in units of the standard deviation of the control of the same repeat, after subtracting the distance expected by chance; mean of the repeats. Darker blue, more similar. Features with a rank correlation of about 0.7 or more were counted once. The tree was built by agglomerative hierarchical clustering with average linkage; blue branches were recovered in at least 80% of the trees when the fields were resampled. (B) P values of randomization tests that shuffle the fields of the two conditions within each repeat (exploratory). (C) P values of one-sided t-tests across the biological repeats. Green, p ≤ 0.05. P values were not corrected for multiple comparisons. The same was calculated from one feature table at a time (Named features and DINO1).

Combined: Named features: DINO1:

**Details**

A small distance can have a small p. A small p does not show that the difference is the same in each repeat: other features can differ each time. “Do the features differ between conditions?” looks at each feature or embedding alone, and at its direction, so its answer can differ.

This assumes: The measured features are enough to describe the cells.

## ✅ Differs Do the features differ between conditions?

Each named feature has an answer. Each embedding (DINO1) has one answer for all its columns together, in a figure of its own.

Reproducible: strong: 2 of 3 features; vehicle: 0 of 3 features; strong, DINO1: yes; vehicle, DINO1: no.

### Every feature against the control

The named features only.

Colour, and number where it fits: Cohen's d · ✓ reproducible

**Legend**

Which features differ from the control, and how much?

Each square compares one condition with ctrl. The values are divided by the mean of the control in the same repeat. For a feature with negative values this has no meaning: its raw values are used. When the repeats hold different numbers of cells, the same number is taken from each. When a repeat has very few, all cells are used and a warning says so.

Cohen's d, the size of the difference. Blue: lower than ctrl. Red: higher. The colour is full from 2. The grey middle: almost no difference. Point at a square for its numbers.

The control, ctrl: the others are compared with it.

✓ Reproducible: also the paired t-test on the means of 6 repeats gives p ≤ 0.05.

“Clustered”: how the order is made

Type In the clustered version, features are ordered by agglomerative hierarchical clustering with average linkage, with 1 − |Spearman's ρ| as the distance between two features. Conditions are ordered by their distance over all features.

Rows Features that rise and fall together in the cells stand side by side: the shorter the branch that joins them, the closer they are.

Columns Similar conditions stand side by side, by their distance over all the features: see “Which conditions are more similar to each other?”.

Lines Features between two lines (blue branches) say nearly the same: a correlation of about 0.7 or more (3 features, 3 groups). Each such group counts once in the distance between conditions.

Only the order changes, not the values. It is not a test: a tree always draws groups.

Ranked by the largest difference (|d|).

For a figure legend

Difference of each feature from ctrl. Colours and numbers show Cohen's d of the cells, calculated after dividing their values by the mean of ctrl in the same repeat (red, higher; blue, lower; full colour at |d| ≥ 2). Ticks (✓), p ≤ 0.05 in a randomization test on the cells (exploratory) and in a two-sided paired t-test on the means of n = 6 biological repeats. P values were not corrected for multiple comparisons. Grey, the control (ctrl). In the clustered version, features are ordered by agglomerative hierarchical clustering with average linkage, with 1 − |Spearman's ρ| as the distance between two features. Conditions are ordered by their distance over all features. Black lines separate groups of features with a rank correlation of about 0.7 or more (blue branches). Blue branches between conditions were recovered in at least 80% of the trees when the data were resampled.

Best-ranked first: Clustered:

Not a candidate for any condition (1 feature): ecc.

### Each embedding against the control

All the columns of an embedding are read together, as one answer for each condition.

**Legend**

0.00 How far the mean of the condition is from the mean of the control, over all the columns of the row, in SD of the observations inside a condition. A mean is that of the field means: each field counts the same. It has no direction (never below 0), and chance alone gives some distance. Compare the rows with one another, not with Cohen's d of one feature.

✓ Reproducible: the condition moves away from the control in the same direction in the repeats (one-sided t-test on the repeats, p ≤ 0.05, not corrected for the number of tests). Each repeat is measured in the direction of the other repeats. They share these directions, so t is made smaller and p larger than in a plain paired t-test. For an embedding, this test alone decides.

– Not tested.

For a figure legend

Distance between each condition and ctrl in the embeddings, as the length of the mean shift over the repeats in units of the pooled standard deviation within conditions. Ticks (✓), p ≤ 0.05 in a one-sided t-test on the projections of each repeat's shift on that of the other repeats, with t multiplied by √((n − 2)/(2(n − 1))), n being the number of repeats; not corrected for multiple comparisons.

### The best-ranked features

The named features only.

#### area: best-ranked feature 1, the main feature

A What do the data look like?One dot is one value. The repeats are side by side.

B How large is the difference?Cohen's d: the difference of the means in units of the spread of the values.Calculated on normalised values (divided by the mean of the column's condition), in the repeats that hold both conditions

C Do the measured values differ on average?p of a randomization test on the values. Exploratory: risk of false positives when repeats are different.Calculated on normalised values (divided by the mean of the column's condition), in the repeats that hold both conditions

D Is the difference reproducible?p of a paired t-test on the means of the repeats. Conservative with few repeats.Compares the log ratios of the repeat means

**Legend**

A What do the data look like? area

area; each biological repeat side by side

area; each biological repeat side by side

● Every cell a point in its condition's colour; hover for where it comes from.

━ The thick line is the median, the thin line holds the middle half of the cells (quartiles): it shows how the cells spread, not how sure the median is.

The tests across repeats use the repeat means.

Raw values without a unit are in the unit of your table.

B, C and D

Each square compares its row with its column. Each pair is shown once. The values are divided by the mean of the column in the same repeat. For a feature with negative values this has no meaning: its raw values are used. When the repeats hold different numbers of cells, the same number is taken from each. When a repeat has very few, all cells are used and a warning says so.

B How large is the difference? (Cohen's d)

🟥 The row is higher than the column.

🟦 The row is lower. The colour is full from 2.

C Do the cell values differ on average? (p of the randomization test)

🟩 p of 0.05 or less, darker for a smaller p. Pale: above 0.05.

D Is the difference reproducible? (p, each repeat counts once)

🟩 p of 0.05 or less, darker for a smaller p. Pale: above 0.05.

For a figure legend

area in ctrl, strong and vehicle. (A) Dots show individual cells (values as measured), coloured by condition, with the biological repeats side by side. Thick lines, medians; thin lines, interquartile ranges. n = 6 biological repeats (270 cells in total, at least 15 per condition and repeat). (B) Cohen's d for each pair of conditions (row minus column; red, higher; blue, lower), calculated on the cells after dividing their values by the mean of the condition in the column in the same repeat. (C) P values of randomization tests on the cells (exploratory). (D) P values of two-sided paired t-tests on the means of the biological repeats, compared as log ratios. Green, p ≤ 0.05. Means relative to ctrl: strong, 2.19-fold (d = +3.46, p ≤ 0.001); vehicle, 0.99-fold (d = −0.02, p = 0.82). P values were not corrected for multiple comparisons.

**Details**

Results for this feature, compared with ctrl (normalised values)

condition | Cohen's d | p, randomization test | fold change of the mean | fold change of the median | p, paired t-test

strong | +3.46 | ≤ 0.001 | ×2.19 | ×2.16 | ≤ 0.001

vehicle | -0.02 | 0.89 | ×0.99 | ×0.997 | 0.82

Fold change: the condition divided by the control of the same repeat; the geometric mean of the repeats.

#### length: best-ranked feature 2

A What do the data look like?One dot is one value. The repeats are side by side.

B How large is the difference?Cohen's d: the difference of the means in units of the spread of the values.Calculated on normalised values (divided by the mean of the column's condition), in the repeats that hold both conditions

C Do the measured values differ on average?p of a randomization test on the values. Exploratory: risk of false positives when repeats are different.Calculated on normalised values (divided by the mean of the column's condition), in the repeats that hold both conditions

D Is the difference reproducible?p of a paired t-test on the means of the repeats. Conservative with few repeats.Compares the log ratios of the repeat means

**Legend**

A What do the data look like? length

length; each biological repeat side by side

length; each biological repeat side by side

● Every cell a point in its condition's colour; hover for where it comes from.

━ The thick line is the median, the thin line holds the middle half of the cells (quartiles): it shows how the cells spread, not how sure the median is.

The tests across repeats use the repeat means.

Raw values without a unit are in the unit of your table.

B, C and D

Each square compares its row with its column. Each pair is shown once. The values are divided by the mean of the column in the same repeat. For a feature with negative values this has no meaning: its raw values are used. When the repeats hold different numbers of cells, the same number is taken from each. When a repeat has very few, all cells are used and a warning says so.

B How large is the difference? (Cohen's d)

🟥 The row is higher than the column.

🟦 The row is lower. The colour is full from 2.

C Do the cell values differ on average? (p of the randomization test)

🟩 p of 0.05 or less, darker for a smaller p. Pale: above 0.05.

D Is the difference reproducible? (p, each repeat counts once)

🟩 p of 0.05 or less, darker for a smaller p. Pale: above 0.05.

For a figure legend

length in ctrl, strong and vehicle. (A) Dots show individual cells (values as measured), coloured by condition, with the biological repeats side by side. Thick lines, medians; thin lines, interquartile ranges. n = 6 biological repeats (270 cells in total, at least 15 per condition and repeat). (B) Cohen's d for each pair of conditions (row minus column; red, higher; blue, lower), calculated on the cells after dividing their values by the mean of the condition in the column in the same repeat. (C) P values of randomization tests on the cells (exploratory). (D) P values of two-sided paired t-tests on the means of the biological repeats, compared as log ratios. Green, p ≤ 0.05. Means relative to ctrl: strong, 1.15-fold (d = +1.50, p ≤ 0.001); vehicle, 0.997-fold (d = −0.02, p = 0.86). P values were not corrected for multiple comparisons.

**Details**

Results for this feature, compared with ctrl (normalised values)

condition | Cohen's d | p, randomization test | fold change of the mean | fold change of the median | p, paired t-test

strong | +1.50 | ≤ 0.001 | ×1.15 | ×1.16 | ≤ 0.001

vehicle | -0.02 | 0.89 | ×0.997 | ×0.99 | 0.86

Fold change: the condition divided by the control of the same repeat; the geometric mean of the repeats.

This assumes: The repeats are independent experiments.

**Details**

Two questions for each feature. Do the cells differ on average (candidate, exploratory)? Is the difference reproducible? Reproducible does not mean large: read the size of the difference too. With few repeats, small differences are missed. No p is corrected for the number of tests: among many features, some candidates arise by chance, more when the averages change between repeats. Reproducible is stricter: the difference must also hold across the repeats. “Not reproducible” does not show that there is no difference. With several controls, also compare the controls with each other: a condition can differ from its control as much as two controls differ.

strong | 2 of 3 features are reproducible: area and length.

vehicle | 0 of 3 features are reproducible.

strong, DINO1 | All the columns of this table together: reproducible (p ≤ 0.001).

vehicle, DINO1 | All the columns of this table together: not reproducible (p 0.54).

### The tests

#### The tests, in short

Paired t-test on the biological repeat means: reproducibilityIn each biological repeat, the mean of the condition's cells is divided by the mean of the control of the same repeat; the repeats' ratios are tested against no change. Each repeat counts once, so it assesses whether the difference is reproducible across biological repeats. It needs 3 repeats, and with 3 only large, consistent effects reach p ≤ 0.05. With 6 repeats or more that all go in the same direction but p above 0.05, there is a trend; with fewer it happens by chance too often (1 experiment in 4 with 3 repeats).Cell-level screen: exploratoryCohen's d of the cells against the control's, and a randomization test that shuffles the condition labels over them. It compares the cells themselves; it does not show that the difference is reproducible. It finds candidates, and runs with one or two repeats. Comparing cells: each of the cells is counted once, as its own measurement, but the cells of one field, and the fields of one well or repeat, share that repeat's culture, staining and imaging, so they are not biological repeats. A test on the cells is exploratory: it describes the cells imaged and is good for finding candidates. It gives more false positives when the averages change between repeats. Whether a difference is reproducible is tested on the biological repeats. Its p-values describe these cells, not reproducibility. Balanced: as many from each repeat; normalised: divided by each repeat's control mean. feature_discovery.csv labels each test in its column evidence_level: reproducible (the screen and the paired t-test both pass; the paired t-test alone where too few values left the screen not run), exploratory (the screen only) or not a candidate; where too few values left the screen not run, a feature that is not reproducible is "not reproducible (exploratory test not run)" from 3 biological repeats that hold both sides, "described only" with fewer; its column evidence_note says why a candidate is not reproducible (the t test not assessed, with a reason code, or not significant) or that a reproducible one rests on near-identical repeats or has the screen and the repeat means in opposite directions.Cohen's dThe difference in means in units of the spread. ‘d’ is the one of the figures and the heatmap, over all the repeats; ‘mean of the d of each repeat’ is computed in each repeat and averaged. They differ when the repeats differ.pEach test's own probability of a difference this large with no effect: read it against 0.05. No p is corrected for the number of tests: among many tests, some p ≤ 0.05 arise by chance. A randomization p cannot fall below 1 in the number of shuffles.

Each condition against the control of the same biological repeats, on the repeat means divided by that control's mean. Change: the condition's mean over the control's, a fold change (the geometric mean over the repeats; the difference of the means for a feature with a value that is not positive, the same scale for every condition), so a significant change can be read for its size. Significant: p ≤ 0.05. d: Cohen's d of the cells, as in the figures and the heatmap; the d of each repeat is calculated within that repeat.

Change of the median: calculated in each repeat, then averaged. When it is far from the change, a few very high or very low values move the mean. The tests compare the means.

feature | condition | verdict | in the repeats | change | change of the median | d | mean of the d of each repeat (range) | p

area | strong | reproducible across repeats | higher in 6 of 6 | ×2.19 | ×2.16 | +3.46 | +3.63 (+2.74 to +4.34) | ≤ 0.001

area | vehicle | no consistent direction | lower in 3, higher in 3 of 6 | ×0.99 | ×0.997 | -0.02 | +0.00 (-0.33 to +0.32) | 0.82

length | strong | reproducible across repeats | higher in 6 of 6 | ×1.15 | ×1.16 | +1.50 | +1.54 (+0.93 to +2.19) | ≤ 0.001

length | vehicle | no consistent direction | lower in 3, higher in 3 of 6 | ×0.997 | ×0.99 | -0.02 | -0.03 (-0.44 to +0.48) | 0.86

ecc | strong | no consistent direction | lower in 2, higher in 4 of 6 | ×1.04 | ×0.99 | +0.08 | +0.04 (-0.38 to +0.32) | 0.59

ecc | vehicle | no consistent direction | lower in 3, higher in 3 of 6 | ×1.02 | ×0.997 | +0.06 | +0.03 (-0.45 to +0.52) | 0.82

**On raw values**

The same test on the raw differences between the repeat means (not divided by each repeat's control mean): a shift shared by a whole repeat, such as a staining batch, stays in it. Shown for comparison; the verdict uses the normalised values.

feature | condition | p

area | strong | ≤ 0.001

area | vehicle | 0.88

length | strong | ≤ 0.001

length | vehicle | 0.86

ecc | strong | 0.67

ecc | vehicle | 0.88

The cells against the control's, as provided, normalised. A candidate: p ≤ 0.05.

Balance: every biological repeat holds cells within 25% of the others, and each condition is compared with the control of its own repeats, so the test is run on the data as provided.

How often this test gives p ≤ 0.05 when there is no effect at all, computed for the readout (area): strong: at least 5%; vehicle: at least 5%: differences between fields are not counted here. It is at least 5% where the averages do not change between repeats; above it, more false positives.

feature | condition | cells (vs control) | d (cells) | p | candidate

area | strong | 90 vs 90 | +3.46 | ≤ 0.001 | yes

area | vehicle | 90 vs 90 | -0.02 | 0.89 | no

length | strong | 90 vs 90 | +1.50 | ≤ 0.001 | yes

length | vehicle | 90 vs 90 | -0.02 | 0.89 | no

ecc | strong | 90 vs 90 | +0.08 | 0.58 | no

ecc | vehicle | 90 vs 90 | +0.06 | 0.70 | no

**The other versions, for the readout (area)**

As provided: the cells pooled as imaged, so the repeat with most weighs most. Raw: not divided by each repeat's control mean.

condition | version | d (cells) | p | p ≤ 0.05 with no effect

strong | as provided, raw | +3.14 | ≤ 0.001 | at least 5%

vehicle | as provided, raw | -0.02 | 0.92 | at least 5%

⚠️ No test where the fields' wells or dishes are unknown (fields of one dish or well are not independent of each other): record the technical_repeat column (or name the well column in group_cols) to test over wells, or pass fields_independent=True (Setup.fields_independent) if the fields are independent samples of the condition.

Assumptions

Across biological repeats, the paired t-test on the repeat means (as in SuperPlots) treats each biological repeat as one replicate and assumes the differences (raw) or the log ratios to the control (normalised) are normally distributed and independent between biological repeats. It keeps false positives at 5% when the effect varies between biological repeats, which the cell-level test does not; the cost is power: in simulated data with 3 biological repeats and 30 cells a well, d 1.5 is found in 98, 90 and 63% of experiments and d 1.0 in 85, 67 and 39% as biological repeats differ by 0, 0.25 and 0.5 SD; the exact sign-flip test (full report) assumes only that each difference is as likely positive as negative.

Cell-level test (Cohen's d, randomization over the cells): it compares the cells themselves; it does not show that the difference is reproducible, and it responds with one or two repeats. Limitation: when the difference varies between repeats it gives p ≤ 0.05 without an effect in at least 2·P(Z > 1.96/√(1 + n·s²/2)) of experiments (n cells per well, each repeat weighted by its share when they differ; s the SD between repeats in observation SDs; in simulated data), the 'with no effect' column; differences between fields are not counted here; more cells per well raise it, and a stricter cutoff does not remove it (22% at p ≤ 0.01 with 30 per well and s = 0.5).

Normalised: each value divided by the mean of its own repeat's control, which removes a scale both wells of a repeat share (staining, imaging) and pairs every condition with its own repeat's control. It assumes a feature without negative values (not computed for one with them, or when a control mean is 0 or below: the raw values are read); it does not remove the part of the effect that varies between repeats, so the cell-level chance still applies.

The test and the effect sizes compare means: a difference confined to a subpopulation of cells or to the shape of the distribution is not tested (see the unusual cells).

Candidates come from the cell-level screen, which is exploratory: it compares the cells themselves; it does not show that the difference is reproducible. The paired t-test on the repeat means (3 or more repeats) assesses whether the difference is reproducible across biological repeats.

## ➖ Not known Did I image enough?

Each named feature has an answer. Each embedding (DINO1) has one answer for all its columns together, on the lines with its name.

If you had imaged other fields of the same samples, would the result stay almost the same?

strong | Not known: at least 5 fields for each condition in each repeat are needed.

vehicle | Not known: at least 5 fields for each condition in each repeat are needed.

strong, DINO1 | Not known: at least 5 fields for each condition in each repeat are needed.

vehicle, DINO1 | Not known: at least 5 fields for each condition in each repeat are needed.

This assumes: Your samples are typical. More fields cannot show whether other samples would differ.

**Details**

### How it is calculated

In each draw, whole fields are taken at random for each condition in each repeat. The same field can be taken again. The difference from the control is calculated in each repeat, in SD of the cells of both conditions, and averaged over the repeats. The number in the table is 1.96 times the standard error of this average. The SD is that of the cells you have, the same in every draw: it can change too with other fields, most for a very large difference, and this is not counted.

The limits (0.2 SD, or a fifth of the difference, the mean of the repeats) are a choice. “Close to the limit”: less than 10% away from it. A new calculation could give the other answer.

With fewer than 3 repeats, the number is the one expected with 3 repeats like yours.

### Precise mean of each sample

This is another question. You do not need it to see a difference.

A mean is precise when its error is at most 5%, also at the upper limit of that error, counting fields. At least 6 fields are needed to judge this, and 5 to say how many fields are needed. That number is a guide: it assumes that more fields vary as these do.

feature | samples with a precise mean | error of the mean now | fields needed in the sample that needs most

area | not judged: fewer than 6 fields | 0.7% to 13% | not calculated: fewer than 5 fields

length | not judged: fewer than 6 fields | 0.6% to 4.4% | not calculated: fewer than 5 fields

ecc | not judged: fewer than 6 fields | 2.0% to 25% | not calculated: fewer than 5 fields

### How much the fields and the samples differ

How variable are the fields (area)? The error of a mean from whole fields is 1.0 to 1.9 times that from as many random cells (median 1.2, over 18 groups). Above 1, SD / sqrt(n), n the cells, is too small an error.

group | fields | cells | between fields | design effect | fields that differ

ctrl · repeat 2026_01_05 | 3 | 15 | 0% | 1.0 | 0%

strong · repeat 2026_01_05 | 3 | 15 | 27% | 2.1 | 33%

vehicle · repeat 2026_01_05 | 3 | 15 | 51% | 3.1 | 67%

ctrl · repeat 2026_01_12 | 3 | 15 | 41% | 2.6 | 67%

strong · repeat 2026_01_12 | 3 | 15 | 0% | 1.0 | 0%

vehicle · repeat 2026_01_12 | 3 | 15 | 0% | 1.0 | 0%

ctrl · repeat 2026_01_19 | 3 | 15 | 40% | 2.6 | 67%

strong · repeat 2026_01_19 | 3 | 15 | 66% | 3.7 | 67%

vehicle · repeat 2026_01_19 | 3 | 15 | 7% | 1.3 | 0%

ctrl · repeat 2026_01_26 | 3 | 15 | 0% | 1.0 | 0%

strong · repeat 2026_01_26 | 3 | 15 | 12% | 1.5 | 0%

vehicle · repeat 2026_01_26 | 3 | 15 | 15% | 1.6 | 0%

ctrl · repeat 2026_02_05 | 3 | 15 | 23% | 1.9 | 33%

strong · repeat 2026_02_05 | 3 | 15 | 0% | 1.0 | 0%

vehicle · repeat 2026_02_05 | 3 | 15 | 49% | 3.0 | 67%

ctrl · repeat 2026_02_12 | 3 | 15 | 14% | 1.6 | 0%

strong · repeat 2026_02_12 | 3 | 15 | 0% | 1.0 | 0%

vehicle · repeat 2026_02_12 | 3 | 15 | 0% | 1.0 | 0%

Groups: condition · biological repeat. Between fields: the share of the variance that lies between fields. Fields that differ: more than random cells would let them (about 5% expected).

⚠️ Mean-precision check in ctrl · repeat 2026_01_05 (5%), ctrl · repeat 2026_01_05 (2.5%), strong · repeat 2026_01_05 (5%) and 33 more: fewer than 5 fields with cells.

Fields: the error of a mean from whole fields is 1.2 times that from as many random cells (median; 1.0 to 1.9 over 18 groups); 0% of fields differ more than random cells would (5% expected).

Unusual cells (exploratory, farther from the ctrl reference than all but 1% of its cells; 0 to 87% of each group that is not a control, against 3% of the controls' own cells, each scored against the other controls): clustered in a few fields (p ≤ 0.05) in 0 of 3 groups tested; 7 groups had too few to test.

⚠️ No field holds at least 3 unusual cells in vehicle · repeat 2026_01_05, vehicle · repeat 2026_01_19, ctrl · repeat 2026_01_26 and 1 more, so no field count is given there.

⚠️ Calculated again with other random draws of the control cells, only 0 to 87% of the unusual cells are the same in 3 of 10 groups (ctrl · repeat 2026_01_26, ctrl · repeat 2026_02_12 and strong · repeat 2026_02_12; below 90%): treat those labels as unstable.

Assumptions The share of unusual cells is often two or three times that of the controls without any real difference: each value is relative to its control, and wells or samples differ anyway. A state the reference already holds, at any share, is not unusual: only its share can change, and the populations (“Are there distinct groups of cells?”) compare each condition's share of such a state with its control's.

## Is the difference from the control seen, and what should I add?

Each named feature has an answer. Each embedding (DINO1) has one answer for all its columns together, on the lines with its name.

The result, then what you can add. Before you add repeats, compare the repeats in the figures of “Do the features differ between conditions?”: if one differs from the others, find out why first. The numbers are a guide: they assume that the next repeats are like these. Each new repeat needs its own control.

strong | At least 5 fields for each condition in each repeat for 1 feature.

vehicle | At least 5 fields for each condition in each repeat.

strong, DINO1 | Shown with the data you have.

vehicle, DINO1 | At least 5 fields for each condition in each repeat.

### Each feature or embedding

feature or embedding | strong | vehicle

area | Reproducible ×2.19Shown with the data you have | Not reproducibleFields: at least 5 for each condition in each repeat

length | Reproducible ×1.15Shown with the data you have | Not reproducibleFields: at least 5 for each condition in each repeat

ecc | Not reproducibleFields: at least 5 for each condition in each repeat | Not reproducibleFields: at least 5 for each condition in each repeat

DINO1 | ReproducibleShown with the data you have | Not reproducibleFields: at least 5 for each condition in each repeat

**Legend**

× The mean of the condition, divided by the mean of ctrl.

This assumes: The repeats are independent experiments. “Not seen” and “Not reproducible” do not show that there is no effect.

## How should I plan the next experiment?

Fields: at least 5 for each condition in each repeat, to know how many are enough. Repeats: up to 12 for each condition (you have 6) are not expected to make more results reproducible. Now: 3 of 8 results.

If “In short” has a line “To check first”, correct that first. The numbers go together: image each new repeat, with its own control, in this number of fields. Choose the row that fits your aim. The table gives what you need and what you have; the section above gives it for each result. Fewer fields can lower the number of reproducible differences. Choose the number of repeats before you test again: testing after each new repeat finds a few more differences that do not exist. If these repeats gave you the idea, test it on new repeats only.

Your aim | you need | you have

The differences that you see nowOther fields would move the result by 0.2 SD or less, or by a fifth of the difference or less. | Not known: at least 5 fields for each condition in each repeat are needed | –

Smaller differencesOther fields would move the result by 0.1 SD or less. | Not known: at least 5 fields for each condition in each repeat are needed | –

A precise mean in every sampleOf area. Error of 5% or less, also at the upper limit of that error. | Not known: fewer than 5 fields each | 3 fields on average

More reproducible differencesEach with about a 4 in 5 chance. For small differences (0.2 SD) the chance is lower, about 6 in 10 in simulated data. | Even with 12 repeats, no more reproducible results are expected. | 6 repeats: 3 of 8 reproducible

Rare cells, found in 1 of 10 fieldsSeen in 2 fields, with a 95% chance. | 46 fields for each condition, all repeats together | 18 fields in the condition with the fewest

This assumes: The next experiment varies like this one.

**Details**

Choose what the next experiment should get right, or what the microscope should look for. The code below needs your data: first open the data in Python.

### Want to optimise your imaging?

What should the next experiment get right?

These wells hold too few fields for optimise to replay: image more fields per well first, then plan the fields for area.

How the stopping rules did on these fields, on the mean of area:

Analysis groups: condition · biological repeat.

Each rule by its own threshold (not a held-out check), in 18 groups:

rule | met with the fields acquired | fields needed in random orders: median (10 to 90%)

mean-precision rule, per cell, 5% | 1 of 18 | never in 84 of 90 orders; 2.5 (1 to 3) in the 6 that met it

mean-precision rule, per field, 5% | none judged; 18 too few fields | not within the 3 fields imaged

Fields when first met in random orders; random: the median of the groups' medians, 10 to 90% from the lowest to the highest group.

The cautions on these rules are in the full report.

These wells hold too few fields for optimise to replay: image more fields per well first, then plan the fields for length.

First look at the images of G1. If the group is real, label its cells with its rule and declare it as the rare phenotype. The text that optimise prints then says how many fields find it in at least 2 fields of every well. The plan is for the condition where it is rarest, ctrl: 11% of its fields hold it. The cells of G1 are picked by area > 15.9 and length > 4.94, a rule fitted on all the cells. Fitted again without some whole fields, such a rule finds 98% of the group's cells in them, and 96% of those it picks are in the group.

Optimise plans each well's own measurements, not a comparison. A difference from the control is planned in biological repeats. The number, for each difference of area, length and ecc not yet reproducible, is the repeats that a paired t-test on the repeat means needs for 80% power, times 1.5 because the difference seen is uncertain. It assumes that the difference and the variation seen here come back. Each repeat needs its own control. Reproducible across repeats already: area (strong) and length (strong).

feature | condition | change seen | repeats needed | with twice the fields per repeat

area | vehicle | ×0.99 | more than 30 | more than 30

length | vehicle | ×0.997 | more than 30 | more than 30

ecc | strong | ×1.04 | more than 30 | more than 30

ecc | vehicle | ×1.02 | more than 30 | more than 30

These wells hold too few fields for optimise to replay: image more fields per well first, then plan the fields for ecc.

### Want to focus on a specific phenotype on the microscope?

Stop each well once…

Each well stops once G1 has been seen in 2 fields, or once enough fields without it show it in fewer than 11% of fields, as in ctrl, where it is rarest here. Given the fields seen, the risk of stopping too early is 5%. No live rule says "enough" before 5 fields (the default) of a well, except a number of fields you chose as a rule. The acquisition labels each field's cells with G1's rule as it writes them.

from dataclasses import replace from morphocoverage import ObjectiveConfig, RareTarget from morphocoverage.strategies import RareIncidenceStrategy from morphocoverage.workflows import LiveFolder, live_session target = RareTarget(fov_incidence=0.1111, detection_probability=0.95, min_fov_occurrences=2, phenotype='G1: area > 15.9 and length > 4.94') setup = replace(result.setup, rare=target, rare_label='G1') rule = RareIncidenceStrategy('G1', prior_a=1.0, prior_b=1.0, max_risk=0.05) session = live_session(setup, rules=(rule,), objective=ObjectiveConfig("rare_discovery", rare=target)) # On the acquisition computer, once per completed field (field_objects: its cells): # from morphocoverage.workflows import write_fov # field_objects['G1'] = (field_objects["area"].astype(float) > 15.945850372314453) & (field_objects["length"].astype(float) > 4.936100006103516) # write_fov('live', field_objects, {"condition": ..., "biological_repeat": ..., "image_file": ...}) LiveFolder('live', session).watch(interval=1.0, until_stop="latest_group")

Each well stops once its stopping rules estimate the standard error of the mean of area at no more than 5% of it (a 95% interval reaches about twice as far either side). No live rule says "enough" before 5 fields (the default) of a well, except a number of fields you chose as a rule. 5% is a limit on the standard error. It is not the largest possible error of the mean, and not the chance of being wrong. The rules look again after every field, and each look is another chance to say “enough” too early. In simulated wells with fields at random places, the rules said “enough” in 16% of the wells while the mean was still more than 5% off (5% to 20%, depending on how uneven the wells were; 6 kinds of wells, 1,500 of each, at most 60 fields in a well). The rule per field can judge its limit from 6 fields on. How reliable these rules are is not known yet: these wells hold too few fields for optimise to check them.

from morphocoverage.workflows import LiveFolder, live_session setup = result.setup # On the acquisition computer, once per completed field (field_objects: its cells): # from morphocoverage.workflows import write_fov # write_fov('live', field_objects, {"condition": ..., "biological_repeat": ..., "image_file": ...}) LiveFolder('live', live_session(setup)).watch(interval=1.0, until_stop="latest_group")

Each well stops once its stopping rules estimate the standard error of the mean of length at no more than 5% of it (a 95% interval reaches about twice as far either side). No live rule says "enough" before 5 fields (the default) of a well, except a number of fields you chose as a rule. 5% is a limit on the standard error. It is not the largest possible error of the mean, and not the chance of being wrong. The rules look again after every field, and each look is another chance to say “enough” too early. In simulated wells with fields at random places, the rules said “enough” in 16% of the wells while the mean was still more than 5% off (5% to 20%, depending on how uneven the wells were; 6 kinds of wells, 1,500 of each, at most 60 fields in a well). The rule per field can judge its limit from 6 fields on. How reliable these rules are is not known yet: these wells hold too few fields for optimise to check them.

from dataclasses import replace from morphocoverage.workflows import LiveFolder, live_session setup = replace(result.setup, readout='length') # On the acquisition computer, once per completed field (field_objects: its cells): # from morphocoverage.workflows import write_fov # write_fov('live', field_objects, {"condition": ..., "biological_repeat": ..., "image_file": ...}) LiveFolder('live', live_session(setup)).watch(interval=1.0, until_stop="latest_group")

Each well stops once its stopping rules estimate the standard error of the mean of ecc at no more than 5% of it (a 95% interval reaches about twice as far either side). No live rule says "enough" before 5 fields (the default) of a well, except a number of fields you chose as a rule. 5% is a limit on the standard error. It is not the largest possible error of the mean, and not the chance of being wrong. The rules look again after every field, and each look is another chance to say “enough” too early. In simulated wells with fields at random places, the rules said “enough” in 16% of the wells while the mean was still more than 5% off (5% to 20%, depending on how uneven the wells were; 6 kinds of wells, 1,500 of each, at most 60 fields in a well). The rule per field can judge its limit from 6 fields on. How reliable these rules are is not known yet: these wells hold too few fields for optimise to check them.

from dataclasses import replace from morphocoverage.workflows import LiveFolder, live_session setup = replace(result.setup, readout='ecc') # On the acquisition computer, once per completed field (field_objects: its cells): # from morphocoverage.workflows import write_fov # write_fov('live', field_objects, {"condition": ..., "biological_repeat": ..., "image_file": ...}) LiveFolder('live', live_session(setup)).watch(interval=1.0, until_stop="latest_group")

Live decides when to stop imaging a well, not where to image. Spread the fields over the whole well: fields side by side look alike, and the rules then say “enough” too early more often.

## ➖ Not known Would I see a known effect?

Not known: no positive control was named. If one of your conditions is known to work, you can name it and run the report again: no new data are needed.

A positive control is a condition known to change the phenotype. If your features do not show it, they can miss other effects too.

This assumes: Your positive control works, and other effects are like it.

**Details**

Write the name of your condition and run:

from dataclasses import replace from morphocoverage.workflows import PositiveControl, html_report, report known = {"condition": "NAME OF YOUR CONDITION"} setup = replace(result.setup, positive=PositiveControl(known, fovs_seen=10)) result = report(objects, fovs, setup, integrity=True) html_report(result, objects, fovs, "report_with_positive_control")

## What can this report not tell?

What was not checked, or cannot be known from these data.

- Whether something changed that you did not measure.

- Whether a difference between repeats comes from staining, imaging or biology.

- Whether something changed slowly during imaging.

- Whether neighbouring fields are alike.

- Whether there are new kinds of cells. You can ask for it: see Details.

**Details**

Assumptions

Every answer holds for the stated features and tolerances.

Drawing the fields again describes these samples; it does not replace new experiments. Statements across samples count samples or repeats.

A number of fields that was enough here must be tested on new samples before you use it as a rule.

Slow technical changes between repeats, batches or plates are not checked: each group is analysed alone, so a shift shared by all its fields is not seen.

How much the fields differ, the stopping rules and the reasons to inspect a field (influence, neighbours) use only area. The other declared features (length and ecc) are used for the unusual cells and the feature ranking: how much they vary between fields or wells is not judged by any stopping rule.

No stage coordinates: neighbouring fields were not compared, and spatial redundancy and dispersed orders were not assessed.

No acquisition order: the recorded order was not replayed, and the random orders treat the fields as exchangeable, so a drift or a raster along the acquisition is not seen.

### Check for new kinds of cells

from dataclasses import replace from morphocoverage.workflows import default_novelty, html_report, report setup = replace(result.setup, novelty=default_novelty(result.setup.features)) result = report(objects, fovs, setup, integrity=True) html_report(result, objects, fovs, "report_with_new_kinds")

With a settings file: write new_kinds = true under [entry].

“New” means: at least 3 similar cells that no other field shows. Small groups that vary normally are often missed. The program warns about this.

## Where are my results?

In 67 files. Open Details to save them.

**Details**

### Open the data in Python

The other code on this page needs these lines first. “features” is the folder or the table with your features. “settings_used.toml” is in the folder of this page. Write the complete paths.

from morphocoverage.workflows import report from morphocoverage.workflows.open_entry import open_folder objects, fovs, setup = open_folder("features", settings="settings_used.toml") result = report(objects, fovs, setup, integrity=True)

You made this report in Python? Then you have objects, fovs and result already.

### All files

file | size

figures/area.pdf | 33 kB

figures/area.png | 280 kB

figures/area_data.csv | 25 kB

figures/area_pairs.csv | 0 kB

figures/area_repeats.csv | 2 kB

figures/condition_similarity.csv | 1 kB

figures/condition_similarity.pdf | 19 kB

figures/condition_similarity.png | 82 kB

figures/condition_similarity_1.pdf | 18 kB

figures/condition_similarity_1.png | 81 kB

figures/condition_similarity_2.pdf | 19 kB

figures/condition_similarity_2.png | 83 kB

figures/embedding_normalised_Combined.csv | 27 kB

figures/embedding_normalised_Named_features.csv | 27 kB

figures/embedding_raw_Combined.csv | 27 kB

figures/embedding_raw_DINO1.csv | 27 kB

figures/embedding_raw_Named_features.csv | 27 kB

figures/feature_discovery.csv | 3 kB

figures/heatmap.pdf | 12 kB

figures/heatmap.png | 31 kB

figures/heatmap_clustered.pdf | 13 kB

figures/heatmap_clustered.png | 35 kB

figures/heatmap_d.csv | 0 kB

figures/length.pdf | 35 kB

figures/length.png | 285 kB

figures/length_data.csv | 25 kB

figures/length_pairs.csv | 0 kB

figures/length_repeats.csv | 2 kB

figures/method_ranking.pdf | 34 kB

figures/method_ranking.png | 176 kB

figures/method_scores.csv | 1 kB

figures/neighbours.pdf | 15 kB

figures/neighbours.png | 56 kB

figures/pca_loadings_normalised_Combined.csv | 0 kB

figures/pca_loadings_normalised_Named_features.csv | 0 kB

figures/pca_loadings_raw_Combined.csv | 0 kB

figures/pca_loadings_raw_DINO1.csv | 0 kB

figures/pca_loadings_raw_Named_features.csv | 0 kB

figures/pca_normalised_Combined.pdf | 28 kB

figures/pca_normalised_Combined.png | 145 kB

figures/pca_normalised_Named_features.pdf | 29 kB

figures/pca_normalised_Named_features.png | 166 kB

figures/pca_raw_Combined.pdf | 28 kB

figures/pca_raw_Combined.png | 147 kB

figures/pca_raw_DINO1.pdf | 30 kB

figures/pca_raw_DINO1.png | 170 kB

figures/pca_raw_Named_features.pdf | 29 kB

figures/pca_raw_Named_features.png | 164 kB

figures/results_and_advice.csv | 3 kB

figures/separation.csv | 1 kB

figures/tests_across_repeats.csv | 2 kB

figures/tests_cell_level.csv | 1 kB

figures/tests_whole_table.csv | 0 kB

figures/umap_normalised_Combined.pdf | 22 kB

figures/umap_normalised_Combined.png | 103 kB

figures/umap_normalised_Named_features.pdf | 23 kB

figures/umap_normalised_Named_features.png | 107 kB

figures/umap_raw_Combined.pdf | 22 kB

figures/umap_raw_Combined.png | 104 kB

figures/umap_raw_DINO1.pdf | 23 kB

figures/umap_raw_DINO1.png | 107 kB

figures/umap_raw_Named_features.pdf | 23 kB

figures/umap_raw_Named_features.png | 105 kB

figures/whole_tables.pdf | 11 kB

figures/whole_tables.png | 21 kB

report_short.txt | 28 kB

report_full.txt | 50 kB

### What was read

270 cells in 54 fields, none empty; a field is condition · biological repeat · image file.

3 features (area, length, ecc); values as given (not normalised).

DINO1: 8 feature columns, every observation matched once by condition, biological_repeat, image_file, label_id; no missing value.

3 named features and 8 columns of the other table DINO1. The other tables are never tested feature by feature: they are tested whole, beside the features, and join the maps, the populations, the copy checks and their own fingerprints, not novelty or unusual observations, which read the named features only; in the combined space the named features count for one half, DINO1 for the other half.

Batch: the other tables centred per biological repeat on the median of the per-condition medians of ctrl, strong and vehicle, the conditions in every repeat; the centred map reads them, never a test.

3 conditions (ctrl, strong, vehicle), 6 biological repeats (2026_01_05, 2026_01_12, 2026_01_19, 2026_01_26, 2026_02_05, 2026_02_12); 18 analysis groups (condition · biological repeat), each analysed apart; 3 fields per condition and repeat.

✅ Data checks: no warning.

➖ Copy checks not run (report(..., integrity=True) runs them).

➖ Acquisition anomalies (quality control): none: no field 5 SDs or more from the other fields of its condition and repeat on the log scale, no field judged, as no condition and repeat holds 8 fields.

### What was checked, and the settings

- Readout: area; its mean over all cells is the summary compared.

- Features: 3 features (area, length and ecc).

- Negative control: ctrl; every condition is compared with it, within each biological repeat.

- Precision asked: the mean of area within 5% and 2.5% of its value (judged on held-back fields by optimise; the stopping rules stop when its standard error is a set share of the mean).

- Values: as measured (the tests between conditions also use them normalised).

- Stopping rules checked: mean-precision rule, per cell, 5% and mean-precision rule, per field, 5%.

- Not declared, so not checked: a positive control, a phenotypic fingerprint, a rare population and the acquisition order and stage positions.

**Other settings**

Population summary: the mean of area over all cells, within 5% and 2.5% (judged on held-back fields by optimise).

Representation: readout area; 3 declared feature columns for unusual cells (against the control, every value relative to the control of its repeat; exploratory); new phenotypes are not assessed (the setting novelty was not given).

Stopping rules: mean-precision rule, per cell, 5% and mean-precision rule, per field, 5% (the default); run live, calibrated by optimise.

Live decision: a stop needs every declared target (population summary); a target no rule decides stays unsupported, never assumed adequate.

Assumptions No phenotypic fingerprint declared (fingerprint), so the answers speak of the mean, not of the distribution of phenotypes. No rare phenotype declared (rare), so no answer says whether a rare state was sampled enough. The mean-precision rules stop when the upper limit of the standard error of the mean is 5% of the mean, not on a ±5% bound on its error; whether the mean is within 5% and 2.5% is judged on held-back fields by optimise. No acquisition order or stage coordinates, so the order is not checked: every stop treats the fields as a random sample of the well's positions; a raster over a spatial trend can stop early; image fields in a random or dispersed order.

Settings: “Did I image enough?” replays each rule in 5 random orders (seeded from random_state); random_state 0.

## Glossary

### Reading the report

AssumptionsWhat an answer rests on that these data cannot check (that the fields are a random sample of the well). Stated once, after the answer, in grey.Where: Every answer.

### The design

Field (FOV)One imaged position of the stage: the unit a microscopist acquires, and the unit most answers count, because cells of one field are not independent of each other.Where: Everywhere.Biological repeatAn independent experiment (often its date). The replicate that a conclusion about the conditions must hold across.Where: Do the features differ between conditions?.Well (technical repeat)A well, dish or coverslip within a biological repeat (the data's technical_repeat column); never a biological repeat. Cells of one well share its conditions, so one well per condition in each repeat gives no within-repeat technical replication. 'single' in the data when there is one.Where: The data, the plots (point shapes).Normalised valuesEach value divided by the mean of the control of its own biological repeat, so a scale shared by a repeat (a staining or imaging batch) is removed. Needs the control mean to be above zero. For a feature with negative values, Cohen's d and the p-values are calculated on its raw values.Where: Do the features differ between conditions?, the plots, the PCA and UMAP.

### Did I image enough?

Mean-precision ruleStops once the mean of the main feature is precise enough: the upper limit of its standard error is at most a share of the mean that you choose, e.g. 5% (its 95% interval is then about ±10% or less). 'Per cell' treats cells as independent; 'per field' draws whole fields.Where: Did I image enough?.See: Zweifach A. Determining how many cells to average for statistical testing of microscopy experiments. J Cell Biol. 2024.Mean-precision count checkWhether the number of cells the mean-precision rule asks for still gives that precision when the cells come as whole fields, as they are acquired.Where: Did I image enough?.See: Zweifach A. Determining how many cells to average for statistical testing of microscopy experiments. J Cell Biol. 2024.Held-back fieldsFields set aside before a rule is replayed, so whether the rule stopped too early is judged on fields it never saw.Where: How should I plan the next experiment?.FingerprintA summary of the cells of a group over several features together, in place of the mean of one feature. The covariance fingerprint: how much each feature varies, and which features rise and fall together. The report says how much it could still change with other fields. Exploratory.Where: Did I image enough?.

### Do the features differ between conditions?

Cohen's dThe difference of two means in units of their pooled standard deviation: 0.2 small, 0.5 medium, 0.8 large by Cohen's convention. Sign: negative is lower than the control.Where: Do the features differ between conditions?.See: Cohen J. Statistical Power Analysis for the Behavioral Sciences. 2nd ed. 1988.Log ratiosThe condition divided by its control in each repeat, on a scale where half (×0.5) and double (×2) are equally far from no change (×1).Where: Do the features differ between conditions?.Cell-level randomization testShuffles the condition labels over the cells of a condition and its control, as the Plot&Stats notebook does. It asks whether these wells differ, not whether the effect repeats: when the difference varies between repeats it gives p ≤ 0.05 more often than 5% with no real effect, and the report prints how often beside it.Where: Do the features differ between conditions?.See: Plot&Stats, the Cell Migration Lab's analysis notebook.Balanced testThe cell-level test when the repeats hold different numbers of cells: each draw takes the same number from every repeat, so none weighs more; d is the median over 100 draws, and p comes from the labels shuffled within each repeat, one permutation test.Where: Do the features differ between conditions?.Paired t-test on the repeat meansEach biological repeat's condition mean paired with its own control mean, the repeat as the replicate (as in SuperPlots). Keeps false positives at 5%, but with 3 repeats only large, consistent effects reach p ≤ 0.05. Given raw and on log ratios to the control (normalised).Where: Do the features differ between conditions?: the test behind 'reproducible across repeats', the result to report.See: Lord SJ, Velle KB, Mullins RD, Fritz-Laylin LK. SuperPlots: communicating reproducibility and variability in cell biology. J Cell Biol. 2020;219(6):e202001064.Comparing cellsEach of the cells is counted once, as its own measurement, but the cells of one field, and the fields of one well or repeat, share that repeat's culture, staining and imaging, so they are not biological repeats. A test on the cells is exploratory: it describes the cells imaged and is good for finding candidates. It gives more false positives when the averages change between repeats. Whether a difference is reproducible is tested on the biological repeats. Its p-values describe these cells, not reproducibility. The randomization test on the cells and the tests within one repeat are exploratory for this reason, usable with one or two repeats; the paired t-test on the repeat means assesses whether the difference is reproducible across biological repeats.Where: Do the features differ between conditions?, the tests in its Details.See: Lord SJ, Velle KB, Mullins RD, Fritz-Laylin LK. SuperPlots: communicating reproducibility and variability in cell biology. J Cell Biol. 2020;219(6):e202001064.Sign-flip testA two-sided paired permutation test on the mean of the per-repeat differences: each difference keeps its magnitude while its sign is flipped under the null. The p is exact up to 16 repeats (every sign assignment enumerated) and Monte Carlo above (20,000 random assignments). Given only where its smallest p can reach 0.05 (from 6 repeats).Where: Do the features differ between conditions?, its Details.Many testsThe p-values are not corrected for the number of tests made. Among many features, some candidates therefore arise by chance, more when the averages change between repeats. Reproducible across repeats is stricter: the difference must also hold across the repeats. A candidate that is not reproducible is to confirm in new repeats.Where: Do the features differ between conditions?.Candidate and reproducible across repeatsA feature is a candidate when the exploratory randomization test on the cells gives p ≤ 0.05 for a condition. Reproducible across repeats: a candidate whose paired t-test on the biological-repeat means also gives p ≤ 0.05, with n repeats (n is said beside it); with 3 repeats only large, consistent effects reach it. Both tests must pass; where the randomization test was not run (too few values), the paired test decides alone. One repeat in the other direction does not forbid it: the report counts the repeats that go the same way. 'p ≤ 0.05, but not a candidate' is a change consistent across the repeats that the randomization test does not tell from the spread between the observations. 'Same direction in every repeat, not significant', said from 6 repeats, is a consistent trend, not evidence of no effect; with fewer, every repeat goes the same way by chance too often (1 experiment in 4 with 3 repeats), so it reads 'not significant across repeats'. With 3 or more repeats that all give the same change the paired test has no variance to test with and gives no p: that reads 'not assessed across repeats', with the reason, never 'not significant'.Where: Do the features differ between conditions?.

### Figures

PCA and loadingsThe two directions along which the standardised features vary most, each labelled with its share of the variance; an arrow shows how much a best-ranked feature weighs on each direction. Describes, does not test.Where: Do the conditions look different overall?.UMAPA map that keeps each cell's nearest neighbours close, so it can show groups that PCA mixes. Its axes have no units and distances between groups are not to scale. Describes, does not test; on raw values a separation can be a batch between repeats.Where: Do the conditions look different overall?.See: McInnes L, Healy J, Melville J. UMAP: Uniform Manifold Approximation and Projection for dimension reduction. arXiv:1802.03426. 2018.Named featuresMeasurements with a meaning of their own, such as an area or a brightness. The numbers of an image embedding have none alone, so they are read only together.Where: Do the conditions look different overall?.Image embedding (DINOv2)A long list of numbers that a trained computer model calculates for each cell from its pixels. Cells that look alike have similar numbers. DINOv2 is one such model.Where: Do the conditions look different overall?.HDBSCANThe method that finds the groups: cells that lie close together, with fewer cells around them, are one group.Where: Are there distinct groups of cells?.Jaccard indexHow much two groups overlap: the cells in both, divided by the cells in at least one. 1: the same cells. 0: none in common.Where: Are there distinct groups of cells?.Other feature tables and the combined mapFeatures not read one by one, such as a deep-learning embedding, loaded as named tables beside the named features and never tested feature by feature: each is tested whole instead, its centre against its control's in every repeat. Each has its own map; in the combined map the named features count for one half and all the other tables together for the other half, however many columns they have. Under each map, the share of each cell's nearest neighbours in its biological repeat, outside its field, that have its condition, against chance: how far the conditions separate in that table; and within each condition, the share that have its repeat: how far the repeats do. Describes, does not test.Where: Do the conditions look different overall?.

### The data

Integrity checksExact checks for accidents of image analysis: a field exported twice, rows pasted into another field, a change of units, a summary written twice. A finding is structure to inspect, not a judgement.Where: Any issues with your images?, Any issues with your measurements?.Unusual cellsCells farther from the cells of their own control than all but 1% of the control's cells are. The control's cells come from all its repeats, each value taken relative to the control of its repeat. Exploratory: never an error or a new state.Where: Did I image enough?.Positive controlA condition known to change the phenotype. If the features do not show it, they can miss other effects too.Where: Would I see a known effect?.Between-field shareThe part of a feature's variance that lies between fields rather than between cells of one field: when it is large, more fields help more than more cells per field.Where: Did I image enough?.
