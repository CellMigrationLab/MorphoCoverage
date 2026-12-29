# MorphoCoverage report

**How to read this report**

Each card has a question, the answer, how to read what is shown, and what it assumes. “Details” has the tests and the full tables. Underlined words open the glossary.

A repeat is one independent experiment.

Each lane is counted once, as its own measurement. A test on all lanes describes the lanes measured and finds candidates. To claim that a difference is reproducible, you need at least 3 biological repeats.

No p is corrected for the number of tests: among many tests, some p ≤ 0.05 arise by chance.

## What did I measure?

15 lanes. 3 conditions, 5 repeats. Control: control.

This card counts what is in your tables. Details give the numbers for each condition and repeat.

This assumes: The names of conditions, repeats and technical repeats in your files are right.

**Details**

### Measured, for each condition and repeat

condition | blot_1 | blot_2 | blot_3 | blot_4 | blot_5 | All repeats

control | 1 lane | 1 lane | 1 lane | 1 lane | 1 lane | 5 lanes

drug_A | 1 lane | 1 lane | 1 lane | 1 lane | 1 lane | 5 lanes

drug_B | 1 lane | 1 lane | 1 lane | 1 lane | 1 lane | 5 lanes

All conditions | 3 lanes | 3 lanes | 3 lanes | 3 lanes | 3 lanes | 15 lanes

Sampling unit: each row, as no column names a field of view and none was chosen.

## In short

Each answer is explained in its own section, the full table is in Details.

condition | Reproducible difference from control? | Measured enough? | What should I add?

drug_A | Yes, for 1 of 1 feature. | Not known: one value for each repeat.

- Shown with the data you have.

drug_B | No (0 of 1 feature). | Not known: one value for each repeat.

- Very many repeats would be needed (more than 30 in all).

Next experiment: Repeats: with up to 12 for each condition (you have 5), no more results are expected to be reproducible than now (1 of 2 results).

**Details**

“No” in the first column does not show that there is no effect. “Measured enough” is about lanes: you can have enough lanes and still need more repeats. A feature can be counted more than once in the last column.

condition | Reproducible difference from control? | Measured enough? | What should I add?

drug_A | Yes, for 1 of 1 feature: band. | Not known: one value for each repeat.

- Shown with the data you have.

drug_B | No (0 of 1 feature). | Not known: one value for each repeat.

- Very many repeats would be needed (more than 30 in all).

## ✅ Nothing to check Any issues with your measurements?

Nothing to check. With so few lanes for each condition and repeat, no lane is compared with others.

Your tables are checked for errors. Single lanes are not compared.

This assumes: The values are good measurements.

**Details**

Influence not judged: fewer than 4 lanes in 15 groups (control · repeat blot_1, drug_A · repeat blot_1, drug_B · repeat blot_1 and 12 more)

## Your dataset at a glance

### Are there distinct groups of lanes?

Not known: at least 2 features are needed.

**Details**

Not assessed: declare at least two features: the populations are found on all of them.

This assumes: The measured features are enough to describe the lanes.

## ✅ Differs Do the features differ between conditions?

Reproducible: drug_A 1 of 1 feature; drug_B 0 of 1 feature.

### Every feature against the control

No heatmap: Cohen's d needs several values in each repeat. The figures below show the changes.

### The best-ranked features

#### band: best-ranked feature 1, the main feature

A What do the data look like?One dot is one value. In each column, the repeats are in the same order.

B Is the difference reproducible?p of a paired t-test on the means of the repeats. Conservative with few repeats.Compares the log ratios of the repeat means

**Legend**

A What do the data look like? band

● One lane. Its repeat is above it.

━ The median of all the repeats. The thin line: the middle half of the values.

Raw values without a unit are in the unit of your table.

B Is the difference reproducible? (p, each repeat counts once)

Each square compares its row with its column. Each pair is shown once.

🟩 p of 0.05 or less, darker for a smaller p. Pale: above 0.05.

**For a figure legend**

n = 15 lanes shown, from 5 biological repeats, at least 1 per condition and repeat; paired t-test on the repeat means (normalised to each repeat's control, as log ratios); significant at p ≤ 0.05. Points: lanes, coloured by condition; the tests use means. drug_A: change ×0.52, p ≤ 0.001; drug_B: change ×0.998, p 0.95. Report the change and p; the lane-level screen is exploratory.

Results for this feature, compared with control

condition | fold change of the mean | p, paired t-test

drug_A | ×0.52 | ≤ 0.001

drug_B | ×0.998 | 0.95

No lane-level test for drug_A and drug_B: too few values for the exploratory test, which needs 2 in a typical repeat (the median) and 5 in total, for the condition and for its control. Fold change: the condition divided by the control of the same repeat, then averaged over the repeats.

**The static figure (as in the PDF)**

This assumes: The repeats are independent experiments. Each gel has its own control lane.

**Details**

For each feature: is the difference reproducible? Reproducible does not mean large: read the size of the difference too. With few repeats, small differences are missed. No p is corrected for the number of tests: among many features, some p of 0.05 or less arise by chance. “Not reproducible” does not show that there is no difference. With several controls, also compare the controls with each other: a condition can differ from its control as much as two controls differ.

drug_A | 1 of 1 feature is reproducible: band.

drug_B | 0 of 1 feature is reproducible.

### The tests

#### The tests, in short

Paired t-test on the biological repeat means: reproducibilityIn each biological repeat, the mean of the condition's lanes is divided by the mean of the control of the same repeat; the repeats' ratios are tested against no change. Each repeat counts once, so it assesses whether the difference is reproducible across biological repeats. It needs 3 repeats, and with 3 only large, consistent effects reach p ≤ 0.05: from 6 repeats, the same direction in every repeat without it is a trend, not evidence of no effect; with fewer it happens by chance too often (1 experiment in 4 with 3 repeats).Lane-level screen: exploratoryCohen's d of the lanes against the control's, and a randomization test that shuffles the condition labels over them. It compares the lanes themselves; it does not show that the difference is reproducible. It finds candidates, and runs with one or two repeats. Comparing lanes: each of the lanes is counted once, as its own measurement, but the lanes of one repeat share that repeat's conditions, so they are not biological repeats. A test on the lanes is exploratory: it describes the lanes measured and is good for finding candidates. It gives more false positives when the averages change between repeats. Whether a difference is reproducible is tested on the biological repeats. Its p are a check of the data's distribution, not of reproducibility. Balanced: as many from each repeat; normalised: divided by each repeat's control mean. feature_discovery.csv labels each test in its column evidence_level: reproducible (the screen and the paired t-test both pass; the paired t-test alone where too few values left the screen not run), exploratory (the screen only) or not a candidate; where too few values left the screen not run, a feature that is not reproducible is "not reproducible (exploratory test not run)" from 3 biological repeats that hold both sides, "described only" with fewer; its column evidence_note says why a candidate is not reproducible (the t test not assessed, with a reason code, or not significant) or that a reproducible one rests on near-identical repeats or has the screen and the repeat means in opposite directions.Cohen's dThe difference in means in units of the spread. ‘d’ is the one of the figures and the heatmap, over all the repeats; ‘mean of the d of each repeat’ is computed in each repeat and averaged. They differ when the repeats differ.pEach test's own probability of a difference this large with no effect: read it against 0.05. No p is corrected for the number of tests: among many tests, some p ≤ 0.05 arise by chance. A randomization p cannot fall below 1 in the number of shuffles.

Each condition against the control of the same biological repeats, on the repeat means divided by that control's mean. Change: the condition's mean over the control's, a fold change (the geometric mean over the repeats; the difference of the means for a feature with a value that is not positive, the same scale for every condition), so a significant change can be read for its size. Significant: p ≤ 0.05. d: Cohen's d of the lanes, as in the figures and the heatmap; the d of each repeat is calculated within that repeat.

condition | verdict | in the repeats | change | d | mean of the d of each repeat (range) | p

drug_A | reproducible across repeats | lower in 5 of 5 | ×0.52 | – | – | ≤ 0.001

drug_B | no consistent direction | lower in 4, higher in 1 of 5 | ×0.998 | – | – | 0.95

**On raw values**

The same test on the raw differences between the repeat means (not divided by each repeat's control mean): a shift shared by a whole repeat, such as a staining batch, stays in it. Shown for comparison; the verdict uses the normalised values.

condition | p

drug_A | ≤ 0.001

drug_B | 0.95

The lane-level screen (exploratory) was not run: it needs at least 2 lanes in a typical repeat (the median) and 5 in total, for the condition and for its control. The paired t-test on the repeat means decides alone.

condition | lanes (vs control) | d (lanes) | p | candidate | p ≤ 0.05 with no effect

drug_A | 5 vs 5 | – | – | not run | –

drug_B | 5 vs 5 | – | – | not run | –

Assumptions

Across biological repeats, the paired t-test on the repeat means (as in SuperPlots) treats each biological repeat as one replicate and assumes the differences (raw) or the log ratios to the control (normalised) are normally distributed and independent between biological repeats. It keeps false positives at 5% when the effect varies between biological repeats, which the lane-level test does not; the cost: small differences are missed more often. No p is corrected for the number of tests: among many tests, some p ≤ 0.05 arise by chance.

Within a repeat the conditions are described by their effect sizes; they are tested across repeats (the first table).

The test and the effect sizes compare means: a difference confined to a subpopulation of lanes or to the shape of the distribution is not tested (see the unusual lanes).

The paired t-test on the repeat means (3 or more repeats) assesses whether the difference is reproducible across biological repeats. feature_discovery.csv labels each test in its column evidence_level: reproducible (the screen and the paired t-test both pass; the paired t-test alone where too few values left the screen not run), exploratory (the screen only) or not a candidate; where too few values left the screen not run, a feature that is not reproducible is "not reproducible (exploratory test not run)" from 3 biological repeats that hold both sides, "described only" with fewer; its column evidence_note says why a candidate is not reproducible (the t test not assessed, with a reason code, or not significant) or that a reproducible one rests on near-identical repeats or has the screen and the repeat means in opposite directions.

## ➖ Not known Did I measure enough?

If you had measured other lanes of the same samples, would the result stay almost the same?

drug_A | Not known: one value for each repeat.

drug_B | Not known: one value for each repeat.

This assumes: Your samples are typical. More lanes cannot show whether other samples would differ.

## Is the difference from the control seen, and what should I add?

The result, then what you can add. Before you add repeats, compare the repeats in the figures of “Do the features differ between conditions?”: if one differs from the others, find out why first. The numbers are a guide: they assume that the next repeats are like these. Each new repeat needs its own control.

drug_A | Shown with the data you have.

drug_B | Very many repeats would be needed (more than 30 in all).

### Each feature

feature | drug_A | drug_B

band | Reproducible ×0.52Shown with the data you have | Not reproducibleVery many repeats would be needed (more than 30 in all)

**Legend**

× The mean of the condition, divided by the mean of control.

This assumes: The repeats are independent experiments. “Not seen” and “Not reproducible” do not show that there is no effect.

## How should I plan the next experiment?

Repeats: with up to 12 for each condition (you have 5), no more results are expected to be reproducible than now (1 of 2 results).

First correct what is listed under “To check first”. The numbers go together: image each new repeat, with its own control, in this number of technical repeats and lanes. Choose the row that fits your aim. The table gives what you need and what you have; the section above gives it for each result. Fewer lanes can lower the number of reproducible differences. Choose the number of repeats before you test again: testing after each new repeat finds a few more differences that do not exist.

Your aim | you need | you have

More reproducible differencesEach with about a 4 in 5 chance. | With 10 repeats, no more than now is expectedWith 12 repeats, no more than now is expected | 5 repeats: 1 of 2

This assumes: The next experiment varies like this one.

**Details**

### What should the next experiment get right?

A difference from the control

A difference from the control is planned in biological repeats. For each condition not yet reproducible across repeats, the repeats a paired t-test on the repeat means needs for 80% power, times 1.5 because what was seen is uncertain, if the change and the variation seen here recur, each repeat with its own control. Reproducible across repeats already: band (drug_A).

feature | condition | change seen | repeats needed

band | drug_B | ×0.998 | more than 30

## Would I see a known effect?

Not known: no positive control was named. If one of your conditions is known to work, you can name it and run the report again: no new data are needed.

A positive control is a condition known to change the phenotype. If your features do not show it, they can miss other effects too.

This assumes: Your positive control works, and other effects are like it.

## What can this report not tell?

What was not checked, or cannot be known from these data.

- Whether something changed that you did not measure.

- Whether a difference between repeats comes from the preparation, the measurement or biology.

- Whether the conditions look different overall: at least 3 features are needed.

**Details**

⚠️ Sampling unit: each row, as no column names a field of view and none was chosen.

Assumptions

Every answer holds for the stated features.

Replays, draws and hold-outs describe these samples; they are not independent experiments. Statements across samples count samples or repeats.

A lane count that preserved this acquisition is not a protocol until it holds on samples it was not chosen on.

Technical drift between repeats, batches or plates is not assessed: groups are analysed apart, and a shift shared by all lanes of a group is not new within it.

## Where are my results?

In 12 files. Open Details to save them.

**Details**

### Open the data in Python

The other code on this page needs these lines first. “features” is the folder or the table with your features. “settings_used.toml” is in the folder of this page. Write the complete paths.

from morphocoverage.workflows import report from morphocoverage.workflows.open_entry import open_folder objects, fovs, setup = open_folder("features", settings="settings_used.toml") result = report(objects, fovs, setup, integrity=True)

You made this report in Python? Then you have objects, fovs and result already.

### All files

file | size

figures/band.pdf | 38 kB

figures/band.png | 254 kB

figures/band_data.csv | 1 kB

figures/band_pairs.csv | 1 kB

figures/band_repeats.csv | 2 kB

figures/feature_discovery.csv | 1 kB

figures/heatmap_d.csv | 0 kB

figures/results_and_advice.csv | 1 kB

figures/tests_across_repeats.csv | 1 kB

figures/tests_cell_level.csv | 0 kB

report_short.txt | 7 kB

report_full.txt | 11 kB

### What was read

15 lanes.

1 feature (band); values as given (not normalised).

3 conditions (control, drug_A, drug_B), 5 biological repeats (blot_1, blot_2, blot_3, blot_4, blot_5); 15 analysis groups (condition · biological repeat), each analysed apart; one value per condition and repeat.

✅ Data checks: no warning.

➖ Copy checks not run (report(..., integrity=True) runs them).

➖ Acquisition anomalies (quality control): none: no lane 5 SDs or more from the other lanes of its condition and repeat on the log scale, no lane judged, as no condition and repeat holds 8 lanes.

### What was checked, and the settings

- Readout: band; its mean over all lanes is the summary compared.

- Negative control: control; every condition is compared with it, within each biological repeat.

- Values: as measured (the tests between conditions also use them normalised).

- Not declared, so not checked: a positive control, a phenotypic fingerprint and a rare population.

**Other settings**

Population summary: the mean of band over all lanes.

Representation: readout band; no feature columns declared, so unusual lanes and new phenotypes are not assessed.

Stopping rules and live decision: not assessed: no field recorded.

Assumptions No phenotypic fingerprint declared (fingerprint), so the answers speak of the mean, not of the distribution of phenotypes. No rare phenotype declared (rare), so no answer says whether a rare state was sampled enough.

Settings: random_state 0.

## Glossary

### Reading the report

AssumptionsWhat an answer rests on that these data cannot check (that the lanes are a random sample of the technical repeat). Stated once, after the answer, in grey.Where: Every answer.

### The design

Lane (sampling unit)One lane: the sampling unit chosen for this table, and the unit most answers count, because lanes of one lane are not independent of each other.Where: Everywhere.Biological repeatAn independent experiment (often its date). The replicate that a conclusion about the conditions must hold across.Where: Do the features differ between conditions?, the design scan.Technical repeatA well, dish or coverslip within a biological repeat (the data's technical_repeat column); never a biological repeat. Lanes of one technical repeat share its conditions, so one technical repeat per condition in each repeat gives no within-repeat technical replication. 'single' in the data when there is one.Where: The data, the plots (point shapes).Normalised valuesEach value divided by the mean of the control of its own biological repeat, so a scale shared by a repeat (a staining or imaging batch) is removed. Needs the control mean to be above zero.Where: Do the features differ between conditions?, the plots, the PCA and UMAP.

### Do the features differ between conditions?

Cohen's dThe difference of two means in units of their pooled standard deviation: 0.2 small, 0.5 medium, 0.8 large by Cohen's convention. Sign: negative is lower than the control.Where: Do the features differ between conditions?.See: Cohen J. Statistical Power Analysis for the Behavioral Sciences. 2nd ed. 1988.Log ratiosThe condition divided by its control in each repeat, on a scale where half (×0.5) and double (×2) are equally far from no change (×1).Where: Do the features differ between conditions?.Lane-level randomization testShuffles the condition labels over the lanes of a condition and its control, as the Plot&Stats notebook does. It asks whether these lanes differ, not whether the effect repeats: when the difference varies between repeats it gives p ≤ 0.05 more often than 5% with no real effect, and the report prints how often beside it. It is named after the declared observation unit: the patch-level test for patches.Where: Do the features differ between conditions?.See: Plot&Stats, the Cell Migration Lab's analysis notebook.Balanced testThe lane-level test when the repeats hold different numbers of lanes: each draw takes the same number from every repeat, so none weighs more; d is the median over 100 draws, and p comes from the labels shuffled within each repeat, one permutation test.Where: Do the features differ between conditions?.Paired t-test on the repeat meansEach biological repeat's condition mean paired with its own control mean, the repeat as the replicate (as in SuperPlots). Keeps false positives at 5%, but with 3 repeats only large, consistent effects reach p ≤ 0.05. Given raw and on log ratios to the control (normalised).Where: Do the features differ between conditions?: the test behind 'reproducible across repeats', the result to report.See: Lord SJ, Velle KB, Mullins RD, Fritz-Laylin LK. SuperPlots: communicating reproducibility and variability in cell biology. J Cell Biol. 2020;219(6):e202001064.Comparing lanesEach of the lanes is counted once, as its own measurement, but the lanes of one repeat share that repeat's conditions, so they are not biological repeats. A test on the lanes is exploratory: it describes the lanes measured and is good for finding candidates. It gives more false positives when the averages change between repeats. Whether a difference is reproducible is tested on the biological repeats. Its p are a check of the data's distribution, not of reproducibility. The lane-level screen and the tests within one repeat are exploratory for this reason, usable with one or two repeats; the paired t-test on the repeat means assesses whether the difference is reproducible across biological repeats. feature_discovery.csv labels each test in its column evidence_level: reproducible (the screen and the paired t-test both pass; the paired t-test alone where too few values left the screen not run), exploratory (the screen only) or not a candidate; where too few values left the screen not run, a feature that is not reproducible is "not reproducible (exploratory test not run)" from 3 biological repeats that hold both sides, "described only" with fewer; its column evidence_note says why a candidate is not reproducible (the t test not assessed, with a reason code, or not significant) or that a reproducible one rests on near-identical repeats or has the screen and the repeat means in opposite directions.Where: Do the features differ between conditions?, the tests in its Details.See: Lord SJ, Velle KB, Mullins RD, Fritz-Laylin LK. SuperPlots: communicating reproducibility and variability in cell biology. J Cell Biol. 2020;219(6):e202001064.Many testsThe p-values are not corrected for the number of tests made. Among many features, some candidates therefore arise by chance, more when the averages change between repeats. Reproducible across repeats is stricter: the difference must also hold across the repeats. A candidate that is not reproducible is to confirm in new repeats.Where: Do the features differ between conditions?.Candidate and reproducible across repeatsA feature is a candidate when its exploratory lane-level screen has p ≤ 0.05 for a condition. Reproducible across repeats: a candidate whose paired t-test on the biological-repeat means also gives p ≤ 0.05, with n repeats (n is said beside it); with 3 repeats only large, consistent effects reach it. Both tests must pass; where too few values left the screen not run, the paired test decides alone. One repeat in the other direction does not forbid it: the report counts the repeats that go the same way. 'p ≤ 0.05, but not a candidate' is a change consistent across the repeats that the screen does not tell from the spread between the observations. 'Same direction in every repeat, not significant', said from 6 repeats, is a consistent trend, not evidence of no effect; with fewer, every repeat goes the same way by chance too often (1 experiment in 4 with 3 repeats), so it reads 'not significant across repeats'. With 3 or more repeats that all give the same change the paired test has no variance to test with and gives no p: that reads 'not assessed across repeats', with the reason, never 'not significant'.Where: Do the features differ between conditions?, the feature ranking.

### The data

Integrity checksExact checks for accidents of image analysis: a lane exported twice, rows pasted into another lane, a change of units, a summary written twice. A finding is structure to inspect, not a judgement.Where: Any issues with your images?, Any issues with your measurements?, the design scan.Unusual lanesLanes far from those of their own control in the same repeat, on values relative to that control; exploratory, never an error or a new state.Where: Did I measure enough?.Positive control (representation)A condition known to differ, used to check that the features can see the phenotype at all before 'nothing new' is trusted.Where: Would I see a known effect?.
