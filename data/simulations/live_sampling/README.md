# Analysing while imaging: when to stop, and what to image

A development study on simulated tissue; it changes nothing in the package. The questions, scenarios, measures and
criteria are in [`PROTOCOL.md`](PROTOCOL.md), written before any result; the amendment below was written before the long run.
This page has the short run (seed 0, 250 experiments a scenario, no failure), a pilot of the repaired study, the commands, and
public data for a next step.

## Amendment of 30 December 2026, before the long run

- **Open edges.** In the short run, the maps of the tissue joined opposite edges, so the four corners of a well were the same
  place. Orders that visit the corners first (*spread out*, *farthest point in space*) looked worse than they are. The wells now
  have open edges. The benchmark's own tissue modules are unchanged.
- **Every order in every tissue, on the same wells:** random, side by side, spread out, and *blocks* (one field at random in each
  of 64 equal blocks, visiting both halves of the well, then its quarters, and so on). They replace the scenarios `usual_raster` and
  `usual_dispersed`. Each rule is compared with the fixed numbers **of the same order**. Side by side has fixed numbers
  only; in *spread out* and *blocks* the live rules, the bootstrap and the confidence sequence are replayed.
- **A criterion that counts the wells that never stopped** (goal `off`): at most 6% of **all** wells more than the tolerance
  off, and at least one field fewer than the smallest fixed number of the same order that does so. The first
  criterion stays beside it.
- **A second tolerance, 0.2 SD,** beside 0.1 SD, with the bootstrap and the confidence sequence also at 0.2 SD.
- **Overview first:** every choice is also compared with fields even in space, and correlation 0.5 (`half_seen`) has its own columns.
- The long run is seeds 1 and 2, not 1 to 8: the standard errors of the short run are already small.

### The pilot of the repaired study

Seed 900: 80 experiments a scenario for the orders and the choices of fields, 10 for the live rules; no failure. Mean ± standard
error. It shows whether the main conclusions hold, not the final numbers.

One field at a time, the six scenarios without a true difference (more than 0.1 SD off, % of all wells):

| Order | 5 fields | 10 fields | 20 fields | 40 fields | 60 fields | Fewest fields for at most 6%: 0.1 SD, 0.2 SD |
| --- | --- | --- | --- | --- | --- | --- |
| random | 51.0 ± 0.9 | 37.7 ± 0.9 | 25.5 ± 0.8 | 12.7 ± 0.6 | 7.3 ± 0.5 | more than 60, 20 |
| side by side | 60.9 ± 0.8 | 53.3 ± 0.8 | 44.6 ± 0.8 | 41.5 ± 0.8 | 39.4 ± 0.8 | more than 60, more than 60 |
| spread out | 51.5 ± 0.8 | 36.5 ± 0.8 | 17.7 ± 0.7 | 3.1 ± 0.3 | 1.5 ± 0.2 | 35, 15 |
| blocks | 49.0 ± 0.9 | 34.2 ± 0.8 | 18.2 ± 0.7 | 6.1 ± 0.4 | 1.4 ± 0.2 | 45, 15 |

- **Spreading holds, in every uneven tissue:** at 40 fields the error is 27 to 37% smaller than in random order, and more than
  twice as large side by side. In even tissue the order matters little. At 5 and 10 fields spreading out gains nothing, and with
  open edges loses nothing.
- **The live rule at 2.5% gains nothing over a fixed number of spread fields:** 49.6 fields on average, and as many wells off as 50
  spread fields (difference 0.3 ± 0.5 points), where 35 to 40 meet the limit.
- **Overview first, 20 fields, error against fields even in space:** *equal shares* is 0.017 ± 0.001 SD better at correlation 0.9,
  0.008 ± 0.003 SD worse at 0.5, and 0.004 ± 0.002 SD worse when the features say nothing.
- **Farthest point in space, judged again:** as random at 5 and 10 fields; at 20 and 40 fields 17% and 31% less error than random.
  It now meets the criterion at 20 fields, not at 10.

## In plain words

**A. One field at a time.**

- **Spread the fields over the well.** In the usual tissue, 40 fields spread out are more than 0.1 SD off in 2.5% of wells, 40 in
  random order in 11.5%, and 40 side by side in 50%. No rule repairs fields imaged side by side. In this tissue about 40
  spread fields are enough for 0.1 SD.
- **The live rule does not see what spreading gains.** It assumes fields at random: with spread fields, the rule at 2.5% used 59.3
  fields for 1.4% of wells off, and never said "enough" in 92% of wells. A fixed number of spread fields is the better choice there.
- **With fields in random order, the live rule at 2.5% meets the criteria**, the second one by default: no fixed number up to 60
  passes the first. It says "enough" wrongly in 0.7% of wells, but in uneven tissue almost never says "enough" (12% of the
  `usual` wells): read a well that reaches the maximum as "not precise enough". What it saves comes from even wells
  (20 fields instead of 60); there, 15 to 20 fields would do as well. Counting also the wells that never stopped, it saves about
  9 fields against a fixed number in random order.
- **2.5% is not a general number.** It fits because 0.1 SD is 5% of the mean here. In general: half your tolerance.
- **The live default (5%) stops too early for a tolerance of 0.1 SD**: 15.7% of wells. This is no fault: its 5% limits
  the standard error, and 0.1 SD is here 5% of the mean, so one standard error. Against a fixed number with the same
  risk it saves less than one field.
- **Novelty, plateau and rare incidence are not rules for a mean**: they are wrong in a third of the wells or more, as is a
  fixed number of 8 to 14 fields. The descriptor spread never stops.
- **Rare phenotype:** no rule meets the criteria. 45 fields or more do, on average only: a phenotype in one small region is
  still missed in 17.5% of the wells after 60 fields.

**B. An overview first.**

- **When the overview predicts well, cut it into groups of equal size by its low-resolution features, and image one field of
  each** (*equal shares*). At correlation 0.9, 20 fields have a third less error than 20 random ones, and 10 are as good as 20
  random ones.
- **Otherwise, spread the fields evenly in space**: 14% less error at 20 fields, and 13% when the features say nothing, where it is
  the best choice. At correlation 0.5, *equal shares* is no better than that (0.062 against 0.060 SD at 20 fields).
- **Never describe a sample from its striking images.** With 20 striking fields the error is 3.5 times that of random ones,
  and the rare cells look 7 times as frequent (up to 34 times); with 20 striking cells the mean is up to 2.6 SD too high and the
  rare cells look 60 times as frequent (up to 200 times). Adding random images in turn does not repair it. They serve to **find** a phenotype.
- *Whole range* (images as different as possible) finds rare cells more often and has less error than random, but counts
  the rare cells 1.6 times (fields) to 2.2 times (cells) too often: also to find, not to describe.
- **Image fields, not single cells, for a mean**: 20 fields hold about 900 cells. 20 random cells have more than twice the error
  of 20 random fields.

In both modes the test on the repeats claims a difference that is not there in 4 to 6% of experiments, whatever the choice. The
exploratory test on cells does so in half to three quarters of them once whole fields are imaged. With a true
difference of 0.4 SD, the test on the repeats finds it in 53% (live default) to 60% (60 fields): more fields do not replace repeats.

## The short results (joined edges, before the amendment)

Mean ± standard error. A: the six scenarios in random order without a true difference. B: 20 images; the error
is given for the four scenarios `seen` and for the three where the low-resolution features say nothing, the rest is the
mean of all eight without a true difference. "Wrong stop" counts only wells where a rule said "enough"; "more than 0.1 SD off"
counts every well. Every scenario, 5, 10 and 40 images, the bias, the shape and the test on cells are in [`results/`](results/).

| Mode | Method | Images | Error of the mean, SD | Error, features say nothing | Wrong stop, % | More than 0.1 SD off, % | Rare missed, % | Rare share | False difference, % | Meets the criteria |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | fixed number: 10 | 10.0 | 0.100 ± 0.001 |  | 37.8 ± 0.5 | 37.8 ± 0.5 | 17.8 ± 0.3 | 0.99 | 5.3 ± 0.6 | no |
| A | fixed number: 20 | 20.0 | 0.071 ± 0.001 |  | 25.6 ± 0.4 | 25.6 ± 0.4 | 9.8 ± 0.2 | 1.00 | 5.5 ± 0.6 | no |
| A | fixed number: 30 | 30.0 | 0.057 ± 0.000 |  | 17.6 ± 0.4 | 17.6 ± 0.4 | 6.9 ± 0.2 | 1.00 | 5.4 ± 0.6 | no |
| A | fixed number: 40 | 40.0 | 0.049 ± 0.000 |  | 13.4 ± 0.3 | 13.4 ± 0.3 | 5.1 ± 0.2 | 1.00 | 5.1 ± 0.6 | no |
| A | fixed number: 50 | 50.0 | 0.044 ± 0.000 |  | 9.6 ± 0.3 | 9.6 ± 0.3 | 3.8 ± 0.2 | 1.00 | 5.7 ± 0.6 | no |
| A | fixed number: 60 | 60.0 | 0.040 ± 0.000 |  | 7.3 ± 0.3 | 7.3 ± 0.3 | 2.9 ± 0.2 | 1.00 | 5.3 ± 0.6 | no |
| A | live default (5%) | 29.3 | 0.059 ± 0.001 |  | 15.7 ± 0.4 | 17.6 ± 0.4 | 9.9 ± 0.3 | 0.98 | 4.6 ± 0.5 | no |
| A | live rule at 2.5% | 49.5 | 0.043 ± 0.000 |  | 0.7 ± 0.1 | 7.7 ± 0.3 | 3.3 ± 0.2 | 0.99 | 5.0 ± 0.6 | yes |
| A | live default with the rare plan | 36.6 | 0.051 ± 0.000 |  | 12.1 ± 0.3 | 14.0 ± 0.3 | 6.4 ± 0.2 | 1.00 | 5.1 ± 0.6 | no |
| A | rare plan | 29.0 | 0.058 ± 0.001 |  | 18.1 ± 0.4 | 18.1 ± 0.4 | 7.2 ± 0.2 | 1.00 | 5.2 ± 0.6 | no |
| A | rare incidence | 8.4 | 0.125 ± 0.001 |  | 44.1 ± 0.5 | 44.1 ± 0.5 | 7.4 ± 0.2 | 1.29 | 5.2 ± 0.6 | no |
| A | bootstrap of fields | 43.5 | 0.048 ± 0.000 |  | 4.1 ± 0.2 | 10.1 ± 0.3 | 6.2 ± 0.2 | 0.98 | 5.5 ± 0.6 | yes |
| A | descriptor plateau | 13.7 | 0.085 ± 0.001 |  | 32.4 ± 0.5 | 32.4 ± 0.5 | 14.6 ± 0.3 | 0.98 | 5.3 ± 0.6 | no |
| A | descriptor spread | 60.0 | 0.040 ± 0.000 |  | 0.0 ± 0.0 | 7.3 ± 0.3 | 2.9 ± 0.2 | 1.00 | 5.3 ± 0.6 | by the letter only: it never stops |
| A | novelty | 12.5 | 0.091 ± 0.001 |  | 34.0 ± 0.4 | 34.0 ± 0.4 | 16.3 ± 0.3 | 0.90 | 5.6 ± 0.6 | no |
| A | confidence sequence (not in the package) | 50.2 | 0.043 ± 0.000 |  | 0.5 ± 0.1 | 7.8 ± 0.3 | 4.0 ± 0.2 | 0.99 | 5.5 ± 0.6 | yes |
| A | 40 fields, side by side (`usual_raster`) | 40.0 | 0.116 ± 0.002 |  | 50.0 ± 1.3 | 50.0 ± 1.3 | 0.7 ± 0.2 | 1.00 | 4.4 ± 1.3 | not judged |
| A | 40 fields, random order (`usual`) | 40.0 | 0.050 ± 0.001 |  | 11.5 ± 0.8 | 11.5 ± 0.8 | 0.0 ± 0.0 | 1.00 | 4.8 ± 1.4 | not judged |
| A | 40 fields, spread out (`usual_dispersed`) | 40.0 | 0.036 ± 0.001 |  | 2.5 ± 0.4 | 2.5 ± 0.4 | 0.0 ± 0.0 | 1.00 | 6.8 ± 1.6 | not judged |
| B | fields, random | 20 | 0.080 ± 0.001 | 0.072 ± 0.001 |  | 28.9 ± 0.4 | 14.4 ± 0.2 | 0.99 | 4.7 ± 0.5 | the reference |
| B | fields, even in space | 20 | 0.068 ± 0.001 | 0.062 ± 0.001 |  | 22.0 ± 0.4 | 12.8 ± 0.2 | 0.99 | 5.7 ± 0.5 | yes |
| B | fields, farthest point in space | 20 | 0.074 ± 0.001 | 0.066 ± 0.001 |  | 25.3 ± 0.4 | 14.4 ± 0.2 | 0.93 | 4.4 ± 0.5 | no |
| B | fields, even over the features, equal shares | 20 | 0.053 ± 0.000 | 0.068 ± 0.001 |  | 18.0 ± 0.3 | 13.8 ± 0.2 | 0.99 | 5.4 ± 0.5 | yes |
| B | fields, even over the features, whole range | 20 | 0.061 ± 0.001 | 0.074 ± 0.001 |  | 22.8 ± 0.4 | 7.0 ± 0.2 | 1.59 | 4.4 ± 0.5 | no |
| B | fields, strata of the score | 20 | 0.082 ± 0.001 | 0.073 ± 0.001 |  | 29.1 ± 0.4 | 13.4 ± 0.2 | 1.02 | 5.7 ± 0.5 | no |
| B | fields, most striking | 20 | 0.279 ± 0.003 | 0.167 ± 0.002 |  | 71.3 ± 0.4 | 11.5 ± 0.2 | 6.88 | 5.1 ± 0.5 | no |
| B | fields, random and striking in turn | 20 | 0.156 ± 0.002 | 0.099 ± 0.001 |  | 51.0 ± 0.4 | 8.5 ± 0.2 | 4.22 | 4.5 ± 0.5 | no |
| B | cells, random | 20 | 0.178 ± 0.002 | 0.178 ± 0.002 |  | 65.7 ± 0.4 | 84.5 ± 0.3 | 0.97 | 4.2 ± 0.5 | the reference |
| B | cells, even in space | 20 | 0.173 ± 0.002 | 0.177 ± 0.002 |  | 64.6 ± 0.4 | 84.2 ± 0.3 | 0.98 | 5.1 ± 0.5 | yes |
| B | cells, even over the features, equal shares | 20 | 0.114 ± 0.001 | 0.180 ± 0.002 |  | 56.6 ± 0.4 | 83.2 ± 0.3 | 1.03 | 4.9 ± 0.5 | yes |
| B | cells, even over the features, whole range | 20 | 0.128 ± 0.001 | 0.181 ± 0.002 |  | 59.2 ± 0.4 | 63.5 ± 0.4 | 2.21 | 4.3 ± 0.5 | no |
| B | cells, strata of the score | 20 | 0.180 ± 0.002 | 0.184 ± 0.002 |  | 66.1 ± 0.4 | 83.8 ± 0.3 | 0.96 | 4.8 ± 0.5 | no |
| B | cells, most striking | 20 | 2.252 ± 0.007 | 0.266 ± 0.003 |  | 90.0 ± 0.3 | 32.5 ± 0.2 | 61.47 | 4.5 ± 0.5 | no |
| B | cells, random and striking in turn | 20 | 1.214 ± 0.005 | 0.208 ± 0.002 |  | 86.6 ± 0.3 | 32.5 ± 0.2 | 32.63 | 5.0 ± 0.5 | no |

## What to know before using them

- **One criterion of the protocol flatters rules that never stop.** A rule that never says "enough" is never wrong, so the
  descriptor spread meets the criteria by the letter, and no fixed number up to 60 does. The column "more than 0.1 SD off" was
  measured from the start; the fields saved at the same value of it (`off_saved`: 8.6 for the live rule at
  2.5%, 7.4 for the confidence sequence, 5.0 for the bootstrap) were added after the results.
- In these tables the advice to spread the fields out rests on one scenario for that order (`usual`), not on the criteria.
- In these tables spread-out fields are worse than random ones at 5 and 10 fields (0.172 against 0.145 SD at 5, 0.112 against 0.100 at 10). The joined edges
  cause it: the first fields go to the corners, which were one and the same place.
- For single cells, *even in space* passes by a hair (3% less error, just above 2 standard errors): it may be chance.
- With 40 striking fields the error is still 3.8 times that of 40 random ones, with 40 striking cells 16 times.
- The exploratory test on cells is here Welch's t-test on all cells, to be fast, not the package's randomization test, and on raw
  values, not divided by the control of each repeat.
- Values are cut at 0 (about 2% of the cells), because the precision rules need values that are not negative.
- The tissue is simulated: how much a real overview says about the high-resolution features decides what *equal shares* gains.

## Commands

From the root of the repository, in the environment where the package is installed. The long run (seeds 1 and 2, 500 new
experiments a scenario; about 9 hours with 4 processes on a busy computer, 1.5 GB of memory, 0.15 GB of disk):

```bash
PYTHONPATH=src:data/simulations python -m live_sampling.run --out live_results_long --seeds 1 2 --workers 4
```

In Windows PowerShell (not tried), first `$env:PYTHONPATH = "src;data/simulations"`, then the same command from `python` on.
The short run of [`results/`](results/) was made with commit `8d75b5b1` and `--out live_results --workers 4` (seed 0).

Stopped at any time, the same command goes on where it was; after a change of the code it refuses, so finish a run with the code it
began with. The tables are written at the end. For those of the seeds already done, name only these: `--seeds 1`.

## Public data with real tile scans

Only the descriptions were read; nothing was downloaded. Sizes and licences are those the sources give.

| Data | Why | Size | Licence |
|---|---|---|---|
| [Tonsil and lung sections](https://doi.org/10.7303/syn17865732) ([paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC6917801/)) | **best for B**: 12 sections, each scanned at 10x and, on a smaller region, at 40x; cell tables with positions for four | tables 121 MB to 1.5 GB a section; `LUNG-1` tables and one 10x channel about 634 MB; all images far above 1 GB | CC BY-SA 4.0 |
| [U2OS nuclei at 10x, 20x, 40x, 60x](https://zenodo.org/records/20041089) | the same places at four resolutions: how much does 10x say about 40x? | 10x 53 MB, 20x 251 MB, 40x 1 GB, 60x 2.2 GB | CC BY 4.0 |
| [HeLa, 96-well plate at 4x and 10x](https://rodare.hzdr.de/record/1436) | whole wells with a density gradient and dust | 61.5 GB in 3 parts | CC BY 4.0 |
| [Neuronal networks, whole wells](https://data.4tu.nl/datasets/08c1ce13-63d0-4950-bb0f-93fd72c894e0) | **best for A**: 225 to 400 tiles a well, one resolution | 72 GB in 7 files | CC0 |
| [Multiplexed tissue, cell table with positions](https://zenodo.org/records/10574085) | A and the choices in space, without images | 206 MB | CC0 |

The first set needs a free Synapse account and has cell tables at 40x only; how exactly its two scans lie on each other is not confirmed.
