# Analysing while imaging: when to stop, and what to image

A development study on simulated tissue; it changes nothing in the package. The questions, scenarios, measures and
criteria are in [`PROTOCOL.md`](PROTOCOL.md), written before any result; the changes made after the first results are listed below.
This page has the long run: seed 1, 250 experiments (1500 wells) a scenario, no failure.

## In plain words

**A. One field at a time.**

- **Spread the fields over the well.** With 40 fields, the mean is more than 0.1 SD off in 3% of wells when they are spread out, 13% in
  random order and 42% side by side. In every uneven tissue, 40 spread fields have 27 to 40% less error than random ones, and
  side by side more than twice as much. In even tissue spreading changes nothing. No rule repairs fields imaged side by side.
- **In these tissues 35 to 40 spread fields are enough for 0.1 SD, and 15 for 0.2 SD.** In random order, 60 are not enough for 0.1 SD, and 20
  are for 0.2 SD. This is an average over six tissues: with the strongest patches, 55 spread fields are needed.
- **With 5 or 10 fields the order matters little**, as long as they are not side by side: at 10 fields, 0.095 SD spread out, 0.089 with one
  field in each block, 0.100 in random order.
- **The live rule does not see what spreading gains.** It assumes fields at random. With spread fields, the rule at 2.5% used 49.9 fields on
  average and was off as often as 50 spread fields (1.7 and 1.8% of wells). It never said "enough" in 71% of wells.
- **With fields in random order, the live rule at 2.5% is rarely wrong when it says "enough"** (0.6% of wells). It meets the first criterion, but by
  default: no fixed number up to 60 does. Counting also the wells that never stopped, 7.5% are off, more than the 6% allowed;
  a fixed number needs 9 fields more for the same. In the `usual` tissue it says "enough" in only 10% of wells: read a well that reaches
  the maximum as "not precise enough". What it saves comes from even wells (20 fields instead of 60).
- **2.5% is not a general number.** It fits because 0.1 SD is 5% of the mean here. In general: half your tolerance.
- **The live default (5%) stops too early for a tolerance of 0.1 SD**, in 17% of wells in random order and 8% spread out. This is no fault: its 5%
  limits the standard error, and 0.1 SD is here 5% of the mean, so one standard error. Against a fixed
  number that is off as often, it uses 0.6 fields more in random order and 0.3 fewer spread out: it saves nothing.
- **One rule meets both criteria:** the bootstrap of fields with one field in each block, 43.9 fields against 45. The gain is one field, among
  26 combinations of rule and order, and 35 spread fields do as well without a rule. It is no reason to prefer it.
- **Novelty, plateau and rare incidence are not rules for a mean**: they are wrong in a third of the wells or more, as is a
  fixed number of 8 to 14 fields. The descriptor spread never stops.
- **Rare phenotype:** no rule meets the criteria. 35 spread fields do, or 45 in random order, on average only: a phenotype in one small
  region is still missed after 60 fields in 4% of the wells spread out, 14% in random order and 74% side by side.

**B. An overview first.**

- **When the overview predicts well, cut it into groups of equal size by its low-resolution features, and image one field of
  each** (*equal shares*). At correlation 0.9, 20 fields have 34% less error than 20 random ones, and 10 are nearly as good as 20
  random ones (0.082 against 0.079 SD).
- **Otherwise, spread the fields evenly in space**: 14 to 17% less error than random at 20 fields, whatever the features say. At correlation
  0.5, *equal shares* is no better than that (0.062 against 0.061 SD). When the features say nothing it is worse (0.072 against 0.061),
  no better than random.
- **Farthest point in space** does the same at 10 and 20 fields and is better at 40 (0.037 against 0.044 SD). It now meets the criteria.
- **Never describe a sample from its striking images.** With 20 striking fields the error is 3.5 times that of random ones,
  and the rare cells look 7 times as frequent (up to 35 times); with 20 striking cells the mean is up to 2.6 SD too high and the
  rare cells look 60 times as frequent (up to 200 times). Adding random images in turn does not repair it. They serve to **find** a phenotype.
- *Whole range* (images as different as possible) finds rare cells more often, but counts them 1.6 times (fields) to
  2.2 times (cells) too often: also to find, not to describe.
- **Image fields, not single cells, for a mean**: 20 fields hold about 900 cells. 20 random cells have more than twice the error
  of 20 random fields.

In both modes the test on the repeats claims a difference that is not there in 3 to 6% of experiments, whatever the choice. In mode A, the
exploratory test on cells does so in 50 to 83%. With a true difference of 0.4 SD, the test on the repeats finds it in 48% (live default),
56% (40 random fields) and 65% (40 spread fields), each ± 3: more fields do not replace repeats.

## What was changed after results were seen

The short run (seed 0, [`results/`](results/), commit `8d75b5b1`) was made first, and a review of it led to these changes on 30 December 2026.
They were written before the pilot and the long run.

- **Open edges.** The maps of the tissue joined opposite edges, so the four corners of a well were the same place. Orders that
  visit the corners first (*spread out*, *farthest point in space*) looked worse than they are: in the short run, spread fields had more error
  than random ones at 5 and 10 fields (0.172 against 0.145 SD at 5), and *farthest point* failed the criteria. The wells now have open edges. The
  benchmark's own tissue modules are unchanged. **Do not use the short run for these orders.**
- **Every order in every tissue, on the same wells:** random, side by side, spread out, and *blocks* (one field at random in each
  of 64 equal blocks, visiting both halves of the well, then its quarters, and so on). They replace the scenarios `usual_raster` and
  `usual_dispersed`. Each rule is compared with the fixed numbers **of the same order**. Side by side has fixed numbers
  only; in *spread out* and *blocks* the live rules, the bootstrap and the confidence sequence are replayed.
- **A second criterion that counts the wells that never stopped:** at most 6% of **all** wells more than the tolerance
  off, and at least one field fewer than the smallest fixed number of the same order that does so. The first criterion alone flatters
  rules that never stop: a rule that never says "enough" is never wrong. It stays beside the second.
- **A second tolerance, 0.2 SD,** beside 0.1 SD, with the bootstrap and the confidence sequence also at 0.2 SD.
- **Overview first:** every choice is also compared with fields even in space, and correlation 0.5 (`half_seen`) has its own columns.
- **The long run is shorter than planned.** The protocol said seeds 1 to 8, the change of 30 December seeds 1 and 2. Only seed 1 was run, because of the
  computing time (about 4.6 hours a seed), not because of its result. The standard errors are already small.

The advice to spread the fields was first given after the short run. The long run has new experiments, so it is a fair test of it. What
this page says about single tissues, or about a rule that no criterion names, describes what was found.

The **pilot** (seed 900, 80 experiments a scenario, 10 for the live rules) agrees with the long run, but for one point: *equal shares* at
correlation 0.5 seemed worse than fields even in space (0.008 ± 0.003 SD); in the long run they are equal (0.001 ± 0.002 SD).

## The long run

Mean ± standard error. **One field at a time:** the six scenarios without a true difference. "Wrong stop" counts only wells where a rule said
"enough"; "off" counts every well. Both criteria are for 0.1 SD. At 0.2 SD no rule meets either.

| Order | Method | Fields | Error of the mean, SD | Wrong stop, % | More than 0.1 SD off, % | More than 0.2 SD off, % | Rare missed, % | False difference, % | Criterion 1, wrong stops | Criterion 2, all wells |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| random | fixed number: 5 | 5.0 | 0.142 ± 0.001 |  | 51.5 ± 0.5 | 25.5 ± 0.4 | 36.5 ± 0.4 | 4.8 ± 0.5 |  |  |
| random | fixed number: 10 | 10.0 | 0.100 ± 0.001 |  | 38.0 ± 0.5 | 13.7 ± 0.4 | 17.8 ± 0.3 | 5.2 ± 0.6 |  |  |
| random | fixed number: 20 | 20.0 | 0.070 ± 0.001 |  | 25.1 ± 0.4 | 4.8 ± 0.2 | 9.4 ± 0.2 | 4.3 ± 0.5 |  |  |
| random | fixed number: 35 | 35.0 | 0.053 ± 0.001 |  | 15.2 ± 0.4 | 1.4 ± 0.1 | 5.8 ± 0.2 | 4.5 ± 0.5 |  |  |
| random | fixed number: 40 | 40.0 | 0.049 ± 0.000 |  | 13.4 ± 0.3 | 1.0 ± 0.1 | 4.9 ± 0.2 | 4.3 ± 0.5 |  |  |
| random | fixed number: 45 | 45.0 | 0.046 ± 0.000 |  | 11.6 ± 0.3 | 0.7 ± 0.1 | 4.2 ± 0.2 | 3.8 ± 0.5 |  |  |
| random | fixed number: 50 | 50.0 | 0.043 ± 0.000 |  | 9.9 ± 0.3 | 0.5 ± 0.1 | 3.6 ± 0.2 | 3.4 ± 0.5 |  |  |
| random | fixed number: 60 | 60.0 | 0.039 ± 0.000 |  | 7.1 ± 0.3 | 0.2 ± 0.1 | 2.4 ± 0.2 | 4.1 ± 0.5 |  |  |
| random | live default (5%) | 29.5 | 0.060 ± 0.001 | 16.9 ± 0.4 | 18.7 ± 0.4 | 1.6 ± 0.1 | 9.7 ± 0.3 | 4.7 ± 0.5 | no | no |
| random | live rule at 2.5% | 49.6 | 0.043 ± 0.000 | 0.6 ± 0.1 | 7.5 ± 0.3 | 0.3 ± 0.1 | 2.7 ± 0.2 | 4.6 ± 0.5 | yes | no |
| random | live default with the rare plan | 36.6 | 0.051 ± 0.000 | 12.5 ± 0.3 | 14.3 ± 0.3 | 0.8 ± 0.1 | 6.2 ± 0.2 | 4.5 ± 0.5 | no | no |
| random | rare plan | 29.0 | 0.058 ± 0.001 | 18.5 ± 0.4 | 18.5 ± 0.4 | 2.1 ± 0.1 | 7.0 ± 0.2 | 4.1 ± 0.5 | no | no |
| random | rare incidence | 8.3 | 0.124 ± 0.001 | 45.0 ± 0.5 | 45.0 ± 0.5 | 20.3 ± 0.4 | 7.2 ± 0.2 | 4.5 ± 0.5 | no | no |
| random | bootstrap of fields | 43.6 | 0.048 ± 0.000 | 4.4 ± 0.2 | 10.2 ± 0.3 | 0.5 ± 0.1 | 6.0 ± 0.2 | 4.5 ± 0.5 | yes | no |
| random | bootstrap of fields, 0.2 SD | 17.2 | 0.082 ± 0.001 | 31.2 ± 0.5 | 31.3 ± 0.5 | 6.4 ± 0.3 | 18.3 ± 0.3 | 4.7 ± 0.5 | no | no |
| random | descriptor plateau | 13.8 | 0.085 ± 0.001 | 32.3 ± 0.5 | 32.3 ± 0.5 | 8.6 ± 0.3 | 14.3 ± 0.3 | 4.3 ± 0.5 | no | no |
| random | descriptor spread (never stops) | 60.0 | 0.039 ± 0.000 | 0.0 ± 0.0 | 7.1 ± 0.3 | 0.2 ± 0.1 | 2.4 ± 0.2 | 4.1 ± 0.5 | yes | no |
| random | novelty | 12.5 | 0.090 ± 0.001 | 34.6 ± 0.4 | 34.6 ± 0.4 | 10.8 ± 0.3 | 16.0 ± 0.3 | 5.0 ± 0.6 | no | no |
| random | confidence sequence (not in the package) | 50.2 | 0.043 ± 0.000 | 0.7 ± 0.1 | 7.8 ± 0.3 | 0.4 ± 0.1 | 3.4 ± 0.2 | 4.2 ± 0.5 | yes | no |
| random | confidence sequence, 0.2 SD | 33.0 | 0.061 ± 0.001 | 13.6 ± 0.4 | 18.1 ± 0.4 | 2.2 ± 0.1 | 12.4 ± 0.3 | 4.3 ± 0.5 | no | no |
| side by side | fixed number: 5 | 5.0 | 0.220 ± 0.002 |  | 61.7 ± 0.4 | 41.6 ± 0.4 | 48.1 ± 0.5 | 4.6 ± 0.5 |  |  |
| side by side | fixed number: 10 | 10.0 | 0.170 ± 0.002 |  | 54.2 ± 0.4 | 33.0 ± 0.4 | 29.6 ± 0.4 | 4.5 ± 0.5 |  |  |
| side by side | fixed number: 20 | 20.0 | 0.123 ± 0.001 |  | 44.4 ± 0.4 | 21.6 ± 0.4 | 16.2 ± 0.2 | 5.1 ± 0.6 |  |  |
| side by side | fixed number: 35 | 35.0 | 0.112 ± 0.001 |  | 42.2 ± 0.5 | 19.0 ± 0.4 | 13.7 ± 0.2 | 5.0 ± 0.6 |  |  |
| side by side | fixed number: 40 | 40.0 | 0.110 ± 0.001 |  | 42.0 ± 0.5 | 18.0 ± 0.4 | 13.2 ± 0.2 | 5.2 ± 0.6 |  |  |
| side by side | fixed number: 45 | 45.0 | 0.107 ± 0.001 |  | 41.1 ± 0.4 | 17.2 ± 0.4 | 13.0 ± 0.2 | 4.9 ± 0.6 |  |  |
| side by side | fixed number: 50 | 50.0 | 0.104 ± 0.001 |  | 40.2 ± 0.5 | 16.1 ± 0.4 | 12.8 ± 0.2 | 5.0 ± 0.6 |  |  |
| side by side | fixed number: 60 | 60.0 | 0.101 ± 0.001 |  | 39.3 ± 0.5 | 15.5 ± 0.4 | 12.5 ± 0.2 | 4.7 ± 0.5 |  |  |
| spread out | fixed number: 5 | 5.0 | 0.141 ± 0.001 |  | 50.8 ± 0.5 | 25.3 ± 0.4 | 35.7 ± 0.4 | 5.5 ± 0.6 |  |  |
| spread out | fixed number: 10 | 10.0 | 0.095 ± 0.001 |  | 35.9 ± 0.5 | 11.7 ± 0.3 | 18.5 ± 0.3 | 4.7 ± 0.5 |  |  |
| spread out | fixed number: 20 | 20.0 | 0.059 ± 0.001 |  | 17.9 ± 0.4 | 1.9 ± 0.1 | 10.1 ± 0.2 | 4.1 ± 0.5 |  |  |
| spread out | fixed number: 35 | 35.0 | 0.038 ± 0.000 |  | 5.1 ± 0.2 | 0.1 ± 0.0 | 2.9 ± 0.1 | 4.0 ± 0.5 |  |  |
| spread out | fixed number: 40 | 40.0 | 0.034 ± 0.000 |  | 3.1 ± 0.2 | 0.0 ± 0.0 | 2.1 ± 0.1 | 4.2 ± 0.5 |  |  |
| spread out | fixed number: 45 | 45.0 | 0.032 ± 0.000 |  | 2.2 ± 0.2 | 0.0 ± 0.0 | 1.6 ± 0.1 | 4.5 ± 0.5 |  |  |
| spread out | fixed number: 50 | 50.0 | 0.030 ± 0.000 |  | 1.8 ± 0.1 | 0.0 ± 0.0 | 1.1 ± 0.1 | 4.7 ± 0.5 |  |  |
| spread out | fixed number: 60 | 60.0 | 0.028 ± 0.000 |  | 1.5 ± 0.1 | 0.0 ± 0.0 | 0.7 ± 0.1 | 4.4 ± 0.5 |  |  |
| spread out | live default (5%) | 30.5 | 0.045 ± 0.000 | 7.6 ± 0.3 | 8.0 ± 0.3 | 0.4 ± 0.1 | 8.0 ± 0.3 | 5.2 ± 0.6 | no | no |
| spread out | live rule at 2.5% | 49.9 | 0.032 ± 0.000 | 0.2 ± 0.1 | 1.7 ± 0.1 | 0.0 ± 0.0 | 0.9 ± 0.1 | 4.5 ± 0.5 | no | no |
| spread out | live default with the rare plan | 37.3 | 0.037 ± 0.000 | 3.6 ± 0.2 | 4.1 ± 0.2 | 0.0 ± 0.0 | 4.2 ± 0.2 | 3.9 ± 0.5 | no | no |
| spread out | bootstrap of fields | 44.4 | 0.036 ± 0.000 | 2.0 ± 0.1 | 3.3 ± 0.2 | 0.1 ± 0.0 | 3.0 ± 0.2 | 4.5 ± 0.5 | no | no |
| spread out | bootstrap of fields, 0.2 SD | 17.7 | 0.068 ± 0.001 | 21.8 ± 0.4 | 21.8 ± 0.4 | 3.5 ± 0.2 | 17.7 ± 0.3 | 5.5 ± 0.6 | no | no |
| spread out | confidence sequence (not in the package) | 50.4 | 0.032 ± 0.000 | 0.5 ± 0.1 | 2.0 ± 0.1 | 0.0 ± 0.0 | 1.6 ± 0.1 | 4.1 ± 0.5 | no | no |
| spread out | confidence sequence, 0.2 SD | 33.8 | 0.047 ± 0.001 | 7.9 ± 0.3 | 9.0 ± 0.3 | 1.1 ± 0.1 | 9.6 ± 0.3 | 4.6 ± 0.5 | no | no |
| blocks | fixed number: 5 | 5.0 | 0.135 ± 0.001 |  | 49.5 ± 0.5 | 23.7 ± 0.4 | 35.2 ± 0.4 | 3.7 ± 0.5 |  |  |
| blocks | fixed number: 10 | 10.0 | 0.089 ± 0.001 |  | 33.5 ± 0.4 | 10.0 ± 0.3 | 16.7 ± 0.3 | 3.5 ± 0.5 |  |  |
| blocks | fixed number: 20 | 20.0 | 0.059 ± 0.001 |  | 18.3 ± 0.4 | 2.1 ± 0.1 | 8.0 ± 0.2 | 4.2 ± 0.5 |  |  |
| blocks | fixed number: 35 | 35.0 | 0.043 ± 0.000 |  | 8.6 ± 0.3 | 0.3 ± 0.1 | 4.2 ± 0.2 | 4.9 ± 0.6 |  |  |
| blocks | fixed number: 40 | 40.0 | 0.039 ± 0.000 |  | 6.6 ± 0.2 | 0.2 ± 0.1 | 3.2 ± 0.2 | 4.1 ± 0.5 |  |  |
| blocks | fixed number: 45 | 45.0 | 0.036 ± 0.000 |  | 4.7 ± 0.2 | 0.1 ± 0.0 | 2.3 ± 0.1 | 4.0 ± 0.5 |  |  |
| blocks | fixed number: 50 | 50.0 | 0.033 ± 0.000 |  | 3.2 ± 0.2 | 0.0 ± 0.0 | 1.7 ± 0.1 | 4.3 ± 0.5 |  |  |
| blocks | fixed number: 60 | 60.0 | 0.029 ± 0.000 |  | 1.9 ± 0.1 | 0.0 ± 0.0 | 1.0 ± 0.1 | 4.3 ± 0.5 |  |  |
| blocks | live default (5%) | 30.0 | 0.047 ± 0.000 | 9.0 ± 0.3 | 9.5 ± 0.3 | 0.4 ± 0.1 | 8.0 ± 0.3 | 3.9 ± 0.5 | no | no |
| blocks | live rule at 2.5% | 49.7 | 0.033 ± 0.000 | 0.3 ± 0.1 | 2.1 ± 0.1 | 0.0 ± 0.0 | 1.4 ± 0.1 | 4.5 ± 0.5 | no | no |
| blocks | live default with the rare plan | 37.0 | 0.041 ± 0.000 | 5.9 ± 0.2 | 6.4 ± 0.2 | 0.1 ± 0.0 | 4.7 ± 0.2 | 4.4 ± 0.5 | no | no |
| blocks | bootstrap of fields | 43.9 | 0.037 ± 0.000 | 2.2 ± 0.2 | 3.8 ± 0.2 | 0.1 ± 0.0 | 4.0 ± 0.2 | 4.3 ± 0.5 | yes | yes |
| blocks | bootstrap of fields, 0.2 SD | 17.6 | 0.068 ± 0.001 | 22.6 ± 0.4 | 22.6 ± 0.4 | 3.4 ± 0.2 | 16.4 ± 0.3 | 4.0 ± 0.5 | no | no |
| blocks | confidence sequence (not in the package) | 50.2 | 0.033 ± 0.000 | 0.5 ± 0.1 | 2.4 ± 0.2 | 0.1 ± 0.0 | 1.9 ± 0.1 | 4.5 ± 0.5 | no | no |
| blocks | confidence sequence, 0.2 SD | 33.8 | 0.048 ± 0.000 | 8.5 ± 0.3 | 9.9 ± 0.3 | 1.0 ± 0.1 | 10.2 ± 0.3 | 3.8 ± 0.5 | no | no |

**An overview first, 20 images.** The columns of error: the four scenarios with correlation 0.9, the one with 0.5, and the three where the
features say nothing. The rest is the mean of all eight without a true difference.

| Unit | Choice | Error, features informative (0.9), SD | Error, correlation 0.5 | Error, features say nothing | More than 0.1 SD off, % | Rare share | Meets the criteria |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fields | random | 0.079 ± 0.001 | 0.074 ± 0.002 | 0.072 ± 0.001 | 28.5 ± 0.4 | 1.00 | the reference |
| fields | even in space | 0.068 ± 0.001 | 0.061 ± 0.001 | 0.061 ± 0.001 | 21.3 ± 0.4 | 1.01 | yes |
| fields | farthest point in space | 0.066 ± 0.001 | 0.060 ± 0.001 | 0.061 ± 0.001 | 20.9 ± 0.4 | 0.95 | yes |
| fields | even over the features, equal shares | 0.051 ± 0.001 | 0.062 ± 0.001 | 0.072 ± 0.001 | 18.9 ± 0.4 | 0.99 | yes |
| fields | even over the features, whole range | 0.061 ± 0.001 | 0.067 ± 0.001 | 0.072 ± 0.001 | 23.2 ± 0.4 | 1.59 | no |
| fields | strata of the score | 0.080 ± 0.001 | 0.074 ± 0.002 | 0.073 ± 0.001 | 29.3 ± 0.4 | 1.01 | no |
| fields | most striking | 0.277 ± 0.003 | 0.176 ± 0.003 | 0.167 ± 0.002 | 71.3 ± 0.4 | 6.95 | no |
| fields | random and striking in turn | 0.157 ± 0.002 | 0.101 ± 0.002 | 0.098 ± 0.001 | 50.9 ± 0.5 | 4.28 | no |
| cells | random | 0.178 ± 0.002 | 0.180 ± 0.004 | 0.178 ± 0.002 | 65.8 ± 0.4 | 1.00 | the reference |
| cells | even in space | 0.175 ± 0.002 | 0.165 ± 0.003 | 0.174 ± 0.002 | 64.7 ± 0.4 | 1.04 | no |
| cells | even over the features, equal shares | 0.115 ± 0.001 | 0.166 ± 0.003 | 0.178 ± 0.002 | 56.7 ± 0.4 | 1.02 | yes |
| cells | even over the features, whole range | 0.130 ± 0.001 | 0.162 ± 0.003 | 0.182 ± 0.002 | 59.8 ± 0.4 | 2.15 | no |
| cells | strata of the score | 0.180 ± 0.002 | 0.180 ± 0.004 | 0.173 ± 0.002 | 64.8 ± 0.4 | 1.01 | no |
| cells | most striking | 2.258 ± 0.007 | 0.715 ± 0.011 | 0.267 ± 0.003 | 89.7 ± 0.2 | 62.39 | no |
| cells | random and striking in turn | 1.216 ± 0.005 | 0.453 ± 0.008 | 0.212 ± 0.002 | 86.9 ± 0.3 | 33.10 | no |

Every scenario and number of images, the bias, the shape and the test on cells are in [`results_long/`](results_long/).

## What to know before using them

- The tissue is simulated: how much a real overview says about the high-resolution features decides what *equal shares* gains, and
  how strong the patches are decides what spreading gains.
- The wells of all scenarios count the same in the averages. A real plate has its own mixture.
- For single cells, *even in space* gains nothing at 20 cells. In the short run it passed by a hair: that was chance.
- The exploratory test on cells is here Welch's t-test on all cells, to be fast, not the package's randomization test, and on raw
  values, not divided by the control of each repeat.
- Values are cut at 0 (about 2% of the cells), because the precision rules need values that are not negative.

## Commands

From the root of the repository, in the environment where the package is installed. The long run (about 4.6 hours with 4 processes on a busy
computer, 1.5 GB of memory; made with commit `6d12c0e5`):

```bash
PYTHONPATH=src:data/simulations python -m live_sampling.run --out live_results_long --seeds 1 --workers 4
```

In Windows PowerShell (not tried), first `$env:PYTHONPATH = "src;data/simulations"`, then the same command from `python` on.
More seeds are added to the same folder with `--seeds 1 2`; the tables then pool them.

Stopped at any time, the same command goes on where it was; after a change of the code it refuses, so finish a run with the code it
began with. The tables are written at the end.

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
