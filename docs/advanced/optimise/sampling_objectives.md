# Sampling objectives

MorphoCoverage does not define "enough imaging" without an acquisition objective.
The objective names the targets a decision must cover, and they are the
targets the microscopist declares ([the setup](../../common/setup.md#what-must-the-acquisition-preserve);
`workflows.Setup.objective()`): the population summary, the
phenotypic fingerprint (the distribution component) and the rare phenotype.

| Objective | Components required |
|---|---|
| `population` | population summary |
| `distribution` | phenotypic fingerprint |
| `rare_discovery` | rare phenotype |
| `phenotype` | population summary and phenotypic fingerprint |
| `balanced` | population summary and rare phenotype |
| `distribution_rare` | phenotypic fingerprint and rare phenotype (a Setup with no readout; owner, 2026-10-06) |
| `all` | all three |
| `no_target` | none: a Setup that declares no target; nothing decides a stop (audit 10, owner, 2026-10-06) |

## Population representation

Question:

> Have enough representative FOVs been acquired to obtain a stable description of the dominant phenotypic population?

This objective prioritizes accurate representation of common population structure. Extremely rare observations should not force indefinite acquisition unless they materially affect the declared population-level target.

## Phenotypic fingerprint (distribution)

Question:

> Have enough representative FOVs been acquired to describe the distribution
> of phenotypes beyond its summary: its spread, its shape, the states present?

Evidence about it is tagged `distribution`: the FOV-bootstrap uncertainty of
the covariance, the quantiles and the PCA summaries (the centroid stays
population evidence), the support-novelty quantities (a field showing a state
no other field supports), the incidence coverage of labelled states, and the
JCS descriptor rules' range of the spread descriptors (SD, IQR:
`max_scale_range`, `max_scale_spread`). Their range of the location
descriptors (mean, median: `max_location_range`, `max_location_spread`) is
population evidence, so with the paper's four descriptors a JCS rule answers
both targets.

## Rare-phenotype discovery

Question:

> Has enough representative imaging been performed to provide the desired sensitivity to phenotypes at or above a user-defined prevalence?

The user should define the scientific target rather than relying on hidden presets.

The target is a `RareTarget`:

- `object_prevalence` and/or `fov_incidence`: at least one is required;
- `detection_probability`: required;
- `min_fov_occurrences`: required, the number of distinct FOVs a rare state must be seen in before it is considered adequately encountered;
- `phenotype`: required, how the state is defined, either an externally labelled column or the estimator's resolution in phenotype space. Without it, "a 1% state" is not a testable quantity.

Seeing a rare state is not the same as knowing how often it occurs: the second needs many more cells ([Pfannenstill, Ko and Fritzsche, Nature Methods 2026](https://doi.org/10.1038/s41592-026-03297-2), figure 4, for independent cells). This objective is about seeing the state in enough fields. A target for the precision of its frequency is not offered.

Cell prevalence and FOV incidence are distinct. A phenotype present in 1% of all cells but restricted to a few FOVs can require substantially deeper imaging than a 1% phenotype dispersed across nearly every FOV.

### Why no precision for its frequency yet

Three questions look alike: was the phenotype **seen**, in what share of the **fields** is it present,
and what share of the **cells** has it? Module P6 of [the benchmark](../../common/validation.md) tests
the intervals for the last two on simulated tissue whose true share is known. 2% of the cells carry
the label and 30 fields of about 40 cells are imaged. A 95% interval should hold the truth in 95 of
100 samples. It did in:

| Where the labelled cells and the fields are | Every cell counted as independent | Fields as the unit (logit scale) |
|---|---|---|
| cells spread evenly | 96% | 96% |
| cells in patches | 73% | 92% |
| all in one niche, 5% of the area | **41%** | 92% |
| crowded patches: more cells where the phenotype is | **34%** | **75%** |
| patches, fields imaged side by side | **45%** | **61%** |
| patches, 1% of the other cells labelled by mistake | **43%** | **68%** |

Counting cells as independent is too confident as soon as the labelled cells sit together. Counting
fields is closer, but not when the fields are neighbours, when the cells crowd where the phenotype
is, or when the labels are wrong. In patches, with 30 fields at random positions, every method that
counts fields misses the truth more often than the benchmark allows (8 to 12% of samples; the limit is
7%), so the benchmark may end without a method it can recommend. With 60 fields it is 6 to 10%. Label errors matter most for
the share of fields: with 40 cells a field and 1% false positives, about a third of the fields without
the phenotype seem to hold it. These are development runs (`data/simulations/tissue.py`). They choose
nothing, so no such interval is in the reports before the benchmark is run in full.

### Would an overview at low magnification help?

The same simulated tissue gives a first answer (`data/simulations/decisions/scout.py`). A niche of 2% of
the area holds every labelled cell, 0.2% of all, and ten fields are imaged out of 576 positions:

| How the ten fields are chosen | The niche is visible in the overview | It is not visible | Not visible, and an artefact stands out |
|---|---|---|---|
| at random | found in 24% of samples | 25% | 25% |
| the highest scores | **100%** | 22% | **8%** |
| in turn, one at random and one by score | **100%** | 23% | 17% |

Choosing by the overview finds a phenotype the overview shows, and is worse than chance when something
else stands out. The 100% assumes that the niche is strongly visible in the overview. It also changes
what the fields can say: the share of labelled cells in 40 fields chosen by score was 14 times the
true one. Only the fields chosen at random gave the right share, so a
mixture keeps both answers apart. Nothing here shows that a real overview predicts a phenotype; that needs
paired images of the same sample at both magnifications.

A rare phenotype is also not automatically equivalent to a single outlier. Independent recurrence, coherent feature-space structure, annotation, or other evidence may be required to distinguish biology from segmentation or imaging artifacts.

### When some labels are wrong

The labels are taken as right: with 40 cells a field, 1 wrong label in 100 cells makes a third of the
fields without the phenotype count as positive. The report says so beside a declared rare phenotype.

The rules count a field as holding the phenotype when one of its cells carries the label. A classifier
that mislabels a few cells therefore finds the phenotype everywhere, and more so the more cells a field
holds. In simulated samples **without a single cell of the phenotype**, with the goal "seen in 3 fields"
(`data/simulations/label_errors.py`):

| Cells wrongly given the label | 10 cells a field | 40 cells a field | 200 cells a field |
|---|---|---|---|
| none | 0% of samples say "seen" | 0% | 0% |
| 1 in 1,000 | 2% | 35% | 99% |
| 1 in 100 | 89% | **100%, after 9 fields** | **100%, after 3 fields** |

The opposite error is milder: missing 30% of the true cells lowers the share of samples that reach the goal
from about 90% to 84%, when 10% of the fields hold the phenotype.

- **Check the label first**: on control images without the phenotype, how many cells get it? Compare that
  with the number of cells in a field.
- **Look at the images** of the fields said to hold the phenotype. Three fields take a minute.
- Asking for more labelled cells per field than mislabelling explains removes the false finds (at most
  0.6% of samples) but loses most true ones: with 40 cells a field and 1 in 100 wrong, it finds a real
  phenotype of one to a few cells per field in 36% of samples instead of 90%. A better label helps
  more than this simple correction, so none is offered.
- In this simulation each cell is mislabelled independently of the others. Real errors may gather in some
  fields (out of focus, badly stained), and then fewer fields are wrongly counted.

The counts of states not yet seen (Chao2, coverage) suffer too. With 40 cells a field and 1 in 100
labels wrong, 10.4 states are seen on average and Chao2 estimates about twelve: the eight real states
plus the four false ones that the simulation offers. The coverage still reads 99%.

## Balanced sampling, and the objectives that combine targets

Question:

> Is the common population adequately represented, and has the requested rare-state discovery target also been met?

`balanced` asks this (population summary and rare phenotype); `phenotype`
asks for the summary and the fingerprint; `all` for all three. The combining
rules below are the same for every objective.

The two components remain visible separately. Every result has `component_decisions`, for example:

```text
component_decisions: {"population": "stop", "rare": "continue"}
decision:            "continue"
```

rather than collapsing both into one opaque coverage percentage.

## How objectives are answered

Estimators report quantities tagged with the component they are evidence about (`population`, `distribution` or `rare`); decision policies decide one component each. The framework combines them:

- each objective needs a decision for every component in the table above;
- an objective with several components stops only when every one stops;
- a required component with no evidence of that kind gives `unsupported`, never `stop`. Among the current-practice baselines, the mean-precision rule and the fixed counts are population rules, so under `distribution` they return `unsupported`; the JCS descriptor rules are population evidence from their location descriptors and distribution evidence from their spread descriptors, so with the default descriptors they decide both. Under `rare_discovery` every baseline returns `unsupported`, while still reporting its own verdict;
- a quantity that needs more data gives `continue`; one that is undefined for the data gives `None`.

Every result therefore carries two decisions. `decision` is the objective's,
as above. `rule_decision` is the rule's own verdict, combined over the
components its policies decide, whatever the objective; it is never
`unsupported`. The live decision, `run_benchmark` and the contract tests read
the first; a self-assessment ("did each criterion say enough, by its own
threshold?"), a replay, a calibration and the frontier read the second, since
they ask what the rule said, not whether the rule alone could settle the
objective. `explain()` prints both when they differ, and
`morphocoverage.results.decision_view` renders several rules on one
acquisition state as one line per target and the overall decision, for
example:

```text
Population summary: stop (2 rules); Phenotypic fingerprint: continue (1 rule);
Overall (phenotype objective): continue
```

A required target that no rule decides is printed as such, and the overall
decision stays `unsupported`: a target is never assumed adequate because no
rule looked at it.

## Current API

The objective is represented independently from the strategy:

```python
from morphocoverage import ObjectiveConfig, RareTarget, SamplingObjective

population = ObjectiveConfig(SamplingObjective.POPULATION)
phenotype = ObjectiveConfig(SamplingObjective.PHENOTYPE)  # summary and fingerprint

target = RareTarget(
    object_prevalence=0.01,
    fov_incidence=0.05,
    detection_probability=0.95,
    min_fov_occurrences=3,
    phenotype="label column 'is_mitotic'",
)
rare = ObjectiveConfig(SamplingObjective.RARE_DISCOVERY, rare=target)
balanced = ObjectiveConfig(SamplingObjective.BALANCED, rare=target)
```

An objective describes what the experiment is trying to achieve. It does not imply a particular statistical estimator. Different strategies may be more or less suitable for different objectives, and that suitability must be established by benchmarking on real data.
