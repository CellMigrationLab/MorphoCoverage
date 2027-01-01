# AGENTS.md - MorphoCoverage

> To **use** the program for an analysis, read [docs/usage.md](docs/usage.md); this file is for changing the code.

> This file is the authoritative engineering context for any AI agent or contributor working in this repository. Read it completely before taking action, and read `docs/advanced/common/project_aim.md` before changing any estimator, scientific claim, validation design, or stopping rule. Prefer repository evidence, tests, and documented scientific contracts over assumptions.

## 0. Aim and rules for cells, fields and repeats (owner, 22 December 2026)

> **MorphoCoverage gives you a report of your data, tells you whether you imaged enough based on your objective, and what imaging more would add.**

"Enough" is always enough for the user's objective, never enough in general.

Key aims:

1. **Report on the data, from tables of measurements.** Find possible mistakes to check (quality control), look for populations across all features, and see whether features change between conditions. Each feature is first compared with the control using exploratory statistics and Cohen's d; with enough biological repeats, its reproducibility across repeats is then checked.
   - Limitation of the exploratory statistics: more false positives when the averages change between repeats.
   - Limitation of the reproducibility statistics: little power with only 2 or 3 repeats.
2. **Benchmark the statistics.** Once the design is robust, a large benchmark estimates the false positives of the different statistical tests.
3. **Show that the field of view, not the object, must be taken into account.**
4. **Say whether enough was imaged for the objective,** using several statistics.
5. **Provide a complementary statistical toolbox to estimate sampling live,** benchmarked too. The goal is a strategy for smart microscopy that tells the microscope when a sample has been imaged enough.

Rules:

1. **Each cell is a unique individual.** Never call cells (or objects) pseudo-replicates or technical repeats.
2. **Microscopes sample fields of view (FOVs), not cells.** Whether enough was imaged is counted in FOVs; the measurements are made on cells or objects. The object is the measurement, the field of view is the sampling.
3. **Comparing cells is legitimate.** It describes the cells imaged, even with one biological repeat.
4. **Only the claim that a difference is reproducible needs biological repeats:** at least 3, tested on the average of each repeat.
5. **Cell-level p-values are shown and labelled exploratory.** They check the data's distribution; they are not evidence of reproducibility.
6. **One or two biological repeats get useful advice,** not a refusal or a warning.
7. **No p-value is corrected for the number of tests** (owner, 28 December 2026): the exploratory and the reproducible test are enough, and the report says that among many features some candidates arise by chance, and that reproducible is stricter, since the difference must also hold across the repeats. "In short" says how many reproducible results there are and how many would be by chance if nothing differed (`answers.short.by_chance`; owner, 31 December 2026): it informs and corrects nothing.

**Agents and reviewers:** a change to a statistical test, to what counts as n, to a p or q value, an evidence level or a threshold, or to the wording about cells and repeats, needs the owner's explicit yes before it is merged. Check a review finding against these rules before acting on it.

## 1. Project identity

| Field | Value |
| --- | --- |
| Repo | `CellMigrationLab/MorphoCoverage` |
| Purpose | Report on the data, whether enough was imaged for the user's objective, and what imaging more would add (section 0), from precomputed feature tables. |
| Ecosystem | MorphoBricks |
| Position | Step 3 of the MorphoBricks pipeline (analysis & applications). It consumes features; it does not extract them. See section 18. |
| Language | Python 3.11+ |
| Tests | `pytest` (all tests, including real-data tests on `data/crick_idr`; runs on every CPU with pytest-xdist, `pytest -n 0` runs serially) |
| Lint | `python -m ruff check src tests data` and `python -m ruff format --check src tests data` (ruff pinned in `pyproject.toml`; run it as `python -m ruff`, since a `ruff` on the PATH may be another version and format differently; lines at most 100 characters) |
| Install / environment | `python -m pip install -e ".[dev]"` |

Key dependencies: `numpy`, `pandas`, `scipy`, `matplotlib` (runtime; imported only by `morphocoverage.plots`, `plots_embedding`, `workflows/figures.py` and `workflows/notebook_figures.py` (which `morphocoverage.workflows` does not import), so importing `morphocoverage.workflows` loads it while the core, `retrospective` and `sampling_unit` do not; added 2026-09-26 at the project owner's request for the PlotsOfData-style figures), `umap-learn` (runtime, required; imported only inside `embedding._umap`, since loading it takes seconds; added 2026-10-01 at the project owner's request for the UMAP beside the PCA, which brings scikit-learn and numba in as its own dependencies), `scikit-learn` (runtime, required, 1.3 or later for HDBSCAN; imported only inside `sampling_unit.populations._cluster` and `sampling_unit._population_rule` (a group's feature rule), with umap-learn inside `populations._embedding`; declared 2026-10-02 at the project owner's request to find the populations of “Are there distinct groups of cells?”); `morphobricks-preprocessing` (runtime, required, pinned to a release tag; its entry machinery of MorphoBricks-Spec ADR 0007, imported only by the entry's modules and, when a report is made, `_version`, so `import morphocoverage` does not load it; it brings normalization, pyarrow, tifffile and imagecodecs, and NumPy 2; owner decision D5 of 21 December 2026, reversing the earlier "no MorphoBricks dependency"); `pytest`, `ruff` (development, with `pytest-xdist` to run the suite on every CPU). Prefer a well-established implementation from these libraries over hand-written numerics (Benjamini-Hochberg is scipy's `false_discovery_control`; a 2026-10-02 survey kept the rest hand-written for a stated reason: field-nested resampling, incremental moments, exact enumeration, a U-statistic, or speed). The package imports scikit-learn in one place only (HDBSCAN for the populations), and there is deliberately no Torch dependency: Torch is held back until an estimator demonstrably needs GPU acceleration, and would then be an optional backend with an explicit `device` that raises when unavailable, never a silent CPU fallback.

MorphoCoverage is deliberately independent of CellPatcher, fiberfeatures, Nyxus, CellProfiler, DINO, Torch, microscopy file formats, segmentation tools, and microscope-control software.

## 2. Scientific question

The central questions are:

> Has this sample been imaged sufficiently for the stated analytical objective?

> Is another representative FOV likely to provide enough useful new information to justify acquiring it?

The exact mathematical solution is intentionally unresolved. See `docs/advanced/common/project_aim.md`. The microscopist's questions, grouped by workflow (REPORT, OPTIMISE, LIVE) with the information each may use, are listed in `docs/advanced/report/questions.md` (R1-R8, starting with the Foundation: whether the field, not only the object, must be counted as the sampling unit), `docs/advanced/optimise/optimise.md` (P1-P10) and `docs/advanced/live/live_session.md` (O1-O9), from `docs/advanced/README.md`; new analyses should name the question they answer there.

The microscope samples spatial acquisition positions. In MorphoCoverage, **one FOV means one independently selected XY acquisition position**, regardless of how many z-planes, channels, or time points were acquired there. Feature observations such as cells, nuclei, patches, slice-level measurements, embeddings, channels and time points are nested inside that position. Therefore cell/object/plane count alone is not assumed to be an adequate measure of spatial sampling effort.

The hierarchy is:

```text
observation (cell/nucleus/patch/slice/FOV summary/embedding) -> FOV = spatial acquisition position -> optional technical/sample unit -> optional biological repeat -> optional condition
```

The package may support arbitrary grouping columns, but it must not assign biological meaning to them automatically.

## 3. Non-negotiable rules

These rules override implementation convenience.

MorphoBricks ecosystem rules (shared with the other MorphoBricks repositories):

- **Changelog.** A PR adds `changelog.d/<branch-or-PR>.<added|changed|fixed|removed>.md`, never edits CHANGELOG.md; the release PR runs `tools/changelog.py assemble VERSION DATE` (`changelog.d/README.md`).
- **Never rename shared CSV columns** (`position_id`, `image_file`, `z` or `z0`/`z1`, `c`, `t` (all 0-based), `condition`, `biological_repeat`, `technical_repeat`, the canonical IDs beside them `repeat_group`, `condition_id`, `technical_repeat_id`, and `mask_file`, `patch_file` as provenance). Other repos depend on them. The biological repeat's column was renamed from `repeat` to `biological_repeat` by the project owner on 2026-09-30; the former name is refused, naming `biological_repeat` (owner ruling 14, 2026-11-10; `metadata.refused_spelling`, section 5). MorphoCoverage rejects near-miss spellings such as `Biological_Repeat`, `bio_repeat` or `tec_repeat` ("did you mean ...?") rather than renaming them.
- **Never hard-code machine-specific paths.** Use function arguments, config or environment variables; tests locate repository data relative to the test file.
- **Never break public interfaces** (anything in `morphocoverage.__all__`) without explicit user approval.
- **Keep public functionality usable as an imported dependency and from notebooks.** The package's one command line of its own is the `morphocoverage` console script of MorphoBricks-Spec ADR 0007 J2 (`run`, `check`, `settings` on a feature output; `workflows/cli.py`, which only calls `workflows.entry.run_folder` and `write_settings`), beside `python -m morphocoverage.workflows` (the guided session); every other command-line use, like napari, Fiji and QuPath, comes through LabConstrictor's Tools bridge (owner, 2026-10-13, DEC-17; section 18). ADR 0007's owner decision of 19 November 2026 supersedes "a CLI of the package's own is not built".

Scientific rules:

- **FOV identity is mandatory for the primary MorphoCoverage analysis.** FOV means one independently selected spatial acquisition position, not a z-plane, channel, time point, or file. Do not silently degrade to object-, plane-, or frame-level sampling when position identity is absent.
- **FOV is an operational acquisition unit, not an automatic independence assumption.** Preserve spatial coordinates, area, and design metadata when available; whole-FOV resampling does not by itself eliminate spatial autocorrelation.
- **Do not assume one mathematical solution.** Ecological coverage, missing mass, clustering, nearest-neighbour novelty, distributional convergence, Bayesian methods, information-theoretic methods, and simple empirical rules remain candidate approaches until comparative validation supports a default.
- **Current cell-number guidance must be benchmarked fairly.** Reproduce the scoped scalar precision problem before arguing that FOV-aware sampling adds information; identify regimes where the simpler approach is sufficient.
- **Retrospective representability is not the prospective sampling requirement.** A completed dataset may be represented by a few well-chosen FOVs, while an experiment that samples representative FOVs needs more to meet the same criterion reliably. Never report a best or minimal subset as a recommendation, and never without the prospective requirement beside it. Planning advice ("how many FOVs next time") must rest on what subsets actually preserved in hidden FOVs, judged by strategy-independent outcome metrics, not on how often a stopping rule says enough.
- **A usual design is not flagged.** Three biological repeats, one technical repeat (well, dish) per condition and repeat, and options left at their defaults (no fingerprint, rare phenotype, acquisition order, stage coordinates or representation control) are described, never warned about. A ⚠️ caution is reserved for a measured property of these data or a missing declaration that kept a check from running; everything that holds for every dataset is a standing assumption (`_caveats`: `assumption(...)`, decided 2026-09-28). A test the design cannot make informative is left out, not flagged: it runs only when its smallest possible p can reach 0.05 (`sampling_unit._reach`). The tone is that of a colleague, never condescending (owner, 2026-09-30).
- **A dataset is one experiment, pooled as provided.** There is no experiment level above the biological repeat; whatever the user supplies is analysed as one experiment (owner, 2026-09-30). Its sub-experiments (the conditions sharing their repeats and control, `sampling_unit._experiments`) are derived from the design and say which repeats may be compared (owner, 2026-10-01).
- **Markers say what an answer found.** ✅ yes (a condition differs across repeats, enough was imaged, the data are clean), ⚠️ partly, not yet, a trend only or something to look at, ❌ check the data first, ➖ no conclusion possible here; the chip's word says which ("Differs", "Trend only", "Not yet", "No conclusion (n = 1)", "Nothing compared" when no biological repeat holds a condition and its control, never "Not shown across repeats", the chip when a difference is not reproducible across the repeats; audit 10, owner, 2026-10-06, and 25 December 2026; ➖ "No conclusion" when the repeats could not be paired and only the exploratory screen ran, whatever it finds; owner, 2026-12-23). The verdict across repeats is "significant across repeats" (the paired t-test, with n and p beside it), never "confirmed"; the report is neutral: with several features, "Do the features differ between conditions?" is answered by all of them alike (✅ when any is significant across repeats for a condition, named), the readout being what optimise and live target, not the report's answer; “Are there distinct groups of cells?” finds groups of cells on every cell pooled (HDBSCAN on a UMAP of all declared features, every cluster listed, none rejected, owner 28 December 2026; one stands clearly apart when its cells' neighbours are in it; the answer is "No group stands clearly apart" only when none does, the clustering allowed to answer one group finds none, and every group's share was tested against the control and none has p ≤ 0.05, the table staying on the page, owner, 29 December 2026; whether it is a separate state is for the user to validate on the images, no gap test being reliable, and each comes with the simplest feature rule that labels it, owner 2026-10-02), then asks whether a condition is enriched in one across repeats (exploratory: ⚠️ "more common (exploratory)", never ✅ nor "significant across repeats"; a group 90% of one condition is "its shift, not a subpopulation"; described against the control its cells are compared with, found on values normalised to each own control when several controls have no `normalize`; a trend from 6 repeats; owner, 2026-10-06, audit 10), and the PCA and UMAP ring them, colour by any feature and describe a selection by its features (owner, 2026-10-02); with a rare label its share is compared like a feature and the label checks the features (“Would I see a known effect?”); with a fingerprint, the distributions of the named features it reads are compared beyond the mean (spread and quantiles on field-balanced subsamples, tested across repeats; owner, 2026-10-06); both targets are answered in "Did I sample enough?" from the fields acquired (owner, 2026-10-02); "Did I sample enough?" likewise asks every feature the same questions (a table across the features, then one feature at a time, saying when it is enough as well as when it is not; on the page one sentence and a table, the rest in the tabs), the stopping rules staying on the readout, as optimise and live run them (in the text report; on the page, in the plan of the next experiment); the cell-level test is an exploratory screen of candidates; a test that pools the wrong control gets no number in the reading; the design is said in lab words (wells, not technical repeats, when there is one per condition and repeat) (owner, 2026-10-01, after a biologist's reading of the reports).
- **The HTML page guides the next step** (owner, 2026-10-02; version 8, 2026-12-27). One page for every kind of data: a section without content is left out or says so in one line, by one rule; a page of embeddings only shows no single feature. In order: what was imaged, In short (each condition: reproducible, imaged enough, what to add), Check first (preprocessing, tables, copies), the fields with unusual measurements (their removal opt-in), the whole dataset (PCA/UMAP, the points drawn around listed beside it), the groups, the fields with a new state (exploratory, never removed), whether the conditions differ (heatmap, the best-ranked features), whether enough was imaged (how much each result moves with other fields), whether the difference is seen and what to add, **the next experiment** (what each goal needs; in Details the code of `optimise` and `live_session`, `_html_plan`), the known effect, what the report cannot tell, and the files. Every card: the question, a plain answer, the general text (what is shown, how to read it), a figure or table with its Legend, "This assumes", and the tests and full tables under "Details". **Every answer is a sentence of the section's module in `workflows/answers`** (owner, 2026-12-28): no other code writes one, a rule picks it, no sentence interprets one case, and none names a cell: `Words` says what was registered (`tests/test_answers_modules.py`; every scenario's page is checked against the tables). Numbers of the results come from `report.results["answers"]` (`ResultAnswers`) only. The code runs on `result`, `objects`, `fovs` (tested by executing it), and no card repeats the plan's. The plots are the best-ranked features, the readout only when it ranks or none does; every figure carries its data as CSV (`_html_data`).
- **Pilots get advice, not verdicts.** A dataset of one or two biological repeats gets every answer its design supports, the cell-level test leading “Do the features differ between conditions?”, and what to change next time within the design the user ran (fields a side per repeat, technical repeats per condition), never a blanket "image 5-6 repeats". The repeats a paired test would need lead the plan, at p 0.05 for each feature (owner, 28 December 2026).
- **No control is not "descriptive only"** (plan v2, owner, 2026-10-06). Without a control, comparisons are available only for explicitly requested contrasts estimable from the repeat design; until the contrast layer ships (after module P2 of `docs/common/validation.md`), "Do the features differ between conditions?" says in one sentence that the report does not support them yet (`_control.NO_CONTROL`), as does the guided session.
- **Exploratory until validated** (plan v2, owner, 2026-10-06). The confirmatory benchmark (`docs/common/validation.md`, modules P0-P5 first) decides what carries a verdict; until their module validates them, population enrichment, beyond the mean, the covariance fingerprint, the rare target and novelty are labelled "exploratory" once per section of the report and the page (`workflows._exploratory`) and in the docs.
- **Permit null results.** Do not optimize validation, examples, or documentation to guarantee that MorphoCoverage outperforms fixed cells/FOVs or scalar precision rules.
- **FOV/spatial position is the primary acquisition/resampling unit.** Never bootstrap, permute, or sequentially reveal individual objects, z-planes, channels, or time points as independent FOVs. All observations from one position must enter together.
- **Never infer feature columns from all numeric columns.** Feature columns must be supplied explicitly; an other feature table, passed by name, declares every column but its identity columns (section 5, owner 2026-10-05). Numeric metadata such as IDs, stage positions, acquisition order, pixel size, or timepoints must never silently enter phenotype space.
- **Feature rows are generic observations, not necessarily cells.** Record `observation_unit` (for example `cell`, `nucleus`, `patch`, `slice`, `fov_summary`); labels are normalized to lowercase singular form, so `Cells` and `nuclei` mean `cell` and `nucleus`. When no unit is given, rows are assumed to be objects and every result records `observation_unit_declared=False`; the report's words then call them cells (`schema.unit_words`, owner 2026-10-02: "cells could be the default"), and with a declared unit every word for the observations, the cell-level test's name included ("patch-level"), is the unit's (`Setup.unit_words`/`unit_word`, `observation_words` of a result's settings). FOV count and observation count are different quantities. Object/cell-specific scientific rules must not silently reinterpret arbitrary observations as cells.
- **Unusual observations are split in two, and one observation per field asks the field questions of its rows** (owner, 2026-10-06, plan v2). Acquisition anomalies read the values themselves, not normalised, as quality control in "What is in the dataset" (`sampling_unit.acquisition`: fields 5 SDs or more from the median of the other fields of their condition and repeat, each feature on its test scale, the log when every value is positive, with one robust scale per feature pooled over the groups' within-group differences, each flag's relative difference and the count expected by chance said, owner 2026-10-06, audit 10; `workflows._acquisition_block`, with the controls apart in intensity), never a biological verdict. Biological unusualness reads values relative to each own control in its repeat (normalised with `normalize`, else the log ratio or the difference to the own control's mean, the feature's scale read in one place, `_unusual_values.ratio_scale`: the scale declared in `Setup.scales`, else the automatic rule; `workflows._unusual_values`), against that control at today's threshold (held for module P10 of `docs/common/validation.md`), labelled exploratory; the definition of new reads the normalised values for the positive control and the fields to check, the novelty stopping rule the raw values, as every stopping rule. The acquisition thresholds are engineering QC thresholds. Novelty's new states are judged against the definition's own null rate at the group's size and feature count (`strategies.novelty_null`, a simulated homogeneous population): above 20%, "not informative with n fields in d features" and no field listed; a positive control recognized no more often than the false alarms is "cannot tell", not judged (owner, 2026-10-06, audit 10). With one observation per field (replacing the earlier "not applicable"), the spread over fields, unusual images, novelty across fields (`strategies.support_novelty.per_field`: an observation is new when no other field holds one within the radius, a state seen once, exploratory; the estimator applies it on such data, so report, `optimise`, `benchmark` and live agree), the positive control and "Did I sample enough?" run on the rows as fields; only the ideas within a field (clustering in fields, the count rule with whole fields) are said not to apply, with that reason.
- **Missing phenotype values are allowed at the input boundary.** NaN is preserved; infinity is rejected. The framework never silently imputes or drops missing values. Every estimator/transform that uses affected features must state its missing-data behavior explicitly.
- **Metadata is not phenotype.** Grouping/acquisition columns such as condition, biological repeat, batch, well, sample, acquisition identifiers, and within-position `z`, `c`, `t` metadata must not enter the phenotype matrix when they encode acquisition dimensions. Feature columns are explicit, so callers must omit such metadata from `feature_cols`; validation refuses `z`, `z0`, `z1`, `c` and `t` there, and a feature measured per plane becomes one feature per plane only on explicit request (`planes_as_features`).
- **One report, one acquisition.** Every analysis result records the identity of the acquisition it was computed on (the digest of its typed FOV keys, `_acquisition.acquisition_identity`), in its `settings` (`acquisition`) or, for `SufficiencyReport`, its `acquisition` field; a new result type records it too. `microscopist_report` refuses results of two acquisitions, and refuses a result that records none (rebuilt by hand or edited), alone or beside others: it is never assembled with a note (issue 277; owner, 2026-11-14, Q-MC-a). Tests that assemble results of separate fixtures for their wording stamp one declared test identity (`tests/one_acquisition.py`).
- **Never pool groups silently.** If the caller requests analysis by condition, repeat, or other groups, analyses operate independently within those groups. Pooling must be explicit.
- **Do not claim that more observations from one FOV equal more independent imaging coverage.** Observation count and FOV count are different quantities and must remain separately visible.
- **Preserve acquired FOVs with zero phenotype observations.** An observation-only table is not a complete acquisition record; support a first-class FOV table.
- **Never report a coverage/novelty result without enough provenance to reproduce the phenotype geometry**, including supplied feature columns, preprocessing, distance metric, and morphological resolution/threshold when applicable; the rules' provenance brackets (strategy name, settings, config id) are printed in the full text report only, never in the short report or on the page (owner, 2026-10-06).
- **Retrospective and prospective analyses are different.** Retrospective analysis may use future/held-out FOVs to measure realized outcomes. A prospective estimator must use only information available up to the current acquisition step.
- **No future-data leakage.** Preprocessing, tuning, threshold selection, dimensionality reduction, and hyperparameter optimization for prospective evaluation must not use future FOVs unless explicitly labelled retrospective/transductive.
- **Scientific estimator changes require scientific tests.** Every estimator must pass constructed contract/counterexample scenarios with known behavior (rare phenotypes, spatial clustering, variable observations/FOV, zero-observation FOVs, technical shifts) and must ultimately be evaluated on deeply sampled real datasets. Constructed tests protect contracts; they are not the primary scientific benchmark.
- **Random procedures must be reproducible.** Expose `random_state` or equivalent; tests use fixed seeds.
- **Do not equate low expected novelty with proof that no rare biology exists.** The package estimates sampling adequacy under an explicit representation and sampling scheme; it cannot guarantee absence of arbitrarily rare unseen states.
- **Smart microscopy starts with continue/stop representative acquisition.** Do not conflate this with targeted next-FOV selection. Targeted acquisition changes the sampling distribution and requires separate treatment.

## 4. Scope boundaries

### This repo owns

- validation of phenotype-observation feature tables and complete FOV metadata;
- feature-space preprocessing required to define phenotype geometry;
- distance/similarity calculations used by candidate methods;
- observation- and FOV-level novelty/statistics where scientifically justified;
- accumulation and sequential holdout;
- candidate sampling-completeness estimators;
- whole-FOV resampling and uncertainty;
- stopping criteria based on validated estimators;
- representation-agnostic results and plots.

### This repo does not own

- image or mask IO (the page's pictures of real observations are cut with preprocessing's own readers, `workflows/_cell_images.py`: they are looked at, never measured, and without images the page is the same without them; DRAFT of 30 December 2026, for the owner to judge);
- segmentation;
- patch generation;
- morphometric/texture/intensity feature extraction;
- DINO or other foundation-model inference;
- Torch/GPU model execution;
- feature-extractor benchmarking/tuning;
- owning the user's final biological-condition inference workflow;
- microscope hardware control.

MorphoCoverage does not replace the user's final biological inference workflow, but the report answers "Do the features differ between conditions, and how confidently?" (“Do the features differ between conditions?”, `sampling_unit.condition_contrast`; owner decisions of 2026-09-26, 2026-09-30 and 2026-10-01; the tests, their assumptions and limitations and the simulation evidence are in `docs/advanced/report/conditions.md`). Per condition against the declared control, it gives:

- **across biological repeats**, the repeat as the replicate (SuperPlots): the direction in every repeat, the per-repeat Cohen's d, and from 3 repeats the paired t-test on the repeat means, raw and on the log ratios to the control of the same repeat (`contrast_repeats`; the verdict reads the log ratios when every observation of the feature is positive, else the differences, one scale per feature for every condition, `statistics.log_scale`, owner 2026-10-06, unless `Setup(scales={"area": "ratio", "velocity": "difference"})` declares it, a declared ratio on a value that is not positive refused, the guided session proposing ratio for features named like an intensity or an area; plan v2, owner 2026-10-06); the exact sign-flip test only where it can reach 0.05 (from 6 repeats, full report);
- **the lab's Plot&Stats cell-level test**: Cohen's d and a randomization test over the observations pooled as provided, on raw values and on values divided by the mean of the same repeat's control, labelled with its chance of p <= 0.05 without an effect, `2·P(Z > 1.96/√(1 + n·s²/2))` (`n` the observations per well, each repeat weighted by its share; `s` the SD between repeats), checked against `data/simulations/test_choice.py` and `unbalanced.py` (`contrast_cells`). When the repeats are unbalanced (one holds more than 25% more observations than another on a side, or the control is pooled from repeats the condition was not imaged in) it is also given balanced: against the control of the condition's own repeats, one permutation test whose d is the median over 100 draws of the same number of observations from every repeat and whose p shuffles the condition and control labels within each repeat, the same statistic on the same draws for each shuffle, `(extreme + 1) / (B + 1)` (owner, 2026-10-05; before, the median p over the draws, which is not the p of one test). With a repeat under a quarter of the median repeat (or with fewer than 5 observations) nothing is balanced: every observation is used and a warning names the repeat (`contrast_cells._balance`; owner, 28 December 2026: provide and warn, never drop). One comparison has one d and one p, the ones of `trusted_test`, in the panels, the heatmap, the tables and the legends;
- **within each repeat**, Cohen's d and the JCS effect size on objects, field means and technical-repeat means, with a randomization test over whole technical repeats only when its smallest p can reach 0.05 (4 a side), over whole fields only without a technical-repeat column;
- **when each condition comes from different biological repeats** (a tissue microarray: one patient, one condition), Welch's t-test on the biological-repeat means, at least 3 repeats a side, the fold change or difference with its Welch 95% interval, n the biological repeats of each side (`contrast_unpaired.unpaired_contrast`, MorphoBricks-Spec ADR 0017, owner 2026-12-15; rate of false positives and power in `data/simulations/unpaired_welch.py`). Declared with `design = "unpaired"` (`Setup.design`), never chosen from the tables; it is the only test across repeats there (`_unpaired_answer.with_one_test` leaves out the randomization over whole repeats, wells or fields and the ranking, also when Welch is refused); “Do the features differ between conditions?” opens with it (`unpaired_text`, `workflows/_unpaired_answer.py`), and what reads the control of the same repeat is "not assessed under the unpaired design";
- with a `target` column, whether independent reagents for one target are on the same side of the control in every repeat (described, not tested);
- **one reading per condition** that puts these together (`reading_text`): significant across repeats (the paired test, normalised, p <= 0.05, and the cell-level test p <= 0.05 too, where it was run: both tests must pass, by one rule for the page, the text and the plan, with one feature or several; `sampling_unit.repeats_verdict`, owner, 28 December 2026), "p ≤ 0.05, but not a candidate" when only the paired test passes, same direction in every repeat but not significant (from 6 repeats, `TREND_REPEATS`; with fewer it happens by chance too often, exactly `2^(1-n)`: 25% with 3, 12.5% with 4, 3.1% with 6, so the verdict is not significant across repeats, or not tested with 2; owner, 2026-10-06, audit 8), not assessed across repeats when 3 or more repeats give the same change, so the paired test has no variance to test with (never read as not significant, #90), no consistent direction, or one repeat; then the evidence (with exactly 3 repeats, each repeat's change and the 95% t interval of the change, and "very limited biological replication" said once per section; plan v2, owner 2026-10-06), and when the raw pooled test disagrees, what it does differently;
- planning the next experiment at the design the user ran (`repeat_plan`; see "Pilots get advice", section 3);
- **with several features, which of them separate the conditions** (`discovery`, owner decision of 2026-10-01): every feature and condition by the cell-level test in the version the readings trust most (normalised, balanced when unbalanced), p <= 0.05 as the discovery gate, ranked by |d|, the features reproducible across repeats first (owner, 23 December 2026); the paired t on the repeat means beside it as the second gate ("significant across repeats"), and the direction in each repeat. The plots draw the best-ranked (`plots(..., ranking=report.discovery)`), and `embedding_plots` the PCA (the best-ranked as arrows) and UMAP of all the features. The ranking over whole technical repeats (`ranking`) is shown only when there are wells to shuffle.

**Several controls** (owner, 2026-10-05): `Setup(control={"condition": {control: {treatment: condition, ...} or [conditions], ...}}, control_parents={control: parent or (parent, treatment)}, master_control=...)` declares several experiments; one control is unchanged, and one control declared in these forms without parents is reduced to it, so its output is identical (owner, 2026-10-05). The declaration generates one **contrast table** (`workflows/_contrasts`; columns `_control.CONTRAST_COLUMNS`), one row per test, shown in “Do the features differ between conditions?” and saved as `contrasts.csv`; `Setup(contrasts=table)` takes one in its place. `own_control` rows (each condition against its own control, each control against its parent) are the main verdicts: the tests above, the cell-level test, "Did I sample enough?", the discovery and the heatmap use them only (pairs resolved by `sampling_unit._groups`). A condition has one `own_control` row, from the declaration when there is one (a table giving it two, or another, is refused). The secondary rows are tested on the repeat means for every named feature, no cell-level test (`sampling_unit.contrast_across.across_features`, `workflows._families.shared_across`, words in `across_text`: the readout's rows first, then the other features' significant ones and a count; saved as `tests_across_experiments.csv`; owner, 2026-10-05): `across_normalised` (the same treatment key under different controls, each condition normalised to its own control: the difference of the log ratios per repeat holding all four) and `vs_master_raw` (with a master, each other control against it on raw values, unless a parent link joins them; the master's repeats and the assumption that experiments were imaged and processed alike said once); a row held in fewer than 3 repeats is named once as not compared. Two controls whose medians of an intensity (a declared column named "intensity", or listed in `intensity_features`) differ 2-fold or more are said once as a ⚠️ caution in the acquisition block of "What is in the dataset" (owner, 2026-10-06, plan v2; before, among the checks of the values) and in “Do the features differ between conditions?”, and the secondary rows joining them are named under their table, the main verdicts joining them (a control against its parent) under the readings (`workflows/_acquisition_gap`, owner 2026-10-05). Figures, PCA/UMAP, population detection and SuperPlots show every condition; normalised views divide each condition by its own control (a control by its parent, else 1), the conditions left out named once, and their pairwise panels compare every pair, each divided by its own column in the shared repeats; unusual observations and population enrichment use each condition's own control, the object rules, clustering and the positive control every control pooled.

The cell-level test answers whether these wells differ, not whether the effect repeats: its false-positive chance is always printed beside it, and only the paired test across repeats confirms a difference. With a control, “Did I image enough?” asks whether the fields acquired resolve the difference from the control in each repeat (`contrast_sampling`: a bootstrap over wells and fields as acquired, empty fields included, and the fields a side a resolution would need, projected from the part of the interval within wells; when the part between wells alone is as wide as the difference, "the wells differ too much to tell: more wells in this repeat would help", since more biological repeats answer another question; owner 2026-10-05, 25 December 2026). A condition without a reproducible feature reads "not shown yet with 3 repeats", with its largest change named and "This is not evidence of no effect", never a trend below 6 repeats (owner, 25 December 2026).

It may also use condition-level analyses (effect sizes, phenotype-frequency differences, treatment rankings, classification or retrieval) as **retrospective benchmark outcomes**, to test whether a stopping rule preserves the biological conclusion that the full acquisition supports. A strategy can preserve a centroid or a distribution distance and still erase a treatment-specific minority state that decides the result. Such outcomes are computed on held-out or full data after the stop, are never inputs to a prospective estimator, and do not turn the package into a hypothesis-testing tool. It may also use **multi-group planning comparators** (such as the JCB multi-sample planning path) when these are needed to evaluate sampling adequacy. Core prospective estimators remain group-local unless a method is explicitly implemented as a separate multi-group planning step.

Do not add dependencies for those concerns merely to make an example easier.

## 5. Inter-repo contract

MorphoCoverage consumes two linked logical tables.

### FOV table

One row per acquired FOV, including FOVs with zero phenotype observations.

Required:
- caller-specified spatial-position/FOV identifier column. Prefer `position_id` when storage layout does not map one file to one position; `image_file` is a fallback only when one file equals one position.

Optional:
- condition, biological_repeat, technical_repeat (a well, a dish, a coverslip within a biological repeat), batch;
- acquisition order;
- stage coordinates;
- FOV dimensions or physical imaged area;
- sampling-design metadata.

### Observation table

One row per phenotype observation. Rows may represent cells, nuclei, patches, slice-level measurements, FOV summaries, embeddings, or another declared unit.

Required:
- the same FOV identifier;
- explicitly supplied numeric phenotype feature columns;
- an `observation_unit` declaration in the API when the rows are not ordinary objects.

Optional:
- object/label/patch identifiers and z/c/t coordinates for traceability.

The API argument is named `objects` (owner, 2026-11-10: kept as the working name), and `ValidatedInput.observations` and `n_observations` are the generic names of the same table and count.

### Other feature tables

Optional, by name, for the same observations, one per provenance, each **tagged explainable or non-explainable** (owner, 2026-10-06; before, the observation table held every named feature and every other table was non-explainable, owner 2026-10-05): `feature_tables={"fiberfeatures": (fiber, "explainable"), "DINOv2": (dino, "non-explainable")}`, any mix; a bare DataFrame is non-explainable, so earlier calls give the same output; another tag is refused (any case, `_` or a space for the hyphen accepted). An explainable table's columns are named features, as the observation table's own (an implicit explainable table): declared in `Setup.features` or as the readout under their final names, tested one by one, with no features declared every column of the explainable tables (the readout still declared, a Setup without one refused); the result tables gain a `table` column and the page lists features under their table; with two or more explainable tables novelty (`transforms.BlockWeights`, fitted on the visible fields), unusual observations and the populations weigh each by MFA, each has its own map and separation line, the "Named features" map is their MFA-weighted space and the combined one MFA over every table, the named features one half of the weight and the non-explainable tables together the other half (owner, 30 December 2026; `_table_weights.Tables`); they follow `Setup.normalize` and get their own copy checks (`workflows._feature_space`, `docs/advanced/report/feature_tables_and_maps.md`). Non-explainable tables are features that are not read one by one, such as a deep-learning embedding ("DINOv2", "DINOv3"), so several models can be compared side by side; they are never tested feature by feature: each is **tested whole** instead, beside the per-feature tests (owner, 2026-10-06; `sampling_unit.whole_table`, `workflows._whole_table`, `docs/advanced/report/conditions.md`): per own-control comparison of the contrast table (the rows across experiments are tested feature by feature only, or not at all without named features, said once) and table, its columns divided by the robust scale of the within-group residuals of the comparison's two sides (owner, 2026-10-06, audit 8: on all observations another condition's effect cut a comparison's power), field means first, the repeat shifts `Δ_r` projected on the other repeats' mean direction and a one-sided paired t that the projections are positive, its t multiplied by `sqrt((n − 2) / (2 (n − 1)))` for the repeats the projections share (an asymptotic high-dimensional, HDLSS, correction, not an exact one; plan v2, owner 2026-10-06) (the plain t rejected 8-20% of nulls; corrected, 1.8-7.5%, `data/simulations/whole_table.py`), from 3 repeats, Benjamini-Hochberg per table and sub-experiment apart from the per-feature families; beside it an exploratory field-level permutation of the labels within repeats (anti-conservative under a well batch, said) and the shift in within-group SDs; named in the conditions' headline when significant, saved as `tests_whole_table.csv`. They join the maps, the populations, the copy checks and their own fingerprints, never novelty or unusual observations, which read the named features only (owner, 2026-10-06, after audit B: the former radius times the square root of the number of tables called 99.6% of null cells new). A wide table's fingerprint reads its first k principal components, fitted on all observations robustly standardised (wherever held-back fields judge them, in `optimise` and a benchmark against a reservoir, refitted on the fields not held back, `OutcomeMetric.trained`; owner, 2026-10-06, plan v2), one k for every group, at most a fifth of the median judged group's observations and at most its columns, said in the line, a judged group of fewer than 5 k observations not assessable and named, in the report and in `optimise` (`ComponentsError.excluded`), never lowering k (owner, 2026-10-06, audit 8; before, the smallest group's, so a pilot condition flipped every verdict); not assessable below k = 2 for the median group, or for a table's fingerprint when no group holds 4 fields (`optimise` then says so, never judging the full width); named features at most that wide keep today's form (owner, 2026-10-06; `workflows._fingerprint_space`, `multivariate_outcomes.ComponentsError`). **Embedding-only reports** (owner, 2026-10-06): `Setup(readout=None)` with no features reads the tables alone in `report`, `html_report`, `scan_design` and `guide` (`workflows._embedding_report`): the whole-table test is the only test of “Do the features differ between conditions?”, the targets are the fingerprint of each table and a labelled phenotype as the user chooses (no averages), the mean-precision rules not applicable (said once, in the declaration), each section needing named features "not applicable: no named features" once with ➖ (the real reason when another keeps it from running: no control, no repeat column, no target declared, one observation per field; audit 8B), unusual observations on the tables' MFA-weighted space (one table: its columns; the report says which); `optimise` judges those targets (no rule to replay) and `live_session` needs explicit rules. The maps: one per table and a weighted combined map, first, beside a view of each other table centred per repeat (each column minus a median of its repeat; maps, and with normalize the tables' analyses, never tests; centred on the median of the per-condition medians of the conditions in every repeat, balanced or not, within each sub-experiment when no condition is in every repeat, a sub-experiment with none left out of the centred values and named, as raw values in a centred space would read as a batch (owner, 2026-10-06, audit 8; before, all of a repeat's observations in a balanced design, else its control from 5 observations); which conditions set the centre, said in one line; with `normalize` declared the tables' populations, unusual observations and separation of the conditions read the centred values, never a test, owner 2026-10-06). The weighted combined space (maps and population detection) is MFA (owner, 2026-10-06): each table robustly standardised (median and MAD, the SD where the MAD is under a quarter of the SD, so a column of mostly zeros cannot carry thousands of times the others' variance) and divided by its own first singular value over `sqrt(n - 1)`, so each table's first axis has variance 1 whatever the order of the tables, with one table nothing weighted (owner, 2026-10-06, audit 8; before, the first table kept weight 1 and set the others' scale, so the order of two tables moved the share of new cells from 2.3% to 8.6%), novelty's radius `sqrt(d)` then read as the square root of the weighted space's total inertia (`BlockWeights(inertia_radius=True)`); under the combined PCA each table's share of each axis ("PC1: explainable 42%, DINOv2 58%"). The populations are searched in each space apart (the named features, each table, the combined space; HDBSCAN in each, the other spaces on at most 5,000 observations); each distinct group is reported once, naming the spaces that found it, groups of two spaces merged at a Jaccard index of 0.5 or more; a group the named features did not find has no rule ("found in DINOv2 only; no rule in the named features describes it"); the enrichment tests run on the merged list. The copy checks run on each table apart, the union reported with the table each copy was found in. A declared fingerprint runs per table (the guided session declares one criterion per table, the same tolerance; "The fingerprint of DINOv2 (...)"). A descriptive separation score per table (`separation`, no p-value; owner, 2026-10-05 and 2026-10-06): by condition, per biological repeat, the share of each observation's k nearest neighbours with its condition against chance, the median over repeats; by repeat, per condition, the share with its repeat against chance, the median over conditions, always on the raw values (owner, 2026-10-06, audit 8: a batch measured after the centring that removes it is circular), the line saying when the repeats separate more than the conditions, and one line under the maps when each condition has one well per repeat or wells are not given (a well difference then reads as a condition separation); neighbours never from the observation's own field, nor its own well when its condition has another well in the repeat, chance computed over what remains; k = min(10, the fewest such neighbours of its own label any observation of the group has), so a perfect separation reads 100%. It is a line under each map and a comparison table on the page (header "feature table", the combined space apart, not ranked). They are passed as `feature_tables={name: table}` to `report`, `html_report`, `scan_design` and `guide` and checked at loading by `attach_feature_tables` (`feature_tables.py`): each row identified as the observation table identifies an observation (the FOV key columns it holds, then `label_id`, `patch_id` (#404: CellPatcher's positional patch, read after the field key, never alone) and `z`/`z0`/`z1`/`c`/`t` when present, a `label_id` or `patch_id` empty in every observation read as absent (CellPatcher's grid patches) and one with values required, filled in every row, in every table (`_within_identity.py`, #596); the field key matched by its typed value (#420), the within-field columns as text, a whole number written as a decimal, `1.0`, read as `1`, each component escaped (`_observation_keys.py`); `patch_set`, `object_set` and `parent_id` checked against the matched observation when both tables hold them, never features, #603), every observation matched exactly once, every other column numeric (the table is the explicit declaration of its features; metadata names are refused), no infinite value, no column without a value, missing values counted and kept (each analysis reading the table leaves the incomplete observations out and says how many), constant columns listed, a column name found in two tables kept in the observation table and prefixed with its table's name in every other table, `"fiberfeatures: area"`, said once in the table's line (owner, 2026-10-06; before, refused), a non-empty name of its own (`explainable`, `combined` and `observation table` are reserved); every problem raised at once. `Setup.feature_tables` records each non-explainable table's columns, `Setup.explainable_tables` each explainable one's. The non-explainable tables are never divided by a control.

MorphoCoverage must be able to consume output derived from CellPatcher or any feature-extraction repo without importing those packages.

Where practical, preserve compatibility with MorphoBricks metadata names such as `condition`, `biological_repeat`, and `image_file`, but the core API accepts caller-specified column names rather than hard-coding them.

### Shared CSV column contract (MorphoBricks)

| Column | MorphoBricks requirement | How MorphoCoverage uses it |
| --- | --- | --- |
| `condition` | string, always | Default analysis group; always part of FOV identity. |
| `biological_repeat` | string, always (`YYYY_MM_DD`, or `single`) | Default analysis group; always part of FOV identity. Any label is accepted; the format is not enforced. Formerly `repeat`, which is refused (below). |
| `repeat_group` | string, beside `biological_repeat` (MorphoBricks-Spec experiment-v1 section 3.4) | The canonical repeat ID: the biological repeat a folder belongs to. **Every pairing of repeats reads it, never `biological_repeat`** (#617; `_repeat_groups.paired_tables`): the paired analyses and the workflows replace each folder label by its repeat group in working copies (unchanged when every label is its group), so `CTRL/rep1` and `DrugA/experiment_23` of one group pair, and `rep1` of two conditions may be two repeats. Absent beside `biological_repeat`, or ambiguous (a folder in two groups, a group with two folders of one condition, an empty value, an observation table that disagrees): the paired analysis raises `PairingRefused` with its `code`; `report` and the figures run what needs no pairing and say why, `optimise` and `benchmark` refuse. No fallback to the folder label. The analyses that pair take `repeat_col="repeat_group"` by default; `repeat_col="biological_repeat"` named explicitly pairs by folder name and is refused while the tables hold `repeat_group` (MC-1). MorphoFeature's coverage export writes it in `coverage/<object_set>/fovs` (MF-5). Never a feature. |
| `condition_id` | string, beside `condition` (experiment-v1 section 3.4) | The canonical condition ID. With it, the paired analyses and the workflows name every condition by its ID in working copies (`_repeat_groups`), so a control is declared by its ID; a folder label that is not an ID is refused, naming the ID (`condition_named_by_folder_label`), in a control, a positive control, a Setup's `experiment` mapping, comparisons and a contrast table alike; a positive control or an `experiment` key that matches no condition is refused, listing the condition IDs (`condition_not_found`, #628). The source label is never replaced in what the user reads: the condition contrast's per-repeat rows gain `folder` and `control_folder`, the fields to check and the acquisition anomalies' rows name their folders (`folder`, #628) and the report and its page say which folder is named by which ID (`settings["repeat_pairing"]`). One ID per folder and one folder per ID, else `PairingRefused`. The analyses that do not pair read conditions by their IDs too, the repeats as given (`_repeat_groups.named_by_id`, #628): `check_tables` (a folder label is a problem naming the ID), `scan_design` (its conditions, control guess and `Setup` use the IDs; its tables keep the folder labels), `dataset_overview`, `plots_of_data`, `pairwise_contrasts` and `fov_clustering`. Never a feature. |
| `technical_repeat_id` | string, beside `technical_repeat` | The canonical technical-repeat ID: metadata, never a feature, not used for grouping. |
| `technical_repeat` | string, optional | The technical repeat within a biological repeat (a well, a dish, a coverslip); never a biological repeat. When present: a default analysis group and part of FOV identity, counted in the report's overview, the shape of the plots' points and the unit their intervals and the condition contrast and feature ranking resample or shuffle first (the contrast and the ranking take the FOV table's column whatever `group_cols` says), and the sample level of the hierarchy `Setup` derives for "more fields or more technical repeats?". Identified with its `condition` and `biological_repeat`, so well `J23` of two plates is two technical repeats. |
| `image_file` | string, always | Storage provenance; fallback FOV identifier only when one file = one spatial position. |
| `position_id` | string, when needed | The fourth field of the FOV key `(condition, biological_repeat, technical_repeat, position_id)` (`morphobricks_preprocessing.discovery.FOV_KEY`); the preferred explicit spatial-position identifier when files/planes/scenes do not map 1:1 to FOVs. |
| `z` or `z0`/`z1`, `c`, `t` | integer, 0-based, when a position has several planes, channels or time points | Within-FOV coordinates: never FOVs, never features (section 20, multidimensional acquisition rule). |
| `mask_file` | string, if used | Preserved as metadata, never a feature. |
| `patch_file` | string, if used | Preserved as metadata, never a feature. |

**A missing hierarchy level is written as the value `single`** (CellPatcher's convention: the level exists with one member), for example `biological_repeat="single"` for a condition without repeats; it is an ordinary label, one member of that level. An empty cell keeps meaning "not recorded".

**The former name `repeat`** (owner ruling 14, 2026-11-10: no backward compatibility before the first pipeline release) is refused, not read. A table or a file that carries `repeat` is refused in one place, with the other near misses of a shared column (`metadata.refused_spelling`: `check_canonical_spellings` raises `ValueError` naming `biological_repeat`, `check_tables` reports `column_misspelt`), even when `group_cols` or `fov_col` names it (owner, 2026-12-25; before, 35 calls did). Where an argument or a table that says `repeat` would otherwise be ignored without a word, `metadata.refuse_former_repeat` refuses it: `Setup`, `PositiveControl`, `dataset_overview` and `attach_feature_tables`; any other column argument that names it is refused as an absent column. Nothing is renamed or translated. The name is the same in outputs: `cluster_summaries`, the distribution `shapes`, the effect-preservation table and the HTML report's figure CSVs and page data all say `biological_repeat`, and the stored `data/crick_idr/*.csv.gz` files carry it (and name the well `technical_repeat`; `datasets.load` renames nothing). The biological repeat still seeds random draws under the text `repeat` (`_seeds._SEED_NAMES`; a seed spelling, not a column name), so the removal changed no result. Near misses of either repeat (`bio_repeat`, `biological repeat`, `Metadata_biological_repeat`, `tec_repeat`, `tech_rep`, `Repeat`, `repeats`, ...) are refused by `metadata.canonical_spelling` with "did you mean ...?", never pooled.

The user-facing description of both tables, every mandatory and optional column, and the validation rules is [`docs/common/data_format.md`](docs/common/data_format.md); keep it in step with this section, with `schema.validate_input_tables` and with `data_check.check_tables` (which must accept exactly what the validator accepts). `tests/test_data_check.py` checks that agreement, and `tests/test_docs.py` runs the page's example and checks that every shared column is listed.

An optional shared column that is empty in every row (`position_id`, `technical_repeat`: `metadata.EMPTY_MEANS_ABSENT`) is read as absent, because producers that write every column, CellPatcher among them, leave it empty when it does not apply; a partly empty one still raises, and one named explicitly in `group_cols`/`fov_col` is kept; when only the observation table's copy is empty, the FOV table's values are used. Group metadata such as `condition`/`biological_repeat` may live only in the FOV table when the supplied FOV identifier (with the other group columns, when field names restart in each repeat) maps unambiguously to one metadata value; the validator then attaches it to observation rows. A MorphoBricks column in the observations but not in the FOV table raises. If an FOV identifier is reused across different metadata values, callers must include the grouping columns on the observation rows or use a globally unique FOV identifier. Non-canonical spellings still raise unless named explicitly. Columns MorphoCoverage adds or recognises beyond the shared contract (`fov_id` as a fallback FOV identifier, `label_id`, acquisition order, stage coordinates, area) are documented in `docs/developer/common/architecture.md` and [the MorphoBricks FOV contract](https://github.com/CellMigrationLab/MorphoFeature/blob/main/docs/advanced/contracts/morphobricks-fov-contract.md) (MorphoFeature). The test data in `data/crick_idr/` uses plate IDs as `biological_repeat`, since no dates exist in the source (see its README); its stored files name the plate `biological_repeat` and the well `technical_repeat`, so `datasets.load` renames nothing.

### Outputs

MorphoCoverage currently produces in-memory result objects (`StrategyResult`, `SequentialResult`, each result carrying its `Evidence`), and, from its entry (ADR 0007), one output folder. No other repository consumes its output yet. Define a file format here before any downstream repository depends on it.

**The entry on a feature output** (MorphoBricks-Spec ADR 0007 "MorphoCoverage" and E8, owner decision of 19 November 2026): `morphocoverage.run_folder(feature_output, output=None, *, check=False, settings=None)` and `morphocoverage run|check <feature_output>`. Its one path is a feature brick's output, MorphoFeature's run folder with its MorphoCoverage export (`coverage/<object set>/coverage.json`, schema 3, `objects`, `fovs` and the feature tables, CSV or Parquet); it opens no preprocessing run folder (but for the pictures of the page, which no result reads: `workflows/_cell_images.py`). It depends on `morphobricks-preprocessing` (pinned to the commit of its alpha v0.13.0a1) and imports its entry machinery instead of copying it (owner decision D5 of 21 December 2026, which reversed "no MorphoBricks library" of 19 November 2026): only names of preprocessing's `__all__`, loaded on first use of the entry, never by `import morphocoverage` (an import scan and the pin are tested, `tests/test_entry_conformance.py`). Every file it reads is first verified against the SHA-256 MorphoFeature's `run_manifest.json` records for it (owner decision of 2 December 2026): a changed byte, a missing digest or no readable manifest is `EXPORT_MALFORMED`, naming the file, before any of its values is read. Its structure checks are its own refusals (`DescriptionRefused` with its code, `EXPORT_MISSING`, `EXPORT_MALFORMED`, `TABLES_REFUSED` included), before anything is computed. Its settings are the ADR 0011 file (`defaults.toml` + `entry_settings.json`; `[entry]` (Spec ADR 0013, as amended 16 December 2026): the object set, the guided session's answers, `design`, `n_jobs` and a feature table's reading keys; `[common]` empty, holding only the shared keys (`channel_ids`, `device`, `keep_border_objects`) of which MorphoCoverage takes none; `[objective]`, `[rare]`, `[calibration]`: off unless given, then `Setup.sampling_objective`, `Setup.rare` and `Setup.calibration`, owner decision of 2 December 2026); a setting left out takes the default of `defaults.toml`, if it has one, and is recorded and listed as a default (Spec ADR 0007 A16, owner decision of 26 December 2026), and every `Setup` field is in its declaration inventory (`workflows/_entry_inventory.py`, row E5): a setting, made from settings, a fact of the export, or fixed at `Setup`'s default and refused as a setting. Its output, `<feature output name>__morphocoverage` next to the input, holds the guided report (`report.html`, `figures/`, `report_short.txt`, `report_full.txt`, `scan.txt`, `morphocoverage_answers.json`), `settings_used.toml` and, last, `morphobricks_entry.json`, the shared record schema written with preprocessing's record code (`build_record`, `write_entry_record`, `reuse_or_refuse`, `brick_identity`; `workflows/_entry_record.py` adds the feature table's check and the table's default output): its identity is the SHA-256 of every table read, the code and the settings that affect values, so a moved feature output with the same tables is reused, and any other identity is refused, never overwritten. `EntryError` and the setting, output and record refusals are preprocessing's, imported from its `__all__`: change a text only in preprocessing; the tests check the record with preprocessing's checker.

**The entry on any feature table** (Spec ADR 0007 amendment of 5 December 2026, T1-T13, accepted 6 December 2026; T13 done: a real fiberfeatures output with its `fovs.csv` runs end to end, `tests/test_fiberfeatures_exports.py`, #690): the same `run_folder` and `morphocoverage run|check` take one CSV, TSV or Parquet file (format by extension, never sniffed; Parquet read with pyarrow, a dependency through preprocessing; spreadsheets refused), read by the one reader of every entry route (`workflows/_table_read.py`, decision 33: only an empty identity cell missing, header and row widths checked) and checked by `check_tables` (`workflows/table_input.py`: `check_table`, `load_table`). Its reading settings (`entry.format`, `fovs`, `columns`, `group_cols`, `select`) are refused for a feature output, and `entry.object_set` is refused for a table. Without `entry.fovs` the FOV table is rebuilt from the observations and the report says the effort is undercounted; feature columns with no value in any row are dropped and listed (both notes in the text reports and on the page, from one source, `Prepared.notes`, #673). Its check (`check=True`, `morphocoverage check <table>`) is `check_table` (T8, #674): only the reading settings and the `[entry]` keys the check reads, its `DataCheck` in `EntryResult.check` and printed by the command line, which exits 1 with `coverage_tables_refused` when it finds an error; a feature output's check is unchanged (every setting, then reuse or refusal). Its refusals: `INPUT_MISSING`, `TABLE_UNREADABLE`, `TABLES_REFUSED`, `ENTRY_SETTING_INVALID`. Its output is `<table stem>__morphocoverage`; its record identity is the SHA-256 of the table and the FOV table read.

## 6. Architecture principles

- Prefer small pure functions with typed inputs/outputs.
- Keep statistical primitives separate from orchestration and plotting.
- Do not create abstractions for algorithms that have not yet been implemented and validated.
- Keep public APIs minimal until scientific behavior stabilizes.
- Raise clear errors on ambiguous or invalid input; never silently guess.
- Avoid hidden state and global configuration.
- Avoid heavyweight dependencies unless they provide demonstrated value.
- Notebooks consume package APIs; they are never homes for production algorithms.
- Make the smallest coherent change needed for the task.

## 7. Repository structure

```text
src/morphocoverage/
    __init__.py            # public API (__all__); changes need approval (section 15)
    metadata.py            # MorphoBricks column resolution: FOV key, groups, spellings (the one resolver)
    _control.py            # private: the control resolved in one place: control rows, pooled controls, labels, the contrast table's columns
    _spelling.py           # private: typing errors of a name (edits), for metadata's near-miss spellings
    schema.py              # ValidatedInput and linked-table validation
    _input_invariants.py   # private: the invariants of a ValidatedInput (checked when built by hand) and its trusted construction for the framework's own subsets
    _observation_units.py  # private: the observation unit: normalised labels, the words for observations (re-exported by schema)
    _plane_rules.py        # private: the plane rule (z/c/t planes are not fields, never features)
    field_summary.py       # summarise_fields: one row per image (count, density, each feature by its declared kind), a table of its own (#602)
    planes.py              # planes_as_features: one feature per plane, objects matched by label_id
    integrity.py           # exact data-integrity checks: copied, reordered or scaled fields, repeated blocks and summaries
    _integrity_match.py    # private: its matching at a stated precision, by sorting, with no loop over pairs of fields
    _integrity_text.py     # private: the integrity checks in words (IntegrityResult.summary), short and full
    _integrity_tables.py   # private: the integrity checks on each feature table apart, their union naming the table
    _integrity_selection.py  # private: what the integrity checks compare (continuous features, informative rows, fields) and the log of their findings
    data_check.py          # check_tables: every data problem at once, where and how to fix it
    _data_check_steps.py   # private: the steps of check_tables in order: tables, arguments, sizes, fields, the validator's own rules
    _data_rules.py         # private: the rules behind check_tables, one function per kind of problem
    _design_rules.py       # private: its rules on the design: the repeats without a control, a declared unpaired design
    _feature_rules.py      # private: its feature-column rule: named once, one role, present, numeric, finite, no generator's output
    _generator_match.py    # private: whether a column equals the draws of a common random number generator, shifted and scaled
    _copy_rules.py         # private: its copy rule: repeated rows, observations repeated within a field, labels twice in a field
    _data_problems.py      # private: the problems a data check reports (Problem with its stable `code`, Collector) and their wording
    _input_traps.py        # private: tables that validate but are probably not meant: invalid rows, undeclared groups, unimaged wells; `caller_stacklevel`
    objectives.py          # sampling objectives and RareTarget, independent of strategies
    evidence.py            # Evidence and Quantity: estimates with direction, units, component
    policies.py            # decision policies, per-objective combination, redecide
    provenance.py          # config_id hashing
    results.py             # StrategyResult and the Decision vocabulary
    evaluator.py           # group iteration, isolation, timing, framework-built results
    sequential.py          # leakage-safe acquisition-prefix replay
    online.py              # live OnlineSession: add one newly acquired spatial FOV at a time
    order_check.py         # acquisition-order check beside every stop: readout trend with order, Moran's I on the stage (flags, never vetoes)
    outcomes.py            # retrospective group-local outcome metrics, strategy-independent
    multivariate_outcomes.py  # distribution-level outcome metrics (centroid ... sliced Wasserstein)
    distances.py           # pure two-sample distance primitives (energy, SW)
    transforms.py          # feature transforms fitted on the visible prefix only
    benchmark.py           # dataset roles, acquisition orders, one record per run
    _benchmark_data.py     # private: a benchmark run's data: the dataset loaded and validated, its groups, streams and reservoirs, imaged area
    reservoir.py           # held-out evaluation reservoirs split by spatial block
    spatial.py             # spatial diagnostics: FOV semivariogram against stage distance
    bounds.py              # Clopper-Pearson bounds and intervals for probabilities from few FOVs
    framework.py           # run_strategies convenience entry point
    _areas.py              # private: the one check of an imaged-area column (benchmark, fixed-area rule)
    _version.py            # private: which MorphoCoverage computed a result, in words (version, commit), closing every report and plan
    _machine.py            # private: the CPUs and memory this process may use (affinity, control groups), and whether workers can start here safely
    _parallel.py           # private: worker pools behind n_jobs (map_units, worker_pool)
    _progress.py           # private: what a long run is doing, on the error output, when the entry asks (stage, steps)
    _wording.py            # private: the one way to write percentages, rates, counts, fields, durations, groups
    _report_text.py        # private: the reader of the text bank (report_text/*.toml), for the modules below sampling_unit/_text_bank.py
    _style.py              # private: the one text style: markers and Status, rule and group labels, tables, wrapping
    _statistics_roles.py   # private: the roles of the two testing levels in words (exploratory screen, reproducibility test, evidence_level; decision 69)
    _rule_names.py         # private: the readable names of the known stopping-rule families, for rule_label
    _fitted.py             # private: every summary fitted to 100 columns, a long line wrapped with its continuation lines
    _caveats.py            # private: the two kinds of caveat (cautions about these data, standing assumptions) and how a section states them
    _single_levels.py      # private: a missing `condition` or `biological_repeat` column read as one level, `single` (decision 82): the check asks, `report` and `html_report` read it
    _coded_refusal.py      # private: `CodedRefusal`, the base of the refusals with a `code` (`PairingRefused`, `DescriptionRefused`, `FieldsJudgedRefused`)
    _condition_ids.py      # private: conditions named by their `condition_id` (`checked_condition_ids`), a folder label refused with its ID, a name matching no condition refused (#628); `PairingRefused`
    _stopping_settings.py  # private: [stopping]: the rules that decide and the rules only shown (`watched`); a rule that counts cells is refused among those that decide
    _packaged_rules.py     # private: a packaged rule or transform as plain values and back, for the sampling plan (JSON) and the settings (TOML)
    settings.py            # the settings of Spec ADR 0011: load, modify, save (TOML), request_parameters; ObjectiveConfig and CalibrationSettings from [objective], [rare], [calibration], the stopping rules from [stopping] (off by default); every section is the entry's
    _brick_settings.py     # private, vendored byte for byte from MorphoBricks-Spec tools/brick_settings.py (ADR 0011), pinned by `_brick_settings.PIN`; never edited
    described.py           # MC-2: the experiment block of MorphoFeature's coverage.json (schema_version 3) read beside the FOV table (`read_experiment`): the default controls (the description's references; chains as chains), the target suggestions (used only once confirmed), every refusal of the block note section 4 (`DescriptionRefused`)
    _described_shape.py    # private: the experiment block's exact shape (keys, types, hex digests, IDs), its versions and refusal codes (MC-2)
    _repeat_groups.py      # private: `paired_tables`, repeats paired by their `repeat_group`, never by folder label (#617), conditions named by their `condition_id`, each folder kept beside its ID (`Pairing`, `with_folders`); `PairingRefused` with its `code` when absent or ambiguous
    _repeat_checks.py      # private: `_checked_groups`, the repeat group of every folder checked before anything is paired (absent, empty, not a label, split, merged, disagreeing, or carried by the observations alone without naming every folder of the FOV table), and its refusal codes
    _field_identity.py     # private: `with_field_identity`, a lean table's condition and repeats attached through the field identifier by the validator's own steps, before the repeats are paired
    _seeds.py              # private: per-group seeds (group_identity, group_seed, group_rng, split_seed) and group_key
    _connected.py          # private: connected groups of items joined by pairs (union-find), for features and conditions
    _unpaired.py           # private: the unpaired design's words (no repeat holds a condition and its control; W_REFERENCE_UNPAIRED), and why “Which fields have unusual measurements?” did not assess influence (no or one paired repeat)
    _gels.py               # private: whether a condition and its control lie on the same gel (column gel of blots): the one rule
    _single_values.py      # private: rows that are their own sampling unit, and the one rule for one value per condition and repeat (a western blot)
    _too_few.py            # private: the fewest values the cell-level test runs with (2 a typical repeat, 5 in all)
    _unequal_words.py      # private: the words on repeats with different numbers of observations, and the warning
    _unpaired_tables.py    # private: tables read without biological repeats, for the exploratory screen (the report's and feature_discovery's)
    _unpaired_declared.py  # private: the declared design (Spec ADR 0017): its two values, its codes, what is not assessed under it, and the data check's lines
    _within_identity.py    # private: label_id and patch_id as a feature table's within-field identity (#404), an all-empty one read as absent
    _observation_keys.py   # private: each observation's identity as one collision-free text for the feature tables: typed field key, within-field ids as text, filled in every row, patch identity checked
    _identity.py           # private: typed identity of FOVs, blocks, conditions and repeats: (text, type) keys, canonical order and codes, display labels (1 and "1" are two values)
    _frozen.py             # private: owned, read-only containers (FrozenDict/FrozenList, freeze, thaw) for frozen result snapshots
    _stage_coordinates.py  # private: the one contract for stage coordinates: two distinct real numeric columns, no booleans, complex, text or coercion, finite (stage_names, stage_matrix, check_xy)
    _rare_label.py         # private: the one contract of a rare-state label column: booleans or 0/1, missing means unknown (check_rare_labels, known_flags)
    _acquisition.py        # private: the identity of the acquisition a result was computed on (digest of the typed FOV universe), checked when results are assembled into one report (issue 277): every result records it, and one that records none, or another acquisition's, is refused (Q-MC-a)
    _acquisition_scope.py  # private: what a FOV table's fields are (acquired, or with observations when rebuilt); adds fovs_from_observations and acquisition_scope to the tables that count fields without observations, that count unknown (pd.NA, never 0) when rebuilt (#688)
    _checks.py             # private: integer and number checks that accept numpy types
    calibration.py         # shuffle check of the next-FOV new-phenotype prediction
    sufficiency.py         # did we sample enough; would one more FOV show something new
    _next_fov.py           # private: its “Did I image enough?” per group: the chance of something new, the observations counted as new, the answers
    sufficiency_text.py    # the sentences of the sufficiency report (its answer columns)
    sufficiency_null.py    # “Did I image enough?” guard: no chance of a new state where the definition of new is not informative at the group's size (audit A2); `fields_judged` refuses a row without `acquisition_scope` or with an unknown empty count on acquired fields (`FieldsJudgedRefused`, `fields_judged_scope_missing`, `fields_judged_empty_count_unknown`, `fields_judged_scope_invalid`, `fields_judged_count_invalid`)
    _rule_tallies.py       # private: in how many groups each rule was met, and which rule answers first
    sufficiency_short.py   # its short summary: the rules in one table across groups, each caveat once
    sufficiency_full.py    # its full summary: every number, group by group, each caveat once
    sufficiency_tables.py  # its criteria tables: each rule on the full acquisition and its stops
    statistics.py          # shared statistics, written once: effect sizes, tolerances, whole-field sampling and bootstrap, variance components, design effect, JCB counts, detection counts, field-level JCB estimands
    _rank_correlation.py   # private: Spearman's rho with its exact p-value for few fields (`spearman`), and the smallest p the values allow; the order check and the field-size check
    _repeat_statistics.py  # private, re-exported by statistics: the paired test across repeats, the values it compares (log ratios or differences), Sarle's bimodality and kurtosis
    _binary_scale.py       # private, re-exported by statistics: one common power of two for the d engines (exact; d and the relative rules unchanged, no overflow or underflow)
    _robust_sd.py          # private, re-exported by statistics: the robust SD under three named rules, detector (the SD only where the MAD is 0: acquisition, influence), geometry (the SD under a quarter-SD MAD, constant columns 0: the maps' robust_scale) and novelty (the SD where the MAD is at rounding level: RobustStandardize), and the constant-column test (owner, 2026-10-12)
    normalize.py           # features divided by the control condition's mean, biological repeat by biological repeat
    plots.py               # PlotsOfData-style figures: every observation a point, the median and quartiles, n under each condition (matplotlib)
    glossary.py            # the report's glossary: every test, rule and term in plain words, with its papers
    embedding.py           # PCA and UMAP of the declared features (embed): coordinates and loadings, no figure
    feature_tables.py      # feature tables tagged explainable or not (a DINO embedding, ...): validated against the observation table, attached as named blocks, names found twice prefixed
    _table_weights.py      # private: a space's tables with their side (`Tables`), and their weights in the combined space: MFA, then one half for the named features, one half for the other tables, or the shares given (`Tables.weighted`)
    applicability.py       # measured_only: the values a feature brick marks as not measured read as missing, counted by reason (owner, 2026-11-03; #603)
    separation.py          # how far the conditions, and the repeats, separate in a feature space: the share of each observation's neighbours, outside its field, with its condition (repeat) against chance (descriptive)
    plots_embedding.py     # the PCA biplot (the top features as arrows) and the UMAP, coloured by condition
    plots_overview.py      # the static figures of what the page draws in the browser: neighbours, similarity, heatmap, fields
    plots_pairwise.py      # every pair of conditions: the paired test (p), the randomization test and signed d, a heatmap each under a plot; a pair with the control shows the report's d and p
    _plain_words.py        # private: the figures' words for a table without fields (each row its own sampling unit)
    _plots_text.py         # private: a plot's title (what is plotted, what its lines are), axis name with the unit, n, legend
    _plots_clusters.py     # private: a plot's clusters: one drawn (points by technical repeat, median, quartiles)
    _palette.py            # private: the colour per condition, technical-repeat shapes, axis style
    _figure_layout.py      # private: a static figure's lettered panels and its legend at the bottom
    retrospective/         # what a completed acquisition achieved, judged on hidden FOVs
        __init__.py        # the subpackage's public names
        criteria.py        # OutcomeCriterion: outcome metric + declared tolerance
        hierarchy.py       # SamplingHierarchy: declared FOV / sample / biological-repeat levels
        reliability.py     # sampling reliability: how often k random FOVs are enough
        reliability_text.py  # its sentences
        effect_preservation.py  # k fields a side against held-back fields: is each repeat's difference from the control kept?
        replay.py          # replayed orders against a fixed reservoir: decisions and outcomes
        _replay_parts.py   # private: one run's decisions and scores, the groups that can be replayed, the checks of the tables
        calibration.py     # stopping-rule calibration: how often a rule's stop was premature
        adequacy.py        # first and sustained apparent and realized adequacy points
        adequacy_text.py   # its words: "what did the extra fields buy?", short and full
        protocol.py        # protocol-level reliability across samples, by independent unit
        protocol_text.py   # its sentences
        frontier.py        # the benchmark score: fields saved at matched risk, transfer
        frontier_families.py  # private: the rule families it scores: decisions by rule and setting, on every run of the replay
        frontier_bootstrap.py  # private: its resampling of independent units, interval withheld below 5 units
        frontier_text.py   # its sentences
        inspection.py      # inspect-these-fields: one traceable reason per FOV and line
        inspection_text.py # its words: the fields in a table (short), every reason per group (full)
        _field_reasons.py  # private: its count and new-state reasons, and what its groups gather beside their fields
        _stage_neighbours.py  # private: its stage-neighbour reason (a field unlike its nearest fields on the stage)
        _run_identity.py   # private: the typed fingerprint of one replayed run (stream, reservoir, labels), required to score a frontier family
        controls.py        # representation controls: detection and false-alarm rates
        controls_text.py   # their sentences
        _control_draws.py  # private: the controls' checks one stratum at a time: draws, leave one field out, planted objects
        effort.py          # nested variance components and projected SE at equal FOVs
        effort_design.py   # its standard errors and allocations: acquired and balanced designs
        effort_text.py     # the effort projection in words (technical repeats, samples, caveats)
        stage.py           # dispersed (farthest-point) orders and stage travel
        spatial.py         # acquisition-order efficiency and redundancy distance (RedundancyResult: table and settings, with the acquisition identity)
        sampling_frame.py  # the fields imaged beside every position that could have been (a candidate table): fair, preferential or unknown choice (P9)
        sampling_frame_text.py  # its words
        order_text.py      # its words: a table per order kind (short), per group and order (full)
        report.py          # the microscopist's report, question by question
        _report_assembly.py  # private: its steps: each answer's text, the notes, the control's gate, the sections and statuses
        report_profile.py  # its sampling profile, one helper per source
        _control_rates.py  # private: the control's rates as other answers read them, and why a rate does not apply
        _new_states.py     # private: the fields holding new states beside the count chance alone gives
        report_status.py   # the status marker and headline of every answer, question by question
        report_needs.py    # what each question not assessed needs, short and in a sentence
        report_status_plan.py  # the status of the planning answers 4, 5 and 7 (re-exported by report_status)
        report_status_conditions.py  # the status and headline of “Do the features differ between conditions?” (the readings, reagents, ranking)
        report_status_controls.py  # the status and headline of “Would I see a known effect?” (weak, cannot tell, false alarms)
        report_plan.py     # “How many fields should I image next time?”, “What did the extra fields buy?” and “More fields or more samples?” in their short form
        report_enough.py   # “Did I image enough?”, short and full: sufficiency, detection-adjusted bound, calibration
        report_answers.py  # “Which fields have unusual measurements?”, “Could I have sampled more efficiently?” and “Do the features differ between conditions?” in short, caveats pooled; the closing "cannot tell me"
        report_sampling.py  # the Foundation and “Would I see a known effect?” and “What limits my sampling?”, short and full, and the counts their headlines read
        overview.py        # what is in the dataset: counts, features, conditions, repeats, technical repeats
        _overview_counts.py  # private: what the overview counts: observations per field, fields per condition and repeat
        _value_checks.py   # private: checks of the values: fields more alike than chance, features with few distinct values
        _feature_relations.py # private: declared features that repeat one measurement: copies, exact affine relations, near copies, on all rows and within each of several controls' experiments (owner, 2026-10-05)
        _text.py           # private: retrospective wording (samples, units, order phrases); re-exports _wording
    sampling_unit/         # why count fields? the Foundation and R4 of docs/advanced/report/questions.md
        __init__.py        # the subpackage's public names
        variability.py     # FOV variability: variance components, design effect, unusual FOVs
        object_rules.py    # mean-precision rule and JCS descriptor spread with random objects and whole FOVs
        _fields_se.py          # private: how far a difference moves when other fields of the same wells are taken
        _shift_rows.py         # private: a whole table's shift in each repeat, read as a feature (d, interval, movement)
        result_rules.py        # one result, one answer: enough imaged, what the repeats show, what to add (owner decisions 53 to 56)
        _whole_field_draws.py  # private: whole fields drawn until the rule's objects (prefix found chunk by chunk), not drawn beyond RULE_DRAW_LIMIT times the objects acquired (issue 646)
        _control_means.py  # private: the control means per repeat behind the rule's reference, and the caution when the repeats' means differ
        contrast.py        # each condition against the control: per repeat, across repeats, cell-level; “Do the features differ between conditions?”
        _contrast_rows.py  # private: its per-repeat rows: each contrast's test, effect sizes and JCS draws, the sides the cell-level test pools
        contrast_text.py   # its words: the readings first, then a table per contrast and per draw size, each caveat once
        contrast_repeats.py  # across biological repeats: direction, per-repeat d, paired t raw and normalised, sign-flip
        repeats_verdict.py  # whether a difference is reproducible across repeats: the one rule, and the table of every feature and condition
        experiment_needs.py  # what the next experiment needs for each aim: fields, repeats, a precise mean, rare observations
        contrast_unpaired.py  # each condition against its own control when they come from different biological repeats (a declared unpaired design, Spec ADR 0017): Welch's t on the repeat means, its interval, its refusal codes
        unpaired_text.py     # the words of the unpaired test: “Do the features differ between conditions?”, its table, what was not tested and why, and the figure legend's sentences
        class_contrast.py  # classes of cells (a cell type, a marker state) compared inside each field that holds both, then averaged per repeat: the exploratory cell-level test and the paired t across repeats, each condition alone, the classes' shares
        _within_fields.py  # private: its arithmetic: the difference inside each field, the fields' weights, the test that shuffles classes inside each field
        contrast_across.py # the contrast table's secondary rows: each normalised to its own control, controls against the master raw
        across_text.py     # its words: "Compared across experiments", the two tables
        repeats_text.py    # its words: the across-repeat table and its notes
        contrast_cells.py  # the Plot&Stats cell-level test, raw and normalised, its balance check and balanced version
        _balanced.py       # private: the balanced test's arithmetic, every labelling at once by matrix products, from the same random keys
        _cell_chance.py    # private: the cell-level test's chance of p <= 0.05 without an effect, re-exported by contrast_cells
        _field_sums.py     # private: the field-level test's sums, fast and in two passes, with their error bounds (_null_counts)
        _cell_sums.py      # private: the cell-level test's centred sums, the observed and every shuffled |d| by one arithmetic
        cells_text.py      # its words: the balance line, the tables, the false-positive chance, the notes
        reading_text.py    # one verdict per condition, read from every test (confirmed, same direction, not significant, not tested, mixed, one repeat)
        _reading_cells.py  # private: the cell-level screen in a reading: the version trusted most, its chance without an effect, in words
        reagents_text.py   # whether independent reagents for one target agree (with a `target` column)
        repeat_plan.py     # planning the next experiment at the design the user ran: fields a side per repeat
        repeat_plan_text.py  # its words
        contrast_sampling.py  # “Did I image enough?” with a control: do the fields acquired resolve the difference per repeat?
        _fields_text.py  # private: the fields that would show a difference, in words (1 experiment of 2, 4 of 5)
        legend_text.py     # what to write in a figure legend for each plotted feature (n, unit, test, change, d, p)
        _experiments.py    # private: sub-experiments (conditions linked by shared repeats)
        _few_observations.py  # private: the repeats that rest on very few observations, said where the conditions are compared and in the plan
        _reach.py          # private: run a test only when the design lets its smallest p reach 0.05
        ranking.py         # which features separate the conditions: |d| ranking gated by p over whole technical repeats
        discovery.py       # the same question by the cell-level gate, the paired t on repeat means beside it
        _discovery_gate.py  # private: its cell-level gate: the candidates, the confirmed and the near-identical features
        _discovery_ranking.py  # private: its ranking, the features reproducible across repeats first, then the other candidates
        _whole_discovery.py  # private: feature_discovery when no repeat holds a condition and its control: over the whole table, exploratory (#793)
        _discovery_tests.py  # private: its tests per feature and condition, the features in worker processes (n_jobs)
        distribution.py    # beyond the mean: spread and 10/50/90% quantiles per repeat on field-balanced subsamples, tested across repeats
        whole_table.py     # the whole-table test: a table's centre shifted the same way in every repeat (leave-one-repeat-out projections, paired t corrected), a field-level permutation beside it
        trial_score.py     # one score per parameter-search trial: neighbour (default), energy or whole-table, within repeats; all pairs without a control; stated statuses, batch flagged
        trial_reference.py # the best trial of a search against chance: the best score over all trials under each within-repeat shuffle (whole wells), its p, NaN below MIN_ASSIGNMENTS
        _label_shuffles.py # private: the within-repeat label shuffles, their count, enumeration and tie rule, shared by whole_table and trial_reference
        _condition_similarity.py  # private: how far apart the conditions are over all the features: distance beyond chance, exploratory and reproducible p, the tree and its support
        _trial_methods.py  # private: its six scores per pair and repeat (ported from fiberfeatures draft PR #363)
        populations.py     # “Are there distinct groups of cells?”: groups of every cell pooled (HDBSCAN on a UMAP, none rejected; one_cloud: they may be pieces of one cloud)
        _population_rule.py  # private: the simplest feature rule that picks out a group (a depth-2 balanced tree, fitted on all cells), its procedure checked on held-out fields
        _units.py          # private: sides, units and the randomization test shared by contrast and ranking
        _screen_opening.py # private: the opening feature_discovery and feature_ranking share (checks, pairing, validation, groups)
        _field_means.py    # private: the field-level test's field means, exact where values cancel or span more than one scale holds (review bv, B2)
        _null_counts.py    # private: what the three |d| randomization tests share: zero spread, ties within 1e-12 + 1e-12 |d| (d units), (k + 1) / (B + 1)
        _groups.py         # private: the analysis groups and each comparison's two sides (one control, or (condition, control) pairs)
        unusual.py         # unusual (out-of-distribution) objects against a declared reference (unusual_objects)
        acquisition.py     # acquisition anomalies: fields far from their condition and repeat on the test scale, quality control
        clustering.py      # state clustering by FOV: are rare or unusual objects spread over the fields or clustered
        _outliers.py       # private: the distances and leave-one-group-out thresholds behind unusual_objects
        _common.py         # private: validation and group helpers shared by the sampling-unit checks
        _group_text.py     # private: groups in the report's text counted and merged by typed identity, labels written after (issue 284)
        _unit_text.py      # private: the Foundation's checks in words, short and full (variability, mean-precision rule, JCS spread)
        _state_text.py     # private: unusual objects and state clustering in words, short and full
    workflows/             # a new dataset in a few lines: report, optimise, benchmark, live
        __init__.py        # the subpackage's public names
        setup.py           # Setup: every scientific choice of the workflows, declared once
        _setup_parts.py    # private: the positive control, the default definition of new and the presets' checks, re-exported by setup
        _setup_checks.py   # private: the checks Setup.__post_init__ runs, in its order, with the messages the user reads
        _feature_space.py  # private: the Setup's feature tables: explainable ones by table, the weighted combined space, the centred view, the tables attached, the space of unusual observations
        _fingerprint_space.py  # private: a wide table's fingerprint on its first k principal components (k at most a fifth of the median judged group), or not assessable
        _whole_table.py    # private: the whole-table test in the report: the comparisons, the words in “Do the features differ between conditions?”, the page's block and CSV
        _effect_plan.py    # private: the words of the plan's “How many fields should I image next time?” on how many fields a side keep the readout's difference from the control (#81)
        _embedding_report.py  # private: the report of an embedding-only Setup (no readout): the tables alone, what needs named features said once
        _source.py         # private: the identity (digest) of the tables a Report or Plan was computed on, checked by html_report and document
        _results.py        # private: Report and Plan, the results of report and optimise, with their summaries (re-exported by retrospective)
        _contrasts.py      # private: one control or several: the contrast table, own controls, the pooled and figure controls
        _answers_json.py   # private: the guided session's answers as JSON, each condition with its type (a number, a date)
        _acquisition_gap.py  # private: several controls apart in intensity, said where the data and the comparisons are
        _acquisition_block.py  # private: the acquisition block of "What is in the dataset": anomalies and the gap, raw values
        _unusual_values.py   # private: the values biological unusualness reads, relative to each own control in its repeat
        _one_per_field.py    # private: one observation per field: the field questions on the rows, new judged across fields
        _sampling_unit.py    # private: the sampling unit of tables without a FOV table: the field, the column the Setup names, or each row (owner, 2026-12-23)
        _unit_names.py       # private: the finished text and page in the words of a sampling unit that is not a field of view (a well, a lane, a row)
        _pairing.py          # private: the workflows' tables paired by repeat group; without, the report runs what needs no pairing and says why, the planning workflows refuse (#617)
        _described.py        # private: `described_setup` (controls default to the description's references, a user override stated), the scan's described design, the confirmed targets for the contrast (MC-2)
        sampling_plan.py   # SamplingPlan, sampling_plan: the frozen plan of a live session, saved as JSON and run by live_session (#83)
        _said.py           # private: each section's answer, made once from the results (Report.said), for the page and the text report
        _flagged_fields.py  # private: the fields to look at and why, and those with a new kind
        # The text bank (section 12): report_text/*.toml, loaded by sampling_unit/_text_bank.py; whole reports as text in report_text/examples/*.md
        answers/           # private: one module per section: its question, its general text, what it assumes, its rules and every answer it can give (overview.py, images.py, fields.py, groups.py, conditions.py, enough.py, known.py, overall.py, plan.py, next_time.py, limits.py; compared.py: can a condition be compared; short.py: "In short"); `words.py` names what was measured (cell, nucleus, track, lane), `sections.py` is the page's order
        open_entry.py      # open_folder: the tables and the Setup of a folder of features, as the entry route opens them
        scan.py            # scan_design, DesignScan: the design and how it was loaded, before any analysis
        _scan_rules.py     # private: the scan's findings, the columns that would say more, the questions
        _scan_parts.py     # private: parts of the scan: the controls as declared, the feature tables by tag, planes, targets, observations per condition and repeat
        _scan_fields.py    # private: the scan's field columns (the FOV column added when absent, the groups with values and the declared group_cols)
        _scan_names.py     # private: conditions read by their names for undescribed tables: the control guess (never when the tables carry condition_id, #631), reagent groups (split out of scan)
        _scan_text.py      # private: the scan in sentences (DesignScan.summary)
        html_report.py     # html_report, zip_results: the report as one HTML page carrying every file; the folder zipped
        _html_page.py      # private: the page's frame: the sections shown, the sidebar, the texts carried, the page around the cards and its scripts
        _html_render.py    # private: the report's text as HTML, glossary term links, status chips
        _html_sections.py  # private: the page's order, titles, plain answers, what is not checked
        _file_names.py     # private: names that would overwrite each other in a folder given a counter (plots, the page's figures and CSVs)
        _html_static.py    # private: under each figure, its text for a figure legend and its static figure (PNG, PDF)
        _html_figures.py   # private: the feature figures as PNG/PDF, palette
        _html_maps.py      # private: the PCA/UMAP data and markup, a map per feature table and the combined one, with the neighbours line under each
        _html_map_spaces.py  # private: every feature space's map computed, the UMAPs beside each other in worker processes
        _html_map_sets.py  # private: one map's data: its points in drawing order, caption, axis titles, arrows and what rides on each point
        _html_map_highlight.py  # private: the maps' Highlight control: repeats, technical repeats, conditions or populations kept in view, the other points dimmed, its script
        _html_map_controls.py  # private: the maps' controls: colour by, search, the Normalised / Raw buttons and the method menu
        _html_map_script.py  # private: the script of the map: points drawn around, their conditions and groups
        _html_map_legend_script.py  # private: the script of the legend under the map, written again at each draw
        _html_map_merge.py  # private: the script that draws near observations of one condition as one dot on a large map
        _html_map_pack.py  # private: a large map's columns as small numbers in one compressed block, the script that reads them back, and what the map says of its dots
        _html_map_text.py  # private: the words around the maps: the comparison of the tables, the neighbours and centred notes, each table's share of an axis
        _html_methods.py   # private: the ranking of the sets of features, a graph for each score (tab "Ranking")
        _method_scores.py  # private: the scores of each set of features, those of a parameter search
        _html_plotly.py    # private: plotly.js (assets/) and the feature figures' data for it
        _html_plotly_script.py  # private: the script drawing the Plotly figures
        _html_style.py     # private: the page's style sheet (light/dark, drawer, lightbox)
        _html_card.py      # private: one card: title, sign, grey answer, help; the parts every card shares
        _html_choice.py    # private: the switch between the feature tables (all together, each one alone), the same in every section
        _html_answers.py   # private: the results on the page (ResultAnswers): one line per result, its repeats, curves and legend
        _html_curves.py    # private: the curve of the smallest difference seen against the fields
        _html_imaged.py    # private: the table of what was imaged, conditions by repeats
        _html_heatmap.py   # private: the heatmap of the differences, with the legend of the marks drawn, best first or clustered
        _html_whole.py     # private: the figure of each embedding against the control, whole and by channel where the columns name one
        _similarity.py     # private: how similar the conditions are over all the features (results["similarity"]), for the page and the text report
        _html_similar.py   # private: "Which conditions are more similar to each other?" under the maps, and the heatmap's clustered order
        _html_similar_script.py  # private: the script of these figures and of the heatmap
        _html_script.py    # private: the page's script (sort, tabs, downloads, lightbox, drawer)
        _html_tabs.py      # private: tabs (a list to search above 12), the tests by kind
        _normalised.py     # private: the values normalised to the control mean; a feature without a control mean is said not assessed, never stops the report
        _html_enough.py    # private: "Did I sample enough?" on the page: the summary, then one feature at a time
        _html_groups.py    # private: the table of the groups of observations
        _html_enough_targets.py  # private: the rare phenotype and the fingerprint in it, a line and a tab each
        _html_next.py      # private: "What to do next" after the answers that call for a look at the images, with its code
        _html_fields.py    # private: the tables of the fields to check and of the checks of the tables
        _html_pictures.py  # private: "What do the {many} behind a result look like?": pictures of real observations for the best-ranked features, their legend, list (CSV) and static figures; only when the images can be found
        _cell_images.py    # private: where the images and outlines of a feature output are (`entry.images`), read with preprocessing's readers; why there are no pictures; a changed file is never shown
        _cell_choice.py    # private: the written rule of which features, conditions and observations are shown
        _cell_pictures.py  # private: the pictures cut around each outline, one width and channel for a feature, one black and white in a repeat
        _html_plan.py      # private: "Plan the next experiment": what to optimise or watch for live, with the code filled in
        _html_plan_rarest.py  # private: the condition where a phenotype is rarest, and its share of fields there: what both plans count on
        _html_plan_repeats.py  # private: its difference from the control: the repeats each condition would need, as rows and a table
        _html_data.py      # private: each figure's and table's data as CSV, and the download links
        _html_drawings.py  # private: the page's figures and maps drawn side by side, in worker processes when the report has them
        _html_tests.py     # private: the tests in the Details of "Do the features differ between conditions?": the tests explained, then one table per test
        _html_across.py    # private: its table across repeats (with exactly 3 repeats, each repeat's change and the 95% t interval) and tests_across_repeats.csv
        _families.py       # private: the readout's tests take the feature discovery's p
        guided.py          # guide, Answers: load, scan, ask, save the answers (continue or start over), report through the entry's writer
        _guided_ask.py     # private: the guided session's questions and how each answer is read
        _guided_controls.py  # private: its control gate: one control, or several with their conditions, parents and master
        _guided_described.py  # private: guide(description=...): the description's default controls instead of the control questions, its target suggestions confirmed, edited or left (Enter leaves them; #631)
        _guided_runtime.py # private: its rough runtime of a report and its page (re-exported by guided)
        _guided_tables.py  # private: its other feature tables: asked for at load with a path and a name, checked, saved with their checksums
        entry.py           # run_folder: the entry on a feature output or any feature table (Spec ADR 0007 J2, E8, T1-T13): settings, structure checks, output, reuse or refusal, the guided report, the record
        plan_entry.py      # plan_folder: optimise on a feature output or a feature table in one call, with run_folder's settings; the fields to judge and the share held back asked for by name; one new folder of texts and tables
        _table_read.py     # private: the one reader of a CSV or TSV on every entry route (decision 33): header and row widths checked, identity columns as text (only an empty cell missing), other columns with pandas' missing tokens
        table_input.py     # check_table, load_table: a feature table from any brick (CSV, TSV, Parquet; [entry] settings: format, fovs, columns, group_cols, select), checked by check_tables (Spec ADR 0007 T2-T9, T11)
        _entry_input.py    # private: the entry's input (a feature output or a feature table, INPUT_MISSING), a table's record parts, its findings of preprocessing and report notes
        _entry_measured.py # private: what a feature output says was not measured (applicability rows, observations left out per field), read and said first in the report (#603)
        cli.py             # the `morphocoverage` console script: run, check, settings (ADR 0007 J2, R2)
        _entry_settings.py # private: the entry's declaration (defaults.toml + entry_settings.json), its settings and sources, the file to fill
        _entry_export.py   # private: a feature output read by its tables' structure (coverage/<set>/coverage.json, objects, fovs, tables), each file verified against run_manifest.json first; EXPORT_MISSING, EXPORT_MALFORMED
        _entry_inventory.py # private: the E5 inventory of the entry: every Setup field (a setting, made from settings, from the export, or fixed and refused as a setting), run_folder's parameters, the CLI flags
        _entry_record.py   # private: morphobricks_entry.json through preprocessing's record code: EntryResult with a table's check, reuse or refusal (RE10) with no resolver, a table's default output
        _snapshot.py       # private: one file read once, its SHA-256 and a handle on those very bytes (T9): what the entry, the guided session and a live folder read
        _entry_report.py   # private: write_report, the one writer of a report's files (scan, text, page, figures, the zip as an option) that run_folder and guide both call (owner decision 101)
        _report_zip.py     # private: zip_results, a report's folder as one zip
        __main__.py        # python -m morphocoverage.workflows: the guided session from a terminal
        _declaration.py    # private: the Setup's declaration in sentences, every preset printed
        _declaration_rare.py  # private: the rare phenotype's and the novelty rule's sentences of the declaration (split out of _declaration)
        retrospective.py   # report, optimise, document: the analyses in question order
        _report_beside.py  # private: the values a figure's statistics use, and the report's result beside a raw plot
        _report_steps.py   # private: steps of report and optimise: the overview, the positive control, the questions between conditions, the document, the replay's analyses
        _unpaired_answer.py  # private: the declared unpaired design in the report (Spec ADR 0017): its test, “Do the features differ between conditions?” opening with it, the evidence labels, its two CSVs and the page's table
        _unpaired_screen.py  # private: an unpaired design (no repeat holds a condition and its control) screened as unpaired tables are (owner, 2026-12-12)
        _unshared_repeats.py  # private: the conditions sharing no repeat with their control, in a paired design, compared on the observations as an exploratory screen of its own (owner, 2026-12-23)
        benchmarks.py      # benchmark, Family, default_families: the rule families at matched risk
        _document.py       # private: the assembled report of the workflows, its parts and settings
        _enough_features.py  # private: the light contrast of every feature, and the features in the order of the page
        _enough_targets.py   # private: the rare and fingerprint targets answered in "Did I sample enough?"
        _exploratory.py      # private: the analyses not yet validated (populations' enrichment, beyond the mean, covariance fingerprint, rare target, novelty), one "exploratory" line per section, report and page
        _distribution.py   # private: "Beyond the mean" in "Do the features differ between conditions?" (with a fingerprint)
        _rare_share.py     # private: the labelled rare state's share, compared like a feature
        _label_control.py  # private: the rare label as a positive control of the features (“Would I see a known effect?”)
        _populations.py    # private: “Are there distinct groups of cells?”, the populations and each condition's enrichment across repeats
        _no_measurement.py   # private: the one list of column names that are no measurement (identifiers, stage, patch geometry, positions in the image), read by the scan, the guided session and `features = "all"` (owner, 2026-12-25)
        _answers.py          # private: fills ResultAnswers from the contrasts and the whole-table shifts, one path for all data
        _result_answers.py   # private: ResultAnswers (report.results["answers"]), its columns and the name of its CSV
        _precision_now.py    # private: how precise each mean is now, and about how many fields its rule needs in all
        _before_compare.py   # private: the card "Check first": the findings of preprocessing a feature output passes on (`report_findings.json`), and no green answer on a condition they name (owner, 2026-12-25); said as not known without the file; the warning on pixel sizes beside the numbers they enter (`size_note`)
        _cells_per_field.py  # private: the line on the outlined cells per field of a condition far from its control's, in the answer to "Do the features differ between conditions?"; a description, no test (owner, 2026-12-25)
        _missing_features.py # private: the features missing for more than 1% of the observations measured in their table, left out of what reads every feature at once (`read_together`) and named; a named feature kept, its cost said (owner, 2026-12-22)
        _population_spaces.py # private: “Are there distinct groups of cells?” groups found in each feature space and merged by Jaccard index
        table_weights.py   # try_table_weights: the shares of the feature tables in "Combined" with the highest score `both` on these data, beside every other set tried; never changes the report's weights
        population_shares.py  # population_shares: each group's share per condition and repeat, the report's enrichment tests and a figure (#796)
        _population_tests.py  # private: “Are there distinct groups of cells?” enrichment tests across repeats
        _population_text_parts.py  # private: parts of “Are there distinct groups of cells?” text: how the groups were searched, the answer without a group, the conditions not compared, the assumptions
        _population_context.py  # private: “Are there distinct groups of cells?” groups against the conditions: mostly one condition, against the compared control, normalised values with several controls, rules on few values, ranking
        _population_rule_words.py  # private: a group's feature rule in words (fitted on all cells; its procedure checked on held-out fields)
        _rule_values.py     # private: a group's rule applied to the values it was fitted on (divided by their control's mean when they were): the share it labels, the code shown
        _result_influence.py  # private: the fields whose removal moves the result (the repeat means the paired test compares)
        figures.py         # plots: the readout and the best-ranked features, from a Setup
        live.py            # live_session; LiveFolder (files) and LiveTables (in memory)
        _manifest.py       # private: the live folder's files (write_fov, the manifest reader), re-exported by live
        _live_record.py    # private: what a live folder keeps of its answers: decisions.csv, sampling_plan.json, and the rules changed on the way
        _live_minimum.py   # private: the fields a live rule waits for before it may say "enough" (Setup.min_fovs)
        _live_rate.py      # private: what the 5% limit of the live rules means, and how often they stop too early, measured on simulated wells (EARLY: the one place of the number)
        _live_order.py     # private: the live session that runs the order check of each group's fields so far, and refuses at the start a deciding rule that counts cells or lacks a feature or a column
        _watched_rules.py  # private: the watched rules of a live session, judged apart: one that fails says "no answer" and never blocks those that decide
        _live_repeats.py   # private: the planned biological repeats of a live session: "enough in this well, repeat 1 of 3" until all are in, the answer for a whole repeat, the warning on pooled repeats
        _live_update.py    # private: LiveUpdate and its printing, re-exported by live
        _live_tables.py    # private: LiveTables, a live session fed from tables in memory, re-exported by live
        _read_rows.py      # private: LiveTables' rows already read: refused when a value the session judged was changed (#465), the last 5 million values compared at each update
        _live_watch.py     # private: when LiveFolder.watch stops: its arguments checked, a field's results ending its group
        _live_text.py      # private: the text of one live update (LiveUpdate.summary)
        notebook_steps.py  # the example notebook's steps that are not one workflow call: its boxes read, the positive control, the overview, the CSVs saved, the LIVE replay (S5)
        measurements.py    # any table with one row per unit and no field: measurement_tables, its figures, normalisation and comparison
        notebook_figures.py  # the example notebook's figures, built without pyplot (display only)
        _shared.py         # private: input checks, orders, rule replays on raw values, outcomes on normalised ones
        _shared_parts.py   # private: steps of the analyses in _shared: unusual observations and their clustering, the feature discovery and ranking
    strategies/
        __init__.py        # the exported strategies, estimators and policies
        base.py            # Estimator interface; SamplingStrategy = estimators + policies
        baselines.py       # fixed-FOV, fixed-area, generic-observation and object-count baselines
        scalar_precision.py  # JCB/Zweifach-style scalar precision baseline
        _scalar_precision_state.py  # private: its incremental path, per-FOV sufficient statistics for live sessions
        _averaging_cv.py   # private: its averaging-CV arithmetic (object and FOV units)
        _precision_steps.py  # private: its estimate's steps: why no estimate yet, the FOV unit's estimate, the cautions
        stabilization.py   # Marcotti et al.-style descriptor-stabilization baselines
        _descriptor_resamples.py  # private: the resample arithmetic of the descriptor spread
        jcb_planning.py    # JCB multi-sample planning from disjoint pilot samples
        fov_bootstrap.py   # FOV-bootstrap uncertainty of multivariate population summaries
        _fov_bootstrap_checks.py  # private: the checks of its settings and data
        _fov_resamples.py  # private: its resample arithmetic, every summary of every resample at once
        rare_planning.py   # binomial FOV-incidence planning for a RareTarget
        rare_incidence.py  # beta-binomial rare-state incidence risk with recurrence
        support_novelty.py # leave-one-FOV-out epsilon-support novelty: estimator and strategy
        novelty_null.py    # the definition of new's own null rate at a group's size (simulated, cached): "not informative" above 20%
        support_geometry.py  # its counting: which observations other FOVs support within epsilon
        incidence_coverage.py  # Chao-Jost incidence coverage and Chao2 on fixed labels

tests/
    scenarios.py           # constructed acquisitions for contract tests (section 9)
    contract_registry.py   # every packaged strategy, metric and transform under contract
    test_contracts.py      # section 9 scenarios: contracts every strategy and the framework pass
    test_contracts_*.py    # outcome-metric, transform and incremental contracts
    test_guards.py         # one guard per recurring bug class, package-wide (section 12)
    test_function_guards.py  # the function index is current and its ratchets only tighten (section 12)
    test_function_tools.py   # the audit tools themselves (tools/) on planted sources
    test_duplicates_tool.py  # tools/duplicates.py, jscpd_review.py and layers.py on planted code in a temporary tree
    test_<module>.py       # unit tests per module or strategy family
    _helpers_*.py          # builders shared by several test modules; a test module never imports another
    test_human_errors.py   # the mistakes people make with the tables, and the message each gives
    test_crick_idr.py      # real-data integrity and end-to-end tests
    test_morphobricks_tables.py  # a fiberfeatures table as written: read as it is, geometry not offered, typos refused
    test_unshared_repeats.py  # a condition sharing no repeat with its control in a paired design: its exploratory screen, apart from the other tests
    test_undeclared_conditions.py  # with several controls, a condition under none of them is said not compared, in the report and on its page
    test_made_up_patches.py  # the made-up patch table and its FOV table, by the command line, to the report
    spec_fixtures/         # MorphoBricks-Spec test material, a byte-exact copy pinned in PIN.toml (the Spec's tools/vendor.py; never edited here)
    test_spec_pin.py       # the Spec's brick-template pin test, copied as it is: the copy hashes to PIN.toml
    morphofeature_exports/ # golden MorphoFeature exports of Spec fixtures v03, v10, v27, v30, v33, each with its provenance.json (README.md)
    test_morphofeature_exports.py  # those exports read, validated and paired by the described repeat groups
    fiberfeatures_exports/ # tables fiberfeatures wrote for drawn images, with their provenance.json (README.md)
    test_fiberfeatures_exports.py  # that output checked and reported by the command line, against numbers worked out by hand (T13)
    test_parallel.py       # n_jobs > 1 gives the results of n_jobs = 1
    test_progress.py       # the lines a long run writes on the error output, and nowhere else
    test_docs.py           # the documentation's examples run and print what they say
    test_notebooks.py      # example notebooks compile, import existing names, carry no outputs
    test_notebook_route.py  # the example notebook, run on tests/notebook_tables, writes the files of the same calls from Python (ADR 0014 S6, G10)
    test_notebook_steps.py  # the notebook's steps and figures on small tables
    conftest.py            # one BLAS thread per test process; the module fixtures several test modules share

tools/                     # the code audits: ast only, import nothing from the package, same result on every Python version
    audit.py               # the command line: regenerates the index and the duplicate list; --tighten, --accept, --rename, --check-against, --fallbacks, --find
    function_index.py      # the function index (module, class and function rows) and the metrics (lines, complexity, arguments)
    callgraph.py           # calls and called_by, resolved through each module's imports and self./cls.
    fallbacks.py           # the silent-fallback detector and its `# fallback: <reason>` markers
    ratchet.py             # the function baselines: only tighten, a new entry needs a reason, compared with the merge base (--check-against, section 13)
    search.py              # --find: the index searched by names, docstrings and synonyms (an embedding model when installed)
    duplicates.py          # identical function bodies (the tier the guard tests fail on) and structural clones, repeated module constants (report-only): docs/common/function_duplicates.json
    jscpd_review.py        # on demand, never in CI: jscpd 5.4.1 token, AST and semantic passes propose duplicate pairs for review
    layers.py              # the import layers and their rule (docs/developer/common/architecture.md#import-layers), runtime cycles and deferred back-edges, from ast alone
    naming.py              # the naming rule (below), read from the tracked paths alone; part of --check-against
    baselines/             # the ratchets: lines, complexity, arguments, no_docstring, fallbacks (unmarked); accepted.json (each admitted entry with its
                           # reason and date), renames.json (moves with edits); duplicates.json (accepted identical groups with a reason),
                           # duplicates_reviewed.json (reviewed jscpd pairs and verdicts), layers.json (recorded edges with a reason)
    gates/                 # MorphoBricks-Spec ADR 0014's shared gates (G1-G10) and code_rules.py: a pinned copy (tools/gates.PIN, checked by
                           # tests/test_gates_pin.py), never edited here; a fix goes to the Spec, then the brick re-pins
    gates_register.toml    # the gates' register: canonical math and constants (G3, G6), primitive homes (G4), the wrapper, routes and refusals (G10)
    suite_parts.py         # the whole suite split over GitHub's 4 machines, shared out by how long the test files take, and their reports joined
    gates_baseline.json    # the gates' known exceptions (G2), only shrink: `python tools/gates/gates.py --lower-baseline`; CI compares it with the base

data/
    crick_idr/             # Crick/IDR feature tables (idr0028 development, idr0139 held out), their analyses and results
    lab/                   # the lab's datasets as MorphoBricks tables: card.toml, DATASET.md, convert.py, NOTICE per
                           # dataset; run_lab.py runs the report, FINDINGS.md logs each run (rules in data/lab/README.md:
                           # only pinned public or owner-released sources, never a manuscript)
    morphobricks/          # small tables as the other MorphoBricks tools write them (fiberfeatures_patches.csv), with provenance, and a made-up one with its FOV table (make_made_up.py)
    reference/             # the reference check (README.md): reference.py runs every committed analysis (jobs.txt) on a
                           # commit or the working tree, outputs outside the repository, and compares two runs
                           # file for file, the run's stamps removed (reference_compare.py); reference_job.py, one job
    simulations/           # simulations behind the report's tests and labels (test_choice.py, unbalanced.py,
                           # unusual_calibration.py, whole_table.py, beyond_the_mean.py, unpaired_welch.py, shapes.py,
                           # group_repeatability.py, group_free.py, false_islands.py: umap-learn's two layouts, label_errors.py: wrong labels and the rare-state rules, tissue.py,
                           # cell_chance.py: the cell-level test's chance without an effect,
                           # does_the_advice_hold.py: the report's advice followed, against the truth) and results;
                           # decisions/: the benchmark fixed before its runs (docs/common/validation.md, owner 2026-10-06)
                           # and its results (decisions/results/README.md)
    synthetic/             # a constructed end-to-end dataset with known answers (make_synthetic.py, expected.json)
    scenarios/             # one small dataset per kind of input (tables, controls, normalisation, unit, wells,
                           # targets; edge designs; user mistakes) with the truth (make_scenarios.py, README.md)

docs/                      # Spec ADR 0016: usage.md, the entry guide; advanced/ and developer/, the detailed pages
    usage.md               # How to use MorphoCoverage: install, inputs, the first analysis (tested by tests/test_usage.py)
    advanced/              # README.md: the documentation map, the three workflows and a reading order;
                           # workflow.md (the entry, its command line and settings; development) and
                           # how-it-works.md (the questions, modes, boundary, status), moved from the README
        report/            # REPORT: running_a_report.md, questions.md (R1-R8 in page order), did_i_image_enough.md,
                           # conditions.md (“Do the features differ between conditions?” tests, several controls), figures.md, feature_tables_and_maps.md,
                           # integrity.md, objects_or_fields.md
        optimise/          # OPTIMISE: optimise.md (P1-P10, held-back outcomes), benchmarking.md, sampling_objectives.md
        live/              # LIVE: live_session.md (O1-O9), stopping_rules.md, online_acquisition.md
        common/            # what_happens.md, glossary.md (from report_text/glossary.toml), project_aim.md,
                           # scientific_contract.md, morphobricks_fov_contract.md (a stub: moved to MorphoFeature)
    developer/             # common/ (architecture.md; roadmap.md, a stub: moved to MorphoFeature; open_work.md);
                           # audit/, proposals/, preliminary_findings.md: records, kept as written
    common/                # the pages the package's own messages name, so they stay here: data_format.md,
                           # setup.md, validation.md (the benchmark fixed before its runs); function_index.jsonl
                           # and function_duplicates.json (written by tools/audit.py)

`tests/test_contracts.py` checks that every module under `src/morphocoverage/` is listed above, as it checks section 9's scenarios. A new strategy family goes in its own module under `strategies/` (section 20). Future modules should be added only when the corresponding behavior is implemented and tested. Do not pre-create a `novelty`, `coverage`, or estimator architecture that implicitly selects a scientific solution before comparative validation. Data-preparation scripts live next to their data, not in the package.

**Naming rule** (owner, 2026-10-13, roadmap ENG-4): a file or directory is named for what it holds, never for the audit, review, pull request, issue, plan phase, date or pass that made it. A test goes in the test file of the module it tests, and its docstring says what it guards against, not where the finding came from; a record of an audit goes in `docs/developer/audit/README.md`, its findings in a GitHub issue. `tools/naming.py` checks every tracked path, and `python tools/audit.py --check-against <base>` fails on a new one. The names that carry the words by design are listed in it: `tools/audit.py`, `tools/jscpd_review.py`, `tools/baselines/duplicates_reviewed.json` and the directory `docs/developer/audit/`.

## 8. Development sequence

Do not skip directly to a polished `analyze()` API.

1. Strict linked FOV/observation input contracts and validation.
2. Define explicit sampling objectives: population representation, rare-phenotype discovery, and balanced sampling.
3. Build one modular strategy interface and one canonical result/provenance contract.
4. Build leakage-safe sequential evaluation for deeply sampled real acquisitions.
5. Reproduce simple/current-practice baselines, including fixed cells/FOVs and the scoped scalar cell-averaging problem.
6. Implement substantially different strategy families behind the same interface.
7. Benchmark candidates on deeply sampled real datasets using strategy-independent scientific and computational criteria.
8. Add targeted counterexamples and regression fixtures when real-data failures reveal them.
9. Select a default estimator or decision rule only if evidence supports one.
10. Validate continue/stop decisions prospectively before considering targeted smart-microscopy acquisition.

**Release sequencing (owner, 2026-10-24):** this development sequence is a scientific dependency order,
not a rule that operational LIVE must precede an offline release. V1 ships stable, usable
REPORT/OPTIMISE with scientifically validated claims, end-to-end MorphoBricks tables and
locked statistics; methods not yet validated remain visibly exploratory or unavailable.
V1 also adds native Plotly highlight and typed lasso-selection export, without an
image viewer dependency. V1 also consumes DINO embeddings offline from
MorphoEmbed, the MorphoBricks model-feature brick and an optional plugin of
MorphoFeature (roadmap INTEG-3, moved from V1.5 by DEC-22). V1.5 studies
large-image spatial coverage and low-resolution scout -> high-resolution FOV
selection, and a reusable phenotype explorer in the MorphoBricks application. PhenoMe is a source of
interface ideas, not a mandatory dependency; optional interoperability needs
a demonstrated use case and verified provenance. V2 adds prospectively tested when/where
recommendations and separately controlled microscope adapters. The original milestone IDs
stay in [the roadmap](https://github.com/CellMigrationLab/MorphoFeature/blob/main/docs/developer/morphobricks-roadmap.md); M4/AUD-4 are V2 gates, not V1 blockers.
MorphoCoverage consumes externally extracted features and spatial tables; image storage,
patch extraction and physical microscope control remain outside its core.
The shared explorer consumes read-only precomputed coordinates and canonical typed
observation/FOV identities, resolves source images/patches outside this package, and
must not refit scientific models, alter statistical decisions, infer independence
from cell counts, or silently collapse missing/failed FOVs. Keep normal standalone
REPORT independent of PhenoMe, image I/O, Torch and browser services. A feature-table
quickstart must never infer an unobserved FOV or biological repeat silently.

The schedule is [the MorphoBricks roadmap](https://github.com/CellMigrationLab/MorphoFeature/blob/main/docs/developer/morphobricks-roadmap.md) (MorphoFeature `docs/developer/morphobricks-roadmap.md`). Its decisions, taken by the owner on 2026-10-13 (DEC-n are the roadmap's ids):

- DEC-1, DEC-21: the benchmark app lives in its own private repository, `guijacquemet/MorphoCoverage-Benchmark`, where GitHub Actions run; its builds read this repository with a read-only token stored as an Actions secret. This repository keeps the local gate of section 13 beside its own Actions, which run a subset (section 13).
- DEC-2: the ECM tables are development data.
- DEC-3: the audit history gains a paragraph per later audit and a table of renamed test files; its earlier paragraphs stay as written.
- DEC-4: the deep held-out acquisition (DS-1) follows the roadmap's DATA-2 specification.
- DEC-5: VP4's estimand becomes the mean over the wells that could have been sampled, not the wells imaged (a deviation in the protocol).
- DEC-6: the benchmark is not a registered study. It is fixed before its confirmatory runs to decide empirically what to implement; it is not deposited, and nothing calls it a pre-registration.
- DEC-7: the confirmatory runs run on the owner's multi-core computer.
- DEC-8: VP9's claim is decided after VP1 to VP5.
- DEC-9: CellPatcher's technical-repeat PR #9 is not merged yet; the upstream FOV work proceeds without it.
- DEC-10, DEC-14: versions follow SemVer 0.x, stable from 1.0, tagged `vX.Y.Z`. The MorphoBricks installer pip-installs each module from its git tag until 1.0, from PyPI after.
- DEC-11: how LIVE reaches the microscope is decided after M4; the prospective pilot uses `live_session` over a `LiveFolder` from a notebook.
- DEC-12: another lab member runs the external audits of OPTIMISE P2 and P6.
- DEC-13: the multi-group outcome contract is specified after M1.
- DEC-15: the repositories become public at paper submission.
- DEC-16: the sampling-frame contract comes later; LIVE-6 is not scheduled.
- DEC-17: napari, Fiji, QuPath and the command line, through LabConstrictor's Tools bridge, are supported usage contexts (section 18).
- DEC-18: each shipping PR of a benchmark winner gets an independent AI adversarial review beside the owner's check.
- DEC-19: the cost-model inputs are given by the user for each experiment; the package has no defaults.
- DEC-20 (superseded release timing, owner 2026-10-24): release 1.0 holds validated offline REPORT/OPTIMISE, minimal one-call and no-code user workflows, MorphoBricks end-to-end reporting and the core statistics/figure benchmarks. LIVE, M4, AUD-4, BRICK-6 and microscope control move to V2; V1.5 introduces spatial/multiscale offline planning. Exploratory analyses are labelled, never authoritative stopping claims. The planned removal of the `repeat` alias remains subject to compatibility tests.
- DEC-22 (owner, 2026-10-26): MorphoFeature's V1 is offline batch extraction with classical providers and DINO embeddings (its decision ledger, D18), so the roadmap's INTEG-3, consuming those embeddings offline, moves into V1; LIVE stays in V2.

## 9. Validation philosophy and required contract tests

Deeply sampled real microscopy datasets are the primary scientific benchmark. Constructed or synthetic data are supporting tools for unit tests, explicit counterexamples, and regression tests after a failure mode is identified; they are not the main evidence that a strategy works.

Constructed data are still required for **contract tests**: acquisitions whose structure is known by construction, used to prove that the framework and every strategy handle that structure correctly. The scenarios below are implemented in `tests/scenarios.py` and exercised by `tests/test_contracts.py` (with `test_contracts_*.py` for metrics, transforms and incremental updates; what is under contract is listed in `tests/contract_registry.py`). Each backticked id must have either a fixture or a named framework contract; `test_agents_section_9_matches_contract_tests` fails if this list and the tests drift apart.

Required scenarios:

- homogeneous phenotype distribution: `homogeneous`;
- clearly separated multimodal phenotypes: `multimodal`;
- rare states at controlled prevalence, e.g. 10%, 1%, 0.1%: `rare_prevalence_10pct`, `rare_prevalence_1pct`, `rare_prevalence_0p1pct`;
- identical rare-state prevalence distributed uniformly versus clustered into few FOVs: `rare_uniform`, `rare_clustered`;
- unequal numbers of observations per FOV: `unequal_objects_per_fov`;
- acquired FOVs with zero detected objects: `zero_object_fovs`;
- unequal physical FOV area when area metadata are available: `unequal_fov_area`;
- correlation between neighbouring FOVs: `neighbour_correlation`;
- direct comparison against fixed-cell, fixed-FOV, and scalar-precision baselines: `baseline_comparison`;
- duplicated objects within an existing FOV versus acquisition of new FOVs: `duplicated_objects`;
- optional condition/repeat groups kept independent: `condition_repeat_groups`;
- technical/batch shifts: `batch_shift`;
- deterministic results under a fixed seed: `deterministic_under_seed`;
- no future-FOV leakage in prospective estimators: `no_future_fov_leakage`.

Rules for these tests:

- Every fixture must also have a test proving it has the property it claims (exact prevalence, FOV incidence, separation, correlation, shift), so contracts are never checked against hollow data.
- Every strategy added to the package must be added to `STRATEGIES_UNDER_CONTRACT` in `tests/contract_registry.py`. It then has to pass, on every scenario: counts that match the acquisition record, determinism, and group independence. Framework-level contracts (whole-FOV reveal in acquisition order, no future-FOV leakage, explicit features only, zero-observation FOVs counted as effort) apply to all strategies automatically.
- An estimator that supports incremental updates (`Estimator.start`) must give, at every step and on every scenario, the same evidence and decisions under `incremental=True` replay as under full recomputation, to floating-point rounding. The incremental-equivalence contract in `tests/test_contracts_incremental.py` runs this for every strategy in `STRATEGIES_UNDER_CONTRACT`.
- Every group-local outcome metric added to the package must be added to `METRICS_UNDER_CONTRACT`. It has to return a finite float or None (never NaN), be deterministic, leave its inputs unchanged, and depend only on the full acquisition and the stop prefix, never on which strategy stopped.
- Future multi-group biological-fidelity outcomes require a **separate contract registry and contract-test module** rather than being silently added to `METRICS_UNDER_CONTRACT`. Those contracts must verify determinism, invariance to strategy identity at matched stop prefixes, preservation of the declared biological-repeat unit, no mutation of inputs, and strict retrospective-only use. Until that registry exists, multi-group outcomes remain proposal/benchmark design work rather than packaged metrics. The one exception is `retrospective.effect_preservation` (owner, 2026-10-05): a standalone retrospective analysis of one feature's per-repeat difference from the control at k fields a side, judged on held-back fields, not an outcome metric; the optimise workflow runs it beside each well's own targets (`workflows/_effect_plan.py`, #81), and no stopping rule and no report reads it.
- Every feature transform added to the package must be added to `TRANSFORMS_UNDER_CONTRACT`. Its fitted state and output at step k must not change when FOVs acquired after step k are altered, and its fitted state must be JSON-serializable provenance.
- Contract tests check correct handling, not scientific performance. Whether a strategy stops early enough, or detects the clustered rare state, is a benchmarking result on real data. Such expectations must not be encoded as contract tests that force a strategy to "win".
- `baseline_comparison` covers the fixed-cell, fixed-FOV, fixed-area (`FixedAreaStrategy`), JCB-style scalar-precision (`ScalarPrecisionStrategy`, and the multi-sample `PlannedObjectCountStrategy`) and Marcotti-style descriptor-stabilization (`DescriptorPlateauStrategy`, `DescriptorSpreadStrategy`) baselines. Any new current-practice baseline must be added to it.

A high line-coverage percentage is not a substitute for these behavior tests or for scientific validation on real acquisitions.

**Held-out data.** A dataset stops being held out for a choice once its results influence that choice; from then on it is development data for that choice. Held-out data are registered in a `BenchmarkRegistry` and their digests locked before anyone reads them, and development work and audits never read them (roadmap, DATA-4).

idr0139, registered held out on 2026-09-25 (`data/crick_idr/datasets.py`), was read during development before this rule, so its status is given per choice:

| Choice | idr0139 for it |
| --- | --- |
| the presets, the definitions of new and the settings of the locked benchmark, all chosen on idr0028 | held out: scored as transfer only (`docs/developer/preliminary_findings.md`, entries 7 and 8) |
| the minimum of fields with objects of `sampling_unit.object_rule_check` (`min_fields`, 5 since audit 10), set with idr0139's wells of 4 fields in view, `min_fields=2` kept to reproduce entry 9 (`object_rules.py`, `docs/advanced/report/objects_or_fields.md`) | not held out |
| the exact integrity checks, built with idr0139's tables among their negative controls (`docs/advanced/report/integrity.md`) | not held out |

## 10. JCB comparison rules

The 2024 JCB "how many cells to average" framework is an important benchmark, not an opponent to caricature.

Any implementation comparing against it must:

1. state the scalar parameter being estimated;
2. reproduce the intended cell-averaging precision problem faithfully;
3. state whether spatial-uniformity assumptions hold;
4. compare scalar precision against held-out-FOV phenotypic outcomes;
5. report regimes where the JCB-style criterion is sufficient;
6. avoid language implying the JCB method is wrong simply because it answers a narrower question.

The strongest intended result is a **regime map**:
- when cell-number guidance is sufficient;
- when fixed-FOV guidance is sufficient;
- when richer FOV-aware sampling materially improves decisions.

## 11. Smart microscopy rules

The first prospective question is:

> Should another representative FOV be acquired?

Prospective deployment uses `OnlineSession.add_fov(observations, fov_metadata)`. The session receives exactly one newly acquired spatial position at a time and must never require identifiers, metadata, or phenotype values for future FOVs. The first FOV fixes the automatically resolved FOV identifier and grouping contract for that session; later FOVs may not silently change it. Online and retrospective replay must use the same estimators and policies; incremental estimators must remain equivalent to full recomputation.

Only after representative continue/stop is validated should the package support:

> Where should the microscope image next?

If acquisition becomes targeted, do not treat targeted FOVs as an unbiased population sample. Use representative/sentinel FOVs, explicit sampling probabilities, or another validated design.

## 12. Coding standards

- PEP 8 style.
- 4-space indentation.
- Descriptive names.
- Type hints on every function, private helpers included (decided 2026-09-26; the whole package meets it).
- Docstrings on public modules/functions/classes.
- No module above 600 lines: split a growing module along its natural seam (computation and wording, geometry and decision), re-exporting the public names so callers do not change.
- Statistics shared by several analyses live once, in `morphocoverage.statistics`, and are reused rather than re-derived.
- The bug classes the audits kept finding are guarded package-wide by `tests/test_guards.py`, so write new code through the shared helpers: percentages and declared rates through `_wording` (`percent`, `rate`), count and number checks through `_checks`, FOV and group identity only through `metadata`'s resolvers, group lookups by `_seeds.group_key` (never the 32-bit `group_identity`, which only seeds), and every new interval with a coverage test. The live session must give the replay's result at every step of every contract scenario, and `check_tables` must accept exactly what the validator accepts.
- Comments explain scientific assumptions or non-obvious reasoning.
- Search before writing a helper: `python tools/audit.py --find "robust scale"` ranks the package's modules, classes and functions by name, docstring and synonyms (BH, FDR, MAD, SD, CI, ...). Reuse what it finds, or say why it does not fit.
- `docs/common/function_index.jsonl` lists every module, class and function (kind, decorators, signature, the first line of its docstring, lines, complexity, arguments, resolved `calls` and `called_by`, body hash; no line numbers): regenerate it with `python tools/audit.py` after changing code, since `tests/test_function_guards.py` fails when it is stale. The same test keeps ratchets that only tighten: no function over 60 lines (counted after the docstring), complexity 15 (counted like ruff `C901`) or 8 named arguments beyond `tools/baselines/`, no public function without a docstring, no unmarked silent fallback, identical function body (parameters and local names aside), import across a layer (the rules: [architecture](docs/developer/common/architecture.md#import-layers)) or deferred import closing a cycle that is not already recorded, and no runtime import cycle at all. New code meets the limits. Record a fix with `python tools/audit.py --tighten` (it lowers and drops entries, never adds); a new or larger function entry needs `--accept KIND:module:name --reason "..."`, which records the reason in `accepted.json`, an identical group that stays `python tools/duplicates.py --accept HASH --reason ...`, and `python tools/audit.py --check-against <base>` fails on any other growth against the base branch (run on every pull request by the gate of section 13). A function moved unchanged keeps its entry; one moved and edited needs `--rename OLD NEW --reason "..."`. The limits themselves are pinned by the test.
- A deliberate silent fallback (an `except` that does not raise, `errors="ignore"`, `contextlib.suppress`, `np.errstate(...="ignore")`, `warnings.simplefilter("ignore")`) carries its reason on its line or the line above: `# fallback: <reason>`. Unmarked ones fail the guard; `python tools/audit.py --fallbacks` lists them all.
- Duplicates the AST guard cannot see (statements reordered, a helper inlined, one idea written twice) are found on demand, never in CI: after adding or moving several functions, and before an audit, run `python tools/jscpd_review.py` (jscpd 5.4.1 via `npx`; the semantic pass needs the local model, downloaded once with `npx -y jscpd@5.4.1 --semantic-download`, and takes about half an hour). It writes the pairs not yet reviewed to `build/duplicate_candidates.json`; check each pair function by function and record the verdict with `python tools/jscpd_review.py --record A B --source jscpd-ast --verdict merged|helper|overlap-kept|intentional --reason ...` into `tools/baselines/duplicates_reviewed.json`, so later runs report only new pairs (owner, 2026-10-12).
- Prefer specific exception types and actionable error messages.
- Do not perform unrelated refactors, dependency upgrades, API renames, or formatting sweeps.

### The text bank (owner, 29 December 2026)

The sentences of the report live in `src/morphocoverage/report_text/`, one TOML file for each section, not in Python (`tests.toml`, `sampling.toml` and `feature_legend.toml` serve the `sampling_unit/*_text.py` modules, `sufficiency.toml`, `replay.toml`, `report.toml` and others the text report). The aim is less code, and text that a person or an agent can read and judge directly.

- **To change a sentence**, edit its TOML file, then run `python tools/report_examples.py`. To find it, search the folder for its words.
- **Python only chooses** which sentence is shown (`workflows/answers/`, `section("overall").answers["pairs"]`). A new sentence goes into the bank; short labels of a few words may stay in Python.
- **To find text that is still in Python**, run `python tools/text_outside_bank.py` (with a name, it prints the sentences of those modules). Docstrings, errors, warnings and code examples are left out. The number of each module can only fall: `tests/test_text_outside_bank.py`, and `--tighten` after moving some.
- **The loader:** `section(name)` of `sampling_unit/_text_bank.py`. The core modules and those `_text_bank` imports for its rules use `section` of `_report_text.py` instead (no import cycle) and give every place themselves, those in capitals included.
- **Places in braces:** in capitals, a number of the rules (`{MIN_REPEATS}`), filled by `RULES` in `sampling_unit/_text_bank.py`, never typed by hand; in lower case, what the caller or the data give (`{many}`: cells, nuclei, lanes).
- **To judge the text, read `report_text/examples/*.md`:** whole reports of made-up data (six repeats, two repeats, a blot) with every sentence filled in and in its place, figure legends included. Compare those with published legends. Never edit the examples by hand: `tests/test_report_examples.py` checks them against the pages.
- **Style:** say what is shown, how to read it and what is assumed; do not interpret the result of a case. Short, plain sentences. A new meaning in statistics, cells or repeats needs the owner.

## 13. Verification

For substantive code changes, when the environment permits:

```bash
pytest
python -m ruff check src tests data
python -m ruff format --check src tests data
```

The whole suite runs locally before every push.

**The local gate.** GitHub Actions run on this repository again (every `tests` run on a pull request has passed since 2026-11-03; checked 2026-11-30, #660). `.github/workflows/tests.yml` runs on each pull request, a documentation-only one included, and on each push to `main` (a merge; #638): lint, formatting, the install and import, the guard tests, `tools/audit.py --check-against` the base, the ADR 0014 gates and the test files of every `[[routes]]` and `[[refusals]]` row of `tools/gates_register.toml` with the entry's tests (pyarrow installed), whose JUnit report `gates.py --test-report` reads (G1), in the job `notebooks` beside `check`, the example notebooks (G9), and, in the job `windows`, the snapshot and entry tests and one `morphocoverage check` and `morphocoverage run` on Windows with Python 3.14: a pull request is green when all are; the whole suite runs, split over 4 machines (`tools/suite_parts.py`), only weekly (Mondays) and on demand (`gh workflow run tests.yml --ref <branch>`), and `spec-freshness.yml` weekly. Since no pull request runs the whole suite on GitHub, every pull request description still pastes the output of

```bash
pytest -n 0 tests/test_guards.py tests/test_function_guards.py tests/test_function_tools.py
python tools/audit.py --check-against <base>
```

run on the pull request's last commit, `<base>` being its base branch (for example `origin/main`), and, before merge, the result of the whole suite (`pytest`: passed, failed, xfailed). A documentation-only pull request runs the gate too.

Beside the gate, a change that must not change behaviour (a refactor, a clean-up, a move) and an audit run the reference check of [`data/reference`](data/reference/README.md): every committed analysis on main and on the change, outputs outside the repository, compared file for file (`python data/reference/reference.py compare`); 0 differences is the proof, and a change that alters outputs on purpose lists them with it. Its README gives the run time of the whole committed tier and the subsets (`--only`, `--skip`).

**The Spec pin.** `tests/spec_fixtures` is MorphoBricks-Spec's test material at the commit its `PIN.toml` names, re-pinned only with the Spec's `tools/vendor.py` in a reviewed pull request (the Spec's `docs/vendoring.md`); `tests/test_spec_pin.py` checks the copy offline, the `spec-pin` job of `tests.yml` runs `vendor.py --check` against the Spec, and `.github/workflows/spec-freshness.yml` opens an issue each week when the pin is behind Spec main (it never blocks).

When Actions run, `.github/workflows/tests.yml` checks a pull request for lint, formatting, the install, the import, the same guard tests, the baseline check (`--check-against HEAD^1`), the ADR 0014 gates and their registered route tests (`gates.py --test-report`), whatever it changes, and a push to `main` for the same but the comparisons with a base; the whole suite runs on demand from the Actions tab and weekly on Mondays at 04:11 UTC (owner 2026-10-05; guards owner 2026-10-12; weekly run owner 2026-11-12, when the repository was private and its Actions minutes billed).

Never claim a command passed unless it actually ran successfully.

For estimator changes, ordinary unit tests are insufficient: report which synthetic scientific scenarios were exercised and what behavior was expected.

## 14. Working with AI coding agents

AI agents should work through narrowly scoped branches/PRs.

Recommended workflow:

1. Builder reads this file and implements one issue-sized change.
2. Builder runs tests/lint and documents scientific assumptions.
3. A separate reviewer is asked to find a counterexample or dataset where the implementation gives a misleading result.
4. Any discovered failure becomes a regression test before acceptance.

Do not let two agents independently expand the architecture in parallel without a shared issue/specification.

When reviewing statistical code, explicitly ask:

> Can you construct a dataset on which this implementation gives a misleading answer while all current tests still pass?

## 15. When to ask before acting

Ask the user before:

- changing the meaning of FOV or another sampling unit;
- changing required input/output contracts;
- changing a public API after release/use, or anything in `__init__.py` that changes `__all__`;
- changing an output format or the shared CSV columns, or making a change that requires updates in other MorphoBricks repos;
- adding a required heavy dependency;
- selecting or replacing the default scientific estimator;
- changing behavior that materially affects scientific interpretation;
- adding image-processing/model-extraction responsibilities to this repo;
- performing destructive or difficult-to-reverse Git operations.

Do not ask before:

- adding tests;
- improving error messages;
- adding docstrings/comments;
- fixing clear private implementation bugs;
- running tests/lint;
- making small internal changes explicitly required by the current task.

## 16. Completion report

For substantive work, report briefly:

- what changed;
- what scientific behavior changed, if any;
- which tests/validation actually ran;
- assumptions and known limitations;
- unresolved scientific questions that should block broader claims.

## 17. Sampling objectives, MorphoBricks defaults, and benchmarking

The sampling objective is separate from the mathematical strategy. Its components are the targets the microscopist declares: the population summary, the phenotypic fingerprint (the `distribution` component) and the rare phenotype with an explicit user target. The objectives are `population`, `distribution`, `rare_discovery`, `phenotype` (summary and fingerprint), `balanced` (summary and rare), `distribution_rare` (fingerprint and rare: a Setup with no readout declaring both, owner 2026-10-06) and `all`. A rule with no evidence about a required component is `unsupported` for the objective and never `stop`; its own verdict is `StrategyResult.rule_decision`, which self-assessments, replays and calibrations read (`docs/advanced/optimise/sampling_objectives.md`).

MorphoBricks metadata handling is centralized. When available, condition, biological_repeat and technical_repeat are kept as independent analysis groups by default and always remain part of FOV identity, even when pooling; `position_id` is preferred as the spatial FOV identifier and `image_file` is only a fallback when one file equals one position; shared metadata columns such as mask_file and patch_file are preserved as metadata rather than phenotype features. Intentional pooling requires an explicit empty group list or another explicit grouping choice.

Strategies must not reimplement condition/repeat splitting. Each core prospective strategy receives one resolved analysis group at a time, and every result records its group identity, parameters, objective, FOV count, observation count/unit, and measured runtime. Methods that require several groups belong in an explicit planning/comparator layer (as with JCB multi-sample planning), not inside a normal group-local estimator. Retrospective benchmark outcomes may compare groups when the purpose is to test whether a stopping rule preserves the biological analysis. This scope expansion is deliberate: it changes the repository contract so that biological-condition comparisons are permitted **only** as retrospective benchmark outcomes or explicit planning comparators, never as hidden inputs to ordinary prospective estimators.

Scientific and computational benchmarking are separate dimensions. Runtime is first-class because smart microscopy requires a decision before the next acquisition is needed. See docs/advanced/optimise/sampling_objectives.md, docs/advanced/optimise/benchmarking.md, and docs/developer/common/architecture.md.

## 18. MorphoBricks pipeline position

```text
[Step 1] raw_data/ + masks/  ->  CellPatcher                  ->  patches/
[Step 2] patches/            ->  Feature extraction            ->  features.csv
                                 (MorphoFeature, planned)
[Step 3] features.csv        ->  Analysis & applications       ->  results
                                 **[MorphoCoverage]**
```

| Step | Repo | Description | Link |
| --- | --- | --- | --- |
| 1 | CellPatcher | Image patching | https://github.com/CellMigrationLab/CellPatcher |
| 2 | MorphoFeature (planned), orchestrating fiberfeatures and other extractors (e.g. MorphoEmbed for DINO, Nyxus, CellProfiler) | Feature extraction | https://github.com/CellMigrationLab/MorphoFeature, https://github.com/CellMigrationLab/fiberfeatures |
| 3 | MorphoCoverage | FOV-aware sampling adequacy | https://github.com/CellMigrationLab/MorphoCoverage |

Inputs: a phenotype-observation feature table from any step-2 tool, plus a FOV table that lists every acquired spatial position, including positions without observations. Current step-1/step-2 outputs do not yet emit such a table; [the MorphoBricks FOV contract](https://github.com/CellMigrationLab/MorphoFeature/blob/main/docs/advanced/contracts/morphobricks-fov-contract.md) (in MorphoFeature) lists what they need to change.

Usage contexts: the importable API and notebooks; napari, Fiji, QuPath and the command line through LabConstrictor's Tools bridge, whose tools call the API (owner, 2026-10-13, DEC-17; roadmap BRICK-5). The pipeline reaches MorphoCoverage through its entry on a feature output (`morphocoverage run <feature_output>`, section 5), after MorphoFeature's own entry has validated the run folder.

## 19. Glossary

| Term | Definition |
| --- | --- |
| Condition | An experimental group, e.g. `treated`, `control` (MorphoBricks shared column). |
| Biological repeat | A biological repeat, identified by date in MorphoBricks (shared column `biological_repeat`, formerly `repeat`, which is refused); `single` when the experiment has one. |
| Technical repeat | A well, dish or coverslip within a biological repeat (shared optional column `technical_repeat`): objects of one technical repeat share its preparation, so it is the unit resampled or shuffled before fields, and the sample level of the derived hierarchy. |
| FOV / spatial position | One independently selected XY acquisition position. A file, z-plane, channel or timepoint is not automatically a separate FOV. |
| FOV key | The columns that jointly identify one FOV: group columns, condition/biological_repeat/technical_repeat, then the FOV column. |
| Observation | One row of phenotype information nested in an FOV; may be a cell, nucleus, patch, slice, FOV summary, embedding, or another declared unit. |
| Feature | An explicitly selected numeric descriptor of an object. |
| Analysis group | FOVs evaluated together; `condition` x `biological_repeat` x `technical_repeat` (those present) by default, pooled only on explicit request. |
| Zero-observation FOV | An acquired spatial position with no phenotype observations; it still counts as acquisition effort. |
| Strategy | A swappable method that assesses the acquisition so far: estimators plus decision policies (section 20). |
| Estimator | Computes named evidence quantities from the visible acquisition; never decides. |
| Decision policy | Turns evidence and effort into continue/stop for one objective component. |
| Component | The part of an objective a quantity or policy addresses: `population`, `distribution` or `rare`. |
| config_id | A stable hash of an estimator's, policy's or strategy's class and parameters. |
| Objective | What "enough imaging" means: `population`, `distribution`, `rare_discovery`, `phenotype` (summary and fingerprint), `balanced` (summary and rare), `distribution_rare` (fingerprint and rare) or `all` (section 17). |
| Feature transform | Preprocessing (standardization, PCA, ...) fitted inside `estimate` on the visible prefix only; its fitted state is recorded as provenance. |
| Outcome metric | A retrospective, strategy-independent score of a stop against the full acquisition of the same group. |
| Dataset role | `development` (may be used for tuning) or `held_out` (never tuned on); declared in a `BenchmarkRegistry`. |
| Prefix / replay | The first k acquired FOVs of a real acquisition; replay evaluates strategies on successive prefixes. |
| Design effect | The variance of a mean with FOVs as the sampling unit, divided by its variance under random-cell sampling. |
| Cell-level test | The lab's Plot&Stats test: Cohen's d and a randomization test over the observations of all repeats pooled. It asks whether these wells differ; its chance of p <= 0.05 without an effect is printed beside it (section 4). |
| Paired test across repeats | The paired t-test on the repeat means (SuperPlots), raw and on log ratios to the control: the biological repeat is the replicate; the only test that confirms a difference in “Do the features differ between conditions?”. |
| Normalised | Divided by the mean of the control of the same biological repeat (a fold change); removes a scale both wells of a repeat share, not the part of an effect that varies between repeats. |
| Balanced | The cell-level test against the control of the condition's own repeats, with the same number of observations drawn from every repeat: d the median over 100 draws, p one permutation test shuffling labels within each repeat (owner, 2026-10-05); given when the repeats are unbalanced. |

## 20. Adding or swapping a strategy

Strategies are interchangeable: the framework never branches on a strategy's identity. A strategy is estimators plus decision policies; a new family implements an estimator. To add one:

1. Subclass `Estimator` in a module under `strategies/`. Give it a `name` (a constant, or a property that names the variant), a `parameters` property holding every setting that defines the estimate (JSON-serializable, since it defines `config_id`), and `estimate(data, *, objective) -> Evidence`.
2. Read phenotype values only through `data.feature_values(name)` or `data.feature_matrix()`, and FOV identity through `data.fov_key`. Treat the input as one analysis group; never split conditions or repeats.
3. Declare the estimator's valid `observation_unit` semantics. Observation-unit-agnostic methods, including FOV-resampling variants, accept any unit. Cell/object-derived methods must never reinterpret slices, patches, embeddings or FOV summaries as cells: they report their quantities as `not_applicable`, with the reason from `unsupported_observation_unit`, so the decision is undefined and a benchmark or live session keeps running.
4. Report each estimate as a named `Quantity` with its `direction`, `units` and `component` (`population` for a summary of the population, `distribution` for the phenotypic fingerprint: spread, shape, the states present; `rare` for a declared `RareTarget`). Report a quantity that cannot be computed yet as `insufficient_data`, and one that is undefined for these data as `not_applicable`, each with a reason; never NaN. Only claim the `rare` component for evidence about the objective's `RareTarget`. Never report effort (`n_fovs`, `n_observations`; `n_objects` is only a compatibility alias): the framework owns it.
5. Preprocess features only with a `FeatureTransform` from `morphocoverage.transforms`, declared as a parameter (use `transform.describe()` in `parameters`) and fitted inside `estimate` on the data received. Record `fitted.provenance()` in the diagnostics, and report quantities as `insufficient_data` when the transform cannot be fitted. Never fit on data from outside the call.
6. Do not decide inside the estimator. Thresholds belong to a `DecisionPolicy` (usually `ThresholdPolicy`), so they are explicit, sweepable with `redecide`, and part of `config_id`.
7. Keep `estimate` a pure recomputation: it runs on a fresh copy for every group and prefix, so instance state is discarded. Randomness takes an explicit seed parameter. Incremental support is optional: `start(template, *, objective)` returns an `EstimatorState` whose `update(new)` receives only each newly revealed FOV and must return the same evidence as `estimate` on the whole prefix. Full recomputation stays the reference implementation.
8. Document the source, any published parameters, and each deviation from the published method in the module docstring; expose non-standard choices as explicit parameters without defaults. To keep a published parameterization, add a `SamplingStrategy` subclass that pairs the estimator with its published policy, as the baselines do.
9. Export it from `strategies/__init__.py`; adding it to the top-level `morphocoverage.__all__` needs approval (section 15), and candidate estimators currently stay in the subpackage. Add a strategy using it to `STRATEGIES_UNDER_CONTRACT`. `test_every_package_strategy_is_under_contract` fails otherwise; it also covers exported estimators and policies. If it is a current-practice baseline, also add it to `baseline_comparison`.

A new method names the microscopist's question it improves (section 2) that the simpler tools cannot answer reliably: a fixed number of fields or objects and the current-practice baselines of `baseline_comparison` (section 9).


### Multidimensional acquisition rule

When feature extraction is performed slice-by-slice or frame-by-frame, retain lowercase `z`, `c`, and/or `t` on observation rows as applicable. All such rows from one spatial acquisition position must share the same `position_id` (or another explicitly supplied `fov_col`). Sequential replay and benchmarking must reveal the whole position atomically. Extra z-planes/channels/time points increase information within a FOV; they do not count as additional sampled positions.

Validation enforces this rather than trusting it:
- a position spread over several `image_file` values must carry `z`/`c`/`t` values that tell those files apart;
- when the FOV column was chosen automatically as `image_file` or `fov_id`, and each FOV holds a single value of a `z`/`c`/`t` column that varies across FOVs, validation raises instead of counting planes as FOVs (a warning with one row per FOV; a FOV-table `z` or `t` counts only when a value recurs in several FOVs, since a stage height distinct in every FOV is not a plane); supply `position_id` or name `fov_col` explicitly;
- `z`, `z0`, `z1`, `c` and `t` are never features. To compare a feature between planes, `planes_as_features` turns it into one feature per plane (`area_z0`, `area_z1`, ...), objects matched across planes by `label_id` within the field; the field stays one FOV. The live session applies the same rules to every FOV so far.
