# Study: a shorter report

This is a study. It changes no code, no test and no other document. It was made at commit `0a065e2`.
The aim, in the owner's words: "We should simplify and let the users draw their own conclusions."
The report shows, the user concludes.

Contents: [1. Summary](#1-summary) · [2. The new report](#2-the-new-report) ·
[3. How to read this report](#3-how-to-read-this-report) · [4. For the owner](#4-for-the-owner) ·
[5. Pull requests 937 and 938](#5-pull-requests-937-and-938) · [6. Code that can go](#6-code-that-can-go) ·
[7. Risks](#7-risks) · [8. Order of work](#8-order-of-work) · [9. Full inventory](#9-full-inventory)

## 1. Summary

**Text places.** The report can print from 2,183 places in the code. A place is one statement that
writes text of three words or more. I found the text of 1,144 of them in at least one of
my reports. The other 1,039 are special cases, texts of `optimise` (181), or texts that the program rewrites
before it prints them.

| Proposal | Places | Share |
| --- | --- | --- |
| KEEP: a fact, a fault warning, a refusal, a needed label | 993 | 45% |
| NUMBER: a value or a table column in place of the sentence | 564 | 26% |
| HELP: said once, on the help page | 127 | 6% |
| REMOVE: interpretation, repetition, special-case advice | 499 | 23% |

KEEP is large for one reason: most of it is short. It holds column names, the reason a test did not
run, and fault warnings. A normal report prints few of them. 128 places are marked "check": I had
a doubt and chose the shorter report.

**Words, for the synthetic data set** (2 conditions, 3 repeats, 30 wells, 180 fields, 3 features):

| | Now | Proposed (estimate) |
| --- | --- | --- |
| Page, visible at first | 7,600 | about 325 |
| Page, folded | 7,100 | about 600 |
| `report_short.txt` | 4,632 | about 462 |
| `report_full.txt` | 11,180 | about 2,500 |

The page is counted in words with letters. The text files count every word and number, as `wc -w`
does. The proposed page and short text are counted on the example in section 2. The figures for
the folded part and the full text are rough: they are the present tables that stay, without the
sentences around them.

**What makes the report long now**

- The same result is told many times. "Not significant, 3 of 3 higher, ×1.14" for area stands at a
  glance, on the card, in the reading, in the table across repeats, in the ranking, in the figure
  legend and among the tests.
- Method is explained inside the results. The glossary alone is 1,598 words on the page.
- Each table is followed by a paragraph that reads it aloud.
- Two sentences for one thing drift apart. In my report the same comparison of fields and cells
  is "3.9x as variable" in one place and "2.0x the error" in another. Both are right, one is the
  square of the other, and a reader cannot know that.

| Section of the present report | Places | KEEP | NUMBER | HELP | REMOVE |
| --- | --- | --- | --- | --- | --- |
| At a glance, the frame of the page and "not assessed" | 215 | 107 | 45 | 14 | 49 |
| The data | 257 | 189 | 39 | 2 | 27 |
| What was asked (the declaration) | 110 | 36 | 50 | 5 | 19 |
| Fields to check | 69 | 60 | 3 | 4 | 2 |
| The maps (PCA, UMAP) | 55 | 33 | 6 | 3 | 13 |
| Groups of cells | 63 | 23 | 18 | 1 | 21 |
| Do the conditions differ | 566 | 291 | 92 | 61 | 122 |
| Did I sample enough | 291 | 96 | 128 | 16 | 51 |
| What limits the sampling, why count fields, the positive control | 205 | 69 | 59 | 3 | 74 |
| The next experiment | 99 | 25 | 13 | 5 | 56 |
| What this data set cannot tell, notes and settings | 36 | 23 | 2 | 0 | 11 |
| Only after optimise (not in the first report) | 181 | 41 | 109 | 0 | 31 |
| Glossary | 36 | 0 | 0 | 13 | 23 |
| **All** | **2183** | **993** | **564** | **127** | **499** |

**How I made the inventory.** I made 45 reports: 4 from `data/synthetic` and the others from the small test
data sets in `data/scenarios`. Then I read every text in the modules that write the report with a
script that lists them, and gave each function or line a proposal. Several pieces of one
statement count as one place (2,356 pieces in all). One scenario did not give a page: the program refused to
normalise a feature with negative values, as it should.

**Not checked.** I did not remove any code, so the words "after", the lines of code saved and the
order of work are estimates. I did not run `optimise` or a live session; their texts are read from the code.
The page was measured by script, not read in a browser. The inventory was made with rules per function and
per line and then looked through; I did not test each of the 2,183 places on its own.

## 2. The new report

Six sections. Each has at most one figure and one table in view. Everything else is folded under
"Details".

| # | Section | Figure | Table columns | Fixed sentences | Under "Details" |
| --- | --- | --- | --- | --- | --- |
| 1 | Check first | none | what · where · value | "Checked, none found: …"; "Not given, so not checked: …"; each fault warning in one line | the list of fields; copied fields; values not measured |
| 2 | Your data | none | condition · repeat · wells · fields (without cells) · cells | "Values divided by the control mean" when so | maps with the neighbours number; groups of cells (exploratory); settings; control mean per repeat |
| 3 | Difference from the control | one dot per repeat, the 95% range as a line, one row per feature and condition | feature · condition · control (if several) · repeats · change · 95% range · change in each repeat · p · adjusted p · result across repeats | name of the test and number of tests; reason when a test did not run | every cell, feature by feature; cell-level screen (exploratory); tests within a repeat; spread and quantiles; whole tables; reagents |
| 4 | Was enough imaged? | error of the mean against fields per well, now and expected | feature · difference shown, k of n repeats · fields per well · error now, median (range) · error asked · fields per well needed · wells that meet it · enough to compare | the reason for "not judged" | each repeat; each well; stopping rules; rare phenotype and fingerprint; whole fields against random cells; positive control |
| 5 | What more imaging would add | none | feature · condition · repeats now · repeats needed (all features tested) · fields a side per repeat, 1 of 2 (4 of 5) | "Projected from these data." | with twice the fields |
| 6 | Files | none | file · size | none | program version; random seed |

Rules for all sections:

- A section without content is one line: its title and the reason.
- With one or two repeats, table 3 shows the cell-level columns first (d · p · adjusted p,
  "exploratory"), and the last column says "not tested: 1 repeat". The user still gets every number.
- With an unpaired design, "repeats" holds both sides (for example "4 and 5"), and the change in each
  repeat is empty.
- A rare phenotype or a fingerprint adds one row to table 4.
- A tables-only report (embeddings) has one row per table in table 3 and no precision curve.
- Rows stand in the order in which the user gave the features. A click on a column sorts them.
- `optimise` adds its own tables to section 5 and no sentences.
- Beside each title stands a link to the help page, not a "?" text.

### The same report, new form

This is the synthetic report with its real numbers. It is what a user would see at first.

> **MorphoCoverage report: synthetic_cells.csv**
> Aim: the mean of area within 5%. Control: control. [How to read this report]
>
> **1. Check first**
>
> | what | where | value |
> | --- | --- | --- |
> | Fields without cells | 1 in every well | 30 of 180 |
>
> Copies, fields far from the others, missing values: checked, none found.
> Not given, so not checked: findings of preprocessing, acquisition order, stage positions, positive control.
>
> **2. Your data**
>
> | condition | repeat | wells | fields (without cells) | cells |
> | --- | --- | --- | --- | --- |
> | control | 2026_01_05 | 5 | 30 (5) | 395 |
> | control | 2026_01_12 | 5 | 30 (5) | 381 |
> | control | 2026_01_19 | 5 | 30 (5) | 384 |
> | drug | 2026_01_05 | 5 | 30 (5) | 432 |
> | drug | 2026_01_12 | 5 | 30 (5) | 399 |
> | drug | 2026_01_19 | 5 | 30 (5) | 430 |
>
> Details: maps (PCA, UMAP) · groups of cells · settings
>
> **3. Difference from the control**
>
> *Figure: one row per feature; a dot is the change in one repeat, the line its 95% range, ×1 is no change.*
>
> | feature | condition | repeats | change | 95% range | change in each repeat | p | adjusted p | result across repeats |
> | --- | --- | --- | --- | --- | --- | --- | --- | --- |
> | area | drug | 3 | ×1.14 | ×1.055 to ×1.23 | ×1.18, ×1.12, ×1.12 | 0.019 | 0.056 | not significant across repeats |
> | intensity | drug | 3 | ×1.005 | ×0.98 to ×1.03 | ×1.01, ×1.01, ×0.99 | 0.45 | 0.58 | no consistent direction |
> | eccentricity | drug | 3 | ×1.004 | ×0.98 to ×1.03 | ×1.02, ×1.00, ×1.00 | 0.58 | 0.58 | no consistent direction |
>
> Paired t-test on the repeat means; p adjusted over 3 tests.
> Details: every cell, feature by feature · cell-level screen (exploratory) · tests within each repeat
>
> **4. Was enough imaged?**
>
> *Figure: error of the mean (%) against fields per well, now (6) and expected up to 24; one line per feature, the band from the best to the worst well, a dashed line at the 5% asked.*
>
> | feature | difference shown, in repeats | fields per well | error of the mean now, median (range) | asked | fields per well needed | wells that meet it | enough to compare |
> | --- | --- | --- | --- | --- | --- | --- | --- |
> | area | 3 of 3 | 6 | 2.3% (0.8 to 4.7%) | 5% | 8 to 16 | not judged | enough |
> | intensity | 0 of 3 | 6 | 2.0% (0.5 to 4.1%) | 5% | 8 to 14 | not judged | not yet |
> | eccentricity | 0 of 3 | 6 | 2.1% (0.8 to 3.7%) | 5% | 8 to 12 | not judged | partly |
>
> Not judged: each well has 5 fields with cells, the rule needs 6.
> Details: each repeat · each well · whole fields against random cells (error 2.0 times larger)
>
> **5. What more imaging would add**
>
> | feature | condition | repeats now | repeats needed (all features tested) | fields a side per repeat, 1 experiment of 2 (4 of 5) |
> | --- | --- | --- | --- | --- |
> | area | drug | 3 | 3 (4) | 6 (16) |
> | intensity | drug | 3 | more than 30 | more than 4 times now in 2 repeats; more wells in 1 |
> | eccentricity | drug | 3 | more than 30 | difference below 0.2 SD in 2 repeats; more wells in 1 |
>
> Projected from these data.
>
> **6. Files**
>
> Every table and figure as a file, the settings, the program version.

Two things here are new to the eye, not to the calculation. The precision curve uses the
projection that already gives "fields needed": the error falls with the square root of the number of
fields. The dot figure draws numbers that are already in `tests_across_repeats.csv`.

## 3. How to read this report

One page, 384 words, linked from every report. It replaces the caveats.

> **How to read this report**
>
> *What it does.* The report shows what your measurements hold. It does not tell you what they mean.
>
> *Check first.* The first table lists possible faults: missing outlines, saturated images, copied images, empty images. Open those images first. A listed image is not always wrong.
>
> *Your data.* A field is one position you imaged on the slide or in the well. The microscope samples fields; the measurements are made on cells. So "enough" is counted in fields. Cells in one image are often more alike than cells in different images. Choose image positions at random.
>
> *Difference from the control.* Each condition is compared with the control of the same repeat. "×1.14" means 14% higher than the control. The range shows which changes fit your data. Look at each repeat: do they all go the same way?
>
> Comparing all cells is valid. It describes the cells you imaged and helps you find candidates. It gives more false positives when the averages change between repeats, so it is labelled exploratory. Only a claim that a difference is reproducible needs biological repeats: at least 3, compared by their averages. With 3 repeats, only large and steady differences are found.
>
> *p and adjusted p.* A small p means that such a difference would be rare if there were no effect. When many features are tested, some give a small p by chance. The adjusted p corrects for this. A large p does not show that there is no effect.
>
> *Was enough imaged?* "Enough" is always enough for the aim you gave. The curve shows how precise each average is now, and how precise it would become with more fields. "Not judged" means too few fields to say.
>
> *What more imaging would add.* These numbers assume that new images vary like the ones you have. Use them as a guide. More fields make each well more precise. More wells help when the wells differ from each other. More repeats tell you whether a difference is reproducible.
>
> *Maps and groups.* A map places similar cells near each other. It is a picture, not a test. Check a group of cells on the images before you name it.
>
> *Limits.* The report only sees what was measured. A change that your features do not capture stays hidden.

## 4. For the owner

1. **Do the badges go?** The marks ✅ ⚠️ ❌ and "At a glance" give a verdict before the numbers.
   *Suggestion:* remove them, except in "Check first". The result stays as a word in the last
   column of tables 3 and 4, unchanged.
2. **Do the words "enough", "partly" and "not yet" stay?** AGENTS.md says the report tells whether enough was
   imaged for the aim. *Suggestion:* keep them, as one column of table 4 and nowhere else.
3. **Second-line results move under "Details".** These are: tests within a repeat, enrichment of
   groups, spread and quantiles, whole tables, reagents, the check of the positive control, and
   the comparison of whole fields with random cells (the present "Why count fields"). None is
   lost, but none stands on the first view. *Suggestion:* yes, with one line in view when
   a whole table or the spread differs across repeats: its name and adjusted p.
4. **Two sentences that AGENTS.md requires.** "This is not evidence of no effect", and the chance of a
   false positive beside the cell-level test. *Suggestion:* the first goes to the help page. The second
   stays as a column of the cell-level table. Change AGENTS.md in the same pull request.
5. **No ranking.** The table of features is now ordered by the size of the difference. *Suggestion:* the order
   in which the user gave them, sortable. With more than 20 features, show the reproducible ones and
   the candidates first; without that, a long table hides its results.
6. **The advice of the report.** "What to do next" and the ready-made code for the next session
   (about 1,400 words with the code). *Suggestion:* remove from the report; move the code to `docs/usage.md`.
7. **Limits shown in the plan.** "More than 4 times now" in place of a very large number, and never
   fewer fields than the report can judge. *Suggestion:* keep both as table values (from #937 and #938).
8. **A group of cells seen in one repeat only.** #938 takes it out of the number of groups "to validate".
   *Suggestion:* drop that number. Show "repeats, k of n" and "largest image, %" for each group.
9. **The text files.** *Suggestion:* keep both names, since other code opens them. The short one holds
   the six sections, the full one adds the tables of "Details". Add new CSV files for the tables that
   have none today (enough, plan, groups, fields to check). The present files do not change.
10. **Before or after 0.5.0?** *Suggestion:* merge #937 now, close #938 when its two table values are
    taken over, and put steps 1 to 3 of section 8 in 0.5.0. The texts of `optimise` can follow.

## 5. Pull requests 937 and 938

Read at `7833ecc` ([#937](https://github.com/CellMigrationLab/MorphoCoverage/pull/937)) and `9a1ce50`
([#938](https://github.com/CellMigrationLab/MorphoCoverage/pull/938)).

| Correction | Does its sentence survive? | What remains |
| --- | --- | --- |
| **#937** 1. The feature that "needs the most" is the right one | No | nothing; the table gives every number |
| 2. "60 to 90 or more", not "60 to 8500" | Sentence no, value yes | the limit in the cells of tables 4 and 5 |
| 3. No well could be judged, so none "fails" | Sentence no, fact yes | "not judged", with the reason, in table 4 |
| 4. "1 to 3 wells, too few for the test" | Shortened | the reason in the table of tests within a repeat; the wells are in table 2 |
| 5. "Each well's own 'enough' says nothing about this variation" | No | nothing |
| 6a. Long names wrap in "Fields to check" | Yes | layout |
| 6b. Error of a mean from whole fields, not its square | Sentence no, value yes | one number under the details of section 4 |
| 6c. "11% (1 of 9 images)" | Yes | the value with its n |
| 6d. "The rule asks more: that the upper limit …" | No | the column "fields per well needed" |
| 6e. The badge "Fields to inspect" above "No field stands out" | No, the badge goes | nothing, if point 1 of section 4 is accepted |
| 6f. "a field, a well or an animal" kept | Yes | the note on a table without fields |
| **#938** 1. "Seen in 1 of 3 repeats only: probably that day's images" | No | a column "repeats, k of n" |
| 2. "The control's usual cells, not a subpopulation" | No | a column "largest condition, %" |
| 3. "5 (the fewest this report can judge)" | Words no, value yes | the lower limit in table 5 |
| 4. "Direction differs between repeats: more fields will not help" | No | the change in each repeat |
| 5. "Not shown: too few cells to redraw" | No | the table of redraws goes as a whole |

So 3 of the 16 corrections survive as they are, 5 as a value or a short reason, and 8 become unnecessary.

## 6. Code that can go

No calculation is in this list. Line counts are of whole modules at `0a065e2`; "part" means that some functions stay.

| Module (lines) | What goes | What must stay |
| --- | --- | --- |
| `sampling_unit/reading_text.py` (600) | `_paired`, `_whole`, `_reading`, `_effect_words`, `readings_parts`, `_bridged`, both headlines | the verdict words and the function that chooses one, `_verdict`; other modules import from here |
| `sampling_unit/_reading_cells.py` (292) | nearly all | `too_few_words`; the choice of the version shown |
| `sampling_unit/cells_text.py` (502) | `_balance`, `_also`, `_pooled_from`, `_notes`, `_short_notes`, `_family_note` | the table; `_sparse` in short form |
| `sampling_unit/repeats_text.py` (243) | all but the reasons for no test | `_untested_notes` |
| `sampling_unit/contrast_text.py` (596) | `_draws_short`, `_test_sentence`, `_cautions`, most of `_head` and `_full` | the table; `_no_within_test` in short form |
| `sampling_unit/reagents_text.py` (87) | all | the values, as rows |
| `sampling_unit/_unit_text.py` (533), `_state_text.py` (539) | the paragraphs | the tables under "Details" |
| `sampling_unit/repeat_plan_text.py` (289) | `_plan_head`, `_plan_notes`, `_planned_change` | the table |
| `sampling_unit/discovery.py` (586), `ranking.py` (526) | their text functions | every calculation; `feature_ranking` is public |
| `sufficiency_text.py` (397), `sufficiency_short.py` (541), `sufficiency_full.py` (407) | the sentences | the tables; the reasons for "not judged" |
| `retrospective/report_status*.py` (4 files, 1,348) | the headlines | the state of each answer, if badges stay in "Check first" |
| `retrospective/report_sampling.py` (558), `report_profile.py` (533), `report_plan.py` (61) | the paragraphs | the profile table |
| `workflows/_html_next.py` (404), `_html_plan.py` (567), `_html_plan_rarest.py` | all but the plan table | the code samples, moved to the docs |
| `workflows/_html_tabs.py` (184), `_html_tests.py` (587) | the cutting of text into tabs, the explanations | the test tables |
| `workflows/_html_enough.py` (500), `_enough_features.py` (585), `_enough_targets.py` (555) | the answer lines | the calculation in the last two; the tables |
| `workflows/_html_sections.py` (599), `_html_render.py` (366), `_html_cards.py` (581) | the "?" texts, badges made from words, card sentences | the heatmap; the tables; the check rows |
| `workflows/_population_context.py` (215), `_population_text_parts.py` (146) | the sentences | the calls that normalise values; the reason for "no group" |
| `workflows/_declaration.py` (560), `_declaration_rare.py` (178) | the paragraphs | one settings table |
| `workflows/_document.py` (599), `_report_assembly.py` | general limits | assembly, settings, refusals |
| `_caveats.py` (192) | the pooling of "assumptions" | still used by `optimise` and live |
| `workflows/_unit_names.py` (155) | nearly all, once the page is built from columns | the names of the unit |
| `glossary.py` (537) | its card on the page | the document made from it, `docs/advanced/common/glossary.md` |

I estimate 5,000 to 7,000 fewer lines. I did not try the deletion.

### Tests

I counted with a script: 254 test files hold 3,871 tests, about 2,660 checks look for words in a text, and 292
tests check nothing else. These files test mostly text that would go:

| Test file | Tests | Why |
| --- | --- | --- |
| `test_reading.py` | 10 | the paragraph per condition |
| `test_bio_reading.py` | 9 | verdict sentences and badges |
| `test_report_words.py` | 14 | wording of the overview and answers |
| `test_reader_findings.py`, `test_outside_readers.py` | 9 and 13 | one sentence each, corrected in December |
| `test_html_next.py`, `test_html_plan.py` | 21 and 15 | the advice and its code; keep the tests that run the code if it moves to the docs |
| `test_caveats.py` | 7 | the "assumptions" lists; only when `_caveats.py` goes |
| `test_retrospective_report_status.py` | about 16 | headlines and marks |

Some tests also protect a fact, for example "two fields that may be copies are named" or "a rule that
could not be judged is not called failed". Before a file is deleted, each such fact must move to a test
of the table. In `test_enough_features.py`, `test_contrast.py`, `test_workflows.py`,
`test_retrospective_report.py`, `test_sufficiency.py` and `test_repeat_plan.py` only a part goes.
The tests that no number changes and that a fault is reported must all stay.

## 7. Risks

**1. Code reads the text.** This is the main risk. These places look for words in finished sentences,
and a shorter sentence breaks them without an error:

| Reader | What it looks for |
| --- | --- |
| `workflows/_html_render.py`, `_answer_word`, `_trend`, `_population_caution` | "nothing compared", "no field stands out;", "same direction", "shown in 0 of", "n = 1", "(exploratory;", "beyond the mean"; it picks the badge from them |
| the same file, `text_html` | columns separated by two spaces, "- " lists, "Assumptions:"; it makes the tables and changes "q" to "adjusted p" |
| `workflows/_html_tabs.py`, `test_blocks` | first words of a paragraph: "Across the", "Cell-level screen", "Within each repeat", "Planning the next experiment" … |
| `workflows/_html_plan.py`, `_enough_features.py`, `_enough_targets.py` | "The stopping rules, as optimise and live run them", "own mean by the" |
| `workflows/_html_cards.py`, `html_report.py`, `_html_sections.py` | marks at the start of a line, "not run", "not applicable", the first sentence as a subtitle, question numbers |
| `retrospective/report_sampling.py`, `largest_sources` | "of the mean is (between …" |
| `retrospective/report_answers.py`, `report_status_conditions.py`, `report_status.py` | "not assessed", "not applicable", marks |
| `workflows/_exploratory.py`, `_before_compare.py`, `_cells_per_field.py`, `_verdict_notes.py`, `_whole_table.py`, `_distribution.py`, `_populations.py` | a known opening, to insert or join a line |
| `workflows/_unit_names.py` | "field" and "well" everywhere, to rename them |

So the state of each answer must become a value before any sentence is removed (step 1 below).

**2. Numbers that live only in the text.** There is no CSV for: difference shown and fields needed, precision
per well, the plan, fields to check, groups of cells, fields against cells. They are in the Python
results. If their table leaves the page and the text, a user without Python loses them.

**3. A fault hidden by a shorter text.** Some warnings are now a clause inside a longer sentence, for example
"see Before you compare" in a headline. Each fault must have its own row in "Check first" before the sentence goes.

**4. A verdict lost.** "Significant for area, only on three near-identical repeats" is now a sentence. In the
table it needs the value of `evidence_note`, which exists in `feature_discovery.csv`.

**5. Public functions.** `summary()` of the results and `feature_ranking` are used in notebooks. They must keep working;
their texts get shorter.

**6. Reference outputs.** `data/reference` and `tools/compare_entry_outputs.py` compare the text files byte
for byte. Every step will show differences there. The CSV files must show none; that is the proof that
no number changed.

**7. Documents and rules.** AGENTS.md and the tests of the documents fix some sentences and headings. `docs/usage.md`,
`docs/advanced/workflow.md` and four pages in `docs/advanced/report` describe the present cards.

**8. Work in parallel.** Open pull requests on the wording of the report will conflict. No new ones should start.

## 8. Order of work

Each step leaves a report that works, and each must show that all CSV files are unchanged.

1. **Values, not words.** The state of each answer, the reasons and the faults become values of the result; the page
   stops reading sentences. Add the help page and its link. The report looks the same. Take over the
   limits in tables from #937 and #938.
2. **Difference from the control.** The dot figure and table 3. Remove the readings, the notes on tests, the
   explanations and the ranking text. Show the range for any number of repeats from 3 (today the page
   shows it for exactly 3; the CSV file has it for all).
3. **Enough, and what more would add.** The precision curve, tables 4 and 5, their new CSV files. Remove the
   sufficiency sentences, "What to do next" and the plan code.
4. **Check first, your data, files.** One row per fault, the data table, the settings table. Fold maps, groups, positive
   control, and fields against cells under "Details". Remove "At a glance", the general limits and the glossary card.
5. **Clean up.** Delete the modules, tests and text readers that nothing uses now. Shorten the texts of
   `optimise`. Update AGENTS.md, the documents and the reference outputs.

## 9. Full inventory

How to read it. "Line" is the first line of the statement at `0a065e2`, in `src/morphocoverage/`. In the pattern, `{…}`
is a value filled in, "/" separates alternatives, and long texts are cut. "(shorten)" means that the
warning or reason stays but gets shorter. For NUMBER, the fourth column says which table or value takes over.
"In my reports" says whether the text showed in one of the 45 reports.
Not listed: labels of one or two words, texts for programmers (errors in the settings),
the guided questions, `scan.txt`, the data check on the command line, and the live session.

### Tables of the present page

| Card | Table | Proposal |
| --- | --- | --- |
| Whole dataset | feature table · columns · neighbours sharing the condition · by chance · repeats · … | KEEP under the map (details) |
| Conditions | feature · condition · verdict · in the repeats · change · change of the median · change in each repeat · 95% t interval · d per repeat · p · adjusted p | KEEP as table 3, without "in the repeats", "change of the median" and "d per repeat" (they stay in the CSV) |
| Conditions | feature · condition · cells · d (cells) · p · adjusted p · candidate | KEEP (details), "exploratory" |
| Conditions | condition · version · d · p · adjusted p · p ≤ 0.05 with no effect | KEEP the last column in the table above; REMOVE the rest (the versions are in the CSV) |
| Conditions | condition · d · adjusted p · change … (one beside each figure) | REMOVE, the same numbers as table 3 |
| Conditions | feature · condition · p · adjusted p (raw values) | REMOVE from the page (in the CSV) |
| Conditions | kind · contrast · corrected within | REMOVE from the page (`contrasts.csv`); several controls give a column "control" |
| Conditions | comparison · by biological repeat · change · p · repeats (across experiments) | KEEP (details) |
| Conditions | feature · condition · statistic · value · in the repeats · p · adjusted p | KEEP (details) |
| Enough | feature · shown, of n comparisons · to show the rest | KEEP as table 4 |
| Enough | comparison · fields · d (95% interval) · enough in this repeat? | KEEP (details) |
| Enough, plan | rule · met with the fields acquired · fields needed in random orders | KEEP (details), once; it is on two cards now |
| Fields to check | field · why | KEEP as table 1, with a column "value" |
| Populations | population · kind · cells · defined by · neighbours inside · rule · fields · in largest field · repeats · most different | KEEP (details), without "neighbours inside" and "kind" |
| What limits | group · cells scored · unusual · share · refits agree · threshold · calibrated | KEEP share (details); REMOVE the last three columns |
| What limits | group · cells · in fields · if random · ratio · p · q · … | KEEP (details) |
| What limits | condition · state · held by | REMOVE |
| Why count fields | group · fields · cells · between fields · design effect · fields that differ (two forms) | NUMBER: one value in the details of section 4 |
| Why count fields | target · cells asked · fields taken · … | REMOVE |
| Controls | recognised as different · after 5 fields · as inspected | KEEP (details) |
| Plan | feature · condition · change seen · repeats needed · all features · with twice the fields | KEEP as table 5, one column fewer |
| Files | file · size | KEEP |

### 1. At a glance, the frame of the page and "not assessed"

215 places: 107 KEEP, 45 NUMBER, 14 HELP, 49 REMOVE.

| Line | Text pattern | What it tells | Already in a table or figure | Proposal | In my reports |
| --- | --- | --- | --- | --- | --- |
| **`retrospective/report.py`** | | | | | |
| 105 | What is in the dataset | Section title or "not assessed" | no | KEEP | yes |
| 106 | What this acquisition was asked to preserve | Section title or "not assessed" | no | KEEP | yes |
| 107 | What this dataset cannot tell me | Section title or "not assessed" | no | KEEP | yes |
| 112 | not assessed: no field recorded | Section title or "not assessed" | no | KEEP | no |
| 116 | Key: ✅ yes, or a clear answer · ⚠️ partly, not yet, a trend only, or something to look at · ❌ check the data first · ➖ no … | What the four markers mean | no | HELP | yes |
| 125 | Foundation: why count fields, and not only {units}? … 1. Can these features detect what I care about? … 2. Did I sample en… | Marker key, question titles and the lines of "At a glance" | the titles stay as 6 section titles | REMOVE | yes |
| 143 | Foundation. Why count fields? … 1. Can the features see the phenotype? … 2. Did I sample enough? … 3. What limits my sampl… | Marker key, question titles and the lines of "At a glance" | the titles stay as 6 section titles | REMOVE | yes |
| 248 | {subject}, planning the next experiment, come from workflows.optimise. | Marker key, question titles and the lines of "At a glance" | the titles stay as 6 section titles | REMOVE | yes |
| 250 | {subject}, planning the number of fields: {NO\_FIELD}. | Marker key, question titles and the lines of "At a glance" | the titles stay as 6 section titles | REMOVE | no |
| 390 | given / not assessed | Not run, not judged or left out, with the reason (one line) | the titles stay as 6 section titles | KEEP | yes |
| **`retrospective/report_status.py`** | | | | | |
| 195 | copy checks not run (report(..., integrity=True) runs them) | The checks were not run | no | KEEP | no |
| 196 | report(..., integrity=True) runs both) | The checks were not run | no | KEEP | no |
| 217 | data checks not run (report() runs them) | Whether the data check ran and what it found | no | KEEP | no |
| 220 | data checks: no warning | Whether the data check ran and what it found | no | KEEP | yes |
| 234 | integrity: {found} in {count(len(fields), 'field')}; check them first | How many fields may be copies | fields to check | KEEP | no |
| 237 | integrity checks not applicable | How many fields may be copies | fields to check | KEEP | no |
| 243 | integrity: nothing found, but copies can only be partly checked here (fields too small or too few features to compare) | How many fields may be copies | fields to check | KEEP | yes |
| 247 | integrity: nothing found | How many fields may be copies | fields to check | KEEP | yes |
| 254 | data checks and copy checks not run ({..} | The checks were not run | no | KEEP | no |
| 272 | the error of a mean from whole fields is {effect}x that from as many random {words} (median) | How much more a mean from whole fields varies than one from random cells | "why count fields": error ratio | NUMBER | yes |
| 276 | each field holds one of the {words}, so fields and {words} coincide | How much more a mean from whole fields varies than one from random cells | "why count fields": error ratio | NUMBER | yes |
| 280 | variability not estimated in {missing} | Not run, not judged or left out, with the reason (one line) | "why count fields": error ratio | KEEP | no |
| 290 | ; {unchecked} more not assessed ({why}) / | Not run, not judged or left out, with the reason (one line) | "why count fields" table | KEEP | yes |
| 294 | mean-precision count rule not applicable{reason} | Not run, not judged or left out, with the reason (one line) | "why count fields" table | KEEP | yes |
| 297 | the mean-precision count rule still held with whole fields in {held}{apart} | How often the count rule failed with whole fields | "why count fields" table | REMOVE | no |
| 300 | {missed} of the {count(total, word)} assessed / {..} | How often the count rule failed with whole fields | "why count fields" table | REMOVE | yes |
| 302 | the mean-precision count rule missed with whole fields in {missed}{apart} | How often the count rule failed with whole fields | "why count fields" table | REMOVE | yes |
| 351 | not assessed (no replayed stop) | Not run, not judged or left out, with the reason (one line) | calibration table | KEEP | no |
| 356 | the recorded order | Share of stops that came before the held-back fields agreed (optimise only) | calibration table | NUMBER | yes |
| 360 | {rule}: in some group up to {percent(premature)} of its stops came before the held-back fields confirmed every target ({ki… | Share of stops that came before the held-back fields agreed (optimise only) | calibration table | NUMBER | no |
| 365 | at most {percent(premature)} of any rule's stops came before the held-back fields confirmed every target | Share of stops that came before the held-back fields agreed (optimise only) | calibration table | NUMBER | no |
| 373 | (up to {percent(share)} of their stops) | Share of stops that came before the held-back fields agreed (optimise only) | calibration table | NUMBER | no |
| 374 | held-back fields: some rules stopped before the target was confirmed {stops} | Share of stops that came before the held-back fields agreed (optimise only) | calibration table | NUMBER | no |
| 397 | every rule said enough in {every} / {len(enough)} of {count(len(tallies), 'rule')} said enough in {every} | How many rules said "enough", in how many groups | rules table | NUMBER | no |
| 404 | 'nothing new' not yet shown | How many rules said "enough", in how many groups | rules table | NUMBER | no |
| 424 | only fixed amounts of effort, which say nothing about the data | How many rules said "enough", in how many groups | rules table | NUMBER | no |
| 431 | / held-back fields: no rule stopped too early / {..} | Share of stops that came before the held-back fields agreed (optimise only) | calibration table | NUMBER | no |
| 449 | the {word} / any of the {count(groups, word)} | How many rules said "enough", in how many groups | rules table | NUMBER | yes |
| 452 | no rule met in {where} | How many rules said "enough", in how many groups | rules table | NUMBER | yes |
| 476 | {headline}; the check for new kinds misses the positive control | The check misses the positive control | controls table | NUMBER | yes |
| 506 | no field stands out; {unpaired} | How many fields to check, or that none stands out | fields-to-check table | KEEP | yes |
| 509 | no reason could be judged in any group | How many fields to check, or that none stands out | fields-to-check table | KEEP | no |
| 512 | influence not judged in {where} ({SMALL\_GROUP}) | How many fields to check, or that none stands out | fields-to-check table | KEEP | yes |
| 513 | no field stands out; {words} | How many fields to check, or that none stands out | fields-to-check table | KEEP | yes |
| 515 | no field stands out; some reasons not judged in some groups | How many fields to check, or that none stands out | fields-to-check table | KEEP | yes |
| 516 | no field stands out | How many fields to check, or that none stands out | fields-to-check table | KEEP | yes |
| 522 | {count(fields, 'field')} to reopen in {where} ({reasons}) | How many fields to check, or that none stands out | fields-to-check table | KEEP | yes |
| 539 | another order needed fewer fields in {among(len(slower), n, word)}{up\_to} | Whether another order needed fewer fields (optimise only) | order table | NUMBER | no |
| 541 | no order beat the recorded one by more than one field | Whether another order needed fewer fields (optimise only) | order table | NUMBER | no |
| 543 | ; orders differ in {among(len(differ), n, word)} | Whether another order needed fewer fields (optimise only) | order table | NUMBER | no |
| 545 | the orders differ by more than one field in {among(len(differ), n, word)} | Whether another order needed fewer fields (optimise only) | order table | NUMBER | no |
| 547 | no order better by more than one field | Whether another order needed fewer fields (optimise only) | order table | NUMBER | no |
| 552 | ; some runs never reliably enough | Whether another order needed fewer fields (optimise only) | order table | NUMBER | no |
| **`retrospective/report_status_conditions.py`** | | | | | |
| 61 | {count(len(across), 'condit..} across {each}: {lower + higher} in the same direction in every repeat | The one-line answer to "Do the conditions differ?" | differences table: verdict column | NUMBER | no |
| 65 | ({lower} lower, {higher} higher than the control) | The one-line answer to "Do the conditions differ?" | differences table: verdict column | NUMBER | yes |
| 71 | ; paired t on the repeat means, raw / normalised: {differ} / {normalised} of {len(tested)} at q ≤ 0.05 | The one-line answer to "Do the conditions differ?" | differences table: verdict column | NUMBER | no |
| 78 | only one technical repeat … too few technical repeats … fewer than 2 fields … fields of one dish or well … no control grou… | Why a test did not run | no | KEEP | yes |
| 92 | {..} / too few units on a side | Why no test ran | no | KEEP | yes |
| 108 | {condition} {side} in every repeat ({features}) | Same direction but not significant | change in each repeat | REMOVE (check) | yes |
| 109 | trend: {'; '.join(parts)}, not significant / | Same direction but not significant | change in each repeat | REMOVE (check) | yes |
| 130 | , \|d\| on field means {span(sizes)} / | Tests within one repeat, in a sentence | within-repeat table | REMOVE | no |
| 144 | no test / {len(untested)} not tested | Why no test ran | no | KEEP | yes |
| 168 | {within}{differ} of {len(tested)} tested differ (Bonferroni p ≤ 0.05) | Tests within one repeat, in a sentence | within-repeat table | REMOVE | yes |
| 181 | opposite signs between repeats | Tests within one repeat, in a sentence | within-repeat table | REMOVE | no |
| 190 | the paired test across repeats was not run: {UNPAIRED\_WHY} | Why no test ran | no | KEEP | yes |
| 193 | the paired test across repeats was skipped: the repeats could not be paired, {code} | Why no test ran | no | KEEP | no |
| 195 | no test across repeats: n = {held} | Why no test ran | no | KEEP | yes |
| 202 | one biological repeat: reproducibility across independent experiments needs biological repeats ({\_no\_test(discovery, 1)});… | One repeat: reproducibility cannot be assessed | no | KEEP | yes |
| 233 | not shown yet … not tested across repeats | Not run, not judged or left out, with the reason (one line) | differences table: verdict column | KEEP | yes |
| 238 | {..}; no single feature yet for {listing(whole, \_CONDITIONS..} / | The one-line answer to "Do the conditions differ?" | differences table: verdict column | NUMBER | no |
| 255 | {n\_features} ({n\_features - 1} features and the {share}) / {n\_features} features | The one-line answer to "Do the conditions differ?" | differences table: verdict column | NUMBER | yes |
| 266 | {len(significant)} of {what} reproducible across repeats{named} | The one-line answer to "Do the conditions differ?" | differences table: verdict column | NUMBER | yes |
| 270 | the exploratory {one}-level screen not run (too few values) | Not run, not judged or left out, with the reason (one line) | differences table: verdict column | KEEP | no |
| 273 | {len(significant)} of {what} reproducible across repeats{named}; {count(passing, 'candidate')} in the exploratory {one}-le… | The one-line answer to "Do the conditions differ?" | differences table: verdict column | NUMBER | yes |
| 285 | , not run for {left} (too few values) | Not run, not judged or left out, with the reason (one line) | differences table: verdict column | KEEP | no |
| 307 | {named} {rest} on {MIN\_REPEATS} near-identical repeats | The one-line answer to "Do the conditions differ?" | differences table: verdict column | NUMBER | yes |
| 329 | {passing} of {n\_features} pass the gate / {n\_features} not ranked (no contrast could be tested) | How many features pass the ranking gate | no | REMOVE | no |
| 361 | no condition to compare with the control | Nothing to compare | no | KEEP | no |
| **`retrospective/report_status_controls.py`** | | | | | |
| 42 | no positive control declared | No positive control, or it could not be judged | no | KEEP | no |
| 47 | a control was declared, but could not be judged | No positive control, or it could not be judged | no | KEEP | no |
| 48 | no positive control declared | No positive control, or it could not be judged | no | KEEP | no |
| 62 | {name} fields recognized in {percent(positive)} of checks / {what} recognized in {percent(detection)} of checks | How often the positive control was recognised | controls table | NUMBER | yes |
| 68 | {headline}{over}; false alarms not assessed | Not run, not judged or left out, with the reason (one line) | controls table | KEEP | no |
| 70 | ; false alarms {percent(false\_alarm)}{over and f', both {pooled}'} | How often the positive control was recognised | controls table | NUMBER | yes |
| 90 | {planted} planted {words} / positive-control fields | How often the positive control was recognised | controls table | NUMBER | yes |
| 99 | {percent(detection)} of checks, false alarms {percent(false\_alarm)}{over} | How often the positive control was recognised | controls table | NUMBER | yes |
| 100 | cannot tell the positive control from the reference with this definition of new | How often the positive control was recognised | controls table | NUMBER | yes |
| 101 | {cannot}: {what} recognized in {rates}; not judged | Not run, not judged or left out, with the reason (one line) | controls table | KEEP | yes |
| 108 | the {planted} planted {words} could not be tested | Not run, not judged or left out, with the reason (one line) | controls table | KEEP | no |
| 109 | {said}, whole fields only: {headline} | How often the positive control was recognised | controls table | NUMBER | no |
| **`retrospective/report_status_plan.py`** | | | | | |
| 61 | in {among(groups, groups)} / in the group | One-line answers of the optimise questions (optimise only) | the tables of optimise | REMOVE | yes |
| 65 | in the {count(groups, 'group')} assessed | One-line answers of the optimise questions (optimise only) | the tables of optimise | REMOVE | no |
| 66 | ; {skipped} more not assessed (too few fields) / | Not run, not judged or left out, with the reason (one line) | the tables of optimise | KEEP | no |
| 69 | {share} of acquisitions enough {where} for no target{apart} | One-line answers of the optimise questions (optimise only) | the tables of optimise | REMOVE | no |
| 71 | {fields(max(reached))}: {share} of acquisitions enough {where} for {among(len(reached), total,..} | One-line answers of the optimise questions (optimise only) | the tables of optimise | REMOVE | no |
| 76 | {text}{apart}; not checked across samples | One-line answers of the optimise questions (optimise only) | the tables of optimise | REMOVE | no |
| 109 | ; {count(most, sample, plural..} could not be judged | Not run, not judged or left out, with the reason (one line) | the tables of optimise | KEEP | yes |
| 111 | ; {count(skipped, sample, plu..} not assessed (too few fields) | Not run, not judged or left out, with the reason (one line) | the tables of optimise | KEEP | no |
| 145 | {fields(max(reached))} served every {sample}{ judged\|} for {among(len(reached), total,..} | One-line answers of the optimise questions (optimise only) | the tables of optimise | REMOVE | no |
| 149 | no field count served every {sample} | One-line answers of the optimise questions (optimise only) | the tables of optimise | REMOVE | no |
| 153 | not shown (held-back fields cap it) | One-line answers of the optimise questions (optimise only) | the tables of optimise | REMOVE | no |
| 171 | ; {int(unjudged.sum())} of {count(len(rows), 'run')} not judged | Not run, not judged or left out, with the reason (one line) | the tables of optimise | KEEP | yes |
| 178 | held-back fields never reliably confirmed everything wanted | One-line answers of the optimise questions (optimise only) | the tables of optimise | REMOVE | no |
| 181 | held-back fields confirmed everything wanted from field {number(sustained.median())} (median) | One-line answers of the optimise questions (optimise only) | the tables of optimise | REMOVE | no |
| 187 | {head}; never in {share} of runs{apart} | One-line answers of the optimise questions (optimise only) | the tables of optimise | REMOVE | no |
| 189 | {head}; by field {number(tail)} in 90% of runs{apart} | One-line answers of the optimise questions (optimise only) | the tables of optimise | REMOVE | no |
| 198 | unit holds observations | One-line answers of the optimise questions (optimise only) | the tables of optimise | REMOVE | no |
| 202 | not estimable with one {sample} per condition; image at least 2 per condition next time to answer it | Not estimable with one sample per condition | no | KEEP | no |
| 214 | ; most variance between {plural(sample)} in {among(between, len(top), w..} / | One-line answers of the optimise questions (optimise only) | the tables of optimise | REMOVE | no |
| 219 | a better split of the same fields found in {among(total, total, word)} | One-line answers of the optimise questions (optimise only) | the tables of optimise | REMOVE | no |
| 229 | ; the estimates lean to more {plural(sample)} in {among(leaning\_strata, tota..} / | One-line answers of the optimise questions (optimise only) | the tables of optimise | REMOVE | no |
| 234 | not established{where} with {few} per {word}{leaning or most} | One-line answers of the optimise questions (optimise only) | the tables of optimise | REMOVE | yes |
| 235 | cannot tell{where} with {few} per {word}{most} | One-line answers of the optimise questions (optimise only) | the tables of optimise | REMOVE | yes |
| **`retrospective/report_needs.py`** | | | | | |
| 7 | needs a positive control: a condition known to change the phenotype … needs sufficiency\_report or a stopping calibration …… | What an unanswered question needs (shorten to a few words) | no | KEEP | yes |
| 20 | run fov\_variability (and object\_rule\_check or descriptor\_spread\_check) from morphocoverage.sampling\_unit … name a conditio… | What an unanswered question needs (shorten to a few words) | no | KEEP | yes |
| **`retrospective/report_answers.py`** | | | | | |
| 30 | Every question could be answered; the assumptions each answer rests on are listed with it. | Every question could be answered | no | REMOVE | yes |
| 93 | no conclusion possible here | The list of what was not assessed, and why | no | KEEP | yes |
| 104 | {..} / {title} Answered in part: see {\_where(title)}. | The list of what was not assessed, and why | no | KEEP | yes |
| 145 | {NOT\_ASSESSED} {title}: not assessed; needs: {needs\[key\]}. | The list of what was not assessed, and why | no | KEEP | yes |
| 150 | not assessed; needs: {needs\[key\]} | The list of what was not assessed, and why | no | KEEP | yes |
| **`retrospective/_report_assembly.py`** | | | | | |
| 41 | No representation control: a 'nothing new' answer says nothing about phenotypes these features and this definition of new … | "Nothing new" holds only for what the features can see | no | HELP | no |
| 58 | , so the answers below cannot exclude a phenotype like it. / . | "Nothing new" holds only for what the features can see | no | HELP | yes |
| 74 | small-state representation not assessed; {headline} | The control could not be judged | no | KEEP | yes |
| 186 | definition of new | Answers hold for the stated aim and these samples | no | HELP | yes |
| 188 | Every answer holds for the stated {listing(stated)}. … Replays, draws and hold-outs describe these samples; they are not i… | Answers hold for the stated aim and these samples | no | HELP | yes |
| 226 | {gate.sentence}, so the adequacy answers (questions 2, 4 and 5) cannot exclude a phenotype like it. / are not checked for it. | "Nothing new" holds only for what the features can see | no | HELP | yes |
| 242 | Whether these were the right positions needs every candidate position from an overview (not available: sampling-frame bias… | General limits repeated in every report | no | REMOVE | no |
| 247 | Technical drift between repeats, batches or plates is not assessed: groups are analysed apart, and a shift shared by all f… | General limits repeated in every report | no | REMOVE | yes |
| **`workflows/_html_page.py`** | | | | | |
| 71 | What it cannot tell | Page frame: titles, file names, navigation | no | KEEP | yes |
| 79 | &lt;section class="card" id="glance"&gt;&lt;h2&gt;At a glance&lt;/h2&gt;&lt;p class="key"&gt;Each marker says what the answer found, in the word b… | What the four markers mean | no | HELP | yes |
| 119 | every figure and file is inside this page (Files) / the larger files open from the figures folder beside it (Files) | Page frame: titles, file names, navigation | no | KEEP | no |
| 125 | &lt;!doctype html&gt;&lt;html lang="en"&gt;&lt;head&gt;&lt;meta charset="utf-8"&gt;&lt;meta name="viewport" content="width=device-width, initial-scal… | Page frame: titles, file names, navigation | no | KEEP | yes |
| **`workflows/_html_render.py`** | | | | | |
| 22 | Check the data first | Badges on the cards and labels | no | KEEP | no |
| 111 | Fields to inspect | Badges on the cards and labels | no | KEEP | yes |
| 123 | (see Before you compare) | Badges on the cards and labels | no | KEEP | no |
| 131 | adjusted p, repeat means … Benjamini-Hochberg adjusted p | Badges on the cards and labels | no | KEEP | yes |
| 192 | shown in 0 of\|no rule met in | Badges on the cards and labels | no | KEEP | no |
| 213 | no field stands out; | Badges read from the wording of the answers (Trend only, Differs beyond the mean …) | verdict column | REMOVE | yes |
| 219 | beyond the mean | Badges read from the wording of the answers (Trend only, Differs beyond the mean …) | verdict column | REMOVE | yes |
| 220 | Differs beyond the mean | Badges read from the wording of the answers (Trend only, Differs beyond the mean …) | verdict column | REMOVE | no |
| 231 | Share differs (exploratory) | Badges read from the wording of the answers (Trend only, Differs beyond the mean …) | verdict column | REMOVE | no |
| 241 | Differs, but check first | Badges read from the wording of the answers (Trend only, Differs beyond the mean …) | verdict column | REMOVE | no |
| 242 | in every repeat | Badges read from the wording of the answers (Trend only, Differs beyond the mean …) | verdict column | REMOVE | yes |
| 243 | Trend only / Not shown across repeats | Badges read from the wording of the answers (Trend only, Differs beyond the mean …) | verdict column | REMOVE | yes |
| 268 | style="margin-left:{min(level, 4) \* 1.1}em" / | Badges on the cards and labels | no | KEEP | yes |
| **`workflows/_html_sections.py`** | | | | | |
| 75 | Fields to check (quality control) … The whole dataset at once … Do the conditions differ? … Are there populations or group… | Card titles (fewer after the change) | no | KEEP | yes |
| 85 | What the tables hold, and whether they read cleanly (missing values, copies). | The "?" text of a card, its purpose and method | no | REMOVE | yes |
| 87 | Fields far from the other fields of their condition and repeat, that move the result strongly or hold an unusual count, or… | The "?" text of a card, its purpose and method | no | REMOVE | yes |
| 95 | Every cell on all the features at once, as a PCA and a UMAP: where the conditions and the populations sit, and which featu… | The "?" text of a card, its purpose and method | no | REMOVE | yes |
| 100 | Each condition against the control: the features reproducible across repeats first, then every feature at once, the best-r… | The "?" text of a card, its purpose and method | no | REMOVE | yes |
| 104 | Groups of cells that sit together on all the features, from whichever condition, and whether a condition holds more or few… | The "?" text of a card, its purpose and method | no | REMOVE | yes |
| 110 | What limits the sampling: how much the fields differ from each other, unusual cells, and whether rare states sit in a few … | The "?" text of a card, its purpose and method | no | REMOVE | yes |
| 114 | How alike the cells of one field are: the more alike, the more the field, the sampling unit, is what counts, and the less … | The "?" text of a card, its purpose and method | no | REMOVE | yes |
| 118 | Whether the features can see a known change: a positive control (a condition known to change the phenotype) against the ne… | The "?" text of a card, its purpose and method | no | REMOVE | yes |
| 134 | Whether the fields imaged are enough to pin down each {group}'s own mean, and whether one more field would show something … | What "enough" means and for which aim | no | HELP | yes |
| 138 | the biological repeat / each biological repeat | What "enough" means and for which aim | no | HELP | yes |
| 139 | against the control / in one repeat | What "enough" means and for which aim | no | HELP | yes |
| 142 | Whether the fields imaged are enough to show each condition's difference from the control within {where}, a comparison bei… | What "enough" means and for which aim | no | HELP | yes |
| 149 | This is per repeat: whether the conditions differ across the repeats is answered in “{TITLES\['conditions'\]}”, which does n… | What "enough" means and for which aim | no | HELP | yes |
| 154 | A mean-precision rule asks that the estimated standard error of the mean be at most the share of the mean in its name; a 9… | What the mean-precision rule asks | no | HELP | yes |
| 162 | A tab with many comparisons lists those not yet shown; every one is in the full report. | What "enough" means and for which aim | no | HELP | yes |
| 218 | Readout: {setup.readout}; its mean over all {unit} is the summary compared. / Readout: none; the other feature tables are … | What was declared: readout, control, values, rules (as one settings table) | no | KEEP | no |
| 231 | Precision asked: the mean of {setup.readout} within {tolerances} of its value (judged on held-back fields by optimise; the… | What was declared: readout, control, values, rules (as one settings table) | no | KEEP | no |
| 240 | Stopping rules checked: {rules}. | What was declared: readout, control, values, rules (as one settings table) | no | KEEP | yes |
| 243 | Not applicable to {unit}: {listing(list(undefined), 3)} (it counts objects such as cells), so it was not used. | What was declared: readout, control, values, rules (as one settings table) | no | KEEP | no |
| 248 | Not declared, so not checked: {listing(missing, 6)}. | What was declared: readout, control, values, rules (as one settings table) | no | KEEP | yes |
| 260 | the biological repeats could not be paired with it ({unpaired}) | What was declared: readout, control, values, rules (as one settings table) | no | KEEP | no |
| 263 | Negative control: {control}; every condition is compared with it over the whole table: {why}. | What was declared: readout, control, values, rules (as one settings table) | no | KEEP | yes |
| 268 | Negative control: {control}; every condition is compared with it, within each biological repeat. | What was declared: readout, control, values, rules (as one settings table) | no | KEEP | no |
| 273 | Positive control: {dict(setup.positive.select..}; it checks that the features see a change. | What was declared: readout, control, values, rules (as one settings table) | no | KEEP | yes |
| 284 | Values: each condition divided by its own control's mean in its repeat for the figures; levels across experiments are read… | What was declared: readout, control, values, rules (as one settings table) | no | KEEP | yes |
| 290 | Values: divided by each repeat's control mean. / Values: as measured (the tests between conditions also use them normalised). | What was declared: readout, control, values, rules (as one settings table) | no | KEEP | no |
| 307 | the acquisition order and stage positions | What was declared: readout, control, values, rules (as one settings table) | no | KEEP | yes |
| 322 | Yes / Partly / Not yet | In how many comparisons the difference is shown, per feature | enough table: shown, of n | NUMBER | yes |
| 324 | within the biological repeat / within each biological repeat | In how many comparisons the difference is shown, per feature | enough table: shown, of n | NUMBER | yes |
| 325 | over the whole table / {..} | In how many comparisons the difference is shown, per feature | enough table: shown, of n | NUMBER | yes |
| 328 | Enough {fields} to compare with the control? {verdict}: {where}, the {fields} imaged show the difference from the control … | In how many comparisons the difference is shown, per feature | enough table: shown, of n | NUMBER | yes |
| 335 | In {count(small, 'comparison')} {SMALL}: the interval leaves no room for more, which is an answer too. | In how many comparisons the difference is shown, per feature | enough table: shown, of n | NUMBER | yes |
| 339 | / in that repeat | In how many comparisons the difference is shown, per feature | enough table: shown, of n | NUMBER | yes |
| 343 | {count(len(needing), 'compa..} not settled, the interval still includes 0: {said}. | In how many comparisons the difference is shown, per feature | enough table: shown, of n | NUMBER | yes |
| 354 | In {count(wells, 'comparison')} {WELLS\_DIFFER}: {MORE\_WELLS} would help. {REPEATS\_ANSWER} | In how many comparisons the difference is shown, per feature | enough table: shown, of n | NUMBER | yes |
| 361 | In {count(\_unassessed(rows), '..} there are {unassessed\_reason(rows, fi..}: not assessable. | Not run, not judged or left out, with the reason (one line) | enough table: shown, of n | KEEP | yes |
| 380 | Enough to pin down each {word}'s own mean of {readout}? The {first\['label'\]}, {met\_where(first, word)}. | How many groups meet the precision rule | enough table: precision now | NUMBER | yes |
| 385 | A different goal from the comparison: it matters when the value of a mean is reported, not for comparing conditions; more … | How many groups meet the precision rule | enough table: precision now | NUMBER | yes |
| 392 | Enough to have seen every phenotype? '{t\['label'\]}' {met\_where(t, word)} (the numbers below). | How many groups meet the precision rule | enough table: precision now | NUMBER | no |
| 492 | feature, best-ranked first | Heatmap: axis names and colour key (one line) | no | KEEP | yes |
| 508 | , alone where the {html.escape(one)}-level screen was not run (–: too few values) | Heatmap: axis names and colour key (one line) | no | KEEP | no |
| 585 | Welch's t-test on the biological-repeat means (unpaired design) / the paired t-test on the repeat means | Heatmap: axis names and colour key (one line) | no | KEEP | no |
| 589 | {..} / reproducible across repeats | Heatmap: axis names and colour key (one line) | no | KEEP | yes |
| 592 | &lt;p class="note hm-legend"&gt;Each square: Cohen's d of the condition against the control on every {one}, as the {one}-level s… | Heatmap: axis names and colour key (one line) | no | KEEP | yes |
| **`workflows/html_report.py`** | | | | | |
| 232 | &lt;p class="note"&gt;Not declared, so not checked: {html.escape(listing(missin..}.&lt;/p&gt; / | Headings and buttons of the page | no | KEEP | yes |
| 245 | &lt;details&gt;&lt;summary&gt;Show more&lt;/summary&gt;{\_html(short)}&lt;h3&gt;What was checked&lt;/h3&gt;&lt;ul class="checked"&gt;{lines}&lt;/ul&gt;&lt;details&gt;&lt;summ… | Headings and buttons of the page | no | KEEP | yes |
| 299 | &lt;h3&gt;Every feature against the control&lt;/h3&gt;{grid}{unranked}&lt;p class="tools"&gt;{data\_buttons(files)}&lt;/p&gt; | Headings and buttons of the page | no | KEEP | yes |
| 305 | &lt;h3&gt;Compared across experiments&lt;/h3&gt;{..} | Headings and buttons of the page | no | KEEP | yes |
| 352 | &lt;h3&gt;The tests behind the reading&lt;/h3&gt;{..} | Headings and buttons of the page | no | KEEP | yes |
| 455 | &lt;section class="card" id="input-notes"&gt;&lt;h2&gt;About the input&lt;/h2&gt;{said}&lt;/section&gt; | Headings and buttons of the page | no | KEEP | no |
| **`workflows/_html_tabs.py`** | | | | | |
| 26 | Cell-level screen … Cell-level screen … No test within a single repeat … Within each repeat … Planning the next experiment… | Names of tabs, search box | no | KEEP | yes |
| 79 | Find one of {len(items)} {label.lower()} | Names of tabs, search box | no | KEEP | no |
| 128 | Cell-level screen | Names of tabs, search box | no | KEEP | yes |
| 157 | Nothing to plan here: without explainable features the targets are the fingerprint of each table and a labelled phenotype,… | Nothing to plan without a readout (one line) | no | KEEP | yes |
| 161 | Without a readout there is no default stopping rule: pass live\_session(setup, rules=(...)), a FOVBootstrapStrategy on a ta… | Nothing to plan without a readout (one line) | no | KEEP | yes |
| **`_style.py`** | | | | | |
| 174 | all fields (pooled) | Marker words and group labels | no | KEEP | no |
| 180 | all fields pooled | Marker words and group labels | no | KEEP | no |
| 191 | none of {n} {words} / {k} of {n} {words} | Marker words and group labels | no | KEEP | yes |
| **`_wording.py`** | | | | | |
| 21 | The false discovery rate is controlled within each family, not across the report. | How numbers and ranges are written | no | KEEP | yes |
| 298 | folder-to-folder / well-to-well | How numbers and ranges are written | no | KEEP | no |
| 315 | all FOVs (pooled) | How numbers and ranges are written | no | KEEP | no |
| **`_version.py`** | | | | | |
| 19 | MorphoCoverage (version unknown: not installed) | Program version | no | KEEP | no |
| **`_acquisition_scope.py`** | | | | | |
| 14 | fields with observations | Empty fields unknown: the FOV table was rebuilt | no | KEEP | no |
| 19 | The FOV table was rebuilt from the observations: fields acquired without observations are unknown, so the effort is underc… | Empty fields unknown: the FOV table was rebuilt | no | KEEP | no |
| **`workflows/_exploratory.py`** | | | | | |
| 49 | the covariance fingerprint / the fingerprint | The label "exploratory", once per section | no | KEEP | yes |
| 51 | the rare target | The label "exploratory", once per section | no | KEEP | yes |
| 62 | the positive control's check, on the definition of new | The label "exploratory", once per section | no | KEEP | no |
| 64 | beyond the mean | The label "exploratory", once per section | no | KEEP | yes |
| 101 | beyond the mean | The label "exploratory", once per section | no | KEEP | yes |

### 2. The data

257 places: 189 KEEP, 39 NUMBER, 2 HELP, 27 REMOVE.

| Line | Text pattern | What it tells | Already in a table or figure | Proposal | In my reports |
| --- | --- | --- | --- | --- | --- |
| **`retrospective/overview.py`** | | | | | |
| 78 | {len(members)} sub-experiments, each | Which conditions share a control | differences table: control column | NUMBER | no |
| 82 | {head} of {count(conditions, 'conditi..} and its own {control} in its own {count(held, 'biological re..} | Which conditions share a control | differences table: control column | NUMBER | yes |
| 89 | {head} with its own {control} in its own repeats: {each} | Which conditions share a control | differences table: control column | NUMBER | no |
| 94 | , empty fields unknown (the FOV table was rebuilt from the observations) | Empty fields unknown; no explainable features | no | KEEP | no |
| 96 | No explainable features: the other feature tables alone are read. | Empty fields unknown; no explainable features | no | KEEP | yes |
| 152 | / (assumed, not declared) | Conditions, repeats, wells, fields, cells, empty fields | "Your data" table | NUMBER | no |
| 164 | (one {unit} per field) / | Conditions, repeats, wells, fields, cells, empty fields | "Your data" table | NUMBER | yes |
| 179 | {axis}: {low\_to\_high(low, high)} planes per field, one field each. | Conditions, repeats, wells, fields, cells, empty fields | "Your data" table | NUMBER | no |
| 203 | each well analysed apart / {count(c\['groups'\], 'analys..} ({group\_columns(group\_cols)}), each analysed apart / every field… | Conditions, repeats, wells, fields, cells, empty fields | "Your data" table | NUMBER | no |
| 217 | ; {each} per condition and repeat | Conditions, repeats, wells, fields, cells, empty fields | "Your data" table | NUMBER | yes |
| 245 | ; {listing(alone, 4)} in no repeat with {control} / | Which condition and repeat are missing | "Your data" table: empty cell | KEEP | yes |
| 257 | {uneven} of the {len(every)} repeats{never} | Which condition and repeat are missing | "Your data" table: empty cell | KEEP | yes |
| 267 | one well per condition in each repeat | Conditions, repeats, wells, fields, cells, empty fields | "Your data" table | NUMBER | yes |
| 271 | ; {each} per condition and repeat / | Conditions, repeats, wells, fields, cells, empty fields | "Your data" table | NUMBER | yes |
| 278 | / (assumed, not declared) | Conditions, repeats, wells, fields, cells, empty fields | "Your data" table | NUMBER | no |
| 283 | , {c\['empty\_fields'\]} of them without {words} / | Conditions, repeats, wells, fields, cells, empty fields | "Your data" table | NUMBER | yes |
| 287 | {count(c\['objects'\], unit, ..}{declared} in {fields}{empty}; a field is identified by {', '.join(self.settings\['f..}. | Conditions, repeats, wells, fields, cells, empty fields | "Your data" table | NUMBER | yes |
| 303 | {axis} takes {low\_to\_high(low, high)} values per field: {words} of several planes, channels or frames of one field (declar… | Conditions, repeats, wells, fields, cells, empty fields | "Your data" table | NUMBER | no |
| 315 | , {int(per.min())} to {int(per.max())} per condition and repeat / , {int(per.iloc\[0\])} per condition and repeat / | Conditions, repeats, wells, fields, cells, empty fields | "Your data" table | NUMBER | yes |
| 320 | {count(self.counts\['technic..} ({technical\_col}, a well or a dish within a repeat{spread}). | Conditions, repeats, wells, fields, cells, empty fields | "Your data" table | NUMBER | yes |
| 332 | No condition or repeat column; the analysis groups are {', '.join(group\_cols)} ({count(c\['groups'\], 'group')}), each analy… | Conditions, repeats, wells, fields, cells, empty fields | "Your data" table | NUMBER | no |
| 337 | No condition or repeat column: every field is one group (all fields pooled). | Conditions, repeats, wells, fields, cells, empty fields | "Your data" table | NUMBER | no |
| 357 | no condition column | Conditions, repeats, wells, fields, cells, empty fields | "Your data" table | NUMBER | no |
| 365 | no repeat column (one implicit repeat) | Conditions, repeats, wells, fields, cells, empty fields | "Your data" table | NUMBER | no |
| 376 | ({len(table)} condition-and-repeat combinations: too many to list; DatasetOverview.layout holds them) | Fields and cells by condition and repeat | "Your data" table | NUMBER | yes |
| 405 | {status.marker} The data check found {count(len(self.warnings), ..} (check\_tables says where and how to fix each): | What the data check found | no | KEEP | yes |
| 595 | the same {column\_word(repeat\_col)} / the whole table | What the values were divided by | no | KEEP | yes |
| 597 | every feature divided by the mean of the control {named} {observations} of {where} | What the values were divided by | no | KEEP | yes |
| **`retrospective/_value_checks.py`** | | | | | |
| 48 | as given (not normalised) | Fields more alike than chance; few distinct values | no | KEEP | yes |
| 99 | Fields more alike than chance: {listed}: their field means agree more closely than {words} drawn at random would let them … | Fields more alike than chance; few distinct values | no | KEEP | no |
| 142 | as given; {listing(named, \_LISTED)} in every repeat of {control}, as after normalising to it, so {control} has no spread | The control has no spread: the values look already normalised (shorten) | no | KEEP | no |
| 167 | Few distinct values: {listing(named, \_LISTED)}: kept in the analysis; a mean, d or test on so few levels rests on the {wor… | Fields more alike than chance; few distinct values | no | KEEP | yes |
| **`retrospective/_feature_relations.py`** | | | | | |
| 55 | Duplicated or derived features | Features that repeat one measurement | no | KEEP | no |
| 235 | are copies / is a copy | Features that repeat one measurement | no | KEEP | no |
| 251 | {x} and {y} correlate at r = {\_r(found\['r'\])} | Features that repeat one measurement | no | KEEP | no |
| 255 | one measurement / close to one measurement, | Features that repeat one measurement | no | KEEP | no |
| 258 | {NAME}: {joined\_clauses(clauses)}: {what} counted {\_times(n)} in each test family; keep one of them. | Features that repeat one measurement | no | KEEP | no |
| 266 | {y} is a copy of {x} | Features that repeat one measurement | no | KEEP | no |
| 269 | {x} and {y} correlate at r = {\_r(relation\['r'\])} | Features that repeat one measurement | no | KEEP | no |
| 275 | {x} and {y} correlate at \|r\| ≥ {NEAR\_R} | Features that repeat one measurement | no | KEEP | no |
| 303 | one measurement / close to one measurement, | Features that repeat one measurement | no | KEEP | no |
| 305 | {NAME}: within each experiment, {joined\_clauses(clauses)}, a and b differing between experiments: {what} counted {\_times(n… | Features that repeat one measurement | no | KEEP | no |
| 310 | {NAME}: in {listing(place\['conditions'..} only, {joined\_clauses(clauses)}; elsewhere they are not one measurement, so the … | Features that repeat one measurement | no | KEEP | no |
| 329 | {NAME}: {len(rest)} more groups, starting with {listing(firsts, 4)}: each repeats one measurement in each test family; kee… | Features that repeat one measurement | no | KEEP | no |
| **`_integrity_text.py`** | | | | | |
| 42 | to {match.DIGITS} significant digits | Copied or repeated fields | no | KEEP | yes |
| 45 | Check where these fields came from (a file read or exported twice, a field identifier reused, a copy in another unit, a me… | Check where the fields came from | no | KEEP | no |
| 70 | Fields are named {group\_columns(columns)}. | Copied or repeated fields | no | KEEP | no |
| 86 | {found} in {fields} (structure to inspect, not a judgment) | Copied or repeated fields | no | KEEP | no |
| 88 | no check could be applied to these features | Copied or repeated fields | no | KEEP | no |
| 90 | nothing found, but copies can only be partly checked here | Copied or repeated fields | no | KEEP | yes |
| 91 | nothing found by the exact copy checks | Copied or repeated fields | no | KEEP | yes |
| 95 | copied small field | Copied or repeated fields | no | KEEP | yes |
| 114 | {count(settings.get('n\_fovs..} and {settings.get('n\_observatio..} {settings.get('observation\_..} checked on {count(len(fea… | How many fields could be compared (one line) | no | KEEP | no |
| 120 | Exact checks for copied data, {PRECISION}: {count(settings.get('n\_fovs..} and {settings.get('n\_observatio..} {settings.get… | How many fields could be compared (one line) | no | KEEP | yes |
| 157 | repeated within a field | Copied or repeated fields | no | KEEP | no |
| 167 | and {more} of findings (IntegrityResult.findings lists every one) | Copied or repeated fields | no | KEEP | no |
| 177 | repeated within a field | Copied or repeated fields | no | KEEP | no |
| 207 | repeated within a field | Copied or repeated fields | no | KEEP | no |
| 244 | {count(small, 'field')} held fewer than {count(settings\['min\_object..} | How many fields could be compared (one line) | no | KEEP | yes |
| 249 | {count(uniform, 'field')} fewer than {settings\['min\_objects'\]} distinct values of every continuous feature, so a coinciden… | How many fields could be compared (one line) | no | KEEP | no |
| 253 | Whole fields compared: {compared} of {n\_fovs}; {' and '.join(parts)}. / . | How many fields could be compared (one line) | no | KEEP | yes |
| 259 | {count(recurring, 'observat..} {recurs\|recur} in {match.RECURRING} or more fields (identical low-information objects, such… | How many fields could be compared (one line) | no | KEEP | no |
| 269 | Out of reach of these checks: a copy re-rounded to fewer than {match.DIGITS} significant digits, a block of fewer than {se… | Which copies these checks cannot find | no | REMOVE | yes |
| **`integrity.py`** | | | | | |
| 236 | repeated field summary | Name and detail of one copy finding | no | KEEP | no |
| 285 | fewer than {DISTINCTIVE\_FEATURES} continuous features ({len(chosen.continuous)}), so one shared observation can be a coinc… | Name and detail of one copy finding | no | KEEP | yes |
| 288 | copied small field | Name and detail of one copy finding | no | KEEP | yes |
| 292 | repeated within a field | Name and detail of one copy finding | no | KEEP | no |
| 311 | in the same order / in another order | Name and detail of one copy finding | no | KEEP | no |
| 318 | the same observations {order}, each feature scaled or shifted ({\_PRECISION}; a change of units?) | Name and detail of one copy finding | no | KEEP | no |
| 322 | copied field / reordered copy | Name and detail of one copy finding | no | KEEP | no |
| 323 | the same observations {order} ({\_PRECISION}) | Name and detail of one copy finding | no | KEEP | no |
| 370 | copied small field | Name and detail of one copy finding | no | KEEP | yes |
| 375 | {length} consecutive observations are the same ({\_PRECISION}), from observation {start\_i + 1} of the first field and {star… | Name and detail of one copy finding | no | KEEP | no |
| 379 | ; {n\_shared} observations are shared in all | Name and detail of one copy finding | no | KEEP | no |
| 387 | {n\_shared} of the first field's {int(rows.sizes\[i\])} observations appear among the second's {int(rows.sizes\[j\])} ({\_PRECIS… | Name and detail of one copy finding | no | KEEP | no |
| 410 | copied small field | Name and detail of one copy finding | no | KEEP | yes |
| 417 | the two fields hold the same single observation | Name and detail of one copy finding | no | KEEP | no |
| 419 | the {small} field's only observation is also in the {other} | Name and detail of one copy finding | no | KEEP | no |
| 421 | all {n\_shared} observations of the {small} field are also in the {other} | Name and detail of one copy finding | no | KEEP | no |
| 423 | {what} ({\_PRECISION}, in at least {DISTINCTIVE\_FEATURES} continuous features): a field too small for the whole-field check… | Name and detail of one copy finding | no | KEEP | no |
| 453 | {n} of its {int(rows.sizes\[i\])} observations appear more than once ({\_PRECISION}) | Name and detail of one copy finding | no | KEEP | no |
| 457 | the field holds its observations {low\_to\_high(start + 1, sta..} again from observation {again + 1} ({\_PRECISION}); {n} obs… | Name and detail of one copy finding | no | KEEP | no |
| 466 | repeated within a field | Name and detail of one copy finding | no | KEEP | no |
| 497 | repeated field summary … the same number of observations and the same mean of every feature, although the observations differ | Name and detail of one copy finding | no | KEEP | no |
| **`_integrity_tables.py`** | | | | | |
| 85 | each feature table apart: {..} | Copy checks made per table | no | KEEP | yes |
| **`workflows/_acquisition_block.py`** | | | | | |
| 88 | {count(anomalies.found, 'fi..} far from their condition and repeat | Fields far from the others; controls apart | no | KEEP | yes |
| 95 | controls apart in intensity | Fields far from the others; controls apart | no | KEEP | yes |
| **`workflows/_acquisition_gap.py`** | | | | | |
| 47 | Controls apart in intensity | Two controls far apart in intensity | no | KEEP | yes |
| 53 | the maps on raw values or centred per repeat, the separation of the conditions and the populations | Two controls far apart in intensity | no | KEEP | yes |
| 59 | {NAME} (see "What is in the dataset"): raw comparisons across experiments may show acquisition rather than biology. | Two controls far apart in intensity | no | KEEP | yes |
| 117 | {pair} differ {\_fold(first\['fold'\])} in median {first\['feature'\]} | Two controls far apart in intensity | no | KEEP | yes |
| 122 | {len(gaps) - \_PAIRS} more pairs of controls | Two controls far apart in intensity | no | KEEP | no |
| 124 | {'; '.join(parts)}: the experiments may have been imaged or processed differently, so raw comparisons across them, {\_SCOPE… | The controls may have been imaged differently (shorten) | no | KEEP | yes |
| 137 | centring per repeat leaves the difference between experiments within a repeat, so the centred view, / the maps, | Why the controls may differ and what it does to the maps | no | REMOVE (check) | no |
| 143 | Controls apart in intensity ({pairs}): {views} the separation of the conditions and the populations may show acquisition r… | Why the controls may differ and what it does to the maps | no | REMOVE (check) | yes |
| **`sampling_unit/acquisition.py`** | | | | | |
| 110 | ; {count(int(small\['fields'\]...} in {count(len(small), 'group')} of fewer than {MIN\_OTHER\_FIELDS + 1} fields counted, not … | Which groups could not be judged (one line) | no | KEEP | yes |
| 118 | the field medians do not vary within a condition and repeat | Which groups could not be judged (one line) | no | KEEP | no |
| 119 | no field judged, as {tied} | Which groups could not be judged (one line) | no | KEEP | yes |
| 121 | no field judged, as no condition and repeat holds {fields} fields{held} | Which groups could not be judged (one line) | no | KEEP | yes |
| 129 | on the log scale | On which scale the limit was computed | no | REMOVE | yes |
| 130 | on the log scale for {listing(logged)}, else on the values / | On which scale the limit was computed | no | REMOVE | yes |
| 137 | ; each field holds one {unit}, so this reads single {units} | Fields 5 SDs or more from the others | no | KEEP | yes |
| 144 | about {expected} expected by chance in the {values} values of a field and feature judged, were the differences Gaussian on… | How many such fields chance alone gives | number beside the count | NUMBER | yes |
| 151 | {number(ANOMALY\_Z)} SDs or more from the other fields of | Fields 5 SDs or more from the others | no | KEEP | yes |
| 155 | none: no field {far} its condition and repeat{how}, {scope} | Fields 5 SDs or more from the others | no | KEEP | yes |
| 160 | {count(self.found, 'field')} {far} {its\|their} condition and repeat{how}: {listed}; {self.\_chance()}; an engineering quali… | Fields 5 SDs or more from the others | no | KEEP | yes |
| 313 | log scale where positive | Fields 5 SDs or more from the others | no | KEEP | no |
| **`workflows/_before_compare.py`** | | | | | |
| 42 | Before you compare | Faults found by preprocessing (outlines, saturation, intensity shift) | no | KEEP | no |
| 44 | Before you read the results | Faults found by preprocessing (outlines, saturation, intensity shift) | no | KEEP | no |
| 46 | Only these signs of wrong outlines were looked for: open some images with their outlines to see whether they fit. | Only these signs were looked for | no | REMOVE (check) | no |
| 72 | what preprocessing found is not known | Faults found by preprocessing (outlines, saturation, intensity shift) | no | KEEP | yes |
| 73 | no report\_findings.json was read with the measurements | Faults found by preprocessing (outlines, saturation, intensity shift) | no | KEEP | yes |
| 80 | {NOT\_KNOWN\[:1\].upper()}{NOT\_KNOWN\[1:\]}: {findings.unknown}, so its warnings | Faults found by preprocessing (outlines, saturation, intensity shift) | no | KEEP | yes |
| 81 | &lt;p class="note"&gt;{html.escape(said)} cannot be shown here.&lt;/p&gt; | Faults found by preprocessing (outlines, saturation, intensity shift) | no | KEEP | yes |
| 100 | Preprocessing found {count(n, 'thing')} to solve before the conditions are compared. {each} can look like a difference bet… | Faults found by preprocessing (outlines, saturation, intensity shift) | no | KEEP | no |
| 108 | Preprocessing found nothing to solve first in what it checked. This does not say that nothing is wrong: | "Nothing found" does not prove nothing is wrong | no | REMOVE (check) | no |
| 113 | What to do / What to do for each | Faults found by preprocessing (outlines, saturation, intensity shift) | no | KEEP | no |
| 114 | {what} is on preprocessing's page: {findings.page} | Faults found by preprocessing (outlines, saturation, intensity shift) | no | KEEP | no |
| 194 | , and {others} more {thing\|things} to solve first | Faults found by preprocessing (outlines, saturation, intensity shift) | no | KEEP | no |
| 195 | {about\[0\]}{more if others else ''} {CHECK\_FIRST}: the difference may come from | The difference may come from a fault found | no | KEEP | no |
| 201 | preprocessing: {things} to solve first{ {CHECK\_FIRST}\|} | Faults found by preprocessing (outlines, saturation, intensity shift) | no | KEEP | no |
| **`workflows/_cells_per_field.py`** | | | | | |
| 35 | Missing outlines can cause this: check them first. | Check the outlines first | no | KEEP | no |
| 36 | Cells cut into pieces can cause this: check the outlines first. | Check the outlines first | no | KEEP | no |
| 37 | Missing outlines, or cells cut into pieces, can cause this: check the outlines first. | Check the outlines first | no | KEEP | no |
| 98 | about {\_about(cells)} in {name} and {\_about(others)} in {control} | Far fewer outlined cells in one condition | no | KEEP | no |
| 100 | , {side} in {repeats} of {repeats} repeats / | Far fewer outlined cells in one condition | no | KEEP | no |
| 104 | Outlined {words} per field: {'; '.join(parts)}{more}. {\_advice(found)} | Far fewer outlined cells in one condition | no | KEEP | no |
| **`workflows/_entry_measured.py`** | | | | | |
| 116 | Only measured values count: {count(total, 'value')} that the feature extraction marks as not measured {is\|are} left out of… | Images that failed, values not measured, specks | no | KEEP | no |
| 122 | {numbers} of them {holds\|hold} a number in the exported tables, read here as missing. | Images that failed, values not measured, specks | no | KEEP | no |
| 126 | {count(measured.unexplained..} without a recorded reason. | Images that failed, values not measured, specks | no | KEEP | no |
| 129 | No measured value is left in {names}, which no analysis reads. | Images that failed, values not measured, specks | no | KEEP | no |
| 167 | condition {name}, biological repeat {group} | Images that failed, values not measured, specks | no | KEEP | no |
| 188 | {count(len(images), 'image')} failed when the features were measured, and what could not be measured is missing from this … | Images that failed, values not measured, specks | no | KEEP | no |
| 223 | Look at the masks first: {specks} of {len(area)} {plural} are far smaller than the others (area below {rate(SPECK\_AREA)} o… | Images that failed, values not measured, specks | no | KEEP | no |
| 243 | The feature extraction left out {dropped} of the {kept + dropped} {plural} of these fields before this analysis{why}. Ever… | Images that failed, values not measured, specks | no | KEEP | no |
| 248 | {count(len(lost), 'more fie..} held {plural}, all of them left out by the feature extraction: not analysed, and not counte… | Images that failed, values not measured, specks | no | KEEP | no |
| **`workflows/_entry_input.py`** | | | | | |
| 49 | a feature table's setting; a feature output's tables are read as exported | Input notes: FOV table rebuilt, no field column, empty columns dropped | no | KEEP | no |
| 56 | The FOV table was rebuilt from the observations (no entry.fovs was given): fields without observations cannot be counted, … | Input notes: FOV table rebuilt, no field column, empty columns dropped | no | KEEP | no |
| 61 | No column names a field of view, so each row is read as its own sampling unit. To use a field, a well or an animal instead… | Input notes: FOV table rebuilt, no field column, empty columns dropped | no | KEEP | no |
| 79 | a folder without an export / not there | Input notes: FOV table rebuilt, no field column, empty columns dropped | no | KEEP | no |
| 105 | the user's: a feature table has no producer manifest to verify against | Input notes: FOV table rebuilt, no field column, empty columns dropped | no | KEEP | no |
| 125 | / is not the one its record lists | Input notes: FOV table rebuilt, no field column, empty columns dropped | no | KEEP | no |
| 127 | is no longer there | Input notes: FOV table rebuilt, no field column, empty columns dropped | no | KEEP | no |
| 130 | cannot be read ({reason.replace(str(folder ..}) | Input notes: FOV table rebuilt, no field column, empty columns dropped | no | KEEP | no |
| 132 | the {FINDINGS\_FILE} beside the table {why} | Input notes: FOV table rebuilt, no field column, empty columns dropped | no | KEEP | no |
| 144 | Feature columns that hold no value in any row were dropped: {', '.join(loaded.dropped)}. | Input notes: FOV table rebuilt, no field column, empty columns dropped | no | KEEP | no |
| **`workflows/_missing_features.py`** | | | | | |
| 45 | the analyses that read every feature at once (the maps, the populations, the separation, unusual observations, the whole-t… | Features or cells left out for missing values | no | KEEP | yes |
| 70 | the observation table's features / the explainable features | Features or cells left out for missing values | no | KEEP | no |
| 130 | , so its control mean is negative / | Features or cells left out for missing values | no | KEEP | no |
| 190 | {count(len(left), 'feature')} left out of {READERS}, with no value for more than {rate(MAX\_MISSING)} of the {setup.unit\_wo… | Features or cells left out for missing values | no | KEEP | yes |
| 197 | No column of {listing(gone)} is left, so they do not read it. | Features or cells left out for missing values | no | KEEP | no |
| 231 | Kept although more than {rate(MAX\_MISSING)} of the {units} measured in their table have no value, as the Setup names them:… | Features or cells left out for missing values | no | KEEP | no |
| 248 | without any value of {name}, not measured there, … with a missing value of {name} | Features or cells left out for missing values | no | KEEP | no |
| 253 | {count(int(lost.sum()), uni..} {words} left out of these analyses{\_by\_condition(rows, lost)}. | Features or cells left out for missing values | no | KEEP | no |
| 267 | no own control … no condition to centre on | Features or cells left out for missing values | no | KEEP | yes |
| **`workflows/_normalised.py`** | | | | | |
| 48 | / by the maps and the populations | Features that could not be normalised | no | KEEP | no |
| 56 | Not assessed on the values normalised to the control: {listing(named, 4)}. | Features that could not be normalised | no | KEEP | no |
| 58 | {text.strip()} The other features are normalised without {without}. / | Features that could not be normalised | no | KEEP | no |
| **`workflows/_sampling_unit.py`** | | | | | |
| 45 | Sampling unit: each row, as no column names a field of view and none was chosen. | Which column is the sampling unit | no | KEEP | no |
| 50 | Not assessed: no field recorded. Each row counts as one field for comparing the conditions only. | Which column is the sampling unit | no | KEEP | no |
| 111 | The table has {named}: if it names the field, choose it as the sampling unit (in Python, Setup(fov\_col={like\[0\]})). | Which column is the sampling unit | no | KEEP | no |
| 115 | The table's {listing(\[repr(c) for c in ..} is empty. | Which column is the sampling unit | no | KEEP | no |
| 117 | Where this report says field, read row.{found} | Which column is the sampling unit | no | KEEP | no |
| 213 | {said}. Where this report says field, read {column}. | Which column is the sampling unit | no | KEEP | no |
| 214 | {said}, in place of the field of view. | Which column is the sampling unit | no | KEEP | no |
| **`_single_values.py`** | | | | | |
| 135 | {int(objects\[READINGS\_COLUM..} readings of {len(objects)} {many}: the readings of each {one} are averaged first, so each {… | Readings averaged per sample | no | KEEP | no |
| **`_single_levels.py`** | | | | | |
| 139 | No {word} column: all rows are read as one {word}, named {SINGLE\_LEVEL} | No condition or repeat column | no | KEEP | no |
| 142 | {..}; reproducibility across biological repeats cannot be assessed. | No condition or repeat column | no | KEEP | no |
| 155 | nothing is compared / the t test across biological repeats is skipped | No condition or repeat column | no | KEEP | no |
| 160 | No {word} column was found. … neither table has a {level} column. … Name the column that holds the {words}: in the setting… | No condition or repeat column | no | KEEP | no |
| **`_too_few.py`** | | | | | |
| 24 | {MIN\_PER\_REPEAT} in a typical repeat (the median) and {MIN\_VALUES} in total, for the condition and for its control | Too few values for a test | no | KEEP | no |
| 28 | too few values for the exploratory test, which needs {ENOUGH\_VALUES} | Too few values for a test | no | KEEP | no |
| 30 | for the features with enough values ({ENOUGH\_VALUES}) | Too few values for a test | no | KEEP | no |
| **`workflows/_feature_space.py`** | | | | | |
| 262 | ; novelty, unusual observations and the populations weigh each table by MFA, so a table of many columns does not outweigh … | How several feature tables were weighed and centred | no | REMOVE | yes |
| 268 | Explainable features by table: {by\_table}. The columns of an explainable table are explainable features, each tested one b… | Names and number of columns of each table | settings table | NUMBER | yes |
| 293 | the copy checks, unusual observations / the copy checks | How several feature tables were weighed and centred | no | REMOVE | yes |
| 295 | {features\_words(setup)}. With no explainable features, each table is tested whole (the whole-table test of question 9) and… | Names and number of columns of each table | settings table | NUMBER | yes |
| 300 | non-explainable / other | How several feature tables were weighed and centred | no | REMOVE | yes |
| 302 | {features\_words(setup)}. The {others} tables are never tested feature by feature: they are tested whole, beside the featur… | Names and number of columns of each table | settings table | NUMBER | yes |
| 323 | {explainable} and {columns} of the other table {next(iter(declared))} | Names and number of columns of each table | settings table | NUMBER | yes |
| 324 | {explainable} and {columns} of {len(declared)} other tables | Names and number of columns of each table | settings table | NUMBER | yes |
| 377 | , each of their {len(blocks)} tables weighted by MFA | In which space unusual cells were judged | no | REMOVE | yes |
| 380 | the readout {setup.readout} alone | In which space unusual cells were judged | no | REMOVE | yes |
| 384 | the weighted combined space of {names} (each table divided by its first singular value; there are no explainable features)… | In which space unusual cells were judged | no | REMOVE | yes |
| 510 | the condition / the conditions | How several feature tables were weighed and centred | no | REMOVE | yes |
| 511 | in every repeat | How several feature tables were weighed and centred | no | REMOVE | yes |
| 519 | , so the centred view shows no difference between these conditions / | How several feature tables were weighed and centred | no | REMOVE | yes |
| 520 | of the conditions in every repeat of its sub-experiment: {'; '.join(parts)}{erased} | How several feature tables were weighed and centred | no | REMOVE | yes |
| 535 | Batch: the other tables are not centred, as no condition is in every repeat of a sub-experiment; they are read as given. | A condition left out of the centred values | no | KEEP | yes |
| 538 | centred per biological repeat on the median of the per-condition medians | How several feature tables were weighed and centred | no | REMOVE | yes |
| 544 | ; {named} {verb} left out of the centred values, as no condition is in every repeat of its sub-experiment | A condition left out of the centred values | no | KEEP | no |
| 548 | the centred map | How several feature tables were weighed and centred | no | REMOVE | yes |
| 549 | the separation of the conditions | How several feature tables were weighed and centred | no | REMOVE | yes |
| 552 | the centred map reads them | How several feature tables were weighed and centred | no | REMOVE | yes |
| 553 | Batch: the other tables {how}; {reads}, never a test. | How several feature tables were weighed and centred | no | REMOVE | yes |
| **`workflows/_contrasts.py`** | | | | | |
| 198 | the controls {names} have no condition under them and no parent, so no condition would be compared with its own control: d… | Which control each condition is compared with | differences table: control column | KEEP | no |
| 209 | {child} is listed twice under control {first} | Which control each condition is compared with | differences table: control column | KEEP | no |
| 212 | {child} is listed under control {first} and linked to the parent {second}: a control is compared with one reference, so ke… | Which control each condition is compared with | differences table: control column | KEEP | no |
| 216 | {child} belongs to two controls, {first} and {second}: a condition belongs to one control (link controls with control\_pare… | Which control each condition is compared with | differences table: control column | KEEP | no |
| 398 | left out of the normalised values where their own control is not imaged: {shown} | Which control each condition is compared with | differences table: control column | KEEP | yes |
| 407 | {..} / Contrasts: as declared in the contrast table (contrasts.csv) | Which control each condition is compared with | differences table: control column | KEEP | no |
| 491 | unusual observations, new states for the positive control and the fields to check | Which control each condition is compared with | differences table: control column | KEEP | yes |
| 502 | the figures, the normalised maps, the populations, the separation, {\_BIOLOGY}, the fingerprint and the outcomes judged on … | Which analyses read the normalised values | no | REMOVE | yes |
| 509 | the figures, the normalised maps, the populations, the separation, {\_BIOLOGY}, the fingerprint and the outcomes judged on … | Which analyses read the normalised values | no | REMOVE | yes |
| 547 | every feature divided by the mean of each condition's own control in the same biological repeat (a control by its parent's… | Which analyses read the normalised values | no | REMOVE | yes |
| **`workflows/_pairing.py`** | | | | | |
| 313 | the positive control, {control\_name(positive.sele..}, is declared but was not checked: the report checks it only when the … | Repeats could not be paired; what did not run | no | KEEP | no |
| 323 | comparing unusual observations and fields with the control | Repeats could not be paired; what did not run | no | KEEP | no |
| 324 | enrichment against the control | Repeats could not be paired; what did not run | no | KEEP | no |
| 326 | normalising to the control, and {reads} | Repeats could not be paired; what did not run | no | KEEP | no |
| 328 | the positive control | Repeats could not be paired; what did not run | no | KEEP | yes |
| 337 | {EXPLORATORY\_SCREEN} screen only ({refused.code}): the biological repeats could not be paired with the control, so each co… | Repeats could not be paired; what did not run | no | KEEP | yes |
| 417 | The biological repeats could not be {could} ({refused.code}): what the report reads per repeat without a control (the anal… | Repeats could not be paired; what did not run | no | KEEP | no |
| **`_repeat_groups.py`** | | | | | |
| 164 | the {EXPLORATORY\_SCREEN} screen still runs {WHERE\_ENOUGH}, each condition against the control over the whole table ({scree… | How repeats and conditions were named | no | KEEP | no |
| 479 | Repeats are paired by their repeat group ({REPEAT\_GROUP\_COLUMN}), not by folder label: {'; '.join(parts)}. | How repeats and conditions were named | no | KEEP | no |
| 488 | Conditions are named by their ID ({CONDITION\_ID\_COLUMN}), each beside its folder label: {'; '.join(parts)}. | How repeats and conditions were named | no | KEEP | no |
| **`workflows/_html_cards.py`** | | | | | |
| 111 | (listed under “Fields to check”) | Rows of "data checks" and "fields to check" | no | KEEP | yes |
| 174 | far from its condition and repeat: {row\['feature'\]}, {abs(row\['z'\])} SDs {side}, {difference\_words(row)} | Rows of "data checks" and "fields to check" | no | KEEP | yes |
| 254 | &lt;li&gt;and {more} more (the heatmap below)&lt;/li&gt; | One line per condition: reproducible features, largest change | differences table | NUMBER | no |
| 328 | ; the same direction in every repeat, not significant: {trend} | One line per condition: reproducible features, largest change | differences table | NUMBER | yes |
| 336 | that {go} the same way in both repeats / | One line per condition: reproducible features, largest change | differences table | NUMBER | yes |
| 340 | described only, too few values for the {unit}-level screen | Not run, not judged or left out, with the reason (one line) | differences table | KEEP | no |
| 343 | ; beyond the mean, the distribution differs for {listing(beyond, 4)} | One line per condition: reproducible features, largest change | differences table | NUMBER | no |
| 352 | no single feature yet / not shown yet | One line per condition: reproducible features, largest change | differences table | NUMBER | no |
| 357 | no candidate in the {unit}-level screen | One line per condition: reproducible features, largest change | differences table | NUMBER | yes |
| 360 | This is not evidence of no effect. | Not significant is not evidence of no effect | no | HELP (check) | yes |
| 382 | Largest change: {row.feature} {\_change(row)}, {way} in {held}{q}. {NOT\_NO\_EFFECT} | The largest change, singled out | differences table: change | REMOVE | yes |
| 400 | one repeat: if repeats vary as they often do, this test finds a difference without any effect in {chance} of experiments (… | One repeat: the cell test cannot show reproducibility | no | HELP | yes |
| 424 | with {have}, no feature can be called reproducible (the test across repeats needs {MIN\_REPEATS}) / the design is declared … | Not run, not judged or left out, with the reason (one line) | cell-level table | KEEP | no |
| 437 | Compared with {controls}: {why}. The candidates of the {unit}-level screen ({screen\_role(unit)}): | How many candidates of the cell-level screen | cell-level table | NUMBER | yes |
| 460 | the {held\[0\]} biological repeats / the biological repeats, {span(held)} per condition | One line per condition: reproducible features, largest change | differences table | NUMBER | yes |
| 465 | Compared with {listing(controls, 8)}, the features reproducible across {across} (the paired t-test on the repeat means, ad… | One line per condition: reproducible features, largest change | differences table | NUMBER | no |
| 488 | &lt;li&gt;&lt;strong&gt;{count(len(quiet\[w\]), 'cond..}&lt;/strong&gt;: {html.escape(w)} ({html.escape(listing(quiet\[..}) / . Their changes: … | One line per condition: reproducible features, largest change | differences table | NUMBER | yes |
| 538 | {result.setup.readout}, compared with {listing(controls, 8)}, condition by condition: | One line per condition: reproducible features, largest change | differences table | NUMBER | yes |
| 576 | The declared label | One line per condition: reproducible features, largest change | differences table | NUMBER | yes |
| **`workflows/_html_data.py`** | | | | | |
| 139 | Everything this report was made with and from is inside this page: save any file with its button, no folder needed. The fi… | Everything is inside this page | no | REMOVE | yes |
| 148 | {tests} is not written beside the page: save it from here. | File list and download buttons | no | KEEP | yes |
| 152 | &lt;/p&gt;&lt;p class="note"&gt;Not found, so not attached: {names}. | File list and download buttons | no | KEEP | no |
| 154 | &lt;section class="card" id="files"&gt;&lt;h2&gt;Files&lt;/h2&gt;&lt;p class="note"&gt;{note}&lt;/p&gt;&lt;div class="table-wrap"&gt;&lt;table class="sortable"&gt;&lt;… | File list and download buttons | no | KEEP | yes |
| 219 | Repeat summaries (CSV) | File list and download buttons | no | KEEP | yes |
| 258 | Points, {values} (CSV) / Points (CSV) | File list and download buttons | no | KEEP | yes |
| 264 | Loadings, {values} (CSV) / Loadings (CSV) | File list and download buttons | no | KEEP | yes |
| **`normalize.py`** | | | | | |
| 230 | {label} has no control objects | Why a feature cannot be normalised | no | KEEP | yes |
| 236 | in {label}, the control mean of {listed} | Why a feature cannot be normalised | no | KEEP | yes |
| 317 | {repeat\_col}={repeat} / the whole table | Why a feature cannot be normalised | no | KEEP | yes |
| 355 | the control objects hold negative values of {listing(\[repr(f) for f in ..}: a feature that can change sign has no ratio sc… | Why a feature cannot be normalised | no | KEEP | no |
| 418 | normalize\_to\_control: {note}. | Why a feature cannot be normalised | no | KEEP | no |
| 476 | normalize\_to\_own: {note}. | Why a feature cannot be normalised | no | KEEP | no |
| **`applicability.py`** | | | | | |
| 78 | it has no column {listing(lacking, 2)} | Refusals about values marked "not measured" | no | KEEP | no |
| 80 | it has none of the columns that name an observation: {list(identity)} | Refusals about values marked "not measured" | no | KEEP | no |
| 83 | it needs the column {listing(without, 6)} to name one observation | Refusals about values marked "not measured" | no | KEEP | no |
| 99 | {feature} is a column of {listing(found, 4)}: name it once | Refusals about values marked "not measured" | no | KEEP | no |
| 105 | no table holds the feature {listing(unknown, \_SHOWN)} | Refusals about values marked "not measured" | no | KEEP | no |
| 115 | {count(len(extra), 'row')} matching no observation ({said}) | Refusals about values marked "not measured" | no | KEEP | no |
| 119 | {count(int(twice.sum()), 'v..} given more than once ({said}) | Refusals about values marked "not measured" | no | KEEP | no |
| 177 | the observation table | Refusals about values marked "not measured" | no | KEEP | no |
| 226 | the observation table | Refusals about values marked "not measured" | no | KEEP | no |
| 237 | the observation table | Refusals about values marked "not measured" | no | KEEP | no |

### 3. What was asked (the declaration)

110 places: 36 KEEP, 50 NUMBER, 5 HELP, 19 REMOVE.

| Line | Text pattern | What it tells | Already in a table or figure | Proposal | In my reports |
| --- | --- | --- | --- | --- | --- |
| **`workflows/_declaration.py`** | | | | | |
| 52 | Population summary: the mean of {setup.readout} over all {units}, within {tolerances} of its value on held-back fields. / … | The settings, one paragraph each | settings table: name, value | NUMBER | yes |
| 63 | Rare phenotype: not declared (no RareTarget in rare), so no answer below says whether a rare state was sampled enough. | What was not declared and what cannot be said therefore | settings table: "not given" | REMOVE | yes |
| 75 | by the column {name} / condition by condition | The settings, one paragraph each | settings table: name, value | NUMBER | yes |
| 76 | Experiments: declared {how}, each corrected on its own. | The settings, one paragraph each | settings table: name, value | NUMBER | no |
| 103 | Phenotypic fingerprint: not declared (no distribution criterion in fingerprint), so no answer below says whether the distr… | What was not declared and what cannot be said therefore | settings table: "not given" | REMOVE | yes |
| 107 | Phenotypic fingerprint: not declared (no distribution criterion in fingerprint), so the answers below speak of the mean, n… | What was not declared and what cannot be said therefore | settings table: "not given" | REMOVE | yes |
| 119 | Values: every declared feature divided by the mean of each condition's own control {setup.unit\_words} of the same repeat (… | The settings, one paragraph each | settings table: name, value | NUMBER | yes |
| 125 | Values: every declared feature divided by the mean of the control {control\_name(setup.referen..} {setup.unit\_words} of the… | The settings, one paragraph each | settings table: name, value | NUMBER | yes |
| 141 | Live decision: {NO\_TARGET\_WORDS}. / Live decision: a stop needs {\_needed(setup)} ({targets}); a rule decides only the targ… | The settings, one paragraph each | settings table: name, value | NUMBER | yes |
| 153 | every declared target | The settings, one paragraph each | settings table: name, value | NUMBER | yes |
| 154 | the targets of the declared objective, {chosen.value} | The settings, one paragraph each | settings table: name, value | NUMBER | no |
| 159 | Values: the other feature tables centred per biological repeat, on the median of the per-condition medians of the conditio… | The settings, one paragraph each | settings table: name, value | NUMBER | yes |
| 178 | Population summary: not declared (tolerances=()), the whole distribution being the aim, so the mean-precision rules are no… | What was not declared and what cannot be said therefore | settings table: "not given" | REMOVE | no |
| 184 | Population summary: none, as there is no readout (no explainable features, an embedding-only report), so the mean-precisio… | What was not declared and what cannot be said therefore | settings table: "not given" | REMOVE | yes |
| 199 | not assessed without a control / | Not run, not judged or left out, with the reason (one line) | settings table: name, value | KEEP | yes |
| 208 | each condition's own control, every value relative to that control in its repeat / the control, every value relative to th… | The settings, one paragraph each | settings table: name, value | NUMBER | yes |
| 212 | unusual {units} (against {against}{; exploratory\|}) | The settings, one paragraph each | settings table: name, value | NUMBER | yes |
| 220 | their weighted combined space / the {count(sum((len(c) for c in..} of {next(iter(tables), 'the ta..} | The settings, one paragraph each | settings table: name, value | NUMBER | yes |
| 227 | centred per biological repeat, against each condition's own control; exploratory / each relative to its own control's mean… | The settings, one paragraph each | settings table: name, value | NUMBER | yes |
| 237 | Representation: the other feature tables only | The settings, one paragraph each | settings table: name, value | NUMBER | yes |
| 238 | {tables\_only}; unusual {unusual}{then} definition of new. | The settings, one paragraph each | settings table: name, value | NUMBER | yes |
| 250 | no feature columns declared, so new phenotypes are not assessed; unusual {units} on the readout alone, the other tables ne… | Not run, not judged or left out, with the reason (one line) | settings table | KEEP | no |
| 254 | no feature columns declared, so unusual {units} and new phenotypes are not assessed | Not run, not judged or left out, with the reason (one line) | settings table | KEEP | yes |
| 258 | declared feature column | Columns read for new and unusual cells | settings table | NUMBER | yes |
| 261 | new phenotypes are not assessed (no definition of new: novelty) | Not run, not judged or left out, with the reason (one line) | settings table | KEEP | yes |
| 264 | {columns}; {new}, and unusual {units} are not assessed without a control | Not run, not judged or left out, with the reason (one line) | settings table | KEEP | yes |
| 268 | new phenotypes (new: {\_new\_words(setup)}) | Columns read for new and unusual cells | settings table | NUMBER | yes |
| 271 | {columns} for {seen}; unusual {units} are not assessed without a control | Not run, not judged or left out, with the reason (one line) | settings table | KEEP | yes |
| 274 | {columns} for {\_unusual\_words(setup, per\_..} and {new}, both exploratory | Columns read for new and unusual cells | settings table | NUMBER | yes |
| 283 | at least {least} similar {setup.unit\_words} / similar observations | The settings, one paragraph each | settings table: name, value | NUMBER | yes |
| 288 | {similar} that no other field shows | The settings, one paragraph each | settings table: name, value | NUMBER | yes |
| 289 | {similar} that fewer than {count(others, 'other field')} show | The settings, one paragraph each | settings table: name, value | NUMBER | yes |
| 298 | paired within each repeat when the FOV table has a repeat column (pair\_cols default), across the whole table otherwise | Positive control and pairing | settings table | NUMBER | yes |
| 302 | paired within each {listing(positive.pair\_cols)} (pair\_cols) | Positive control and pairing | settings table | NUMBER | yes |
| 305 | paired across the whole table, every repeat pooled (pair\_cols=()), so a shift between repeats can read as a detected pheno… | Pairing across repeats can read a repeat shift as an effect (shorten) | no | KEEP | no |
| 313 | the controls {listing(pooled)} pooled | Positive control and pairing | settings table | NUMBER | yes |
| 315 | Positive control: fields of {control\_name(positive.sele..} judged against {against} after {count(positive.fovs\_seen, ..}, … | Positive control and pairing | settings table | NUMBER | yes |
| 336 | (the default, rules=None: the mean-precision rule {sides} at {rate(setup.tolerances\[0\])}) | The settings, one paragraph each | settings table: name, value | NUMBER | yes |
| 341 | Stopping rules: {named}; assessed in the report, calibrated by optimise, run live. | The settings, one paragraph each | settings table: name, value | NUMBER | yes |
| 349 | The mean-precision rules stop when the {\_limited(setup)} of the mean is {cvs} of the mean, not on a bound of ±{rate(target… | Image fields at random positions; what the rule asks | no | HELP | yes |
| 374 | Image fields in a random or dispersed order. | Image fields at random positions; what the rule asks | no | HELP | yes |
| 377 | Acquisition order: no acquisition\_order\_col or stage\_cols, so nothing is checked and every stop {RANDOM\_SAMPLE\_ASSUMPTION}… | How the order check works | settings table: acquisition order | REMOVE | yes |
| 382 | a trend of the field means of {setup.readout} with {order} (Spearman) | How the order check works | settings table: acquisition order | REMOVE | yes |
| 385 | alike means in neighbouring fields by {listing(stage)} (Moran's I, permutation p-value), with the stage extent covered bes… | How the order check works | settings table: acquisition order | REMOVE | yes |
| 389 | Acquisition order: every stop, live and in the report, is printed with a check of the fields seen so far for {' and '.join… | How the order check works | settings table: acquisition order | REMOVE | yes |
| 399 | image fields in a random or dispersed order | How the order check works | settings table: acquisition order | REMOVE | yes |
| 403 | No acquisition order or stage coordinates, so the order is not checked: every stop {RANDOM\_SAMPLE\_ASSUMPTION}; {advice} | How the order check works | settings table: acquisition order | REMOVE | yes |
| 411 | alike neighbours by {listing(stage)} (Moran's I) | How the order check works | settings table: acquisition order | REMOVE | yes |
| 412 | Order check beside every stop: {' and '.join(tests)}. | How the order check works | settings table: acquisition order | REMOVE | yes |
| 415 | a flagged order trend is a caution, never a veto, and finding none does not show the fields to be a random sample of the w… | Image fields at random positions; what the rule asks | no | HELP | no |
| 432 | Population summary: the mean of {setup.readout} over all {setup.unit\_words}, within {tolerances} (judged on held-back fiel… | The settings, one paragraph each | settings table: name, value | NUMBER | yes |
| 474 | no phenotypic fingerprint declared (fingerprint), so the answers speak of the mean, not of the distribution of phenotypes … | What was not declared and what cannot be said therefore | settings table: "not given" | REMOVE | no |
| 489 | Positive control: fields of {control\_name(positive.sele..} against the control {control\_name(setup.referen..}; below {perc… | The settings, one paragraph each | settings table: name, value | NUMBER | yes |
| 497 | the positive control's fields are paired across the whole table (pair\_cols=()), so a shift between repeats can read as a d… | Pairing across repeats can read a repeat shift as an effect (shorten) | no | KEEP | no |
| 511 | Stopping rules: {rules}{default}; run live, calibrated by optimise. | The settings, one paragraph each | settings table: name, value | NUMBER | yes |
| 520 | the mean-precision rules stop when the {\_limited(setup)} of the mean is {cvs} of the mean, not on a ±{rate(targets\[0\])} bo… | Image fields at random positions; what the rule asks | no | HELP | yes |
| 538 | Values: each condition divided by its own control's mean in the same repeat; {normalised\_readers(several..}. | The settings, one paragraph each | settings table: name, value | NUMBER | yes |
| 543 | Values: features divided by the control mean of the same repeat; {normalised\_readers()}. | The settings, one paragraph each | settings table: name, value | NUMBER | yes |
| 556 | Live decision: {NO\_TARGET\_WORDS}. / Live decision: a stop needs {\_needed(setup)} ({targets}); a target no rule decides sta… | The settings, one paragraph each | settings table: name, value | NUMBER | yes |
| **`workflows/_declaration_rare.py`** | | | | | |
| 22 | Stopping rules and live decision: {NO\_FIELD}. | The rare phenotype asked for, and its rules | settings table | NUMBER | no |
| 29 | taken as right: with 40 {units} a field, 1 wrong label in 100 {units} makes a third of the fields without the phenotype co… | Labels are taken as right | no | HELP | yes |
| 51 | Rare phenotype: {target.phenotype}, present in {\_shares(setup, target)}, to be seen in at least {count(fields, 'field')} w… | The rare phenotype asked for, and its rules | settings table | NUMBER | yes |
| 56 | {line} The fields to see it are not assessed: no field recorded. | Not run, not judged or left out, with the reason (one line) | settings table | KEEP | no |
| 60 | At that field incidence the binomial plan asks for {needed} independent representative fields; fields that cluster the sta… | How the fields for a rare phenotype are counted | plan table | REMOVE | yes |
| 65 | The fields to see it are counted from the share of fields holding it in the data (“Did I sample enough?”); object prevalen… | How the fields for a rare phenotype are counted | plan table | REMOVE | yes |
| 71 | Without a field incidence or a label, no field count is planned: object prevalence is never converted to field incidence. | How the fields for a rare phenotype are counted | plan table | REMOVE | no |
| 76 | Judged with the label column {setup.rare\_label}: in the report from the fields acquired (“Did I sample enough?”), on held-… | The rare phenotype asked for, and its rules | settings table | NUMBER | yes |
| 82 | No label column: stated and planned for, not judged on held-back fields. | Not run, not judged or left out, with the reason (one line) | settings table | KEEP | no |
| 91 | ; judged on held-back fields with the label {setup.rare\_label}; the labels are {\_labels\_as\_right(setup.uni..} | The rare phenotype asked for, and its rules | settings table | NUMBER | yes |
| 103 | no rare phenotype declared (rare), so no answer says whether a rare state was sampled enough | The rare phenotype asked for, and its rules | settings table | NUMBER | no |
| 108 | Rare phenotype: {target.phenotype} in {\_shares(setup, target)}, to be seen in at least {count(target.min\_fov\_occur..} with… | The rare phenotype asked for, and its rules | settings table | NUMBER | yes |
| 113 | {line}; the fields to see it are not assessed: no field recorded. | Not run, not judged or left out, with the reason (one line) | settings table | KEEP | no |
| 119 | ; the binomial plan asks for {needed} representative fields | How the fields for a rare phenotype are counted | plan table | REMOVE | yes |
| 121 | ; the fields to see it are counted from the data | How the fields for a rare phenotype are counted | plan table | REMOVE | yes |
| 124 | no rare\_label column: the rare phenotype is not judged on held-back fields | Not run, not judged or left out, with the reason (one line) | settings table | KEEP | no |
| 132 | A state that fewer than {setup.resolved\_few\_fovs} other fields show is counted as seen in few fields (few\_fovs). | The rare phenotype asked for, and its rules | settings table | NUMBER | yes |
| 136 | Novelty: new as defined above. {few} | The rare phenotype asked for, and its rules | settings table | NUMBER | no |
| 139 | Novelty: 'Would one more field show something new?' is answered without a target (novelty\_target=None), and no novelty rul… | The rare phenotype asked for, and its rules | settings table | NUMBER | no |
| 146 | judged once in the report / judged in the report on the readout and the features, as live, so the next-field answer states… | The rare phenotype asked for, and its rules | settings table | NUMBER | no |
| 152 | Novelty rule: the upper bound of the chance that one more field shows something new at most {target} (novelty\_target) is o… | The rare phenotype asked for, and its rules | settings table | NUMBER | no |
| 157 | Report-only rule: with this definition of new, 'Did I sample enough?' also judges whether the chance that one more field s… | The rare phenotype asked for, and its rules | settings table | NUMBER | yes |
| 167 | ; seen in few fields: fewer than {setup.resolved\_few\_fovs} other fields | The rare phenotype asked for, and its rules | settings table | NUMBER | yes |
| 169 | Novelty: as defined{few}. | The rare phenotype asked for, and its rules | settings table | NUMBER | no |
| 171 | Novelty: answered without a target (novelty\_target=None){few}. | The rare phenotype asked for, and its rules | settings table | NUMBER | no |
| 174 | Novelty rule: nothing new ≤{target} is one of the stopping rules{few}. | The rare phenotype asked for, and its rules | settings table | NUMBER | no |
| 176 | Report-only rule: nothing new ≤{target}, judged by the report only (not live, not calibrated by optimise and benchmark){few}. | The rare phenotype asked for, and its rules | settings table | NUMBER | yes |
| **`workflows/_embedding_report.py`** | | | | | |
| 60 | not applicable: no explainable features | What does not apply without explainable features | no | KEEP | yes |
| 62 | the other feature tables centred per biological repeat (Batch, below), never divided | What does not apply without explainable features | no | KEEP | yes |
| 69 | ➖ Per feature (the difference from the control, the mean's precision): … ➖ Per feature (the discovery, the heatmap, SuperP… | What does not apply without explainable features | no | KEEP | yes |
| 117 | not applicable: no target declared; declare the fingerprint of a table (fingerprint) or a labelled phenotype (rare with ra… | What does not apply without explainable features | no | KEEP | yes |
| 123 | not applicable: unusual {units} are judged against the control, and none is declared | What does not apply without explainable features | no | KEEP | yes |
| 127 | not applicable: no biological repeat column, and the whole-table test compares the repeats | What does not apply without explainable features | no | KEEP | no |
| 230 | there is no readout / no mean target (tolerances=()) | What does not apply without explainable features | no | KEEP | no |
| 231 | not applicable: no stopping rule, as {why} | What does not apply without explainable features | no | KEEP | no |
| **`workflows/_fingerprint_space.py`** | | | | | |
| 88 | the covariance / the error | Which fingerprint was judged, or why not | no | KEEP | yes |
| 99 | Covariance fingerprint / Phenotypic fingerprint | Which fingerprint was judged, or why not | no | KEEP | yes |
| 105 | {title}: {named} (not assessable here, see "Did I sample enough?"). | Which fingerprint was judged, or why not | no | KEEP | yes |
| 107 | {title}: {named} (judged on held-back fields by optimise). | Which fingerprint was judged, or why not | no | KEEP | yes |
| 108 | {title}: {named}; judged on held-back fields. | Which fingerprint was judged, or why not | no | KEEP | yes |
| 117 | covariance fingerprint / fingerprint | Which fingerprint was judged, or why not | no | KEEP | yes |
| 134 | the explainable features | Which fingerprint was judged, or why not | no | KEEP | yes |
| 164 | holding / each holding | Which fingerprint was judged, or why not | no | KEEP | no |
| 166 | ; not assessable in {listing(few, 4)}, {hold} fewer than {SHARE} k, {count(SHARE \* self.compone..} | Which fingerprint was judged, or why not | no | KEEP | yes |
| 172 | ; not assessable in {listing(list(self.unvalued..}, {their} {units} without a value here: no own control in the repeat, or… | Which fingerprint was judged, or why not | no | KEEP | yes |
| 176 | read on its first {self.components} principal components (k at most a fifth of the median group's {count(self.median, unit… | Which fingerprint was judged, or why not | no | KEEP | yes |
| 202 | {named(self.nouns.get(c, 'f..} is not assessable: {r}. | Which fingerprint was judged, or why not | no | KEEP | yes |
| 215 | {what} is not assessable in {listing(few, 4)}: fewer than {SHARE} k, {count(SHARE \* int(r.compon..}. | Which fingerprint was judged, or why not | no | KEEP | no |
| 220 | {what} is not assessable in {listing(list(r.unvalued), 4)}: {units} without a value here, no own control in the repeat or … | Which fingerprint was judged, or why not | no | KEEP | no |
| 260 | no group holds {min\_fields} fields, so no group sets the number of its principal components | Which fingerprint was judged, or why not | no | KEEP | no |
| 271 | its median group holds {count(median, setup.unit\_w..}, and {MIN\_COMPONENTS} principal components need groups of at least {… | Which fingerprint was judged, or why not | no | KEEP | yes |

### 4. Fields to check

69 places: 60 KEEP, 3 NUMBER, 4 HELP, 2 REMOVE.

| Line | Text pattern | What it tells | Already in a table or figure | Proposal | In my reports |
| --- | --- | --- | --- | --- | --- |
| **`retrospective/inspection_text.py`** | | | | | |
| 44 | biology, technique or simply a large field / biology or technique | A listed field is not an error: look at the image | no | HELP | yes |
| 45 | None of these is called an error: look at the images to see whether it is {what}. | A listed field is not an error: look at the image | no | HELP | yes |
| 50 | a state no other field shows … sways a declared summary … an unusual count … unlike its stage neighbours | Reason names in the table | no | KEEP | yes |
| 58 | The influence on the {summary} was not checked in {groups}: it {reason} … Stage neighbours were not compared in {groups}: … | A reason that could not be judged (one line) | no | KEEP | yes |
| 136 | Influence on the result was not checked: {why}. / | No field stands out, or not checked | no | KEEP | yes |
| 142 | No field was checked: no reason was turned on (summaries, novelty, count\_ratio or stage\_cols), or none could be judged in … | No field stands out, or not checked | no | KEEP | no |
| 146 | No field stands out under the declared thresholds{which}.{unchecked} | No field stands out, or not checked | no | KEEP | yes |
| 166 | sways the result | Reason names in the table | no | KEEP | yes |
| 169 | a state fewer than {others} other fields show | Reason names in the table | no | KEEP | no |
| 202 | {count(len(listed), 'field')} to reopen in {count(group\_count, word)} | Which field, and why | fields-to-check table: field, reason, value | NUMBER | yes |
| 220 | {..}and {fields\_text(more)} more (report\_full.txt). | Which field, and why | fields-to-check table: field, reason, value | NUMBER | yes |
| 239 | {label}: fields to reopen before trusting the result | Which field, and why | fields-to-check table: field, reason, value | NUMBER | yes |
| **`retrospective/inspection.py`** | | | | | |
| 74 | fewer than {INFLUENCE\_MIN\_FIELDS} fields | Reason with its value | no | KEEP | yes |
| 208 | has a value in {SMALL\_GROUP} here | Reason with its value | no | KEEP | no |
| 223 | has negative values, so a relative change is undefined | Reason with its value | no | KEEP | no |
| 231 | has no value here | Reason with its value | no | KEEP | no |
| 233 | is 0 here, so a relative change is undefined | Reason with its value | no | KEEP | no |
| 268 | removing it {direction} the field-weighted {summary.label} by {percent(abs(change))} | Reason with its value | no | KEEP | yes |
| **`retrospective/_field_reasons.py`** | | | | | |
| 65 | no {words}; the median is {median} | Reason with its value | no | KEEP | yes |
| 67 | {count(int(held), unit, wor..}; the median is {median} | Reason with its value | no | KEEP | yes |
| 70 | {count(int(held), unit, wor..}; most fields have none (the median is 0) | Reason with its value | no | KEEP | no |
| 101 | novelty is not estimable | Reason with its value | no | KEEP | no |
| 116 | no other field shows / fewer than {others} other fields show | Reason with its value | no | KEEP | yes |
| **`retrospective/_stage_neighbours.py`** | | | | | |
| 22 | ; fields tied in distance taken by field name | How ties in distance are ordered | no | REMOVE | yes |
| 28 | {len(fovs)} fields, not more than the {k} neighbours compared | Reason with its value | no | KEEP | no |
| 30 | stage coordinates are missing | Reason with its value | no | KEEP | no |
| 38 | its {k} nearest fields | Reason with its value | no | KEEP | yes |
| 39 | {used} of its {k} nearest fields ({count(k - used, 'field')} without a value) | Reason with its value | no | KEEP | yes |
| 106 | its mean {feature} is {abs(z)} SD {above\|below} {\_neighbour\_words(valued, k)} (within {reach} {unit}{\_TIED if tied\[fov\] el… | Reason with its value | no | KEEP | yes |
| **`workflows/_html_fields.py`** | | | | | |
| 26 | Fields to look at (new states, exploratory) | Heading of the list | no | KEEP | yes |
| 28 | Fields holding a state no other field shows, by the declared definition of new: a rare phenotype, or an artefact. Explorat… | A listed field is not an error: look at the image | no | HELP | yes |
| 32 | &lt;p class="note"&gt;None of these is called an error: look at the images to see whether it is biology, technique or simply a l… | A listed field is not an error: look at the image | no | HELP | yes |
| 87 | &lt;p&gt;Please check these fields of view, and why:&lt;/p&gt;{..}{..} | Heading of the list | no | KEEP | yes |
| 101 | &lt;p&gt;These fields hold a state no other field shows:&lt;/p&gt; | Heading of the list | no | KEEP | yes |
| **`workflows/_result_influence.py`** | | | | | |
| 130 | {change(before, values)} to one no longer defined as a fold change | How the change moves without the field | no | KEEP | no |
| 133 | , the paired t-test's p from {p\_value(p\_before)} to {p\_value(p\_after)} | How the change moves without the field | no | KEEP | yes |
| 262 | {named}'s mean / the control's mean | How the change moves without the field | no | KEEP | yes |
| 264 | its change against the control / {named}'s change against it | How the change moves without the field | no | KEEP | yes |
| 269 | the change of {named} | How the change moves without the field | no | KEEP | yes |
| 276 | removing it {lowers\|raises} {side} of {readout} in this repeat (every {unit} weighing one, as in the test across repeats) … | How the change moves without the field | no | KEEP | yes |
| **`workflows/_one_per_field.py`** | | | | | |
| 103 | the mean-precision count rule is not checked with whole fields: each field holds one {unit}, so random {words} and whole f… | What does not apply with one value per image (one line) | no | KEEP | no |
| 107 | the labelled state | What does not apply with one value per image (one line) | no | KEEP | yes |
| 113 | whether {' or '.join(clustered)} {verb} in a few fields is not applicable: each field holds one {unit}, so a field holds a… | What does not apply with one value per image (one line) | no | KEEP | yes |
| 137 | {count(fields, 'field')} named among the acquisition anomalies {is\|are} not listed again as new states: each field holds o… | What does not apply with one value per image (one line) | no | KEEP | no |
| **`_unpaired.py`** | | | | | |
| 30 | nothing compared: no biological repeat holds both a condition and its control, an unpaired design ({UNPAIRED}); a conditio… | No repeat holds a condition and its control | no | KEEP | no |
| 37 | no condition and its control together in this biological repeat | No repeat holds a condition and its control | no | KEEP | yes |
| 39 | influence not assessed: no biological repeat holds both a condition and its control | No repeat holds a condition and its control | no | KEEP | no |
| 44 | only one biological repeat holds both a condition and its control, so there is no result across repeats to sway | No repeat holds a condition and its control | no | KEEP | yes |
| 47 | influence not assessed: one paired biological repeat | No repeat holds a condition and its control | no | KEEP | yes |
| 50 | is 0 here, so a relative change is undefined | No repeat holds a condition and its control | no | KEEP | no |
| 51 | no group could be tested by leaving one field out | No repeat holds a condition and its control | no | KEEP | yes |
| 58 | one paired biological repeat only for {listing(conditions)}, so there is no result across repeats to sway | No repeat holds a condition and its control | no | KEEP | yes |
| 63 | has negative values, so a relative change is undefined | No repeat holds a condition and its control | no | KEEP | no |
| 64 | has no value on one side of this repeat's comparison, so there is no result to sway | No repeat holds a condition and its control | no | KEEP | no |
| 82 | no value on one side of the comparison … no condition and its control together in the same repeat … one paired biological … | No repeat holds a condition and its control | no | KEEP | yes |
| 88 | one paired biological repeat for {listing(lone)} | No repeat holds a condition and its control | no | KEEP | no |
| 117 | influence not checked: {why} | No repeat holds a condition and its control | no | KEEP | yes |
| 120 | influence not assessed for {listing(lone)}: one paired biological repeat | No repeat holds a condition and its control | no | KEEP | yes |
| 137 | Unpaired design ({UNPAIRED}): no {word} holds both a condition and its control, as when each condition comes from differen… | No repeat holds a condition and its control | no | KEEP | no |
| 153 | {has\|have} no control field | No repeat holds a condition and its control | no | KEEP | yes |
| 155 | lacks the {} it holds / lack the {} they hold | No repeat holds a condition and its control | no | KEEP | no |
| 156 | control declared for a condition | No repeat holds a condition and its control | no | KEEP | no |
| 158 | The design pairs nothing ({UNPAIRED}): no repeat holds both a condition and its control, and {count(lacking, 'repeat')} {w… | No repeat holds a condition and its control | no | KEEP | yes |
| 163 | MorphoCoverage tests a condition across repeats only against the control of the same biological repeat, so with these tabl… | No repeat holds a condition and its control | no | KEEP | no |
| 179 | each condition against the control over the whole table; {screen\_role('observation')} | No repeat holds a condition and its control | no | KEEP | no |
| 182 | no biological repeat holds both a condition and its control, {UNPAIRED} | No repeat holds a condition and its control | no | KEEP | yes |
| 190 | no {word} holds both a condition and its control, as when each condition comes from different patients (an unpaired design… | No repeat holds a condition and its control | no | KEEP | yes |
| 205 | The candidates of the {unit}-level screen, in “Do the conditions differ?”, are exploratory: they say which features to watch. | Advice for the next experiment | no | REMOVE | no |
| 215 | No biological repeat holds both a condition and its control ({UNPAIRED}, an unpaired design), so no difference can be call… | No repeat holds a condition and its control | no | KEEP | no |

### 5. The maps (PCA, UMAP)

55 places: 33 KEEP, 6 NUMBER, 3 HELP, 13 REMOVE.

| Line | Text pattern | What it tells | Already in a table or figure | Proposal | In my reports |
| --- | --- | --- | --- | --- | --- |
| **`workflows/_html_maps.py`** | | | | | |
| 113 | No map of {listing(absent, 4)}: fewer than {MIN\_FEATURES} features vary there. | Controls and headings of the map | no | KEEP | no |
| 221 | fewer than {MIN\_FEATURES} features vary once normalised | Controls and headings of the map | no | KEEP | no |
| 417 | Neighbours sharing the condition, per repeat (CSV) | Controls and headings of the map | no | KEEP | yes |
| 461 | &lt;div class="viz" data-viz="embedding"&gt;&lt;div class="controls"&gt;&lt;span class="seg" role="group" aria-label="Feature table"&gt;{tab… | Controls and headings of the map | no | KEEP | yes |
| 496 | &lt;div class="viz-body"&gt;&lt;div class="pl-embed"&gt;&lt;/div&gt;&lt;div class="selection" aria-live="polite"&gt;&lt;/div&gt;&lt;/div&gt;&lt;p class="caption … | Controls and headings of the map | no | KEEP | yes |
| 526 | All {len(setup.columns)} features at once, {words}. | Which features the map reads | no | KEEP | yes |
| 528 | All {features\_words(setup)} at once, {words}. | Which features the map reads | no | KEEP | yes |
| 531 | All {features\_words(setup)} ({', '.join(setup.feature\_ta..}) at once, {words}: the weighted combined map first, then one p… | Which features the map reads | no | KEEP | yes |
| 535 | &lt;p&gt;{html.escape(intro)}&lt;/p&gt;&lt;p class="note"&gt;{html.escape(left)}&lt;/p&gt; / {viz}&lt;details&gt;&lt;summary&gt;Static PCA and UMAP (PNG and P… | Controls and headings of the map | no | KEEP | yes |
| 553 | the centred view takes out of the map / a control would let the centred view take out of the map | What centring would do to a batch | no | REMOVE (check) | no |
| 560 | repeats; values normalised to each repeat's control mean would take it out, but the report reads no control, so none are s… | What centring would do to a batch | no | REMOVE (check) | yes |
| 565 | repeats, which the normalised values ({divided}) take out.&lt;/p&gt;&lt;/div&gt; | What centring would do to a batch | no | REMOVE (check) | yes |
| 567 | repeats; values normalised to each repeat's control mean would take it out, but they are not shown: {html.escape(unnormali… | What centring would do to a batch | no | REMOVE (check) | yes |
| **`workflows/_html_map_text.py`** | | | | | |
| 26 | Divided by the control mean … Minus the repeat median | Names of the views | no | KEEP | yes |
| 30 | Centred per repeat | Names of the views | no | KEEP | yes |
| 33 | The values as measured, no correction. … Each explainable feature divided by the mean of its control in the same biologica… | What each view of the map does | no | REMOVE | yes |
| 47 | Under each map: of each observation's {K} nearest neighbours among the other observations of its biological repeat, never … | What the neighbours number means | no | HELP | yes |
| 60 | No separation of the conditions under the maps: the data hold one condition, so there is nothing to separate. | Why no separation is given | no | REMOVE | yes |
| 66 | Centred: each column of an other feature table minus a median of its biological repeat, which removes a shift shared by a … | What each view of the map does | no | REMOVE | yes |
| 87 | {own} of {len(columns)} tables, standardised, each table divided by its first singular value | Which tables the map reads | no | KEEP | no |
| 90 | {len(others)} other tables / the table {next(iter(others))} | Which tables the map reads | no | KEEP | yes |
| 92 | {own} and {count(sum(others.values())..} of {tables}, standardised, each table divided by its first singular value | Which tables the map reads | no | KEEP | no |
| 135 | {r.space}: all the tables at once, not ranked | How far conditions and repeats separate | number under each map; separation.csv | NUMBER | yes |
| 139 | &lt;p&gt;The repeats separate more than the conditions in {html.escape(', '.join(batc..}: there, a batch between repeats is larg… | The repeats separate more than the conditions | repeat share beside condition share | REMOVE (check) | no |
| 146 | &lt;p&gt;&lt;strong&gt;How far the conditions and the repeats separate in each feature table&lt;/strong&gt;&lt;/p&gt;&lt;div class="table-wrap"&gt;&lt;tabl… | How far conditions and repeats separate | number under each map; separation.csv | NUMBER | yes |
| 158 | no PCA or UMAP, as fewer than {MIN\_FEATURES} of the features vary. | No map: too few features vary | no | KEEP | no |
| 166 | each divided by its repeat's control mean | What each view of the map does | no | REMOVE | yes |
| 169 | each condition divided by its own control's mean in its repeat, the raw values being where levels across experiments are r… | What each view of the map does | no | REMOVE | yes |
| **`workflows/_html_map_sets.py`** | | | | | |
| 26 | population (groups found) | Axis names, variance explained | no | KEEP | no |
| 107 | , {many} PCs hold {percent(VARIANCE)} of it | Axis names, variance explained | no | KEEP | yes |
| 114 | to the right … towards the top | Strongest loadings in a sentence | arrows on the PCA; pca_loadings CSV | REMOVE | no |
| 123 | PC{axis}, strongest loadings: {named}; a feature with + is higher {side}. | Strongest loadings in a sentence | arrows on the PCA; pca_loadings CSV | REMOVE | no |
| 199 | PCA of {n} ({values} values): PC1 {percent(first)} and PC2 {percent(second)} of the variance{held}; arrows: {drawn}. | Axis names, variance explained | no | KEEP | yes |
| 217 | the loadings of the best-ranked features | Axis names, variance explained | no | KEEP | no |
| 221 | the {len(shown)} largest loadings, as no feature ranks | Axis names, variance explained | no | KEEP | no |
| 236 | UMAP of {n} ({values} values), {settings\['umap\_points'\]} observations (n\_neighbors {settings\['n\_neighbors'\]}, min\_dist {se… | Axis names, variance explained | no | KEEP | no |
| **`workflows/_html_map_highlight.py`** | | | | | |
| 24 | &lt;div class="highlight" hidden&gt;&lt;label class="colour-by-label"&gt;Highlight &lt;select class="highlight-by"&gt;&lt;option value=""&gt;nothi… | "Highlight" menu | no | KEEP | yes |
| **`workflows/_html_map_controls.py`** | | | | | |
| 28 | &lt;span class="note"&gt;Colour by and the selection use the {shown} best-ranked of {n\_features} features.&lt;/span&gt; / | "Colour by" note | no | KEEP | no |
| **`separation.py`** | | | | | |
| 135 | median over {count(int(row\['repeats'\]),..} / in its one repeat | Share of neighbours of the same condition, and by chance | under the map; separation.csv | NUMBER | no |
| 140 | {space}: {percent(row\['share'\])} of neighbours share the condition, against {percent(row\['chance'\])} by chance; {over}. | Share of neighbours of the same condition, and by chance | under the map; separation.csv | NUMBER | no |
| 144 | on the raw values, / | Share of neighbours of the same condition, and by chance | under the map; separation.csv | NUMBER | yes |
| 147 | Within a condition,{raw} {percent(row\['repeat\_share'\])} share the repeat, against {percent(row\['repeat\_chance..} by chance. | Share of neighbours of the same condition, and by chance | under the map; separation.csv | NUMBER | no |
| 151 | Here the repeats separate more than the conditions. | The repeats separate more than the conditions | no | REMOVE (check) | no |
| 154 | {count(int(row\['left\_out'\])..} with a missing value left out. | Cells left out | no | KEEP | no |
| 158 | no value here | Cells left out | no | KEEP | no |
| 159 | {count(int(dropped), unit)} of {where} left out: {why}. | Cells left out | no | KEEP | yes |
| 167 | as no biological repeat with two conditions has a second field of one of them (neighbours never come from an observation's… | Why no value | no | KEEP | no |
| 170 | as no biological repeat holds two conditions | Why no value | no | KEEP | no |
| 179 | Each condition is imaged in one well per biological repeat, no within-repeat technical replication, so a difference betwee… | A difference between wells looks like a separation | no | HELP | no |
| 185 | The wells are not given, so a difference between the wells of the conditions reads here as a separation of the conditions. | A difference between wells looks like a separation | no | HELP | yes |
| **`plots_embedding.py`** | | | | | |
| 70 | in no group or in {count(more, 'smaller group')} / in no group | Axis names and legend of the static map | no | KEEP | no |
| 239 | PC1 ({percent(first)} of the variance) | Axis names and legend of the static map | no | KEEP | no |
| 240 | PC2 ({percent(second)} of the variance) | Axis names and legend of the static map | no | KEEP | no |
| 242 | PCA of {count(n\_features, 'feature')}, standardised; {count(len(points), unit)}; arrows: the features' loadings | Axis names and legend of the static map | no | KEEP | no |
| 259 | UMAP of {count(n\_features, 'feature')}, standardised; {count(settings\['umap\_point..} (n\_neighbors {settings\['n\_neighbors'\]… | Axis names and legend of the static map | no | KEEP | no |

### 6. Groups of cells

63 places: 23 KEEP, 18 NUMBER, 1 HELP, 21 REMOVE.

| Line | Text pattern | What it tells | Already in a table or figure | Proposal | In my reports |
| --- | --- | --- | --- | --- | --- |
| **`workflows/_populations.py`** | | | | | |
| 74 | “Do the conditions differ?” | Pointer to another section | no | REMOVE | yes |
| 206 | no change in {n} of {n} | Each group: cells, share per condition, repeats | groups table | NUMBER | no |
| 207 | mixed ({higher} higher, {lower} lower, of {n}) | Each group: cells, share per condition, repeats | groups table | NUMBER | no |
| 258 | Share differs / More common / Less common | Each group: cells, share per condition, repeats | groups table | NUMBER | no |
| 287 | {more} common in {t\['condition'\]} (exploratory; {inside}) | Where the group is more common, in words | groups table: share per condition, q | REMOVE | yes |
| 289 | {t\['condition'\]} {side} in every repeat, not significant ({inside}) | Where the group is more common, in words | groups table: share per condition, q | REMOVE | no |
| 291 | both repeats / {int(t\['repeats'\])} repeats | Where the group is more common, in words | groups table: share per condition, q | REMOVE | yes |
| 293 | {t\['condition'\]} {side} in {both}{versus}, not tested | Where the group is more common, in words | groups table: share per condition, q | REMOVE | yes |
| 319 | {side} in {t\['condition'\]} in every repeat, not significant ({inside}) | Where the group is more common, in words | groups table: share per condition, q | REMOVE | no |
| 322 | {more} common in {t\['condition'\]} (exploratory; {versus}{q}) | Where the group is more common, in words | groups table: share per condition, q | REMOVE | yes |
| 340 | {best\['population'\]}: {percent(best\['purity'\])} of its {units} carry the label {label}, and it holds {percent(best\['held'\]… | How the group matches the declared label | groups table: labelled, % | NUMBER | yes |
| 346 | {label\_words(best\['populati..} ({percent(best\['purity'\])} of them; it holds {percent(best\['held'\])} of the labelled ones);… | How the group matches the declared label | groups table: labelled, % | NUMBER | no |
| 351 | The {units} labelled {label}: {percent(best\['held'\])} of them in {best\['population'\]}, which they make {percent(best\['puri… | How the group matches the declared label | groups table: labelled, % | NUMBER | no |
| 359 | {name} is the declared rare phenotype, {label}: most of its {units} carry the label | Each group: cells, share per condition, repeats | groups table | NUMBER | yes |
| 371 | main (the rest) | Each group: cells, share per condition, repeats | groups table | NUMBER | yes |
| 386 | {found} to validate on the images | How many groups are "to validate", or are in one image | groups table: images, largest image % | REMOVE (check) | yes |
| 388 | {found}, {\|each }all in one image: not a result | How many groups are "to validate", or are in one image | groups table: images, largest image % | REMOVE (check) | no |
| 390 | all in one image / each all in one image | How many groups are "to validate", or are in one image | groups table: images, largest image % | REMOVE (check) | no |
| 391 | {found}: {left} to validate on the images, {single} {each} (not a result) | How many groups are "to validate", or are in one image | groups table: images, largest image % | REMOVE (check) | no |
| 398 | {shares}; {percent\_fine(max(none, 0.0))} of the {units} in none | Each group: cells, share per condition, repeats | groups table | NUMBER | yes |
| 444 | most different (vs {control}) / most different | Column names | no | KEEP | yes |
| 454 | rule ({{RELATIVE}; \|}held-out fields: found, right) … in largest field | Column names | no | KEEP | yes |
| 481 | {..} / the declared label (not tested again) / the rest (not tested) | Not run, not judged or left out, with the reason (one line) | groups table | KEEP | yes |
| 518 | no control to compare their shares | Each group: cells, share per condition, repeats | groups table | NUMBER | yes |
| 535 | {found}; {label\_words(labelled\[0\], s..}; its share is compared in {COMPARED\_IN} | How many groups were found | groups table | NUMBER | yes |
| 554 | {found}; no condition consistently enriched | How many groups were found | groups table | NUMBER | yes |
| 562 | (n = {held}: no test across repeats) | How many groups were found | groups table | NUMBER | yes |
| **`workflows/_population_context.py`** | | | | | |
| 56 | Defined by: each group's {units} against those of the control they are compared with, a group mostly of a control against … | Whether a group is "a shift, not a subpopulation" | groups table: largest condition, % | REMOVE | yes |
| 60 | Clustered on the values as given, not normalised to each condition's own control | Whether a group is "a shift, not a subpopulation" | groups table: largest condition, % | REMOVE | no |
| 62 | on values normalised to each condition's own control, as the experiments have their own controls | Whether a group is "a shift, not a subpopulation" | groups table: largest condition, % | REMOVE | yes |
| 83 | all in one image: not a result | The whole group is in one image | groups table: in largest image, % | NUMBER | no |
| 91 | mostly {condition}, {percent(share)} of its {units}: its shift, not a subpopulation | Whether a group is "a shift, not a subpopulation" | groups table: largest condition, % | REMOVE (check) | yes |
| 191 | for the control {reference}, {problem} | Why values could not be normalised | no | KEEP | no |
| 206 | its rule thresholds {listing(features)}, {what} with few distinct values: the rule rests on the {units} off the most commo… | Whether a group is "a shift, not a subpopulation" | groups table: largest condition, % | REMOVE | yes |
| **`workflows/_population_spaces.py`** | | | | | |
| 45 | the explainable features … the combined space | In which feature table a group was found | groups table: found in | KEEP | yes |
| 175 | {number} of {where} left out{of}: {found\['reason'\]} | In which feature table a group was found | groups table: found in | KEEP | yes |
| 209 | no own control … no condition to centre on | In which feature table a group was found | groups table: found in | KEEP | yes |
| 265 | found in {named} only | In which feature table a group was found | groups table: found in | KEEP | yes |
| 266 | found in {named} only; no rule in the explainable features describes it | In which feature table a group was found | groups table: found in | KEEP | no |
| 281 | Not found in the explainable features, so no rule in them describes {them}: {listing(named, 8)}. | How the search was done | no | REMOVE | yes |
| 305 | ; {count(missing, unit)} with a missing value left out | Not run, not judged or left out, with the reason (one line) | no | KEEP | no |
| 309 | the combined space of {features\_words(setup)} | How the search was done | no | REMOVE | yes |
| 313 | in each feature space apart: {listing(parts, 8)} | How the search was done | no | REMOVE | yes |
| **`workflows/_population_text_parts.py`** | | | | | |
| 27 | {count(settings\['observatio..} in all, every condition pooled, clustered on the {count(len(settings\['featur..} (HDBSCAN on… | How groups are searched and compared | no | REMOVE | yes |
| 35 | Every condition pooled, clustered {spaces\_method(pops, setup)}; in each, HDBSCAN on a UMAP of the robust standardisation, … | How groups are searched and compared | no | REMOVE | yes |
| 55 | {method}: not assessed: no {setup.unit\_word} has a value of every feature ({count(settings\['incomplete..} with a missing v… | No group, or too few cells | no | KEEP | no |
| 61 | not assessed: every {setup.unit\_word} misses a value | No group, or too few cells | no | KEEP | no |
| 64 | {method}: not clustered: too few {units} (or no feature that varies) for two clusters of {settings\['min\_cells'\]}. | No group, or too few cells | no | KEEP | yes |
| 69 | not clustered: too few {units} | No group, or too few cells | no | KEEP | yes |
| 74 | {method}: no candidate group passed the neighbours-inside check on these features ({percent(settings\['purity'\])} or more o… | No group, or too few cells | no | KEEP | yes |
| 80 | no group: no candidate group passed the check on these features | No group, or too few cells | no | KEEP | yes |
| 92 | Not compared: {listing(\[str(c) for c in u..} (no biological repeat shared with the control). | Conditions not compared, and why | no | KEEP | no |
| 104 | the design is declared unpaired / the biological repeats could not be paired with it | Conditions not compared, and why | no | KEEP | no |
| 108 | the control is declared, but was not used because {why} | Conditions not compared, and why | no | KEEP | no |
| 118 | Assumptions: The {units} of every condition are clustered together, then each condition is compared with its own control o… | Groups must be checked on the images; no test proves a cell type | no | HELP | yes |
| **`workflows/_population_rule_words.py`** | | | | | |
| 17 | times the control's mean | The rule that finds the group, and how well | groups table: rule, found %, right % | NUMBER | yes |
| 35 | , cells held out / | The rule that finds the group, and how well | groups table: rule, found %, right % | NUMBER | no |
| 54 | refitted with {units} held out (the group is in one field), finds {percent(row\['rule\_recall'\])} of its {units} / refitted … | The rule that finds the group, and how well | groups table: rule, found %, right % | NUMBER | no |
| 61 | picked by {rule}, fitted on all the {units}; the procedure, {held}, {percent(row\['rule\_precisio..} of those it picks being… | The rule that finds the group, and how well | groups table: rule, found %, right % | NUMBER | yes |
| **`workflows/_rule_values.py`** | | | | | |
| 70 | result.setup / replace(result.setup, normalize={CONTROL\_MEAN}) | Code that applies the rule (folded) | no | KEEP | yes |
| 77 | # The rule reads each value divided by the mean of its control in the same repeat. values = {setup}.prepared(objects, fovs… | Code that applies the rule (folded) | no | KEEP | yes |
| 89 | The rule reads each value divided by the mean of the control's {units} in the same repeat, so image the control first: a {… | Code that applies the rule (folded) | no | KEEP | yes |
| 101 | # # control\_objects: the cells of its control in the same repeat, imaged first # values = field\_objects\[{features}\] / cont… | Code that applies the rule (folded) | no | KEEP | yes |

### 7. Do the conditions differ

566 places: 291 KEEP, 92 NUMBER, 61 HELP, 122 REMOVE.

| Line | Text pattern | What it tells | Already in a table or figure | Proposal | In my reports |
| --- | --- | --- | --- | --- | --- |
| **`sampling_unit/reading_text.py`** | | | | | |
| 73 | reproducible across repeats | The verdict words | no | KEEP | yes |
| 74 | same direction in every repeat, not significant | The verdict words | no | KEEP | yes |
| 75 | not significant across repeats | The verdict words | no | KEEP | yes |
| 76 | not tested across repeats | The verdict words | no | KEEP | yes |
| 79 | not assessed across repeats | The verdict words | no | KEEP | yes |
| 80 | no consistent direction | The verdict words | no | KEEP | yes |
| 84 | no repeats paired | The verdict words | no | KEEP | yes |
| 88 | With {MIN\_REPEATS} biological repeats, very limited biological replication: each verdict gives the change in each repeat a… | With 3 repeats only large, steady effects are found | no | HELP | yes |
| 171 | no paired test: the change is the same in every {word} | Not run, not judged or left out, with the reason (one line) | differences table | KEEP | no |
| 173 | the paired test needs {count(MIN\_REPEATS, word)} | Not run, not judged or left out, with the reason (one line) | differences table | KEEP | yes |
| 176 | paired t-test on the {n} repeat means {uncorrected}q {p\_value(q)} | One paragraph per condition: change, direction, p, q, verdict | differences table | NUMBER | yes |
| 181 | ; on raw values q {p\_value(raw)} | One paragraph per condition: change, direction, p, q, verdict | differences table | NUMBER | yes |
| 197 | {percent\_fine(abs(fold - 1))} {lower\|higher} than the control | One paragraph per condition: change, direction, p, q, verdict | differences table | NUMBER | yes |
| 199 | mean {changed} / {changed} (geometric mean of the ratios per repeat) | One paragraph per condition: change, direction, p, q, verdict | differences table | NUMBER | yes |
| 219 | change {contrasts\_words(text, valu..} in the {MIN\_REPEATS} repeats, {change(effect, values)} overall{interval} | With 3 repeats only large, steady effects are found | no | HELP | yes |
| 233 | {listing(others, 2)} ({row\['target'\]}) not imaged in the same {word} | Not run, not judged or left out, with the reason (one line) | one row per reagent | KEEP | no |
| 243 | one repeat cannot show … the whole table cannot show | One paragraph per condition: change, direction, p, q, verdict | differences table | NUMBER | yes |
| 272 | lower / higher / mixed | One paragraph per condition: change, direction, p, q, verdict | differences table | NUMBER | yes |
| 276 | {direction} than the control over the whole table | One paragraph per condition: change, direction, p, q, verdict | differences table | NUMBER | yes |
| 303 | / Cohen's d {row\['d\_mean'\]} / Cohen's d per repeat, mean {row\['d\_mean'\]} | One paragraph per condition: change, direction, p, q, verdict | differences table | NUMBER | yes |
| 320 | {direction} than the control in its one {word} | One paragraph per condition: change, direction, p, q, verdict | differences table | NUMBER | yes |
| 325 | lower in {lower} and higher in {higher} of {n} {word}s | One paragraph per condition: change, direction, p, q, verdict | differences table | NUMBER | yes |
| 382 | {on}{listing(names, 4)} against {control}, {held} in a repeat | Several conditions share one small control (shorten) | no | KEEP | yes |
| 386 | Shared small control: {'; '.join(parts)}. These conditions are significant the same way against a control imaged in fewer … | Several conditions share one small control (shorten) | no | KEEP | no |
| 417 | its own control, {listing(controls, len(cont..} | One paragraph per condition: change, direction, p, q, verdict | differences table | NUMBER | yes |
| 420 | {unit}-level screen (exploratory) was not run, for too few values: | The cell-level test did not run | no | KEEP | no |
| 422 | {unit}-level screen (as Plot&Stats) is exploratory: it {compares\_the(units)}: | What the exploratory cell-level test says | no | HELP | yes |
| 452 | experiments as declared, in / sub-experiments, each with its own | Which conditions form one experiment | differences table: control column | KEEP | no |
| 453 | {held} / {control} in its own {held} | Which conditions form one experiment | differences table: control column | KEEP | no |
| 472 | both sets / all {sets} sets | Which conditions form one experiment | differences table: control column | KEEP | no |
| 474 | {condition}, imaged in {both} of {word}s, joins them into one sub-experiment of {count(members \* features, ..}. | Which conditions form one experiment | differences table: control column | KEEP | no |
| 518 | {feature}, {count(len(readings), 'cond..} over the whole table (no repeats paired, so no conclusion across repeats): | The verdict in one line | differences table: verdict | NUMBER | no |
| 523 | {feature}, {count(len(readings), 'cond..} in one {word} (n = 1, so no conclusion across repeats): | The verdict in one line | differences table: verdict | NUMBER | no |
| 527 | {feature}, {count(len(readings), 'cond..} across {each}: / against the control, each in {each} ({total} in all): | The verdict in one line | differences table: verdict | NUMBER | no |
| 571 | {unit}-level screen, {ONE\_REPEAT\_SCREEN} / exploratory {unit}-level screen | The verdict in one line | differences table: verdict | NUMBER | yes |
| **`sampling_unit/_reading_cells.py`** | | | | | |
| 27 | values normalised to each repeat's control … values normalised to each repeat's control, as declared in the Setup … the di… | The cell-level test in words | cell-level table | NUMBER | yes |
| 37 | The {words\[0\]}-level screen (exploratory) was not run{conditions}: it needs at least {MIN\_PER\_REPEAT} {words\[1\]} in a typi… | Too few values for the cell-level test | no | KEEP | no |
| 49 | Only Welch's t-test on the biological-repeat means can say whether the feature differs. | The test on repeat means decides reproducibility | no | HELP | no |
| 53 | The paired t-test on the repeat means decides alone. | The test on repeat means decides reproducibility | no | HELP | no |
| 55 | With {MIN\_REPEATS} biological repeats / With {MIN\_REPEATS} biological repeats that each hold the condition and its control… | The test on repeat means decides reproducibility | no | HELP | no |
| 61 | The values are described. {more}, a test on the repeat means can say whether the difference is reproducible. | The test on repeat means decides reproducibility | no | HELP | no |
| 138 | differences between fields are not counted here | What the cell-level test does not show | no | HELP | yes |
| 153 | a check of the data's distribution, not of reproducibility | What the cell-level test does not show | no | HELP | yes |
| 168 | one repeat cannot show how much repeats vary: at typical variation, with no real effect this test gives p ≤ {ALPHA} in {ch… | How often p ≤ 0.05 comes without an effect | cell-level table: last column | NUMBER (check) | no |
| 173 | what its p is for: at typical variation between biological repeats, which one repeat cannot show, it gives p ≤ {ALPHA} in … | How often p ≤ 0.05 comes without an effect | cell-level table: last column | NUMBER (check) | yes |
| 179 | with no real effect it gives p ≤ {ALPHA} in {least} of experiments like this one: {FIELDS\_NOT\_COUNTED} | How often p ≤ 0.05 comes without an effect | cell-level table: last column | NUMBER (check) | yes |
| 188 | it pools the control of repeats this condition was not imaged in | Why the raw test is not read | no | REMOVE | no |
| 190 | it lets the repeat with most {units} weigh more | Why the raw test is not read | no | REMOVE | no |
| 191 | it keeps a scale shared within each repeat | Why the raw test is not read | no | REMOVE | no |
| 201 | {words\[0\]}-level screen (exploratory) not run: too few values | Not run, not judged or left out, with the reason (one line) | cell-level table | KEEP | no |
| 206 | {words\[0\]}-level screen (exploratory) unresolved ({label}: beyond the precision of the values) | Not run, not judged or left out, with the reason (one line) | cell-level table | KEEP | no |
| 219 | ; the raw pooled test is not read here: {\_why\_raw(row, label, words..} | The cell-level test in words | cell-level table | NUMBER | no |
| 228 | {unit}-level screen's p and q are {ONE\_REPEAT\_SCREEN}: | One repeat: exploratory only | no | HELP | yes |
| 236 | the change / Cohen's d | The test on repeat means decides reproducibility | no | HELP | yes |
| 239 | the table holds no biological repeats to pair / {..} | The test on repeat means decides reproducibility | no | HELP | no |
| 242 | Reading, condition by condition, against {control}, over the whole table: the direction and {size}, a description; the des… | The test on repeat means decides reproducibility | no | HELP | no |
| 248 | Reading, condition by condition, against {control}, over the whole table: the direction and {size}; {why}, so the paired t… | The test on repeat means decides reproducibility | no | HELP | yes |
| 258 | Reading, condition by condition, against {control}, in one {word}: the direction and {size} of the {units} imaged in it, a… | The test on repeat means decides reproducibility | no | HELP | yes |
| 269 | Reading, condition by condition, against {control}, in {where}: the direction and {size} of {that repeat\|each}; whether a … | The test on repeat means decides reproducibility | no | HELP | yes |
| 277 | (with 3 repeats only large, consistent effects reach it) / | The test on repeat means decides reproducibility | no | HELP | yes |
| 279 | Same direction, not significant: on one side of the control in every repeat without reaching q ≤ 0.05, a consistent trend … | The test on repeat means decides reproducibility | no | HELP | yes |
| 287 | Reading, condition by condition, against {control}. Reproducible across repeats: the paired t-test on the biological repea… | The test on repeat means decides reproducibility | no | HELP | yes |
| **`sampling_unit/contrast_text.py`** | | | | | |
| 80 | The test and the effect sizes compare means: a difference confined to a subpopulation of {words} or to the shape of the di… | The tests compare means | no | HELP | yes |
| 84 | whole fields, treated as independent samples as declared (fields\_independent; if they came from a few wells or dishes, the… | Fields were declared independent (shorten) | settings table | KEEP | no |
| 113 | the control ({control\_name(control)}) / its own control | Tests and effect sizes within one repeat, in words | within-repeat table (full report) | REMOVE | yes |
| 116 | {words}, fields and {above} / {words} and fields | Tests and effect sizes within one repeat, in words | within-repeat table (full report) | REMOVE | yes |
| 118 | {settings\['feature'\]}, each condition against {against}{within}; the fields of a condition's analysis groups are pooled. C… | Tests and effect sizes within one repeat, in words | within-repeat table (full report) | REMOVE | yes |
| 122 | Feature {settings\['feature'\]}, each condition against {against}{within} | Tests and effect sizes within one repeat, in words | within-repeat table (full report) | REMOVE | yes |
| 125 | with the {technical\_named(shared, Fa..} as the unit / | Tests and effect sizes within one repeat, in words | within-repeat table (full report) | REMOVE | yes |
| 126 | and, where each side has at least two, {above} | Tests and effect sizes within one repeat, in words | within-repeat table (full report) | REMOVE | yes |
| 128 | {compared}. The fields of a condition's analysis groups are pooled for this comparison. {words.capitalize()} are compared … | Tests and effect sizes within one repeat, in words | within-repeat table (full report) | REMOVE | yes |
| 136 | no control fields | Column names | no | KEEP | no |
| 162 | tech. repeats / tech. | Column names | no | KEEP | yes |
| 166 | d on field means | Column names | no | KEEP | yes |
| 170 | over control SD, every {unit} | Column names | no | KEEP | yes |
| 176 | no own control in this repeat | Column names | no | KEEP | yes |
| 202 | only one technical repeat | Tests and effect sizes within one repeat, in words | within-repeat table (full report) | REMOVE | no |
| 208 | fewer than 2 fields … too few technical repeats | Not run, not judged or left out, with the reason (one line) | within-repeat table (full report) | KEEP | no |
| 228 | Within a repeat the conditions are described by their effect sizes; they are tested across repeats (the first table). | No test within a repeat, with the reason (one line) | no | KEEP | yes |
| 236 | no well-level test within a repeat in {which}{named}: {status} | No test within a repeat, with the reason (one line) | no | KEEP | no |
| 240 | no test over {over} in {which}{named}: {folder\_status(status, unit)} | No test within a repeat, with the reason (one line) | no | KEEP | no |
| 242 | no randomization test of the conditions: {status} | No test within a repeat, with the reason (one line) | no | KEEP | no |
| 259 | an infinite d is a perfect separation: no variation within either side | Tests and effect sizes within one repeat, in words | within-repeat table (full report) | REMOVE | no |
| 261 | the tests over {\_DECLARED} | Fields were declared independent (shorten) | settings table | KEEP | no |
| 270 | {key\[0\]} differs from the control at p &lt;= {P\_ALPHA} | A test within one repeat passes | within-repeat table: p | NUMBER | no |
| 273 | and the rare label / | Tests and effect sizes within one repeat, in words | within-repeat table (full report) | REMOVE | yes |
| 280 | ; where a side has fewer than two, they resample its fields only / | Tests and effect sizes within one repeat, in words | within-repeat table (full report) | REMOVE | no |
| 286 | The whole-field draws take the fields of {technical\_drawn(resampled)} drawn with replacement, so their same-sign share inc… | Tests and effect sizes within one repeat, in words | within-repeat table (full report) | REMOVE | yes |
| 296 | The draws resample these fields and {words}, not wells or repeats: a same-sign share describes these fields and is not a c… | Tests and effect sizes within one repeat, in words | within-repeat table (full report) | REMOVE | yes |
| 314 | JCS effect size (Marcotti et al. 2026: treated mean minus control mean, over the control SD) from every {observation\_words… | How often random draws keep the sign | no | REMOVE | yes |
| 322 | ; in draws of a fixed number of {words}, the share of draws with that sign (lowest to highest contrast): / : | How often random draws keep the sign | no | REMOVE | no |
| 335 | whole fields took | How often random draws keep the sign | no | REMOVE | yes |
| 349 | each condition and its control have one well in each repeat / the control has one well in each repeat / each condition has… | No test within a repeat, with the reason (one line) | no | KEEP | no |
| 357 | , no within-repeat technical replication | No test within a repeat, with the reason (one line) | no | KEEP | no |
| 361 | no well recorded, so treated as one well per condition and repeat | No test within a repeat, with the reason (one line) | no | KEEP | yes |
| 362 | too few technical repeats | No test within a repeat, with the reason (one line) | no | KEEP | no |
| 363 | too few wells a side for the test to reach p ≤ 0.05 | No test within a repeat, with the reason (one line) | no | KEEP | yes |
| 367 | some repeats hold no own control | No test within a repeat, with the reason (one line) | no | KEEP | yes |
| 375 | No condition to compare with the control. | No condition to compare | no | KEEP | no |
| 395 | No test within a single repeat: {text} | Tests and effect sizes within one repeat, in words | within-repeat table (full report) | REMOVE | yes |
| 398 | {WITHIN\_REPEAT\_HEAD}: {count(len(rows), 'contrast')}, one per condition and repeat, with Cohen's d on observations and on … | Tests and effect sizes within one repeat, in words | within-repeat table (full report) | REMOVE | no |
| 430 | whole fields (declared independent) / whole {technical\_named(unit)} | Tests and effect sizes within one repeat, in words | within-repeat table (full report) | REMOVE | no |
| 438 | , as few as {int(by\_unit\['distinct\_assi..} distinct assignments / | Tests and effect sizes within one repeat, in words | within-repeat table (full report) | REMOVE | yes |
| 443 | every assignment enumerated / {contrast.settings\['n\_permu..} shuffles where the assignments are more | Tests and effect sizes within one repeat, in words | within-repeat table (full report) | REMOVE | no |
| 449 | Randomization tests over {over}{fewest} ({exact}); p Bonferroni-corrected over {count(n, 'comparison')}; {WITHIN\_REPEAT\_RO… | Tests and effect sizes within one repeat, in words | within-repeat table (full report) | REMOVE | yes |
| 460 | whole {technical\_words(row\['permu..} ( / {row\['permutation\_unit'\]}; only {int(row\['distinct\_assignme..} distinct assignmen… | Tests and effect sizes within one repeat, in words | within-repeat table (full report) | REMOVE | yes |
| 465 | every assignment of the condition labels enumerated, so p is exact / {contrast.settings\['n\_permu..} shuffles of the condit… | Tests and effect sizes within one repeat, in words | within-repeat table (full report) | REMOVE | yes |
| 470 | {\_name(row, contrast.settin..}: randomization test over {shuffled}, {how}: p = {row\['p\_value'\]} (Bonferroni over {count(n\_… | Tests and effect sizes within one repeat, in words | within-repeat table (full report) | REMOVE | yes |
| 527 | No condition to compare with the control. | No condition to compare | no | KEEP | no |
| 547 | These tests within a repeat are {WITHIN\_REPEAT\_ROLE}. | Tests and effect sizes within one repeat, in words | within-repeat table (full report) | REMOVE | yes |
| 552 | JCS effect size (Marcotti et al. 2026: treated mean minus control mean, over the control SD) from draws of {words}: median… | Tests and effect sizes within one repeat, in words | within-repeat table (full report) | REMOVE | yes |
| **`sampling_unit/cells_text.py`** | | | | | |
| 96 | The randomization test over whole repeat folders still runs, because it shuffles whole repeat folders, not {units}; it is … | How the cell-level test is balanced and normalised | cell-level table: version | REMOVE | no |
| 112 | {d}, p unresolved (beyond the precision of the values) | p could not be resolved | no | KEEP | no |
| 135 | {count(held\_out\[0\], word)} the condition was not imaged in | How the cell-level test is balanced and normalised | cell-level table: version | REMOVE | yes |
| 138 | {word}s the condition was not imaged in ({numbers} of them) / ({span(held\_out)} of them) | How the cell-level test is balanced and normalised | cell-level table: version | REMOVE | no |
| 149 | The control means differ up to {shift}x between {word}s, so a raw test pooling them would compare each condition with othe… | Control means differ between repeats, x-fold | within "Your data": control mean per repeat | NUMBER | yes |
| 162 | so the test is also given balanced (each condition against the control of its own {word}s, the same number of {words} from… | How the cell-level test is balanced and normalised | cell-level table: version | REMOVE | yes |
| 181 | Balance: every {word} holds {words} within {percent(IMBALANCE - 1)} of the others, and each condition is compared with the… | How the cell-level test is balanced and normalised | cell-level table: version | REMOVE | yes |
| 189 | for {\_which(uneven, cells)}, one {word} holds more than {percent(IMBALANCE - 1)} more {words} than another on one side (up… | How the cell-level test is balanced and normalised | cell-level table: version | REMOVE | yes |
| 195 | for {\_which(others, cells)}, the control as provided is pooled from {\_pooled\_from(others, cells..} | How the cell-level test is balanced and normalised | cell-level table: version | REMOVE | yes |
| 199 | Balance: {'; and '.join(reasons)}; {\_also(cells, word, words)}where the control comes from the condition's own {word}s.{..… | How the cell-level test is balanced and normalised | cell-level table: version | REMOVE | yes |
| 243 | the balanced test balances the other {count(kept, word)} / one {word} alone would be left, so there is no balanced test an… | A repeat with very few cells (shorten) | "Your data" table | KEEP | no |
| 252 | {listing(conditions, 3)}: {word if one else f'{word}s'} {listing(list(names), 3)} {holds\|hold} very few {words} (under {pe… | A repeat with very few cells (shorten) | "Your data" table | KEEP | no |
| 313 | Not given as provided for {listing(pooled, 3)}: {its\|their} control would include {word}s the condition was not imaged in;… | Control repeats without this condition: not given (shorten) | no | KEEP | yes |
| 346 | {words} per repeat, condition / control | Column names and heading | no | KEEP | yes |
| 347 | gives p ≤ {ALPHA} with no effect | Column names and heading | no | KEEP | yes |
| 349 | Balanced over the repeats: | Column names and heading | no | KEEP | yes |
| 362 | q: the version the reading uses (balanced and normalised when given, else normalised) is corrected over the {features\_coun… | How the cell-level test is balanced and normalised | cell-level table: version | REMOVE | yes |
| 376 | p ≤ {ALPHA} where conditions do not differ (typical repeats) | How the cell-level test is balanced and normalised | cell-level table: version | REMOVE | yes |
| 391 | {\_unit(contrast).capitalize()}-level screen (as in Plot&Stats), describing the {words} imaged: Cohen's d on every {\_unit(c… | Column names and heading | no | KEEP | yes |
| 414 | {..} / gives p ≤ {ALPHA} with no effect | Column names and heading | no | KEEP | yes |
| 433 | The {\_unit(contrast)}-level test {compares\_the(words)}. Normalised: each value divided by its own repeat's control mean | How the cell-level test is balanced and normalised | cell-level table: version | REMOVE | yes |
| 451 | {\_unit(contrast).capitalize()}-level test (Cohen's d, randomization over the {words}): it {compares\_the(words)}, and it re… | What the cell-level test does not show | no | HELP | yes |
| 469 | Normalised: each value divided by the mean of its own repeat's control, which removes a scale both wells of a repeat share… | How the cell-level test is balanced and normalised | cell-level table: version | REMOVE | yes |
| 480 | Balanced: one permutation test against the control of the condition's own repeats, d the median over {BALANCED\_DRAWS} draw… | How the cell-level test is balanced and normalised | cell-level table: version | REMOVE | yes |
| **`sampling_unit/repeats_text.py`** | | | | | |
| 44 | lower in {n} of {n} | Direction and change across repeats, in words | differences table: change in each repeat | NUMBER | yes |
| 46 | higher in {n} of {n} | Direction and change across repeats, in words | differences table: change in each repeat | NUMBER | yes |
| 48 | {lower} lower, {higher} higher, {same} equal / | Direction and change across repeats, in words | differences table: change in each repeat | NUMBER | yes |
| 76 | vs control, by repeat … d {words} per repeat: mean (range) | Direction and change across repeats, in words | differences table: change in each repeat | NUMBER | yes |
| 88 | Every number is in the full report (report\_full.txt). | Where to find the numbers | no | REMOVE | no |
| 93 | The per-repeat d are in question 2, and every number in the full report (report\_full.txt). | Where to find the numbers | no | REMOVE | yes |
| 97 | The {units} of one well share its conditions: the {unit}-level screen above is exploratory, and whether a difference is re… | Where to find the numbers | no | REMOVE | yes |
| 110 | the {count(held\[0\], word)} / the {word}s, {span(held)} per condition | Direction and change across repeats, in words | differences table: change in each repeat | NUMBER | yes |
| 115 | Across {across} (each repeat's value is the mean of its {words}, paired with the control of the same repeat): | Direction and change across repeats, in words | differences table: change in each repeat | NUMBER | yes |
| 147 | {names} {has\|have} the same change in every {word}, so the paired test has no variance to test with: no p is given, and th… | Why the paired test did not run | no | KEEP | no |
| 165 | With {numbers} holding both sides, {names} {is\|are} described by direction and effect size; the paired test across repeats… | Why the paired test did not run | no | KEEP | yes |
| 179 | the feature is declared on the difference scale (scales) / a value of the feature is not positive, so there is no ratio to… | What the test across repeats does | no | HELP | no |
| 184 | the raw q: {why} / the normalised q, the raw q for {listing(\[str(c) for c in r..} where a repeat mean is not positive / | What the test across repeats does | no | HELP | no |
| 196 | , but with 3 {word}s only large, consistent effects reach q ≤ 0.05 / | What the test across repeats does | no | HELP | yes |
| 201 | The paired t-test on the repeat means treats each {word} as one replicate: it keeps false positives at 5%{few}. q: Benjami… | What the test across repeats does | no | HELP | yes |
| 215 | : small differences are missed more often / is power: with 3 {word}s and 30 cells a well, d 1.5 is found in 98, 90 and 63%… | What the test across repeats does | no | HELP | yes |
| 222 | Across {word}s, the paired t-test on the repeat means (as in SuperPlots) treats each {word} as one replicate and assumes t… | What the test across repeats does | no | HELP | yes |
| **`sampling_unit/across_text.py`** | | | | | |
| 54 | {first} in {higher}, {second} in {lower}, equal in {same} / | Comparisons across experiments | second differences table | NUMBER | no |
| 100 | {listing(named, 3)}: {joins\|join} controls apart in intensity ({listing(list(dict.fromkeys..}) | Controls apart in intensity (shorten) | no | KEEP | yes |
| 105 | {joins}; each side is normalised to its own control, which takes out a gap that scales every value of an experiment alike,… | Controls apart in intensity (shorten) | no | KEEP | yes |
| 111 | {joins}, so {it\|they} may show acquisition rather than biology. | Controls apart in intensity (shorten) | no | KEEP | yes |
| 136 | The master control {master} was imaged in every {word}. | Comparisons across experiments | second differences table | NUMBER | yes |
| 139 | The master control {master} was imaged in {len(held)} of the {len(every)} {word}s, not in {missing}. | Comparisons across experiments | second differences table | NUMBER | yes |
| 152 | over the {features} features / | Comparisons across experiments | second differences table | NUMBER | yes |
| 154 | The contrasts tested, one row per test (contrasts.csv): the main verdicts, own\_control, corrected within each {family\_noun… | Comparisons across experiments | second differences table | NUMBER | yes |
| 179 | The other features' rows at q ≤ {ALPHA}: | Comparisons across experiments | second differences table | NUMBER | yes |
| 184 | other {n\_features} features' / other feature's | Comparisons across experiments | second differences table | NUMBER | no |
| 185 | none is / 1 is / {len(hits)} are | Comparisons across experiments | second differences table | NUMBER | yes |
| 188 | Of the {owner} {count(len(others), 'row')} compared, {found} significant at q ≤ {ALPHA}; every row is in {ACROSS\_CSV}. | Comparisons across experiments | second differences table | NUMBER | yes |
| 208 | across experiments: {hits} of {len(compared)} significant / | Comparisons across experiments | second differences table | NUMBER | yes |
| 217 | each family corrected on its own, over its rows of the {features} features / | Comparisons across experiments | second differences table | NUMBER | yes |
| 220 | ; first {readout}, the readout: / : | Comparisons across experiments | second differences table | NUMBER | yes |
| 222 | Compared across experiments, secondary to the verdicts above: the paired t-test on the {word} means, one value per {word},… | Comparisons across experiments | second differences table | NUMBER | yes |
| 237 | log ratio of each to | Comparisons across experiments | second differences table | NUMBER | yes |
| 239 | difference of each from | Comparisons across experiments | second differences table | NUMBER | no |
| 243 | The same treatment in two experiments, each condition normalised to its own control: in every {word} holding all four, the… | Comparisons across experiments | second differences table | NUMBER | yes |
| 262 | {\_master(contrast, word)} The controls against it on the raw values, not normalised, in the {word}s holding both, on each … | Comparisons across experiments | second differences table | NUMBER | yes |
| 281 | declared on the difference scale / a value is not positive | Which scale was compared | table: scale | REMOVE | yes |
| 284 | differences of the raw differences | Which scale was compared | table: scale | REMOVE | no |
| 291 | {listing(list(fell\['compari..}: {why}, so the {compared\_values} are compared instead of log ratios. | Which scale was compared | table: scale | REMOVE | no |
| 307 | Not compared: {listing(list(left\['compari..}: fewer than {MIN\_REPEATS} {word}s hold every condition of the comparison. | Fewer than 3 shared repeats | no | KEEP | yes |
| **`sampling_unit/reagents_text.py`** | | | | | |
| 28 | not compared: no repeat holds them all | Not run, not judged or left out, with the reason (one line) | one row per reagent | KEEP | no |
| 30 | all {direction} in {agree} of {n} | Whether reagents for one target agree | one row per reagent | NUMBER | no |
| 32 | on one side in {agree} of {n}, lower in some and higher in others | Whether reagents for one target agree | one row per reagent | NUMBER | no |
| 33 | on one side in none of {n} | Whether reagents for one target agree | one row per reagent | NUMBER | no |
| 50 | Independent reagents for one target ({column}){on}, against the control in each repeat: | Whether reagents for one target agree | one row per reagent | NUMBER | no |
| 58 | Reagents of one target that go the same way in every repeat speak against an off-target effect of one of them; this is des… | Agreement speaks against an off-target effect | no | REMOVE | no |
| 81 | the reagents of a target go the same way in every repeat for {every} of {count(len(targets), 'targe..} (described, not tes… | Whether reagents for one target agree | one row per reagent | NUMBER | no |
| **`sampling_unit/legend_text.py`** | | | | | |
| 43 | the repeat effects do not vary or a value is missing | Text to copy into a figure legend: n, unit, test (one short legend per section) | no | KEEP | no |
| 134 | {spread} {wells} per condition in each repeat | Text to copy into a figure legend: n, unit, test (one short legend per section) | no | KEEP | yes |
| 178 | per condition and repeat / per condition | Text to copy into a figure legend: n, unit, test (one short legend per section) | no | KEEP | yes |
| 183 | another condition / the control | Text to copy into a figure legend: n, unit, test (one short legend per section) | no | KEEP | no |
| 185 | a condition it is compared with | Text to copy into a figure legend: n, unit, test (one short legend per section) | no | KEEP | yes |
| 190 | , at least {min(paired.values())} per repeat | Text to copy into a figure legend: n, unit, test (one short legend per section) | no | KEEP | yes |
| 192 | , and {unpaired} in repeats without {without}, not compared | Text to copy into a figure legend: n, unit, test (one short legend per section) | no | KEEP | yes |
| 194 | {condition}: n = {unpaired} {units}, in repeats without {without}, | Text to copy into a figure legend: n, unit, test (one short legend per section) | no | KEEP | no |
| 210 | over {features\_counted(int(featu..} and their conditions | Text to copy into a figure legend: n, unit, test (one short legend per section) | no | KEEP | yes |
| 227 | {size} tests in each of {len(groups)} experiments as declared | Text to copy into a figure legend: n, unit, test (one short legend per section) | no | KEEP | no |
| 228 | {size} tests in each of {len(groups)} sub-experiments, each with its own control | Text to copy into a figure legend: n, unit, test (one short legend per section) | no | KEEP | no |
| 237 | normalised to each repeat's control, as log ratios | Text to copy into a figure legend: n, unit, test (one short legend per section) | no | KEEP | no |
| 240 | the scale declared / a value not being positive | Text to copy into a figure legend: n, unit, test (one short legend per section) | no | KEEP | yes |
| 241 | the differences of the repeat means, {why} | Text to copy into a figure legend: n, unit, test (one short legend per section) | no | KEEP | yes |
| 243 | normalised to each repeat's control as log ratios, the differences of the means where a mean is not positive | Text to copy into a figure legend: n, unit, test (one short legend per section) | no | KEEP | no |
| 311 | fields, each its share of labelled {unit\_words} | Text to copy into a figure legend: n, unit, test (one short legend per section) | no | KEEP | yes |
| 312 | each repeat's share of all its {unit\_words} | Text to copy into a figure legend: n, unit, test (one short legend per section) | no | KEEP | yes |
| 314 | Points: {points}, coloured by condition; thick line: the median; thin line: the middle half of the {'fields' if by\_field e… | Text to copy into a figure legend: n, unit, test (one short legend per section) | no | KEEP | yes |
| 329 | compared over the whole table | Text to copy into a figure legend: n, unit, test (one short legend per section) | no | KEEP | yes |
| 330 | per condition in each repeat | Text to copy into a figure legend: n, unit, test (one short legend per section) | no | KEEP | yes |
| 337 | paired t-test on the repeat means ({\_values(rows, scale)}), Benjamini-Hochberg{within}{family}; significant at adjusted p … | Text to copy into a figure legend: n, unit, test (one short legend per section) | no | KEEP | yes |
| 341 | d: Cohen's d, the mean of the per-repeat values. / | Text to copy into a figure legend: n, unit, test (one short legend per section) | no | KEEP | no |
| 343 | {n}{join}{\_lead(test, by\_condition)}. {drawn}{size} {conditions}. Report the change and the adjusted p; the {one}-level sc… | Change and d in the legend | differences table | NUMBER | yes |
| 361 | Described over the whole table: {'; '.join(readings)}. / | Text to copy into a figure legend: n, unit, test (one short legend per section) | no | KEEP | yes |
| 364 | no test across repeats (the table holds no biological repeats to pair) | Text to copy into a figure legend: n, unit, test (one short legend per section) | no | KEEP | no |
| 369 | no test across repeats (the biological repeats could not be paired with the control, {code}: the paired test was skipped) … | Text to copy into a figure legend: n, unit, test (one short legend per section) | no | KEEP | no |
| 374 | Give the repeat groups, or repeat | "Repeat the experiment before testing" | no | REMOVE | yes |
| 380 | {opening}{\_lead(absent, by\_condition)}. {drawn}{described} {then} the experiment before testing; the {one}-level screen is… | "Repeat the experiment before testing" | no | REMOVE | yes |
| 391 | Described as one experiment: {'; '.join(readings)}. / | Text to copy into a figure legend: n, unit, test (one short legend per section) | no | KEEP | yes |
| 403 | no test across repeats ({why}) | Text to copy into a figure legend: n, unit, test (one short legend per section) | no | KEEP | yes |
| 405 | {opening}{\_lead(absent, by\_condition)}. {drawn}{described} Repeat the experiment before testing; the {one}-level screen is… | "Repeat the experiment before testing" | no | REMOVE | yes |
| **`sampling_unit/_few_observations.py`** | | | | | |
| 85 | its average there is / their averages there are | A repeat rests on very few cells (shorten) | "Your data" table | KEEP | no |
| 96 | test across repeats / change across repeats | A repeat rests on very few cells (shorten) | "Your data" table | KEEP | yes |
| 98 | {\_who\_has(contrast, few)}, but counted in full, like every other repeat, in the {where}. | A repeat rests on very few cells (shorten) | "Your data" table | KEEP | no |
| 117 | but counted in full, like every other repeat, in this plan | How the plan counts that repeat | no | REMOVE (check) | no |
| 121 | this repeat / a repeat too small to give an interval | How the plan counts that repeat | no | REMOVE (check) | no |
| 123 | but counted in full in the change shown; {which} does not count in the number of repeats needed | How the plan counts that repeat | no | REMOVE (check) | no |
| 130 | {listing(shared, \_NAMED)} also {counts\|count} as {a condition\|conditions} in the plan for the others. / | How the plan counts that repeat | no | REMOVE (check) | no |
| **`sampling_unit/_experiments.py`** | | | | | |
| 129 | no {word} holds both / for each, no {word} holds both | What was not compared | no | KEEP | no |
| 131 | no {word} holds both it and {control} | What was not compared | no | KEEP | no |
| 133 | none shares a {word} with {control} | What was not compared | no | KEEP | no |
| 134 | Not tested across repeats: {names} ({why}). | What was not compared | no | KEEP | no |
| 142 | {n} of its {n + len(missing)} {word}s {verb} {control}; {listing(missing, 3)} left out | What was not compared | no | KEEP | yes |
| 151 | The {control} of {which}, which {holds} no other condition, is in no comparison. | What was not compared | no | KEEP | no |
| 194 | experiment / sub-experiment | What was not compared | no | KEEP | yes |
| 203 | the condition's {family\_noun(settings)} / each {family\_noun(settings)} | What was not compared | no | KEEP | yes |
| 207 | within {where}, over its {counted} and their conditions | What was not compared | no | KEEP | yes |
| **`sampling_unit/_units.py`** | | | | | |
| 87 | fields of one dish or well are not independent of each other: no technical-repeat column and no group column nested within… | Why a test did not run | no | KEEP | no |
| 93 | No test where the fields' wells or dishes are unknown (fields of one dish or well are not independent of each other): reco… | Why a test did not run | no | KEEP | yes |
| 204 | the group column {name} holds one value per condition and repeat, so it cannot serve as a unit to shuffle | Why a test did not run | no | KEEP | no |
| 312 | {what(key if isinstance(key..} in opposite directions in {listed}: that reads as a shift between repeats, wells or dishes,… | Opposite directions read as a shift between wells | change in each repeat | REMOVE | no |
| 345 | fewer than 2 fields with observations on one side | Why a test did not run | no | KEEP | no |
| 349 | only one technical repeat{named} (well) with observations on one side, no within-repeat technical replication: the fields … | Why a test did not run | no | KEEP | no |
| 544 | the field means do not vary, so there is nothing to test | Why a test did not run | no | KEEP | no |
| **`sampling_unit/discovery.py`** | | | | | |
| 99 | no condition could be tested | Which features pass, in words | differences table, ordered as given | NUMBER | no |
| 210 | Which features separate the conditions? None of the {n} could be tested. | Which features pass, in words | differences table, ordered as given | NUMBER | no |
| 214 | its own control / the control, {compared\_name(self.settings)} | Which features pass, in words | differences table, ordered as given | NUMBER | yes |
| 223 | {count(int(sizes.iloc\[0\]), ..} in each of {len(sizes)} {noun} / {span(list(sizes))} tests in each of {len(sizes)} {noun} /… | Which features pass, in words | differences table, ordered as given | NUMBER | no |
| 230 | Which features separate the conditions? {passing} of {self.\_of(n)} {is a candidate\|are candidates} in the exploratory {sel… | Which features pass, in words | differences table, ordered as given | NUMBER | yes |
| 248 | by the largest difference (\|d\|) | How the ranking works | no | REMOVE | yes |
| 249 | Welch's t-test / the paired t-test | How the ranking works | no | REMOVE | yes |
| 250 | , then the features without a d, by the q of {test} on the repeat means | How the ranking works | no | REMOVE | no |
| 255 | Ranked with the features {self.\_across\_word()} first, {size}{without}; then the other candidates, by \|d\| | How the ranking works | no | REMOVE | yes |
| 273 | Ranked by the q of that test; change: the condition's mean over the control's (the difference of the means for a feature w… | The screen did not run | no | KEEP | no |
| 280 | Which features separate the conditions? {too\_few\_words(words)}. {decided}{self.\_unpaired()}{ranks} | The screen did not run | no | KEEP | yes |
| 286 | is reproducible across repeats when the paired t-test on the repeat means | How the ranking works | no | REMOVE | yes |
| 287 | differs between these biological repeats when the unpaired test | How the ranking works | no | REMOVE | no |
| 289 | candidate {test} also gives q ≤ {alpha}: | How the ranking works | no | REMOVE | yes |
| 294 | different between these repeats / reproducible across repeats | How the ranking works | no | REMOVE | no |
| 299 | over every {self.\_unit()}, so not the unpaired test's own change | How the ranking works | no | REMOVE | no |
| 300 | the fold change the paired t-test compares | How the ranking works | no | REMOVE | yes |
| 335 | ; the p-values at or below {alpha} rerun with {span(list(rerun))} shuffles, so that q can reach {alpha} in a family this l… | How the ranking works | no | REMOVE | no |
| 343 | its own control / {..} | The screen did not run | no | KEEP | yes |
| 391 | of the median … change in each repeat | Column names | no | KEEP | yes |
| 400 | {..}and {len(ranked) - max\_rows} more ranked features | Column names | no | KEEP | no |
| 405 | {..}Reproducible across repeats (paired t-test on the repeat means, q ≤ {self.settings\['alpha'\]}): {self.\_counted(confirme… | Column names | no | KEEP | yes |
| 421 | Not a candidate for any condition ({self.\_counted(failing)}): {listing(failing, limit)}. | Features that are not candidates, listed again | differences table | REMOVE | yes |
| 434 | Not {self.\_across\_word()} for any condition ({self.\_counted(untested)}): {listing(untested, limit)}. | Features that are not candidates, listed again | differences table | REMOVE | yes |
| 456 | Candidates, but lower in some repeats and higher in others: {names}; a shift between repeats, not a consistent effect. | Candidates that go both ways | change in each repeat | REMOVE | no |
| 470 | No condition to compare with the control. | No condition to compare | no | KEEP | no |
| 476 | {..}Plotted by default: up to {TOP\_FEATURES} best-ranked features (the readout when none ranks). | Which features are plotted | no | REMOVE | yes |
| 578 | No condition to compare with the control, {control\_name(control)}. | No condition to compare | no | KEEP | no |
| **`sampling_unit/_discovery_tests.py`** | | | | | |
| 44 | its control would include repeats the condition was not imaged in | Why no test across repeats ran | no | KEEP | yes |
| 47 | no spread within the condition and the control | Why no test across repeats ran | no | KEEP | no |
| 196 | No paired test: {not\_paired(code)}, so the test across repeats, the test of reproducibility, was skipped. | Why no test across repeats ran | no | KEEP | yes |
| 203 | No paired test: fewer than {MIN\_REPEATS} biological repeats hold a condition and the control. | Why no test across repeats ran | no | KEEP | yes |
| 207 | No paired test: the repeat effects do not vary (or a value is missing), so the test has no variance to use. | Why no test across repeats ran | no | KEEP | no |
| 227 | {r.feature} for {r.condition} (SD {r.repeat\_sd}, fields alone {r.fields\_sd}) | Three repeats closer to each other than their fields allow | evidence_note column ("near-identical repeats") | NUMBER (check) | no |
| 233 | Rests on {MIN\_REPEATS} near-identical repeats: {shown}. The repeats agree more closely than the scatter of their own field… | Three repeats closer to each other than their fields allow | evidence_note column ("near-identical repeats") | NUMBER (check) | no |
| 250 | The {unit}-level screen and the test on the repeat means both pass, but in opposite directions: {named}. The test on the r… | Cell test and repeat test point in opposite directions | evidence_note column | NUMBER (check) | no |
| 311 | one value everywhere | Why no test across repeats ran | no | KEEP | no |
| 423 | ; declared in the Setup: {'; '.join(named\[:6\])} / | Why no test across repeats ran | no | KEEP | yes |
| **`sampling_unit/ranking.py`** | | | | | |
| 82 | , so those technical repeats cannot pass the gate however large the difference | Second ranking of features within repeats | feature table | REMOVE (check) | no |
| 84 | , above the gate of {alpha:g}, so those tests cannot pass it however large the difference | Second ranking of features within repeats | feature table | REMOVE (check) | no |
| 86 | the fields' wells or dishes are unknown | Second ranking of features within repeats | feature table | REMOVE (check) | yes |
| 138 | {len(by\_unit)} of the tests shuffled whole technical repeats; with as few as {int(worst\['distinct\_assign..} distinct assig… | Second ranking of features within repeats | feature table | REMOVE (check) | yes |
| 146 | {len(by\_field)} of the tests shuffled so few whole fields that a p-value cannot fall below {floor}{\_consequence(floor, m, … | Second ranking of features within repeats | feature table | REMOVE (check) | no |
| 162 | fields, where the fields are declared independent, | Second ranking of features within repeats | feature table | REMOVE (check) | no |
| 177 | {ranking\_name(self.\_unit\_wo..}: each of the {self.settings\['n\_features'\]} declared features, each condition against its ow… | Second ranking of features within repeats | feature table | REMOVE (check) | yes |
| 205 | {name}. None is ranked: no contrast could be tested for the {n} features. | Nothing could be tested (one line) | no | KEEP | no |
| 211 | {name}: {passing} of {what} pass the gate (q &lt;= {self.settings\['alpha'\]}, Benjamini-Hochberg over {count(n\_tests, 'test')}… | Second ranking of features within repeats | feature table | REMOVE (check) | no |
| 234 | and {len(ranked) - max\_rows} more ranked features | Second ranking of features within repeats | feature table | REMOVE (check) | no |
| 249 | No contrast passes the gate for {count(len(failing), 'featu..}: {\_listed(failing, limit)}. | Second ranking of features within repeats | feature table | REMOVE (check) | yes |
| 263 | Not ranked because no contrast could be tested ({count(len(features), 'feat..}: {\_listed(features, limit)}): {reason}. | Nothing could be tested (one line) | no | KEEP | no |
| 275 | {key\[0\]} passes the gate for {key\[1\]} | Second ranking of features within repeats | feature table | REMOVE (check) | yes |
| 285 | Tests over whole fields treat the fields as independent samples, as declared (fields\_independent); if they came from a few… | Second ranking of features within repeats | feature table | REMOVE (check) | no |
| 302 | No condition to compare with the control. | No condition to compare | no | KEEP | no |
| 317 | No condition to compare with the control. | No condition to compare | no | KEEP | no |
| 387 | Every analysis group is the control, {control\_name(control)}: no other condition to compare. | Nothing could be tested (one line) | no | KEEP | no |
| 480 | ; corrected over the {m} tests, a lone contrast at that floor gets q = {min(lone, 1.0)}, above the gate of {alpha}, so a l… | Second ranking of features within repeats | feature table | REMOVE (check) | yes |
| **`sampling_unit/unpaired_text.py`** | | | | | |
| 25 | Welch's t-test reads one mean per biological repeat: the biological repeats are different individuals or experiments, inde… | Unpaired design: repeats are different individuals | no | HELP | no |
| 65 | Imaged but without a value, so not counted in n: {listing(named, len(named))}. A biological repeat without cells may itsel… | What was not tested, repeats without a value | no | KEEP | no |
| 83 | each experiment you declared / every feature of all the conditions that share a control or a biological repeat | Figure legend: n, test, correction | no | KEEP | no |
| 87 | The controls against the master control are corrected apart. | Figure legend: n, test, correction | no | KEEP | no |
| 92 | Corrected together: {together}; here {'; and, apart, '.join(grou..}. / | Figure legend: n, test, correction | no | KEEP | no |
| 95 | {name}: p corrected for testing several comparisons at once (Benjamini-Hochberg); of the changes with {q} ≤ 0.05, at most … | Figure legend: n, test, correction | no | KEEP | no |
| 107 | unpaired design, declared | Result of the unpaired design, in words | differences table (n of each side) | NUMBER | no |
| 110 | unpaired design, declared: Welch's t on the means of n = {sides\[0\]} and {sides\[1\]} biological repeats | Result of the unpaired design, in words | differences table (n of each side) | NUMBER | no |
| 127 | {design\_words(result)}; a difference between these biological repeats not assessed ({listing(codes)}) | Not run, not judged or left out, with the reason (one line) | differences table (n of each side) | KEEP | no |
| 132 | ({\_named(found)}) / , which is not evidence of no difference | Result of the unpaired design, in words | differences table (n of each side) | NUMBER | no |
| 136 | ; {count(empty, 'biological r..} imaged without a value, not counted in n | Result of the unpaired design, in words | differences table (n of each side) | NUMBER | no |
| 173 | Welch's t-test not run ({result.settings\['refused'\]}): {result.settings\['why'\]}. | What was not tested, repeats without a value | no | KEEP | no |
| 182 | ; the change seen, described only: {listing(seen, 4)} / | What was not tested, repeats without a value | no | KEEP | no |
| 186 | The other feature tables tested whole ({listing(whole)}): {NOT\_UNDER\_UNPAIRED}. | What was not tested, repeats without a value | no | KEEP | no |
| 189 | Beyond the mean (spread and quantiles): {NOT\_UNDER\_UNPAIRED}. | What was not tested, repeats without a value | no | KEEP | no |
| 192 | The {share}: compared by the exploratory screen only ({NO\_UNPAIRED\_ROW}); Welch's t-test reads the features. | What was not tested, repeats without a value | no | KEEP | no |
| 202 | {words\[0\].upper()}{words\[1:\]}: no comparison could be tested. | Result of the unpaired design, in words | differences table (n of each side) | NUMBER | no |
| 204 | {words\[0\].upper()}{words\[1:\]}. Each biological repeat counts once, by the mean of its observations, however many fields or… | Result of the unpaired design, in words | differences table (n of each side) | NUMBER | no |
| 220 | With {few} biological repeats on a side, only large and consistent changes reach it. / | How to read the unpaired test | no | HELP | no |
| 225 | A change with {q} ≤ 0.05 differs between these biological repeats. One with a larger {q} is not shown, and not shown to be… | How to read the unpaired test | no | HELP | no |
| 246 | {..}and {len(rows) - len(shown)} more (report\_full.txt) | Result of the unpaired design, in words | differences table (n of each side) | NUMBER | yes |
| 257 | Not assessed across biological repeats: they could not be counted. | Figure legend: n, test, correction | no | KEEP | no |
| 261 | n = {r.n\_condition} and {r.n\_control} biological repeats | Figure legend: n, test, correction | no | KEEP | yes |
| 271 | Imaged without a value, not in n: {listing(named, 6)}. / | Figure legend: n, test, correction | no | KEEP | no |
| 273 | Unpaired design: Welch's t-test on the biological-repeat means: {'; '.join(parts)} (q: p corrected over the features and c… | Figure legend: n, test, correction | no | KEEP | no |
| **`sampling_unit/contrast_unpaired.py`** | | | | | |
| 164 | not assessed: it divides each condition by the control of the same biological repeat, which an unpaired design does not have | Refusals of the unpaired test | no | KEEP | no |
| 170 | refused: {count(len(shared), 'biolog..} {hold} both {entry\['condition'\]} and {entry\['reference'\]} ({listing(shared, len(sh… | Refusals of the unpaired test | no | KEEP | no |
| 187 | not assessed: {count(n, 'biological repea..} of {entry\['condition'\]} and {m} of {entry\['reference'\]}; the test needs at le… | Refusals of the unpaired test | no | KEEP | no |
| 195 | not assessed across repeats: the means of the biological repeats do not vary on either side, so the test has no variance t… | Refusals of the unpaired test | no | KEEP | no |
| **`_unpaired_declared.py`** | | | | | |
| 28 | Design: unpaired, declared (design = "unpaired"): each condition comes from different biological repeats than its control,… | The declared design and its refusals | no | KEEP | no |
| 34 | Design: unpaired, declared (design = "unpaired"); no control is declared, so no condition is compared and no test is run. | The declared design and its refusals | no | KEEP | no |
| 40 | the unpaired design has one test across biological repeats, Welch's t-test on their means | The declared design and its refusals | no | KEEP | no |
| 44 | not assessed under the unpaired design ({NEEDS\_PAIRED\_DESIGN}): it reads the control of the same biological repeat, which … | The declared design and its refusals | no | KEEP | no |
| 49 | The repeat folders are not independent ({MERGED}): one biological repeat holds several folders of a condition, so what cou… | The declared design and its refusals | no | KEEP | no |
| 55 | The repeat folders are not biological repeats: one biological repeat is in several of them. | The declared design and its refusals | no | KEEP | no |
| 61 | If the biological repeats are different individuals for each condition, declare design = "unpaired": the biological-repeat… | The declared design and its refusals | no | KEEP | no |
| 76 | the unpaired design compares biological repeats, and the tables have no {REPEAT\_GROUP\_COLUMN} column to count them by; fol… | The declared design and its refusals | no | KEEP | no |
| 100 | {held}, so this biological repeat would be counted once per folder. The folders of one individual (a patient, an animal, a… | The declared design and its refusals | no | KEEP | no |
| 131 | the design is declared unpaired | The declared design and its refusals | no | KEEP | no |
| 132 | the biological repeats could not be paired with the control ({code}) | The declared design and its refusals | no | KEEP | yes |
| 139 | Unpaired design, declared: each comparison needs at least 3 biological repeats of the condition and 3 of its control, and … | The declared design and its refusals | no | KEEP | no |
| 152 | Design: unpaired, declared (design = "unpaired"); its test is not run ({refused}). | The declared design and its refusals | no | KEEP | no |
| 153 | No biological repeat holds both ({UNPAIRED}), as declared. / | The declared design and its refusals | no | KEEP | no |
| 162 | {count(len(repeats), 'biolo..} in both arms of the declared unpaired design ({REPEAT\_IN\_BOTH\_ARMS}): the conditions they s… | The declared design and its refusals | no | KEEP | no |
| 169 | {count(len(repeats), 'biolo..} {holds\|hold} both a condition and one of the controls ({REPEAT\_IN\_BOTH\_ARMS}): a condition … | The declared design and its refusals | no | KEEP | no |
| 174 | Declare design = "{PAIRED}" if the biological repeats are paired, or correct {REPEAT\_GROUP\_COLUMN}. | The declared design and its refusals | no | KEEP | no |
| 184 | Biological repeats with nearly identical names: they are counted as different individuals, and one individual counted twic… | The declared design and its refusals | no | KEEP | no |
| 188 | Check {listing(names, 4)}: give one individual one {REPEAT\_GROUP\_COLUMN} name everywhere; leave them if they are different… | The declared design and its refusals | no | KEEP | no |
| **`_statistics_roles.py`** | | | | | |
| 39 | not {REPRODUCIBLE} ({EXPLORATORY\_SCREEN} test not run) | Evidence labels (also in feature_discovery.csv) | no | KEEP | yes |
| 51 | where too few values left the screen not run, a feature that is not {REPRODUCIBLE} is "{NOT\_REPRODUCIBLE}" from {repeats},… | Evidence labels (also in feature_discovery.csv) | no | KEEP | yes |
| 56 | feature\_discovery.csv labels each test in its column {EVIDENCE\_COLUMN}: {REPRODUCIBLE} (the screen and the paired t-test b… | What the CSV column holds | no | REMOVE | yes |
| 68 | feature\_discovery.csv labels each test in its column {EVIDENCE\_COLUMN}: {REPRODUCIBLE} (the screen and the unpaired test b… | What the CSV column holds | no | REMOVE | no |
| 78 | t test not assessed | Evidence labels (also in feature_discovery.csv) | no | KEEP | yes |
| 83 | t test not significant | Evidence labels (also in feature_discovery.csv) | no | KEEP | no |
| 84 | unpaired test not assessed | Evidence labels (also in feature_discovery.csv) | no | KEEP | no |
| 85 | unpaired test not significant | Evidence labels (also in feature_discovery.csv) | no | KEEP | no |
| 94 | exploratory test not run: too\_few\_values | Evidence labels (also in feature_discovery.csv) | no | KEEP | no |
| 95 | near-identical repeats | Evidence labels (also in feature_discovery.csv) | no | KEEP | yes |
| 97 | screen and repeat means in opposite directions | Evidence labels (also in feature_discovery.csv) | no | KEEP | no |
| 99 | not yet validated by the benchmark | Evidence labels (also in feature_discovery.csv) | no | KEEP | yes |
| 112 | it describes the {units} {seen} and is good for finding candidates … it gives more false positives when the averages chang… | What each test can and cannot say | no | HELP | yes |
| 130 | Each of the {units} is a unique individual, but the | What each test can and cannot say | no | HELP | yes |
| 131 | {units} are pieces of the images, not individuals; comparing them is exploratory. The | What each test can and cannot say | no | HELP | no |
| 150 | {units} of one field, and the fields of one well or repeat, share that repeat's culture, staining and imaging / {units} of… | What each test can and cannot say | no | HELP | yes |
| 157 | {\_INDIVIDUALS.format(units=..} {shared}, so they are not biological repeats. A test on the {units} is {sentences\[0\].lower(… | What each test can and cannot say | no | HELP | yes |
| 172 | assesses whether the difference is reproducible across biological repeats | What each test can and cannot say | no | HELP | yes |
| 175 | differs between these biological repeats | What each test can and cannot say | no | HELP | no |
| 176 | assesses whether the feature {DIFFERS} | What each test can and cannot say | no | HELP | no |
| 186 | {EXPLORATORY\_SCREEN}: the wells, technical repeats or fields of one repeat are compared within one repeat: this describes … | Name of the within-repeat tests | no | KEEP | yes |
| 192 | Within each repeat ({EXPLORATORY\_SCREEN}) | Name of the within-repeat tests | no | KEEP | yes |
| 197 | Ranking within repeats ({units} as the unit, {EXPLORATORY\_SCREEN}) | Name of the second ranking | no | REMOVE | yes |
| 203 | compares the {units} themselves; it does not show that the difference is reproducible | What each test can and cannot say | no | HELP | yes |
| 220 | The paired t-test on the repeat means | What each test can and cannot say | no | HELP | yes |
| 223 | Welch's t-test on the biological-repeat means | What each test can and cannot say | no | HELP | no |
| 224 | repeats on each side | What each test can and cannot say | no | HELP | no |
| 229 | Candidates come from the {unit}-level screen, which is {EXPLORATORY\_SCREEN}: it {compares\_the(units)}. {comparing\_observat… | What each test can and cannot say | no | HELP | yes |
| 337 | paired t-test not run: {code} | Not run, not judged or left out, with the reason (one line) | no | KEEP | no |
| 339 | Welch's t-test / not run: {c} | Not run, not judged or left out, with the reason (one line) | no | KEEP | no |
| **`sampling_unit/contrast_cells.py`** | | | | | |
| 246 | the control mean of repeat {repeat} is {reason} | Why a cell-level test has no value | no | KEEP | no |
| 251 | a value of repeat {repeat} over its control mean exceeds float64 | Why a cell-level test has no value | no | KEEP | no |
| 538 | balanced / as provided | Why a cell-level test has no value | no | KEEP | yes |
| **`sampling_unit/contrast_repeats.py`** | | | | | |
| 73 | fewer than {MIN\_REPEATS} biological repeats hold both the condition and the control | Why a test across repeats has no value | no | KEEP | no |
| 74 | the repeat effects are identical, so the paired test has no variance to test with | Why a test across repeats has no value | no | KEEP | no |
| 367 | lower / higher / mixed | Why a test across repeats has no value | no | KEEP | no |
| **`sampling_unit/contrast_across.py`** | | | | | |
| 82 | fewer than {MIN\_REPEATS} biological repeats hold | Why a row was not compared | no | KEEP | yes |
| **`workflows/_html_tests.py`** | | | | | |
| 97 | not run: too few values | Column values of the test tables | no | KEEP | no |
| 98 | as provided, normalised … as provided, raw | Column values of the test tables | no | KEEP | yes |
| 210 | not run / yes / no | Column values of the test tables | no | KEEP | yes |
| 278 | / &lt;p&gt;Every {html.escape(result.setup.u..} against the control's, {listing(versions, 3)}. A candidate: adjusted p ≤ 0.05.&lt;/p&gt; | How often p ≤ 0.05 comes without an effect | cell-level table: last column | NUMBER (check) | yes |
| 293 | &lt;p&gt;How often this test gives p ≤ 0.05 when there is no effect at all, computed for the readout ({html.escape(readout)}): {… | How often p ≤ 0.05 comes without an effect | cell-level table: last column | NUMBER (check) | yes |
| 333 | {..} / p ≤ 0.05 with no effect | How often p ≤ 0.05 comes without an effect | cell-level table: last column | NUMBER | yes |
| 375 | &lt;p&gt;Not shown as provided for {names}: its control would include repeats the condition was not imaged in.&lt;/p&gt; / | Control repeats without this condition: not given (shorten) | no | KEEP | yes |
| 383 | &lt;details&gt;&lt;summary&gt;The other versions, for the readout ({html.escape(readout)})&lt;/summary&gt;&lt;p&gt;As provided: the {html.escape(u… | Explanations around the test tables | no | REMOVE | yes |
| 404 | spread (SD ratio) | Column names of the "spread and quantiles" table | no | KEEP | yes |
| 427 | &lt;p&gt;Per biological repeat against its own control: the spread (the condition's SD over the control's) and the 10%, 50% and … | How spread and quantiles are computed | no | REMOVE | yes |
| 436 | value: mean (range) … in the repeats | Column names of the "spread and quantiles" table | no | KEEP | yes |
| 450 | Normalised: divided by the control's mean over the whole table; the repeats are not paired, so there is no repeat to balan… | Explanations around the test tables | no | REMOVE | yes |
| 453 | Balanced: as many from each repeat; normalised: divided by each repeat's control mean. | Explanations around the test tables | no | REMOVE | yes |
| 460 | Welch's t-test on the biological repeat means: a difference … The mean of the {unit} of each biological repeat counts once… | What each test, d, p and adjusted p mean | no | HELP | no |
| 467 | Paired t-test on the biological repeat means: reproducibility … In each biological repeat, the mean of the condition's {un… | What each test, d, p and adjusted p mean | no | HELP | yes |
| 485 | Cohen's d of every {one} against the control's, and a randomization test that shuffles the condition labels over them (as … | What each test, d, p and adjusted p mean | no | HELP | yes |
| 494 | Beyond the mean | What each test, d, p and adjusted p mean | no | HELP | yes |
| 496 | The spread and 10%, 50% and 90% quantiles of each feature the fingerprint reads, per repeat on as many fields and observat… | What each test, d, p and adjusted p mean | no | HELP | yes |
| 499 | Beyond the mean | What each test, d, p and adjusted p mean | no | HELP | yes |
| 502 | Whether independent reagents for one target go the same way in every repeat; described, not tested (they share the control). | What each test, d, p and adjusted p mean | no | HELP | no |
| 505 | Reagents of one target | What each test, d, p and adjusted p mean | no | HELP | no |
| 507 | The difference in means in units of the spread. ‘d per repeat’ is computed in each repeat and averaged; the {one}-level d,… | What each test, d, p and adjusted p mean | no | HELP | yes |
| 512 | p is each test's own probability of a difference this large with no effect. The adjusted p (Benjamini-Hochberg, also calle… | What each test, d, p and adjusted p mean | no | HELP | yes |
| 521 | &lt;h4&gt;The tests, in short&lt;/h4&gt;&lt;dl class="tests-explained"&gt;{items}&lt;/dl&gt; | What each test, d, p and adjusted p mean | no | HELP | yes |
| 540 | Beyond the mean | Explanations around the test tables | no | REMOVE | yes |
| 579 | the conditions at once | How many tests were corrected together | no | KEEP | no |
| 587 | {what} at once in each of {len(sizes)} {noun} / | How many tests were corrected together | no | KEEP | no |
| **`workflows/_html_across.py`** | | | | | |
| 40 | Change of the median: the typical value. When it is far from the change, a few very high or very low values move the mean.… | What a difference between mean and median may mean | no | REMOVE | yes |
| 78 | lower in {n} of {n} | Column names and values of the table across repeats | no | KEEP | yes |
| 80 | higher in {n} of {n} | Column names and values of the table across repeats | no | KEEP | yes |
| 81 | lower in {lower}, higher in {higher} of {n} | Column names and values of the table across repeats | no | KEEP | yes |
| 99 | not tested (needs {MIN\_REPEATS} repeats) | Column names and values of the table across repeats | no | KEEP | yes |
| 108 | adjusted p ≤ 0.05, but not a candidate of the {one}-level screen | Passes across repeats, not in the cell-level screen | evidence_note column | NUMBER | no |
| 239 | &lt;p&gt;Each condition against the control of the same biological repeats, on the repeat means divided by that control's mean. … | What the test across repeats does | no | HELP | yes |
| 260 | No paired test: the design is declared unpaired. The test across biological repeats, Welch's t-test on their means, is in … | No paired test: unpaired design | no | KEEP | no |
| 282 | in the repeats | Column names and values of the table across repeats | no | KEEP | yes |
| 283 | change of the median | Column names and values of the table across repeats | no | KEEP | yes |
| 284 | change in each repeat | Column names and values of the table across repeats | no | KEEP | yes |
| 285 | d per repeat: mean (range) | Column names and values of the table across repeats | no | KEEP | yes |
| 293 | &lt;details&gt;&lt;summary&gt;On raw values&lt;/summary&gt;&lt;p&gt;The same test on the raw differences between the repeat means (not divided by … | Column names and values of the table across repeats | no | KEEP | yes |
| **`workflows/_html_figures.py`** | | | | | |
| 170 | best-ranked feature {top.index(feature) + 1} / | Rank of the feature in the title | no | REMOVE | yes |
| 173 | {rank}, the readout / the readout | Rank of the feature in the title | no | REMOVE | yes |
| 186 | {parts} figures, one legend: n and the tests are of all of them. {legend} | Captions and headings of the figures | no | KEEP | yes |
| 198 | &lt;p&gt;(B) and (C): as in the first figure above.&lt;/p&gt; | Captions and headings of the figures | no | KEEP | yes |
| 223 | data-view="{key}" / hidden | Captions and headings of the figures | no | KEEP | yes |
| 291 | In every figure below: | Captions and headings of the figures | no | KEEP | yes |
| 293 | Under every “The report's result for this feature” below: | Captions and headings of the figures | no | KEEP | yes |
| 315 | &lt;div class="feature" data-spec="{html.escape(name)}"&gt;&lt;div class="feature-head"&gt;&lt;h4&gt;{html.escape(label)}&lt;/h4&gt;&lt;span class="t… | Captions and headings of the figures | no | KEEP | yes |
| **`workflows/_html_plotly.py`** | | | | | |
| 119 | {row} and {column}: normalised to different controls, {APART} | Hover text of the figures | no | KEEP | no |
| 137 | {row} minus {column}: Cohen's d {text} ({mine} vs {theirs} observations); imaged in different repeats, so d holds the batc… | Hover text of the figures | no | KEEP | no |
| 153 | ; the paired t-test on {pair.shared\_repeats} repeats' means gives p {format\_p(float(pair.p\_pair..} / | Hover text of the figures | no | KEEP | no |
| 159 | {row} and {column}: randomization test on d, p {format\_p(float(pair.p))}, adjusted p {format\_p(q)} (Benjamini-Hochberg ove… | Hover text of the figures | no | KEEP | no |
| 191 | p, uncorrected / adjusted p of the report's table | Hover text of the figures | no | KEEP | yes |
| 193 | {row} and {column}: paired t-test on {pair.shared\_repeats} repeats' means ({pair.paired\_values}), {what} {text\[i\]\[j\]} | Hover text of the figures | no | KEEP | no |
| 241 | ; hover for its repeat, well and field | Hover text of the figures | no | KEEP | yes |
| **`plots.py`** | | | | | |
| 138 | FOV table / observations | Axis names and colours of the figures | no | KEEP | yes |
| 387 | ({conditions\|condition} {low\_to\_high(start + 1, sta..} of {len(rest)}, with the control) / ) / | Axis names and colours of the figures | no | KEEP | yes |
| 438 | in colour the control and the highlighted conditions; the other {greyed} in grey | Axis names and colours of the figures | no | KEEP | no |
| **`_plots_text.py`** | | | | | |
| 45 | {\_named('well', layout.tech..}, in order within each biological repeat | Figure title: what a point and a line are | no | KEEP | no |
| 57 | up to {n\_technical} {\_named('wells', layout.tec..} per biological repeat: the first {len(shapes)} shaped in order, the oth… | Figure title: what a point and a line are | no | KEEP | no |
| 104 | , its shape the {technical\_word} | Figure title: what a point and a line are | no | KEEP | yes |
| 105 | {feature}{part}{repeats} every {words\[0\]} a point in its condition's colour{coloured} | Figure title: what a point and a line are | no | KEEP | yes |
| 109 | the tests across repeats use the repeat means / the tests use means | Which tests use the means | no | REMOVE | no |
| 111 | {head} the thick line is the median, the thin line holds the middle half of the {words\[1\]} (quartiles): it shows how the {… | Figure title: what a point and a line are | no | KEEP | no |
| 162 | ; each condition's {\_pooled\_name(layout)} pooled (more than the {layout.max\_repeats} that can be shown side by side) | Figure title: what a point and a line are | no | KEEP | no |
| 166 | ; each {repeats\_word} side by side | Figure title: what a point and a line are | no | KEEP | yes |
| 171 | ; {'/'.join(unshown)} not shown apart, pooled within each cluster | Figure title: what a point and a line are | no | KEEP | no |
| 197 | imaged, but without {word}: {listing(names, 6)} | Figure title: what a point and a line are | no | KEEP | no |
| **`_plain_words.py`** | | | | | |
| 19 | the repeats that imaged both … the repeats that hold both … in every repeat that imaged both … in every repeat that holds … | Words used for tables without fields | no | KEEP | yes |
| 25 | the observations imaged … biological repeats with all their fields … repeats with all their {units} … were imaged in … wer… | Words used for tables without fields | no | KEEP | yes |
| 34 | each {unit} is an independent sample, as the user declared | Words used for tables without fields | no | KEEP | no |
| **`plots_pairwise.py`** | | | | | |
| 75 | paired t-test, repeat means: reproducibility, conservative with few repeats … d · randomization test: {EXPLORATORY\_SCREEN}… | Names of the pairwise panels, "not tested" | no | KEEP | yes |
| 82 | ◣ lower left: p · ◥ upper right: adjusted p of the report's table, against the control only … ◣ lower left: Cohen's d · ◥ … | How to read the panels | no | HELP | yes |
| 92 | The test that {REPRODUCIBILITY\_ROLE}: it holds its false-positive rate when the repeats differ, but it is conservative, mo… | How to read the panels | no | HELP | yes |
| 98 | {PAIR\_READING} Every pair of conditions; the row and the column of the control answer the question, the other squares desc… | How to read the panels | no | HELP | yes |
| 113 | different references: not compared | Names of the pairwise panels, "not tested" | no | KEEP | no |
| 115 | imaged in different repeats | Names of the pairwise panels, "not tested" | no | KEEP | yes |
| 119 | one value everywhere | Names of the pairwise panels, "not tested" | no | KEEP | no |
| 121 | the row and the column of the control answer the question … the pair of a condition and its own control answers the questi… | How to read the panels | no | HELP | yes |
| 130 | –: no d and no randomization test: they need at least {MIN\_PER\_REPEAT} values in a typical repeat (the median) and {MIN\_VA… | Names of the pairwise panels, "not tested" | no | KEEP | no |
| 134 | {PAIRED\_READING} The paired t-test on the biological repeats' means: each condition's mean paired with the other's in ever… | How to read the panels | no | HELP | yes |
| 168 | normalised to different controls, {APART} | Names of the pairwise panels, "not tested" | no | KEEP | yes |
| 170 | not tested ({shared} repeats imaged both, fewer than {MIN\_REPEATS}) | Names of the pairwise panels, "not tested" | no | KEEP | no |
| 172 | not assessed (the difference is the same in all {shared} repeats imaged both, so the paired test has no variance to test w… | Names of the pairwise panels, "not tested" | no | KEEP | no |
| 184 | no adjusted p: only a comparison with the control is in the table | Names of the pairwise panels, "not tested" | no | KEEP | no |
| **`workflows/_report_beside.py`** | | | | | |
| 63 | on raw values / on normalised values | Small result table beside each figure | no | KEEP | yes |
| 74 | statistics {label}, the values drawn above | On which values the panels were computed | no | REMOVE | yes |
| 77 | statistics on the {setup.unit\_words}, each 1 (in the state) or 0, {label}; each point above is the share of a field | On which values the panels were computed | no | REMOVE | yes |
| 82 | / , between conditions with the same control | On which values the panels were computed | no | REMOVE | yes |
| 84 | compares the log ratios of the repeat means, the same for raw and for normalised values{whose} | On which values the panels were computed | no | REMOVE | no |
| 88 | compares the differences between the repeat means, {label} | On which values the panels were computed | no | REMOVE | no |
| 122 | change of the median | Small result table beside each figure | no | KEEP | yes |
| 146 | The report's result for this feature, on normalised values where the control allows it, is in “Do the conditions differ?”. | What the result means, below every figure | no | REMOVE | yes |
| 160 | each against its own control / against {compared\_name(settings)} | Small result table beside each figure | no | KEEP | yes |
| 161 | The report's result for this feature, {against} | Small result table beside each figure | no | KEEP | yes |
| 165 | {title}: also on raw values | Small result table beside each figure | no | KEEP | yes |
| 167 | its own control's mean / the control's mean | Small result table beside each figure | no | KEEP | yes |
| 168 | over the whole table / in the same repeat | Small result table beside each figure | no | KEEP | yes |
| 169 | , but on raw values for {listing(list(raw\['conditio..} / | Small result table beside each figure | no | KEEP | no |
| 170 | {title}: on normalised values (each value divided by {control} {where}){but} | Small result table beside each figure | no | KEEP | yes |
| 189 | adjusted p, repeat means | Small result table beside each figure | no | KEEP | yes |
| 215 | the values cannot be divided by the control's mean | Why raw values are shown (shorten) | no | KEEP | no |
| 230 | Raw values{whose}, since a feature is normalised only by a positive control mean: {why}. | Why raw values are shown (shorten) | no | KEEP | yes |
| 235 | No {observation\_words(settings..}-level test for {listing(list(rows\['conditi..}: {status}. | Why raw values are shown (shorten) | no | KEEP | yes |
| 239 | The change is a difference of the raw means, not a ratio. | Why raw values are shown (shorten) | no | KEEP | yes |
| 256 | The {one}-level result is {EXPLORATORY\_SCREEN}: it describes the {units} imaged. | What the result means, below every figure | no | REMOVE | yes |
| 259 | Both adjusted p are / The adjusted p is | What the result means, below every figure | no | REMOVE | yes |
| 261 | , not over the pairs of this figure as in {letter} / | What the result means, below every figure | no | REMOVE | yes |
| 263 | {both} over every feature and condition of the {family\_noun(settings)}{than}. | What the result means, below every figure | no | REMOVE | yes |
| 270 | ; it compares the log ratios of the means, the same for raw and for normalised values / | What the result means, below every figure | no | REMOVE | yes |
| 274 | The test on the repeat means {role}{logs}. | What the result means, below every figure | no | REMOVE | yes |
| **`workflows/figures.py`** | | | | | |
| 91 | {..} / relative to control | Which conditions are in colour | no | KEEP | no |
| 261 | reproducible across repeats … best-ranked candidates of the cell-level screen … with the largest effects | How the coloured conditions were chosen | no | REMOVE | yes |
| 279 | the {shown} conditions {words} / no other condition | Which conditions are in colour | no | KEEP | yes |
| 281 | With {len(colours)} conditions, the control and {which} are in colour; the other {greyed} are grey. | Which conditions are in colour | no | KEEP | no |
| **`workflows/_distribution.py`** | | | | | |
| 43 | Beyond the mean | Differences of spread and quantiles, in words | spread-and-quantiles table | NUMBER | yes |
| 45 | {HEAD}: not compared, as the fingerprint reads no explainable feature (the distributions are compared on the explainable f… | Not compared, with the reason | no | KEEP | yes |
| 84 | both repeats / all {row.repeats} repeats | Differences of spread and quantiles, in words | spread-and-quantiles table | NUMBER | yes |
| 107 | in {row.split\_repeats} of {row.assessed} repeats | Differences of spread and quantiles, in words | spread-and-quantiles table | NUMBER | yes |
| 108 | in {row.split\_repeats} of {row.assessed} repeats assessed, {row.not\_assessed} | Differences of spread and quantiles, in words | spread-and-quantiles table | NUMBER | no |
| 125 | {r.feature} (bimodality coefficient {r.bimodality}, the control {r.control\_bimodality}, {\_of\_assessed(r)}) | Cells may split into two groups | the figure | REMOVE (check) | yes |
| 129 | its figure / their figures | Cells may split into two groups | the figure | REMOVE (check) | no |
| 131 | its {units} may split into two groups on {listing(named, 4)}, where the control's do not (see {figures}) | Cells may split into two groups | the figure | REMOVE (check) | yes |
| 138 | a split into two groups is not assessed on {listing(named, 4)} | Not run, not judged or left out, with the reason (one line) | the figure | KEEP | no |
| 153 | differs beyond the mean: {..} | Differences of spread and quantiles, in words | spread-and-quantiles table | NUMBER | no |
| 155 | the same way in every repeat, not significant: {..} | Differences of spread and quantiles, in words | spread-and-quantiles table | NUMBER | no |
| 159 | not tested (fewer than {MIN\_REPEATS} repeats): {..} | Not run, not judged or left out, with the reason (one line) | spread-and-quantiles table | KEEP | yes |
| 161 | - {condition} — {..} / not significant beyond the mean | Differences of spread and quantiles, in words | spread-and-quantiles table | NUMBER | yes |
| 182 | {HEAD} (the fingerprint is declared): does the distribution of each of the {features} the fingerprint reads differ from th… | Differences of spread and quantiles, in words | spread-and-quantiles table | NUMBER | yes |
| 212 | and {count(len(grid) - MAX\_ROWS..} (report\_full.txt) | Differences of spread and quantiles, in words | spread-and-quantiles table | NUMBER | yes |
| 215 | With {repeats} biological repeats only large, consistent changes reach q ≤ 0.05; not significant is not evidence of no dif… | With few repeats only large changes are found | no | HELP | yes |
| 233 | beyond the mean, the distribution differs for {..} | Differences of spread and quantiles, in words | spread-and-quantiles table | NUMBER | no |
| 237 | beyond the mean, the same way in every repeat for {conditions}, not significant | Differences of spread and quantiles, in words | spread-and-quantiles table | NUMBER | no |
| 241 | beyond the mean, not tested for {conditions} (fewer than {MIN\_REPEATS} repeats) | Not run, not judged or left out, with the reason (one line) | spread-and-quantiles table | KEEP | no |
| 242 | beyond the mean, not significant | Differences of spread and quantiles, in words | spread-and-quantiles table | NUMBER | no |
| **`sampling_unit/distribution.py`** | | | | | |
| 166 | no spread in the control | Why a row has no test | no | KEEP | no |
| 336 | beyond the mean | Why a row has no test | no | KEEP | yes |
| 462 | no spread in {flat} of {len(row\['values'\])} repeats, not tested | Why a row has no test | no | KEEP | no |
| 464 | SD {mean}x the control ({low\_to\_high(f'{low:.2f}', ..}) | Why a row has no test | no | KEEP | yes |
| 483 | {per} in each of {len(sizes)} {family\_noun(result.setting..} | Why a row has no test | no | KEEP | no |
| **`workflows/_whole_table.py`** | | | | | |
| 56 | The rows across experiments of the contrast table are tested feature by feature only: {}. | How the whole-table test works | no | REMOVE | yes |
| 60 | The rows across experiments of the contrast table are not tested: {}, and there are no explainable features to test them on. | Not run, not judged or left out, with the reason (one line) | no | KEEP | yes |
| 66 | a difference of log ratios has no meaning in a table such as an embedding … the whole-table test compares each condition w… | How the whole-table test works | no | REMOVE | yes |
| 123 | the {count(shifted, 'repeat')} that show{s\|} a shift | Whether a whole table shifts across repeats | whole-table table; tests_whole_table.csv | NUMBER | no |
| 130 | - {name}: not tested, no biological repeat holds both. | Why it was not tested | no | KEEP | yes |
| 132 | - {name}: not tested, one observation a side and repeat, no spread to scale on. | Why it was not tested | no | KEEP | no |
| 138 | shifted the same way in {row.same\_way} of {count(row.repeats, 'repeat')}, p {p\_value(row.p\_repeats)} (q {p\_value(row.q\_rep… | Whether a whole table shifts across repeats | whole-table table; tests_whole_table.csv | NUMBER | yes |
| 150 | ; the control holds fewer than {FEW\_CONTROL} fields in {few}, so one field can carry that repeat's shift | The control has very few fields | no | KEEP | no |
| 154 | , the shifts do not vary between them / | Not run, not judged or left out, with the reason (one line) | whole-table table; tests_whole_table.csv | KEEP | no |
| 155 | not tested across repeats, {count(row.repeats, 'repeat')}{why} | Why it was not tested | no | KEEP | yes |
| 156 | ; the centres {row.effect} within-group SDs apart / | Whether a whole table shifts across repeats | whole-table table; tests_whole_table.csv | NUMBER | yes |
| 172 | The whole tables, each condition against its own control on all of a table's columns at once: | Whether a whole table shifts across repeats | whole-table table; tests_whole_table.csv | NUMBER | yes |
| 181 | ; {count(left, 'observation')} with a missing value left out): / ): | Whether a whole table shifts across repeats | whole-table table; tests_whole_table.csv | NUMBER | no |
| 186 | Across repeats, the verdict: each comparison's columns scaled on the spread of its two sides within their repeats; per rep… | How the whole-table test works | no | REMOVE | yes |
| 215 | the whole {name} table shifted across repeats in {named} | Whether a whole table shifts across repeats | whole-table table; tests_whole_table.csv | NUMBER | yes |
| 219 | no whole-table test: one observation a side and repeat | Why it was not tested | no | KEEP | no |
| 221 | no whole-table test: the shifts do not vary between repeats | Why it was not tested | no | KEEP | no |
| 225 | no whole-table test: at most {count(fewest, 'repeat')} hold a condition and its control, and the test needs {MIN\_REPEATS} | Why it was not tested | no | KEEP | no |
| 234 | no whole-table shift reproducible across repeats; {names} shifted the same way in every repeat | Whether a whole table shifts across repeats | whole-table table; tests_whole_table.csv | NUMBER | no |
| 237 | no whole-table shift reproducible across repeats | Whether a whole table shifts across repeats | whole-table table; tests_whole_table.csv | NUMBER | yes |
| 283 | &lt;h3&gt;The whole tables&lt;/h3&gt;{..}&lt;p class="tools"&gt;{files}&lt;/p&gt; | Whether a whole table shifts across repeats | whole-table table; tests_whole_table.csv | NUMBER | yes |
| 295 | &lt;p&gt;&lt;strong&gt;Whole feature tables:&lt;/strong&gt; {html.escape(words)}.&lt;/p&gt; | Whether a whole table shifts across repeats | whole-table table; tests_whole_table.csv | NUMBER | yes |
| **`sampling_unit/whole_table.py`** | | | | | |
| 89 | not tested: one observation a side and repeat | Why it was not tested | no | KEEP | no |
| 90 | not tested: the shifts do not vary between repeats | Why it was not tested | no | KEEP | no |
| 277 | not tested: no repeat holds both | Why it was not tested | no | KEEP | no |
| 298 | not tested: {len(both)} repeats | Why it was not tested | no | KEEP | yes |
| **`workflows/_unshared_repeats.py`** | | | | | |
| 54 | Compared without a shared repeat (exploratory) | Conditions without a shared repeat with their control (shorten) | no | KEEP | no |
| 159 | {HEAD}: {listing(names, len(names))} {was} imaged in no biological repeat of the control, and could not be compared with i… | Conditions without a shared repeat with their control (shorten) | no | KEEP | no |
| 163 | {HEAD}: {listing(names, len(names))} {was} imaged in no biological repeat of the control, so the {result.units} are compar… | Conditions without a shared repeat with their control (shorten) | no | KEEP | no |
| 172 | repeats (condition, control) | Conditions without a shared repeat with their control (shorten) | no | KEEP | no |
| 204 | {count(left, 'smaller diffe..} not shown; the page's {CSV} holds every one. | How many smaller differences are not shown | CSV | REMOVE (check) | no |
| **`workflows/_unpaired_answer.py`** | | | | | |
| 240 | Biological repeat means (CSV) | Heading and files of the unpaired test | no | KEEP | no |
| 243 | &lt;h3&gt;Unpaired design, declared&lt;/h3&gt;&lt;p&gt;{html.escape(head(result))}&lt;/p&gt;{grid}{..}&lt;p class="tools"&gt;{data\_buttons(files)}&lt;/p&gt; / | Heading and files of the unpaired test | no | KEEP | no |
| **`workflows/_unpaired_screen.py`** | | | | | |
| 74 | Described only ({refused.code}): the {EXPLORATORY\_SCREEN} screen was not run, as it needs {ENOUGH\_VALUES}. The paired t-te… | The screen did not run | no | KEEP | no |
| **`workflows/_verdict_notes.py`** | | | | | |
| 29 | this may be a difference between two fields | The difference may be between two fields, or copied fields | no | KEEP | no |
| 82 | look first at the {len(named)} fields that may be copies / | The difference may be between two fields, or copied fields | no | KEEP | no |
| **`workflows/_rare_share.py`** | | | | | |
| 66 | {count(missing, setup.unit\_..} of {len(objects)} carry no {label} label: unknown, not negative, so they are left out of ev… | Cells without a label | no | KEEP | no |
| **`workflows/_unusual_values.py`** | | | | | |
| 44 | each relative to its own control in its repeat, as normalised | On which values unusual cells were judged | no | REMOVE | yes |
| 47 | centred per biological repeat, against each condition's own control | On which values unusual cells were judged | no | REMOVE | yes |
| 49 | each relative to its own control's mean in its repeat, as a log ratio when the feature is declared on the ratio scale or, … | On which values unusual cells were judged | no | REMOVE | yes |
| **`workflows/_shared.py`** | | | | | |
| 152 | check\_tables found {count(len(likely\_mistakes)..} in these tables: {..} Print morphocoverage.check\_tables(objects, fovs, .… | Notes on what did not run | no | KEEP | no |
| 275 | stopping rules on raw values; outcome criteria on normalised values | Which values the rules read | no | REMOVE | no |
| 333 | report-only rule, not one of the setup's rules (not run live, not calibrated): {..} | Notes on what did not run | no | KEEP | no |
| 389 | the object-rule check against the control is | Notes on what did not run | no | KEEP | no |
| 393 | unusual {setup.unit\_words} and their clustering are | Notes on what did not run | no | KEEP | no |
| 452 | not applicable: the FOV table holds one condition, {only}, so no other condition is compared with the control | Notes on what did not run | no | KEEP | yes |
| 462 | the condition contrast and the feature ranking are | Notes on what did not run | no | KEEP | no |
| **`workflows/_report_steps.py`** | | | | | |
| 221 | looking for groups of {setup.unit\_words} | Name of a step that did not run | no | KEEP | no |

### 8. Did I sample enough

291 places: 96 KEEP, 128 NUMBER, 16 HELP, 51 REMOVE.

| Line | Text pattern | What it tells | Already in a table or figure | Proposal | In my reports |
| --- | --- | --- | --- | --- | --- |
| **`sufficiency_text.py`** | | | | | |
| 39 | not within the {imaged} {field\|fields} imaged | Each rule in a sentence, one group at a time | rules table | NUMBER | yes |
| 44 | If the images come from different patients, name the patient as the repeat: then image more patients, not more fields. | Advice when images come from patients | no | REMOVE | no |
| 87 | recorded order / random order | Each rule in a sentence, one group at a time | rules table | NUMBER | yes |
| 90 | not met at any point in {where or count(orders, kind)} | Each rule in a sentence, one group at a time | rules table | NUMBER | no |
| 91 | first met after {count(stops\['stop\_fov\_medi..} | Each rule in a sentence, one group at a time | rules table | NUMBER | no |
| 94 | / ; Monte Carlo SE {number(se)} | Each rule in a sentence, one group at a time | rules table | NUMBER | no |
| 116 | {n} FOVs with observations / {n} acquired FOVs | Each rule in a sentence, one group at a time | rules table | NUMBER | yes |
| 118 | {criterion}: undefined for these data ({final\['undefined\_reason'\]}). | Not judged yet, with the reason | no | KEEP | no |
| 123 | {criterion}: no, not met by the {acquired} | Each rule in a sentence, one group at a time | rules table | NUMBER | no |
| 126 | (it cannot be judged yet: {reason}) | Not judged yet, with the reason | no | KEEP | no |
| 128 | {criterion}: its target was reached by the {acquired} | Not judged yet, with the reason | no | KEEP | no |
| 130 | {criterion}: yes, its threshold was met by the {acquired} | Each rule in a sentence, one group at a time | rules table | NUMBER | no |
| 132 | (treats observations as independent: assumes a spatially uniform sample) | A limit holds for a number of fields fixed before | no | HELP | no |
| 146 | ; it was met and then lost as more FOVs arrived / | Each rule in a sentence, one group at a time | rules table | NUMBER | no |
| 175 | raw feature units / {..} | The declared definition of new (settings) | no | KEEP | no |
| 177 | at least 1 observation / a cluster of at least {m} similar observations (each linked to another by a step within the dista… | The declared definition of new (settings) | no | KEEP | yes |
| 182 | {cells} with {\_other\_fovs(novelty.min\_ot..} within distance | The declared definition of new (settings) | no | KEEP | yes |
| 189 | ; two observations of a state that varies by one SD per feature sit about {math.sqrt(2 \* len(names))} apart | Distance of two cells of one state | no | REMOVE | yes |
| 198 | no other FOV | Each rule in a sentence, one group at a time | rules table | NUMBER | yes |
| 212 | They may hold several different states, each rarer: one seen in only {fewest} FOVs needs about {int(row\['fovs\_to\_see\_fewes… | Several rare states may hide | no | REMOVE | no |
| 250 | Check on this dataset: predicting from {int(calibrated\['fovs\_image..} random FOVs, predicted {predicted}, actual {actual};… | Each rule in a sentence, one group at a time | rules table | NUMBER | no |
| 264 | Chance: {percent(row\['chance\_new'\])} (nominal {confidence} upper bound {percent(row\['chance\_new\_at..}, approximate: the le… | Each rule in a sentence, one group at a time | rules table | NUMBER | no |
| 278 | The count includes {count(empty, 'FOV')} without observations, which cannot show a state. / | Each rule in a sentence, one group at a time | rules table | NUMBER | yes |
| 285 | A state carried by fewer than {int(m)} similar observations per FOV is never counted, however many FOVs hold it. / | Several rare states may hide | no | REMOVE | no |
| 293 | Not yet seen: a state this definition detects but no FOV has shown is in at most {percent(row\['unseen\_state\_..} of FOVs ({… | Each rule in a sentence, one group at a time | rules table | NUMBER | no |
| 308 | Seen in few FOVs: not estimable ({row\['few\_reason'\]}). | Not judged yet, with the reason | no | KEEP | no |
| 310 | {fewest} FOVs / {fewest} to {int(few)} FOVs | Each rule in a sentence, one group at a time | rules table | NUMBER | yes |
| 313 | Seen in few FOVs: {int(seen\_in\_few)} of {row\['fovs\_imaged'\]} FOVs hold a state that other FOVs show too, but fewer than {i… | Each rule in a sentence, one group at a time | rules table | NUMBER | no |
| 322 | Planning for such a state: these FOVs together are {percent(row\['few\_state\_inc..} of FOVs ({confidence} interval {..}); to… | Each rule in a sentence, one group at a time | rules table | NUMBER | no |
| 341 | To rule out unseen states in more than {percent(target)} of FOVs | Fields without anything new that would be needed | rules table: fields needed | NUMBER | no |
| 343 | {rule\_out}: more than {\_more\_fovs(EXTRA\_TRIALS\_LI..} with nothing new. / {rule\_out}: already reached. / {rule\_out}: at lea… | Fields without anything new that would be needed | rules table: fields needed | NUMBER | no |
| 349 | To bring the nominal {confidence} bound for the next FOV below {percent(target)} | Fields without anything new that would be needed | rules table: fields needed | NUMBER | no |
| 356 | never at the current rate of new FOVs / {\_more\_fovs(rate)} if new FOVs keep appearing at the current rate | Fields without anything new that would be needed | rules table: fields needed | NUMBER | no |
| 361 | more than {\_more\_fovs(EXTRA\_TRIALS\_LI..} / at least {\_more\_fovs(best)} | Fields without anything new that would be needed | rules table: fields needed | NUMBER | yes |
| 365 | {goal}: {least} if none shows anything new; {at\_rate}. | Fields without anything new that would be needed | rules table: fields needed | NUMBER | no |
| 367 | The bound holds at a number of FOVs fixed in advance, not at the first FOV where it passes: stopping there is premature mo… | A limit holds for a number of fields fixed before | no | HELP | no |
| 389 | Fields of one technical repeat are not independent of each other: this group pools {int(n)} technical repeats, so the FOV … | A group pools several wells (shorten) | no | KEEP | no |
| **`sufficiency_short.py`** | | | | | |
| 103 | the order / the {stopped} | Rules met, and at how many fields | rules table | NUMBER | yes |
| 104 | never in {total - stopped} of {total} orders; {text} in {that} that met it | Rules met, and at how many fields | rules table | NUMBER | yes |
| 118 | {tally\['met'\]} of {of} judged / none judged | Rules met, and at how many fields | rules table | NUMBER | yes |
| 120 | {waiting} too few fields | Not run, not judged or left out, with the reason (one line) | rules table | KEEP | yes |
| 131 | was met in {met\_count(tally, word)} | Rules met, and at how many fields | rules table | NUMBER | yes |
| 133 | could not be judged: too few fields for this rule in {count(waiting, word)}{also} | Not judged: too few fields | no | KEEP | yes |
| 141 | not defined here / {..} | Not run, not judged or left out, with the reason (one line) | rules table | KEEP | no |
| 150 | met with the fields that hold observations / met with the fields acquired … fields when first met | Rules met, and at how many fields | rules table | NUMBER | yes |
| 156 | fields needed in random orders: median (10 to 90%) | Rules met, and at how many fields | rules table | NUMBER | yes |
| 162 | the group / {groups} groups | Rules met, and at how many fields | rules table | NUMBER | yes |
| 164 | {pad}Each rule by its own threshold (not a held-out check), in {where}: | What the columns mean | no | REMOVE | yes |
| 169 | recorded: the range over groups | What the columns mean | no | REMOVE | yes |
| 172 | random: the median of the groups' medians, 10 to 90% from the lowest to the highest group | What the columns mean | no | REMOVE | yes |
| 176 | Fields when first met: in the order acquired, when it first said enough … Fields when first met in random orders | What the columns mean | no | REMOVE | yes |
| 203 | Not estimable in {among(len(missing), groups)}: {reasons}. | Not judged: too few fields | no | KEEP | yes |
| 214 | Not yet seen: a state no field has shown is in at most {unseen} of fields ({confidence} confidence); rarer states can remain. | Rules met, and at how many fields | rules table | NUMBER | yes |
| 224 | How many more fields would rule out unseen states, or bring the next-field bound below {percent(target)}, is in the full r… | Rules met, and at how many fields | rules table | NUMBER | yes |
| 239 | One more field: no field showed a state counted as new{where}; nominal {confidence} bound for the next field {bound}. | Rules met, and at how many fields | rules table | NUMBER | no |
| 245 | One more field: {shown} showed a state counted as new; chance {percent(new\['chance\_new'\]...}, nominal {confidence} bound {… | Rules met, and at how many fields | rules table | NUMBER | no |
| 256 | One more field: fields with a state counted as new in {among(len(new), len(estima..}: {named}; chance up to {percent(new\['… | Rules met, and at how many fields | rules table | NUMBER | yes |
| 271 | Pooled technical repeats ({among(len(technical), grou..}): a state none of them showed is in at most {share} of technical … | Fields are read as independent random positions | no | HELP | no |
| 285 | the next-field bound is approximate: the leave-one-field-out outcomes share their reference fields … the novelty bounds tr… | Fields are read as independent random positions | no | HELP | no |
| 295 | fields of one technical repeat are not independent of each other: where a group pools technical repeats, the field bound i… | Fields are read as independent random positions | no | HELP | no |
| 301 | every novelty bound holds at a number of fields fixed in advance, not at the first field where it passes: stopping there i… | Fields are read as independent random positions | no | HELP | no |
| 311 | a state carried by fewer than {int(m.max())} similar {words} per field is never counted, however many fields hold it | Fields are read as independent random positions | no | HELP | yes |
| 319 | in {among(len(empty), groups)} the field counts include fields without observations, which cannot show a state | Fields are read as independent random positions | no | HELP | yes |
| 334 | Seen in few fields: not estimable in {among(unjudged, len(frame))}. | Not judged: too few fields | no | KEEP | no |
| 342 | no field holds / no group holds | Rules met, and at how many fields | rules table | NUMBER | no |
| 343 | Seen in few fields: {who} a state seen in only {span} fields. | Rules met, and at how many fields | rules table | NUMBER | yes |
| 352 | Seen in few fields: {who} a state seen in only {span} fields{where}; look at those fields before calling the sample settled. | Look at those fields | fields-to-check table | REMOVE | yes |
| 362 | {label} treats {plural(unit)} as independent: it assumes a spatially uniform sample | Fields are read as independent random positions | no | HELP | yes |
| 376 | {label}: in simulations its upper bound, a bootstrap of whole fields, covered the true averaging error about 85 to 95% of … | Fields are read as independent random positions | no | HELP | yes |
| 399 | {label}: a fixed amount of effort reaching its target says nothing about what the data show | Special cases of a rule | no | REMOVE | no |
| 410 | cannot be judged yet | Not judged: too few fields | no | KEEP | yes |
| 422 | {label} was met and then lost as more fields arrived, in {among(tally\['lost'\], groups)} | Special cases of a rule | no | REMOVE (check) | yes |
| 477 | order check in {listing(mine, limit=3)}: {flagged} | The order check found a trend (shorten) | no | KEEP | no |
| 482 | so every stop … so every stop{where} | The order check found a trend (shorten) | no | KEEP | yes |
| 516 | at least {int(max(m))} similar {words} / similar {words} | The declared definition of new (settings) | no | KEEP | yes |
| 519 | no other field shows / fewer than {few} other fields show | The declared definition of new (settings) | no | KEEP | yes |
| 523 | 'New': {least} that {shown}; the exact definition is in the full report. | The declared definition of new (settings) | no | KEEP | yes |
| **`sufficiency_full.py`** | | | | | |
| 89 | {count(orders, 'random orde..}: median (MC SE; 10 to 90%) | Rules and next-field chance per group | rules table; next-field table | NUMBER | yes |
| 131 | {label}: cannot be judged yet ({reason}) | Not judged, with the reason | no | KEEP | yes |
| 141 | the order check, for {listing(labels, 4)}: {caution} | Rules and next-field chance per group | rules table; next-field table | NUMBER | no |
| 181 | One more field: not estimable ({row\['reason'\]}). | Not judged, with the reason | no | KEEP | yes |
| 183 | One more field: {row\['uninformative'\]}. | Not judged, with the reason | no | KEEP | yes |
| 188 | One more field: chance {percent(row\['chance\_new'\])} (nominal {confidence} bound {percent(row\['chance\_new\_at..}); {int(row\[… | Rules and next-field chance per group | rules table; next-field table | NUMBER | yes |
| 195 | Not yet seen: at most {percent(row\['unseen\_state\_..} of fields ({confidence} confidence, about {successes} / {fields}) | Rules and next-field chance per group | rules table; next-field table | NUMBER | yes |
| 201 | ; over its {int(technical)} technical repeats, at most {percent(share)} of them ({int(technical)} independent technical re… | Rules and next-field chance per group | rules table; next-field table | NUMBER | no |
| 218 | Seen in few fields: not estimable ({row\['few\_reason'\]}). | Not judged, with the reason | no | KEEP | no |
| 222 | Seen in few fields: {int(seen)} of {count(int(row\['fovs\_imaged..} hold a state seen in {span} fields | Rules and next-field chance per group | rules table; next-field table | NUMBER | yes |
| 227 | ; together {percent(row\['few\_state\_inc..} of fields ({confidence} interval {..}): to see it once with {confidence} probabi… | Rules and next-field chance per group | rules table; next-field table | NUMBER | yes |
| 238 | ; they may hold several states, each rarer: one seen in only {fewest} fields needs about {int(row\['fovs\_to\_see\_fewes..} | Rules and next-field chance per group | rules table; next-field table | NUMBER | yes |
| 249 | unseen states in more than {goal} of fields already ruled out / at least {count(int(extra), 'more fi..} with nothing new t… | Rules and next-field chance per group | rules table; next-field table | NUMBER | yes |
| 258 | the next-field bound is already below {goal} | Rules and next-field chance per group | rules table; next-field table | NUMBER | no |
| 262 | {number(rate)} at the current rate of new fields / never, at the current rate of new fields | Rules and next-field chance per group | rules table; next-field table | NUMBER | yes |
| 268 | at least {count(int(best), 'more fie..} / more than {count(EXTRA\_TRIALS\_LIMIT, ..} | Rules and next-field chance per group | rules table; next-field table | NUMBER | yes |
| 273 | to bring the next-field bound below {goal}, {least} if none shows anything new ({at\_rate}) | Rules and next-field chance per group | rules table; next-field table | NUMBER | yes |
| 276 | Fields still needed: {'; '.join((p for p in (rul..}. | Rules and next-field chance per group | rules table; next-field table | NUMBER | yes |
| 290 | Check on this dataset: from {int(best\['fovs\_imaged'\])} random fields, predicted {percent(best\['predicted'\])}, actual {perc… | Rules and next-field chance per group | rules table; next-field table | NUMBER | no |
| 304 | a state below the not-yet-seen bound can remain: rarer states can remain | Limits of the bounds, repeated per group | no | REMOVE | no |
| 309 | a state seen in few fields (fields counted as new are not among them) is not new to the next field but is not established … | Limits of the bounds, repeated per group | no | REMOVE | no |
| 318 | the check on this dataset draws random subsets, which break the acquisition order and the neighbours, so it cannot reveal … | Limits of the bounds, repeated per group | no | REMOVE | no |
| 365 | {label} is undefined in every group: {reason}. | Not run, not judged or left out, with the reason (one line) | no | KEEP | no |
| 370 | Per group below: whether each rule was met by its own threshold, where it was first met, and the fields imaged beyond that… | What the block below holds | no | REMOVE | yes |
| 393 | with observations / acquired | Rules and next-field chance per group | rules table; next-field table | NUMBER | yes |
| **`sufficiency_null.py`** | | | | | |
| 181 | : this definition of new calls {shown} of the fields of a homogeneous population of that size new | "New" is not informative with these fields and features (shorten) | no | KEEP | no |
| 186 | One more field: not informative{where} with {size} fields in the declared features{rate}, so no chance of a new state and … | "New" is not informative with these fields and features (shorten) | no | KEEP | no |
| 192 | the group / all {n} groups / {k} of {n} groups | "New" is not informative with these fields and features (shorten) | no | KEEP | no |
| **`sufficiency_tables.py`** | | | | | |
| 362 | table of answers | Table values | no | KEEP | no |
| 372 | target reached / yes | Table values | no | KEEP | no |
| **`_rule_names.py`** | | | | | |
| 28 | new fields ({}, point estimate) … new {units} per field ({}) | Names of the stopping rules | no | KEEP | no |
| 37 | expected new states ({}) … new state in the next field ({}) … Good-Turing new state ({}) … fields with a new state ({}) … … | Names of the stopping rules | no | KEEP | no |
| 70 | per field / per {words} | Names of the stopping rules | no | KEEP | yes |
| 89 | {..} / fixed imaged area {target} | Names of the stopping rules | no | KEEP | no |
| 97 | mean-precision plan, {count(needed, unit, plural..} / mean-precision planned count | Names of the stopping rules | no | KEEP | no |
| 112 | mean-precision rule, {\_per(parts\[0\], unit)}, {shown} | Names of the stopping rules | no | KEEP | yes |
| 117 | , pilot of {count(pilot, 'field')} / , from a pilot | Names of the stopping rules | no | KEEP | no |
| 154 | field bootstrap of the {\_BOOTSTRAP\[summary\]}, {measure} {\_bound(tolerance, False)} | Names of the stopping rules | no | KEEP | no |
| 169 | rare-state risk {\_bound(risk, True)} | Names of the stopping rules | no | KEEP | no |
| 174 | rare-state field plan | Names of the stopping rules | no | KEEP | no |
| **`_rule_tallies.py`** | | | | | |
| 19 | mean-precision rule, per … mean-precision rule, per field | Names of the stopping rules | no | KEEP | yes |
| **`_next_fov.py`** | | | | | |
| 148 | next-field table | Why a value is missing | no | KEEP | no |
| 252 | the leave-one-FOV-out flags of the observations are not available | Why a value is missing | no | KEEP | no |
| **`order_check.py`** | | | | | |
| 65 | treats the fields as a random sample of the well's positions; a raster over a spatial trend can stop early | Fields are read as a random sample of the well | no | HELP | yes |
| 69 | treats the fields as exchangeable: a rare state confined to positions not yet visited cannot have been seen | Fields are read as a random sample of the well | no | HELP | no |
| 73 | the acquisition order was not checked | The order check: trend found, or not checked (shorten) | no | KEEP | no |
| 74 | not enough fields to assess | The order check: trend found, or not checked (shorten) | no | KEEP | no |
| 175 | the field means of {self.readout} trend with acquisition order (Spearman rho {self.spearman\_rho}, p = {\_p(self.spearman\_p)}) | The order check: trend found, or not checked (shorten) | no | KEEP | no |
| 180 | neighbouring fields have alike means of {self.readout} (Moran's I {self.moran\_i}, permutation p = {\_p(self.moran\_p)}) | The order check: trend found, or not checked (shorten) | no | KEEP | no |
| 190 | trend with acquisition order | The order check found nothing | no | REMOVE (check) | yes |
| 197 | flagged at the Bonferroni threshold of {self.level} | The order check found nothing | no | REMOVE (check) | yes |
| 205 | {NOT\_ENOUGH} a trend with acquisition order (with the ties here p cannot be below {\_p(self.spearman\_smallest\_p)}, and the … | The order check: trend found, or not checked (shorten) | no | KEEP | no |
| 221 | / unless the positions were chosen at random, | The order check: trend found, or not checked (shorten) | no | KEEP | no |
| 223 | caution: {' and '.join(self.\_found())} over {fields}, so {condition}the fields may not represent the well and this stop ca… | The order check: trend found, or not checked (shorten) | no | KEEP | no |
| 229 | order check: {' and '.join(tested)} over {fields} / | The order check: trend found, or not checked (shorten) | no | KEEP | no |
| 243 | the {count(stop\_after, 'field')} up to the recorded stop covered {percent(share)} of the stage extent of the acquired fiel… | Share of the stage covered by the fields | enough table (when positions are given) | NUMBER (check) | no |
| 249 | the fields so far cover the stage at {span}; it {RARE\_ASSUMPTION} | Share of the stage covered by the fields | enough table (when positions are given) | NUMBER (check) | no |
| 263 | ; every stop still treats | The order check: trend found, or not checked (shorten) | no | KEEP | yes |
| 265 | {NOT\_CHECKED}, so every stop {text.removeprefix('it ')} | The order check: trend found, or not checked (shorten) | no | KEEP | yes |
| 292 | / {NOT\_ENOUGH} ({n} with a mean, {MIN\_FIELDS} needed) | The order check: trend found, or not checked (shorten) | no | KEEP | no |
| 307 | the field means do not vary | The order check: trend found, or not checked (shorten) | no | KEEP | no |
| 309 | some fields have no acquisition order | The order check: trend found, or not checked (shorten) | no | KEEP | no |
| 311 | the acquisition order does not vary | The order check: trend found, or not checked (shorten) | no | KEEP | no |
| 335 | {keep.sum()} with a mean and a stage position, {MIN\_FIELDS} needed | The order check: trend found, or not checked (shorten) | no | KEEP | no |
| 342 | the field means do not vary | The order check: trend found, or not checked (shorten) | no | KEEP | no |
| 348 | no two fields are stage neighbours | The order check: trend found, or not checked (shorten) | no | KEEP | no |
| 403 | the stage columns are not in the FOV table | The order check: trend found, or not checked (shorten) | no | KEEP | no |
| **`retrospective/report_enough.py`** | | | | | |
| 58 | {planted} planted positive-control {\_words(controls)} | The bound corrected for the control's detection rate | rules table | NUMBER | no |
| 61 | positive-control fields | The bound corrected for the control's detection rate | rules table | NUMBER | yes |
| 65 | the detection-adjusted bound holds for whole-field phenotypes like the control only: a small state in an ordinary field is… | What the corrected bound assumes | no | REMOVE | no |
| 71 | the detection-adjusted bound assumes detection is independent between fields | What the corrected bound assumes | no | REMOVE | no |
| 76 | Adjusted for detection ({what} recognized in {percent(recognized / checks)} of {checks} checks, at least {percent(low)} at… | The bound corrected for the control's detection rate | rules table | NUMBER | yes |
| 97 | The precision of each group's own mean: | Pointers to other parts | no | REMOVE | yes |
| 107 | The cautions on these rules are in the full report. | Pointers to other parts | no | REMOVE | yes |
| **`retrospective/report_resolved.py`** | | | | | |
| 81 | any difference is small (below {SMALL\_D} SD) | Whether the difference is shown in each repeat | enough table: shown, d, interval | NUMBER | yes |
| 94 | more than {PRACTICAL} times the {fields} would be needed | "More than 4 times the fields"; no projection | no | KEEP | yes |
| 130 | too few {fields} with a value, or no variation | Too few fields to judge | no | KEEP | no |
| 131 | fewer than {MIN\_FIELDS} {fields} a side | Too few fields to judge | no | KEEP | yes |
| 144 | over the whole table / within single repeats | Whether the difference is shown in each repeat | enough table: shown, d, interval | NUMBER | yes |
| 145 | to compare with the control, {within}: shown in {resolved} of {..} | Whether the difference is shown in each repeat | enough table: shown, d, interval | NUMBER | yes |
| 155 | ; in {wells} {WELLS\_DIFFER}: {MORE\_WELLS} would help | Whether the difference is shown in each repeat | enough table: shown, d, interval | NUMBER | yes |
| 175 | not projected (no candidate difference) | "More than 4 times the fields"; no projection | no | KEEP | no |
| 186 | yes, in these {imaged} | Whether the difference is shown in each repeat | enough table: shown, d, interval | NUMBER | yes |
| 188 | yes: in these {imaged} {SMALL} | Whether the difference is shown in each repeat | enough table: shown, d, interval | NUMBER | yes |
| 193 | not settled, {WELLS\_DIFFER}: {MORE\_WELLS\_HERE} would help | Whether the difference is shown in each repeat | enough table: shown, d, interval | NUMBER | yes |
| 219 | Other wells of the same conditions may differ; no well is recorded, so this cannot be judged. | Other wells of the same condition may differ | no | HELP | yes |
| 223 | Other {units} of the same conditions may differ; with 1 or 2 {units} a side this cannot be judged. | Other wells of the same condition may differ | no | HELP | yes |
| 245 | {fields} (condition vs control) … enough? / enough in this repeat? | Column names | no | KEEP | yes |
| 264 | With fewer than {MIN\_FIELDS} {fields} a side, not assessable. | Too few fields to judge | no | KEEP | yes |
| 266 | When the interval lies between −{SMALL\_D} and +{SMALL\_D}, any difference is small: that is an answer too. Any other interv… | How the interval is computed | no | REMOVE | yes |
| 273 | exact from the noncentral t distribution, each field holding one observation and each side one well; it takes the fields a… | How the interval is computed | no | REMOVE | yes |
| 279 | Shown: the {percent(LEVEL)} interval of d, {exact}, excludes 0. {few} The {fields} a side it would take are projected from… | How the interval is computed | no | REMOVE | yes |
| 285 | Where each field holds one observation and each side one well, the interval is exact, from the noncentral t distribution. / | How the interval is computed | no | REMOVE | no |
| 293 | Shown: the {percent(LEVEL)} interval of d, from resampling the {fields} as acquired, empty fields included, widened for fe… | How the interval is computed | no | REMOVE | yes |
| 302 | Shown: the {percent(LEVEL)} interval of d, from resampling the {technical\_words(unit)\[1\]} and their fields as acquired, em… | How the interval is computed | no | REMOVE | yes |
| 320 | Over the whole table, does the difference from the control show? {feature}, each condition against the control | How the interval is computed | no | REMOVE | yes |
| 324 | Within each repeat, does the difference from the control show? {feature}, each condition against the control of the same r… | How the interval is computed | no | REMOVE | yes |
| 352 | (every one in the full report) / | Whether the difference is shown in each repeat | enough table: shown, d, interval | NUMBER | no |
| 355 | The other {count(hidden, 'comparison')} show it{full}. | Whether the difference is shown in each repeat | enough table: shown, d, interval | NUMBER | no |
| 368 | {\_asked(contrast)}, {percent(LEVEL)} interval of d from the fields resampled as acquired: | Whether the difference is shown in each repeat | enough table: shown, d, interval | NUMBER | yes |
| 392 | each {word}'s own mean by the {first\['label'\]}: {met}, a different goal from the comparison | How many groups meet the precision rule | enough table: precision now | NUMBER | yes |
| **`workflows/_enough_features.py`** | | | | | |
| 87 | just shown when looked at alone | Shown alone, not after correction | differences table: q | NUMBER | no |
| 92 | The precision of each group's own mean: | One line per feature: shown, fields needed | enough table | NUMBER | yes |
| 170 | some values were not measured | Not measured, or rule not defined | no | KEEP | no |
| 171 | {..} / the rule is not defined here | Not measured, or rule not defined | no | KEEP | no |
| 267 | was enough imaged? One measurement after the other | One line per feature: shown, fields needed | enough table | NUMBER | no |
| 305 | {row\['beyond'\]} not settled (more than {PRACTICAL} times the {fields}) | One line per feature: shown, fields needed | enough table | NUMBER | yes |
| 318 | {row\['verdict'\]}: shown in {row\['shown'\]} of {row\['comparisons'\]} | One line per feature: shown, fields needed | enough table | NUMBER | yes |
| 320 | , a small difference at most in {row\['small'\]} | One line per feature: shown, fields needed | enough table | NUMBER | yes |
| 328 | not after correction for {count(features, 'feature')} | Shown alone, not after correction | differences table: q | NUMBER (check) | no |
| 336 | – / could not be worked out | Not run, not judged or left out, with the reason (one line) | enough table | KEEP | yes |
| 366 | difference from the control shown … to show the rest … {word}s whose mean meets the {\_short\_rule(rule, len(rule..} | One line per feature: shown, fields needed | enough table | NUMBER | yes |
| 406 | over all {features} features / of {names\[0\]} / over {listing(names, 3)} | One line per feature: shown, fields needed | enough table | NUMBER | yes |
| 421 | ; every {word} holds too few fields for {named} (it needs {BOUND\_FIELDS}), so no {word}'s own mean is judged | Not run, not judged or left out, with the reason (one line) | enough table | KEEP | yes |
| 427 | ; for {precise\['feature'\].iloc\[0\]}, {met} of {count(groups, word)} {meets\|meet} {named}, a different goal from the comparison | One line per feature: shown, fields needed | enough table | NUMBER | yes |
| 431 | all {len(precise)} / none of the {len(precise)} / {every} of {len(precise)} | "A different goal from the comparison" | no | REMOVE | yes |
| 438 | ; each {word}'s own mean meets {named} in every {word} for {share} features, a different goal from the comparison | "A different goal from the comparison" | no | REMOVE | yes |
| 448 | ; how precise each {word}'s own mean is could not be worked out for {listing(list(those\['featur..}: {why} | Not measured, or rule not defined | no | KEEP | yes |
| 477 | over the whole table / within single repeats | One line per feature: shown, fields needed | enough table | NUMBER | yes |
| 479 | (the exploratory screen) | One line per feature: shown, fields needed | enough table | NUMBER | yes |
| 480 | to compare with the control, {within}, of {..} | One line per feature: shown, fields needed | enough table | NUMBER | yes |
| 493 | ; in {count(wells, 'comparison')} {WELLS\_DIFFER}: {MORE\_WELLS} would help | One line per feature: shown, fields needed | enough table | NUMBER | yes |
| 498 | of the rest, / | One line per feature: shown, fields needed | enough table | NUMBER | yes |
| 500 | ; {which}{worst\['feature'\]} needs the most if its difference is real ({fields\_short(fields\_needed..}) | Which feature needs the most fields | enough table: fields needed | REMOVE | yes |
| 516 | those that differ between these biological repeats | How the rows are ordered | no | REMOVE | no |
| 517 | reproducible across repeats | How the rows are ordered | no | REMOVE | yes |
| 539 | ; the rule of the last column: the {rules\[0\]} / | How the rows are ordered | no | REMOVE | yes |
| 541 | Each feature alike, {..}, ordered as in “Do the conditions differ?” ({\_first(contrast)} first){own}: | How the rows are ordered | no | REMOVE | yes |
| 552 | The stopping rules, as optimise and live run them (on the readout): {..} | One line per feature: shown, fields needed | enough table | NUMBER | yes |
| **`workflows/_enough_targets.py`** | | | | | |
| 272 | no own control in its repeat | Not judged, with the reason | no | KEEP | no |
| 274 | too few observations for the common k | Not judged, with the reason | no | KEEP | yes |
| 278 | no defined error on {span(shares, 'percent')} of the random halves, more than {percent(UNDEFINED\_TOLERANCE)} | Not judged, with the reason | no | KEEP | no |
| 293 | Not judged in {count(len(missing), word)}: {\_unjudged\_reasons(missing,..}. | Not judged, with the reason | no | KEEP | yes |
| 304 | In {count(len(some), word)}, {span(shares, 'percent')} of the random halves have no defined error; the error there is from… | Not judged, with the reason | no | KEEP | no |
| 316 | Optimise judges it on held-back {fields}: holding back {rate(HELD\_BACK)} of a {word}'s {fields}, their own error (about {\_… | What optimise would judge | no | REMOVE | yes |
| 344 | covariance fingerprint / fingerprint | Rare phenotype and fingerprint: reached, fields needed | enough table: one row each | NUMBER | yes |
| 356 | No declared target can be judged on these data. | No target can be judged | no | KEEP | yes |
| 373 | {count(left, unit)} with a missing value of its columns left out. / | Not judged, with the reason | no | KEEP | no |
| 382 | {said} {number} of {listing(where, 4)} left out: no own control. | Not judged, with the reason | no | KEEP | yes |
| 401 | {title}: not judged in any {word}: {\_unjudged\_reasons(rows, fi..}. | Not run, not judged or left out, with the reason (one line) | enough table: one row each | KEEP | no |
| 408 | {title}: its error with the {fields} acquired, estimated from random halves of each {word}'s {fields}, is {low\_to\_high(\_nu… | Rare phenotype and fingerprint: reached, fields needed | enough table: one row each | NUMBER | yes |
| 415 | : enough. / : enough in the {word}s judged. | Rare phenotype and fingerprint: reached, fields needed | enough table: one row each | NUMBER | no |
| 419 | ; about {span(needed)} {fields} per {word} would bring it there ({span(judged\['fields'\].asty..} acquired). | Rare phenotype and fingerprint: reached, fields needed | enough table: one row each | NUMBER | yes |
| 437 | , about {span(needed)} {fields} / , not seen | Rare phenotype and fingerprint: reached, fields needed | enough table: one row each | NUMBER | yes |
| 440 | The rare phenotype, {setup.rare.phenotype}, to be seen in at least {count(k, field)}: seen in at least {k} of the {fields}… | Rare phenotype and fingerprint: reached, fields needed | enough table: one row each | NUMBER | yes |
| 459 | {setup.rare\_label} seen in at least {setup.rare.min\_fov\_occurre..} fields in {seen} of {len(rows)} | Rare phenotype and fingerprint: reached, fields needed | enough table: one row each | NUMBER | yes |
| 473 | the {what} of {named} / the {what} | Rare phenotype and fingerprint: reached, fields needed | enough table: one row each | NUMBER | yes |
| 487 | {name} judged in none of {groups} | Rare phenotype and fingerprint: reached, fields needed | enough table: one row each | NUMBER | no |
| 493 | {name} within its tolerance in {met} of {of} | Rare phenotype and fingerprint: reached, fields needed | enough table: one row each | NUMBER | yes |
| 523 | The stopping rules, as optimise and live run them | Rare phenotype and fingerprint: reached, fields needed | enough table: one row each | NUMBER | yes |
| **`workflows/_precision_now.py`** | | | | | |
| 129 | from fewer than {MIN\_FIELDS} {fields}{holding} it is often far too low | Not given with fewer than 5 fields | no | KEEP | yes |
| 131 | no standard error can be estimated | Not given with fewer than 5 fields | no | KEEP | no |
| 133 | ; {unestimated} of them without a standard error either | Not given with fewer than 5 fields | no | KEEP | no |
| 134 | The / For {count(missing, word)} the | Not given with fewer than 5 fields | no | KEEP | yes |
| 135 | {where} number of {fields} the rule needs in all is not given: {why}. | Not given with fewer than 5 fields | no | KEEP | yes |
| 150 | The standard error of {the\|each {word}}{\|{..}s} mean is now {low\_to\_high(\*errors)} of the mean, with {low\_to\_high(str(imag… | Error of the mean now, and fields the rule needs | precision curve; enough table | NUMBER | yes |
| 162 | {said} The rule would need more than {\_MOST} {fields}.{missing} | Error of the mean now, and fields the rule needs | precision curve; enough table | NUMBER | no |
| 166 | / in the {count(len(open\_), word)} not there yet | Error of the mean now, and fields the rule needs | precision curve; enough table | NUMBER | yes |
| 170 | {said} If further {fields} vary as these do, the rule needs about {low\_to\_high(str(ends\[0\]), ..}{more} {fields}{where} in … | Error of the mean now, and fields the rule needs | precision curve; enough table | NUMBER | yes |
| **`workflows/_html_enough.py`** | | | | | |
| 107 | With {count(repeats, 'biological..}, no difference can be called reproducible: the test across repeats needs at least {MIN… | Fewer than 3 repeats: reproducibility not assessable | no | KEEP | yes |
| 121 | Over the whole table | The same answers for the page | enough table | NUMBER | yes |
| 122 | Within the biological repeat / Within each biological repeat | The same answers for the page | enough table | NUMBER | yes |
| 141 | are not settled: {not\_settled(fields)} … are not settled, and more {fields} could show them … need {MORE\_WELLS}, not more … | Sentence parts around k of n | enough table | REMOVE | yes |
| 144 | are not assessable, with {\_reason(rows)} | Not assessable, with the reason | no | KEEP | yes |
| 150 | ; most of the others {said} | Sentence parts around k of n | enough table | REMOVE | yes |
| 169 | {\_where(repeats, whole)}, the {fields} imaged show the difference from the control | The same answers for the page | enough table | NUMBER | yes |
| 173 | {..} / both features / all {total} features | The same answers for the page | enough table | NUMBER | no |
| 179 | for {everyone} / in every comparison, for {everyone} | Sentence parts around k of n | enough table | REMOVE | no |
| 182 | for / in every comparison for … in some for … not for / in none for | Sentence parts around k of n | enough table | REMOVE | yes |
| 200 | in no comparison, for any feature | Sentence parts around k of n | enough table | REMOVE | yes |
| 202 | in at most {high} of {of} comparisons for any feature | Sentence parts around k of n | enough table | REMOVE | yes |
| 204 | in {high} of {of} comparisons for every feature | Sentence parts around k of n | enough table | REMOVE | no |
| 206 | in {low} to {high} of {of} comparisons for each feature | Sentence parts around k of n | enough table | REMOVE | yes |
| 208 | ; in {count(small, 'comparison')} {SMALL}, which is an answer too | Sentence parts around k of n | enough table | REMOVE | yes |
| 221 | {\_named(names, False)}: just shown when looked at alone, {not\_after\_correction(len(r..}. | The same answers for the page | enough table | NUMBER | no |
| 241 | {beyond} not settled (more than {PRACTICAL} times the {fields}) | The same answers for the page | enough table | NUMBER | yes |
| 255 | shown, of {count(int(rows\['comparison..} / shown | The same answers for the page | enough table | NUMBER | yes |
| 261 | {..} / {r\['shown'\]} of {r\['comparisons'\]} (looked at alone) / | The same answers for the page | enough table | NUMBER | no |
| 270 | to show the rest | The same answers for the page | enough table | NUMBER | yes |
| 275 | “Shown” looks at one feature at a time; a candidate must also pass a test adjusted over all features, so a feature can be … | "Shown" and "reproducible" are two questions | no | HELP | no |
| 299 | Enough to pin down each {word}'s own mean of {feature}? The {first\['label'\]}, {met\_where(first, word)} | The same answers for the page | enough table | NUMBER | yes |
| 303 | : enough (by the estimated standard error of the mean, not a bound on it). | Which of two rules to go by | no | REMOVE | no |
| 307 | The {tally\['label'\]}, {met\_where(tally, word)}, but it takes the fields as alike: go by the rule per field. | Which of two rules to go by | no | REMOVE | yes |
| 397 | &lt;div class="long-table"&gt;{shown}&lt;button type="button" class="show-all" data-rows="{\_FIRST\_ROWS}" aria-expanded="false"&gt;Show… | Buttons of the long table | no | KEEP | no |
| 402 | Each tab gives the comparisons and how precise each {word}'s own mean is. | What each tab holds | no | REMOVE | yes |
| 405 | &lt;div class="reading"&gt;{annotate(top)}&lt;/div&gt;{shown}{shown\_note(features.table,..}&lt;h3&gt;One feature at a time&lt;/h3&gt;&lt;p class="not… | Buttons of the long table | no | KEEP | yes |
| 424 | {where}, the {fields} imaged show the difference from the control | The same answers for the page | enough table | NUMBER | yes |
| 427 | every comparison / the comparison with the control | The same answers for the page | enough table | NUMBER | no |
| 428 | {where}, the {fields} imaged are enough: in {what} {SMALL}. | The same answers for the page | enough table | NUMBER | no |
| 430 | {head} in every comparison, all {n}. / {head}. | The same answers for the page | enough table | NUMBER | no |
| 433 | in {small}, {SMALL}, which is an answer too | The same answers for the page | enough table | NUMBER | yes |
| 443 | in {wells} {WELLS\_DIFFER}: {MORE\_WELLS} would help | The same answers for the page | enough table | NUMBER | yes |
| 445 | {\_unassessed(rows)} not assessable, with {unassessed\_reason(rows, fi..} | Not assessable, with the reason | no | KEEP | yes |
| **`workflows/_html_enough_targets.py`** | | | | | |
| 52 | in every {word} / in {int(seen.sum())} of {count(len(rows), word)}{..} | Rare phenotype and fingerprint, for the page | enough table | NUMBER | yes |
| 57 | The rare phenotype, {name}, was seen in at least {count(k, field)} {where}. | Rare phenotype and fingerprint, for the page | enough table | NUMBER | yes |
| 93 | The {what}{named} is not assessable: {reason}. | Not judged | no | KEEP | yes |
| 95 | The {what}{named} is not judged in any {word}. | Not judged | no | KEEP | no |
| 99 | in every {word} / in {met} of {count(len(own), word)} / judged | Rare phenotype and fingerprint, for the page | enough table | NUMBER | yes |
| 103 | The {what}{named} is within its tolerance {within}. | Rare phenotype and fingerprint, for the page | enough table | NUMBER | yes |
| **`sampling_unit/_fields_text.py`** | | | | | |
| 16 | The range comes from the calculation's random draws; another pilot experiment could give another number. | Projected numbers are a guide | no | HELP | yes |
| 82 | for {never} of them, 4 of 5 needs {MORE\_WELLS\_HERE} / | Fields that would show the difference | enough table: fields needed | NUMBER | no |
| 90 | about {\_range(needed, 'fields')} {fields} a side{where} for 1 experiment of 2 | Fields that would show the difference | enough table: fields needed | NUMBER | yes |
| 102 | about {\_range(needed, 'fields')} {fields} a side{where} would show {it\|each} in 1 experiment of 2, about {most} in 4 of 5{… | Fields that would show the difference | enough table: fields needed | NUMBER | yes |
| **`sampling_unit/contrast_sampling.py`** | | | | | |
| 103 | the wells differ too much to tell | The wells differ too much: more wells, not more fields | enough table: "more wells" | NUMBER (check) | yes |
| 104 | more wells in the same repeat | The wells differ too much: more wells, not more fields | enough table: "more wells" | NUMBER (check) | yes |
| 105 | more wells in this repeat | The wells differ too much: more wells, not more fields | enough table: "more wells" | NUMBER (check) | yes |
| 108 | less often if the wells differ | More repeats answer another question | no | REMOVE (check) | yes |
| 109 | More biological repeats answer another question: is it reproducible? | More repeats answer another question | no | REMOVE (check) | yes |
| 112 | more repeat folders (biological repeats) | The wells differ too much: more wells, not more fields | enough table: "more wells" | NUMBER (check) | yes |
| 114 | more biological repeats | The wells differ too much: more wells, not more fields | enough table: "more wells" | NUMBER (check) | no |
| **`strategies/novelty_null.py`** | | | | | |
| 103 | not informative with {count(fields, 'field')} in {count(len(columns), 'featu..}: this definition of new calls {percent(rat… | "New" is not informative here (shorten) | no | KEEP (check) | no |
| 120 | New states are not listed in {labels\[0\]}: {entries\[0\]\['reason'\]} | "New" is not informative here (shorten) | no | KEEP (check) | no |
| 132 | New states are not listed in {len(entries)} groups ({listing(labels, 3)}): not informative with {size} fields in {width} f… | "New" is not informative here (shorten) | no | KEEP (check) | no |
| **`calibration.py`** | | | | | |
| 222 | the group has {total} FOVs, so predicting from {k} leaves none to check the prediction against | Too few fields to check the prediction | no | KEEP | no |

### 9. What limits the sampling, why count fields, the positive control

205 places: 69 KEEP, 59 NUMBER, 3 HELP, 74 REMOVE.

| Line | Text pattern | What it tells | Already in a table or figure | Proposal | In my reports |
| --- | --- | --- | --- | --- | --- |
| **`retrospective/report_sampling.py`** | | | | | |
| 62 | largest source of uncertainty of the mean | Which part of the variation is largest, in words | "why count fields" table | REMOVE | no |
| 159 | {..} / {missed} of the {count(total, word)} assessed | Which part of the variation is largest, in words | "why count fields" table | REMOVE | no |
| 163 | ; {skipped} more not assessed ({why}) / | Not run, not judged or left out, with the reason (one line) | "why count fields" table | KEEP | yes |
| 164 | descriptors from whole fields never settled in {never}{apart} | Which part of the variation is largest, in words | "why count fields" table | REMOVE | no |
| 168 | descriptor spread not assessed in {among(skipped, total + ski..} ({why}) | Not judged, with the reason | no | KEEP | no |
| 194 | not judged in {listing(where, limit=2)} ({reason}) | Not judged, with the reason | no | KEEP | yes |
| 215 | {state\_words(result, state,..} clustered in {hits} of {count(len(block), word or ..} | Which part of the variation is largest, in words | "why count fields" table | REMOVE | yes |
| 229 | of the mean is (between \[^;(\]+) | Which part of the variation is largest, in words | "why count fields" table | REMOVE | no |
| 239 | most variance {level} in {where} | Which part of the variation is largest, in words | "why count fields" table | REMOVE | no |
| 271 | the largest share of the variance of the mean is {caveat\[2:\]} | Which part of the variation is largest, in words | "why count fields" table | REMOVE | no |
| 278 | Largest share of the variance of the mean: {'; '.join(entries)}. | Which part of the variation is largest, in words | "why count fields" table | REMOVE | no |
| 293 | ; {percent(shares.median())} of fields differ more than random {observations} would (5% expected) / | Which part of the variation is largest, in words | "why count fields" table | REMOVE | yes |
| 301 | Fields: the error of a mean from whole fields is {effects.median()} times that from as many random {observations} (median;… | A mean from whole fields varies x times more than from random cells | one number in "Enough" | NUMBER | yes |
| 310 | field-to-field heterogeneity | A mean from whole fields varies x times more than from random cells | one number in "Enough" | NUMBER | no |
| 318 | / , against {percent(background)} of the controls' own | Which part of the variation is largest, in words | "why count fields" table | REMOVE | yes |
| 328 | (on one feature: not informative beyond the mean shift in question 9) | Share of unusual cells | unusual table (details) | NUMBER | no |
| 333 | each against its own control, farther from it / farther from the {control\_name(settings\['ref..} reference | Share of unusual cells | unusual table (details) | NUMBER | yes |
| 339 | ({exploratory}{reference} than all but {percent(settings\['quantile..} of its {words}; {shares} of {scored\_label(unusual)}{… | Share of unusual cells | unusual table (details) | NUMBER | yes |
| 364 | clustered in a few fields (q ≤ {CLUSTER\_ALPHA}) in {len(hits)} of the {run} groups where tested{where} / not tested: too f… | Which part of the variation is largest, in words | "why count fields" table | REMOVE | yes |
| 370 | , {len(seen) - run} more where seen too few to reach 0.05 | Which part of the variation is largest, in words | "why count fields" table | REMOVE | yes |
| 377 | ; there, seeing them takes about {factor.median()} times the fields a count of {words} predicts | Which part of the variation is largest, in words | "why count fields" table | REMOVE | yes |
| 390 | : the declared reference's … : this definition of new | Which part of the variation is largest, in words | "why count fields" table | REMOVE | yes |
| 424 | How well the declared control is seen: question 1. | Which part of the variation is largest, in words | "why count fields" table | REMOVE | yes |
| 448 | Measured quantities (the sampling profile), each with where it holds: | Which part of the variation is largest, in words | "why count fields" table | REMOVE | yes |
| 504 | unusual {words} {shares} of {scored\_label(unusual)}{against} (exploratory) | Which part of the variation is largest, in words | "why count fields" table | REMOVE | yes |
| 515 | fields against random objects | Which part of the variation is largest, in words | "why count fields" table | REMOVE | no |
| 520 | each field holds one of | Which part of the variation is largest, in words | "why count fields" table | REMOVE | yes |
| 522 | one of the {words} per field / whole fields {effect}x as variable as random {words} | Which part of the variation is largest, in words | "why count fields" table | REMOVE | yes |
| 531 | the one group tested / the {seen} groups tested | A mean from whole fields varies x times more than from random cells | one number in "Enough" | NUMBER | yes |
| 532 | no clustering shown for {\_seen\_states(clustering, w..} in {where} | Which part of the variation is largest, in words | "why count fields" table | REMOVE | yes |
| **`retrospective/report_profile.py`** | | | | | |
| 77 | for {planted} planted positive-control {\_words(controls)}: {percent(detection)} of ordinary reference fields with them rec… | Corrections for the control's detection rate | controls table | REMOVE | no |
| 84 | {percent(detection)} of its fields recognized against the reference fields of an analysis group | Corrections for the control's detection rate | controls table | REMOVE | yes |
| 88 | This holds for whole-field phenotypes like the control only: a small state in an ordinary field is recognized less often (… | Corrections for the control's detection rate | controls table | REMOVE | yes |
| 104 | all FOVs (pooled) | Corrections for the control's detection rate | controls table | REMOVE | no |
| 106 | {label}: up to {percent(adjusted)} of FOVs (the {percent(float(bound))} bound above divided by {percent(low)}), if detecti… | Corrections for the control's detection rate | controls table | REMOVE | yes |
| 143 | The unseen-state bound is not adjusted for detection: {different}. | The bound could not be corrected (one line) | no | KEEP | yes |
| 147 | The unseen-state bound is not adjusted for detection: the declared positive control could not be judged against the refere… | The bound could not be corrected (one line) | no | KEEP | yes |
| 153 | The declared positive control was never recognized against the reference fields of an analysis group, so the unseen-state … | The bound could not be corrected (one line) | no | KEEP | no |
| 164 | Adjusted for the declared control's detection rate ({what}; at least {percent(low)} at {percent(confidence)} confidence, o… | Corrections for the control's detection rate | controls table | REMOVE | yes |
| 185 | ; {percent(shares.median())} of fields differ more than random {observations} would (5% expected) / | The "sampling profile" of the full report | its CSV-like table (profile) | NUMBER | yes |
| 190 | median of {len(ok)} groups / 1 group | The "sampling profile" of the full report | its CSV-like table (profile) | NUMBER | yes |
| 193 | between the fields of each group ({', '.join(variability.grou..}) / between all fields, pooled | The "sampling profile" of the full report | its CSV-like table (profile) | NUMBER | yes |
| 199 | fields against random objects … the error of a mean from whole fields is {effect.median() \*\* 0.5} times that from as many … | The "sampling profile" of the full report | its CSV-like table (profile) | NUMBER | yes |
| 226 | {clustering.state\_name(state)}: clustered in a few fields (q &lt;= {CLUSTER\_ALPHA}) in {len(clustered)} of the {run} groups w… | The "sampling profile" of the full report | its CSV-like table (profile) | NUMBER | yes |
| 238 | ; there, seeing it takes about {factor.median()} times the fields that a count of {observations} predicts | The "sampling profile" of the full report | its CSV-like table (profile) | NUMBER | yes |
| 243 | rare-state clustering | The "sampling profile" of the full report | its CSV-like table (profile) | NUMBER | no |
| 259 | after {seen} reference fields / | The "sampling profile" of the full report | its CSV-like table (profile) | NUMBER | yes |
| 267 | declared positive-control fields recognized as different{after} … fields with planted positive-control {observations} reco… | The "sampling profile" of the full report | its CSV-like table (profile) | NUMBER | yes |
| 331 | field-to-field heterogeneity … the error of a mean from whole fields is {effect \*\* 0.5} times that from as many random {ob… | The "sampling profile" of the full report | its CSV-like table (profile) | NUMBER | yes |
| 350 | largest source of uncertainty of the mean … {percent(first\['share'\])} of the variance of the mean is {words.get(first\['lev… | The "sampling profile" of the full report | its CSV-like table (profile) | NUMBER | no |
| 372 | , from {span} pairs of fields closer than that per group | Whether close fields are alike, in words | redundancy table | REMOVE | no |
| 378 | too few fields … no pair of fields in the distance bins … the FOV means … the field means do not vary | Why not measured | no | KEEP | yes |
| 390 | ; {len(rows)} more not assessed ({'; '.join(reasons)}) / | Not run, not judged or left out, with the reason (one line) | its CSV-like table (profile) | KEEP | yes |
| 398 | beyond what shuffling the positions within each group gives / not tested against chance | Whether close fields are alike, in words | redundancy table | REMOVE | no |
| 403 | in {len(alike)} {of}, fields closer than about {np.median(alike\['redundanc..} {unit} (the median of point estimates, {test… | Whether close fields are alike, in words | redundancy table | REMOVE | no |
| 418 | in {len(always)} {of}, fields are more alike than random pairs at every distance measured{reach} | Whether close fields are alike, in words | redundancy table | REMOVE | no |
| 442 | in {len(suggested)} {of} the point estimate suggested that closer fields are more alike, but shuffling their positions wit… | Whether close fields are alike, in words | redundancy table | REMOVE | no |
| 463 | of the {count(assessed, 'group')} assessed / of {len(redundancy)} groups | Whether close fields are alike, in words | redundancy table | REMOVE | no |
| 489 | in the {count(assessed, 'group')} assessed, / | Whether close fields are alike, in words | redundancy table | REMOVE | no |
| 491 | {among}no group shows neighbouring fields more alike than random pairs, down to the closest spacing measured ({smallest} {… | Whether close fields are alike, in words | redundancy table | REMOVE | no |
| **`retrospective/_new_states.py`** | | | | | |
| 44 | (not compared with the declared reference's false alarms: {different}) | Not compared with the false-alarm rate (shorten) | no | KEEP | no |
| 50 | the declared reference's false-alarm rate{pooled} each field judged against the other fields of its group | Whether the new states are more than chance | no | REMOVE (check) | yes |
| 57 | at most {percent(high)} at {percent(\_CONFIDENCE)} confidence | Whether the new states are more than chance | no | REMOVE (check) | yes |
| 61 | {source}, was {new} of {total} fields, {percent(rate)}, {bound} | Whether the new states are more than chance | no | REMOVE (check) | yes |
| 76 | this definition of new on a homogeneous population of the same sizes, the features independent and Gaussian | Whether the new states are more than chance | no | REMOVE (check) | no |
| 100 | compatible with chance / more than chance alone gives | Fields with new states, and the number chance gives | fields-to-check: count and chance count | NUMBER (check) | no |
| 102 | ; false alarms alone would give about {round(expected)}, up to {ceil(most)}, of the {judged} fields judged, so these are {… | Fields with new states, and the number chance gives | fields-to-check: count and chance count | NUMBER (check) | yes |
| 118 | new states come from {found} fields{..} | Whether the new states are more than chance | no | REMOVE (check) | yes |
| **`retrospective/_control_rates.py`** | | | | | |
| 50 | the control used another definition of new, or other features | The control's rate does not apply here (shorten) | no | KEEP | no |
| 54 | the control's rates were measured within {\_groups(lofo)}, this answer within {\_groups(groups)} | The control's rate does not apply here (shorten) | no | KEEP | no |
| 62 | the groups {', '.join(columns)} / whole strata | The control's rate does not apply here (shorten) | no | KEEP | no |
| **`retrospective/_control_draws.py`** | | | | | |
| 173 | no positive-control field holds {size} objects to plant (the largest holds {largest}) | Why a check of the control did not run | no | KEEP | no |
| 284 | the positive control was not imaged here | Why a check of the control did not run | no | KEEP | no |
| 286 | no positive-control field with {\_observations(run.data)} | Why a check of the control did not run | no | KEEP | no |
| 288 | {len(seeing)} reference fields with {\_observations(run.data)}, not more than the {run.fovs\_seen} seen | Why a check of the control did not run | no | KEEP | yes |
| **`sampling_unit/_unit_text.py`** | | | | | |
| 55 | yes / no / {k} of {n} | How variable fields are, the count rule, the descriptor spread, in words | "why count fields" table | REMOVE | yes |
| 95 | one observation per field | One value per image; column name | no | KEEP | no |
| 122 | The fields spread by {span(cvs, 'percent')} of their mean (the SD over fields; median {percent(float(pd.Series(cv..}, over… | Error of a mean from whole fields against random cells | one number in "Enough" | NUMBER | yes |
| 128 | How variable are the fields ({feature})? Each field holds one {unit}, so fields and {words} coincide: a mean from whole fi… | How variable fields are, the count rule, the descriptor spread, in words | "why count fields" table | REMOVE | yes |
| 143 | SD over fields | One value per image; column name | no | KEEP | yes |
| 156 | fields against random objects | How variable fields are, the count rule, the descriptor spread, in words | "why count fields" table | REMOVE | no |
| 160 | each field holds one of the {observations}, so a mean from whole fields is one of as many random {observations} (design ef… | Error of a mean from whole fields against random cells | one number in "Enough" | NUMBER | yes |
| 175 | per group in {among(len(missing), len(ro..} / | How variable fields are, the count rule, the descriptor spread, in words | "why count fields" table | REMOVE | yes |
| 176 | {words} with no value were left out: {span(numbers)}{where} | Cells left out, not estimated | no | KEEP | no |
| 180 | the {words} do not vary within any field in {listing(\[row\_label(r, keys..}, so its fields cannot be compared with random {… | Cells left out, not estimated | no | KEEP | no |
| 198 | How variable are the fields ({feature})? The error of a mean from whole fields is {\_ones(ratios)} times that from as many … | Error of a mean from whole fields against random cells | one number in "Enough" | NUMBER | yes |
| 208 | How variable are the fields ({feature})? Not estimated in any group. | Cells left out, not estimated | no | KEEP | no |
| 223 | fields that differ | How variable fields are, the count rule, the descriptor spread, in words | "why count fields" table | REMOVE | yes |
| 228 | {groups}Between fields: the share of the variance that lies between fields. Fields that differ: more than random {words} w… | Cells of one image are more alike than cells of two images | no | HELP | yes |
| 246 | How variable are the fields? Feature {result.settings\['feature'\]}; analysis groups: {group\_columns(keys)}. | How variable fields are, the count rule, the descriptor spread, in words | "why count fields" table | REMOVE | yes |
| 252 | no value, left out | Cells left out, not estimated | no | KEEP | no |
| 269 | Between: the share of the variance that lies between fields. Design effect: how many times the variance of a mean from who… | Cells of one image are more alike than cells of two images | no | HELP | yes |
| 290 | of the same {column\_word(repeat)} / , every repeat pooled | How variable fields are, the count rule, the descriptor spread, in words | "why count fields" table | REMOVE | no |
| 291 | the mean of all {selector\_values(control)} {words}{within} | How variable fields are, the count rule, the descriptor spread, in words | "why count fields" table | REMOVE | yes |
| 305 | mean-precision check in {listing(where, limit=3)}: {reason} | Not checked, with the reason | no | KEEP | no |
| 319 | Would the mean-precision count rule hold with whole fields? The {words} it asks for, taken as whole fields drawn at random… | How variable fields are, the count rule, the descriptor spread, in words | "why count fields" table | REMOVE | yes |
| 352 | error: SD/sqrt(n) → real … as fields (upper-95 SD) | How variable fields are, the count rule, the descriptor spread, in words | "why count fields" table | REMOVE | yes |
| 354 | Ranges are over the groups; as / As | How variable fields are, the count rule, the descriptor spread, in words | "why count fields" table | REMOVE | yes |
| 357 | {ranges} fields: the fields to acquire when the rule counts fields, not {words}. | How variable fields are, the count rule, the descriptor spread, in words | "why count fields" table | REMOVE | yes |
| 364 | The rule misses its target with whole fields: {where}. | How variable fields are, the count rule, the descriptor spread, in words | "why count fields" table | REMOVE | yes |
| 377 | Would the mean-precision object-count rule hold with whole fields? Feature {result.settings\['feature'\]}; reference mean: {… | How variable fields are, the count rule, the descriptor spread, in words | "why count fields" table | REMOVE | yes |
| 402 | SD/sqrt(n) → real | How variable fields are, the count rule, the descriptor spread, in words | "why count fields" table | REMOVE | yes |
| 407 | , counted in fields with {words} ('to acquire': scaled to the acquired fields) / , of the acquired fields ('of') | How variable fields are, the count rule, the descriptor spread, in words | "why count fields" table | REMOVE | yes |
| 413 | Target: met or missed by the real error. {words.capitalize()} asked: the rule's number of {words}; fields taken: the mean … | How variable fields are, the count rule, the descriptor spread, in words | "why count fields" table | REMOVE | yes |
| 448 | no ratio: the random-object samples never varied in that descriptor | Not checked, with the reason | no | KEEP | no |
| 454 | JCS check in {where}: not checked: {skipped\['observations'\]} {words}, fewer than the threshold of {threshold} | Not checked, with the reason | no | KEEP | no |
| 462 | Do descriptors stabilise as fast with whole fields? Feature {result.settings\['feature'\]}, spread over {result.settings\['n\_… | How variable fields are, the count rule, the descriptor spread, in words | "why count fields" table | REMOVE | no |
| 490 | never matched in | How variable fields are, the count rule, the descriptor spread, in words | "why count fields" table | REMOVE | no |
| 494 | From: the smallest sample of {words} from which whole-field samples stay within the random-{words} spread at the threshold… | How variable fields are, the count rule, the descriptor spread, in words | "why count fields" table | REMOVE | no |
| 511 | {\_spread\_head(result, words)}; analysis groups: {group\_columns(keys)}. Each entry: the spread ratio (whole fields over ran… | How variable fields are, the count rule, the descriptor spread, in words | "why count fields" table | REMOVE | no |
| **`sampling_unit/_state_text.py`** | | | | | |
| 56 | each condition's own control | Unusual cells and in how many fields they are | unusual table; clustering table | NUMBER | yes |
| 69 | Unusual {words} (exploratory) / Unusual {words} | Unusual cells and in how many fields they are | unusual table; clustering table | NUMBER | yes |
| 71 | {label}: farther from {reference\_words(settings)} than all but {percent(settings\['quantile..} of reference {words} are fro… | Unusual cells and in how many fields they are | unusual table; clustering table | NUMBER | no |
| 104 | On one feature, {feature}, unusual {words} restate its shift from the control: not informative beyond the mean shift in qu… | Limits of "unusual" | no | REMOVE | no |
| 115 | – (none unusual; refits flag {int(refits)}) / – (none unusual) | Unusual cells and in how many fields they are | unusual table; clustering table | NUMBER | yes |
| 132 | each group that is not a control | Unusual cells and in how many fields they are | unusual table; clustering table | NUMBER | yes |
| 133 | each scored group | Unusual cells and in how many fields they are | unusual table; clustering table | NUMBER | yes |
| 159 | The controls' own {words} are not scored{why}, so no share has a background. | Limits of "unusual" | no | REMOVE | yes |
| 162 | Background: the controls' own {words}, scored the same way against the other control groups, are {percent(flagged / scored… | Limits of "unusual" | no | REMOVE | yes |
| 172 | A state the reference already holds, at any share, is not unusual: only its share can change, and the populations (“Are th… | Limits of "unusual" | no | REMOVE | yes |
| 197 | unusual {words} not scored in {listing(groups, limit=3)}: {reason} | Not judged, with the reason | no | KEEP | yes |
| 205 | refits with other reference samples agree on only {span(shares, 'percent')} of the unusual {words} in {among(len(unstable)… | Limits of "unusual" | no | REMOVE | no |
| 214 | {count(failed, 'refit')} with other reference samples failed in {named}, so those labels may depend on the sample: {failin… | A refit failed, or cells without a label (one line) | no | KEEP | no |
| 223 | against a single reference group, {named}, the threshold comes from its fields scored against its other fields, so a shift… | Limits of "unusual" | no | REMOVE | yes |
| 256 | {span(scored\_shares(result)..} of the {words} of {scored\_label(result)} are unusual ({span((int(r\['unusual'\]) fo..} {words… | Unusual cells and in how many fields they are | unusual table; clustering table | NUMBER | no |
| 345 | fields whose {words} carry no label were left out of the fields assessed: {span(numbers)} per group in {listing(\[row\_label… | A refit failed, or cells without a label (one line) | no | KEEP | no |
| 353 | no field holds at least {m} {state\_words(result, state,..} in {where}, so no field count is given there | Not judged, with the reason | no | KEEP | yes |
| 359 | the field counts assume fields from independent technical repeats: a state held by few technical repeats is clustered in t… | What the field counts assume | no | REMOVE | no |
| 380 | Are the {name} spread over the fields? | Unusual cells and in how many fields they are | unusual table; clustering table | NUMBER | yes |
| 382 | Not seen in any group. | Unusual cells and in how many fields they are | unusual table; clustering table | NUMBER | no |
| 386 | Clustered in a few fields (q ≤ {CLUSTER\_ALPHA} after Benjamini-Hochberg over the {tests} of every group and state) in {amo… | Unusual cells and in how many fields they are | unusual table; clustering table | NUMBER | yes |
| 390 | / No clustering shown. | Unusual cells and in how many fields they are | unusual table; clustering table | NUMBER | yes |
| 394 | Not tested in {listing(left, 3)}: too few {name} for a p that can reach {CLUSTER\_ALPHA}, the tests that can be corrected o… | Not judged, with the reason | no | KEEP | yes |
| 400 | {row\_label(r, keys)} ({int(r\['labelled'\])} {words} scored in {count(int(r\['fovs'\]), 'fie..}, none {result.state\_name(state)}) | Unusual cells and in how many fields they are | unusual table; clustering table | NUMBER | yes |
| 404 | Not seen in {listing(where, 3)}. | Unusual cells and in how many fields they are | unusual table; clustering table | NUMBER | yes |
| 408 | {row\_label(r, keys)} (none of the {words} of its {count(int(r\['fovs\_acquired..} scored) | Unusual cells and in how many fields they are | unusual table; clustering table | NUMBER | yes |
| 412 | Not looked for in {listing(where, 3)}. | Not judged, with the reason | no | KEEP | yes |
| 431 | to see in ≥{k}, {chance} / to see, {chance} | Column names | no | KEEP | yes |
| 490 | a field with at least {m} of it / a field with one of it | What the field counts assume | no | REMOVE | yes |
| 493 | Technical repeats: every technical repeat holds it ({holds}), in {among(len(found), len(foun..}. / Technical repeats: ever… | What the field counts assume | no | REMOVE | no |
| 505 | Technical repeats holding each state ({holds}): | What the field counts assume | no | REMOVE | yes |
| 528 | In fields: the fields holding the state; if random: the fields as many random {words} would fill; p: how often shuffled la… | Unusual cells and in how many fields they are | unusual table; clustering table | NUMBER | yes |
| **`sampling_unit/object_rules.py`** | | | | | |
| 104 | not applicable: the feature takes negative values here or in the control, and an error relative to the mean depends on whe… | Why the count rule does not apply | no | KEEP | no |
| 108 | not applicable: the reference mean is 0, so an error relative to it is undefined | Why the count rule does not apply | no | KEEP | no |
| 110 | not applicable: no control object in this group's repeat, so there is no reference mean of the same repeat | Why the count rule does not apply | no | KEEP | yes |
| 114 | the feature does not vary, so the mean of any objects is exact and the rule has nothing to average | Why the count rule does not apply | no | KEEP | no |
| 172 | each group's own mean | Why the count rule does not apply | no | KEEP | yes |
| 187 | of the same {column\_word(repeat\_col)} / | Why the count rule does not apply | no | KEEP | yes |
| 188 | mean of all objects of the control groups, {control\_name(control)}{within} | Why the count rule does not apply | no | KEEP | no |
| 324 | fewer than {context.min\_fields} fields with {context.words} | Why the count rule does not apply | no | KEEP | yes |
| **`sampling_unit/_control_means.py`** | | | | | |
| 94 | the control means of the repeats differ by {ratio}x (repeat {low}: {levels\[low\]}, repeat {high}: {levels\[high\]}); each rep… | Control means differ x-fold between repeats | "Your data" table: control mean per repeat | NUMBER | no |
| **`sampling_unit/variability.py`** | | | | | |
| 62 | one observation per field | Why not estimated | no | KEEP | no |
| 106 | the feature is constant / {..} | Why not estimated | no | KEEP | no |
| 140 | fewer than 2 fields with observations | Why not estimated | no | KEEP | no |
| 190 | the feature is constant / ok | Why not estimated | no | KEEP | no |
| **`sampling_unit/unusual.py`** | | | | | |
| 282 | no reference group in the repeats of its sub-experiment / no other reference group to score against | Why not scored | no | KEEP | no |
| 353 | its repeat holds no own control | Why not scored | no | KEEP | yes |
| 355 | none of its {len(scores)} {words} has a value of every feature | Why not scored | no | KEEP | no |
| 403 | mean Euclidean distance to the n\_neighbors nearest reference observations | Why not scored | no | KEEP | no |
| **`sampling_unit/_outliers.py`** | | | | | |
| 35 | leave-one-field-out (a single reference group) | Why not scored | no | KEEP | no |
| 103 | fewer than {k} reference observations outside some reference group | Why not scored | no | KEEP | yes |
| 130 | fewer than {k} reference observations outside some reference FOV | Why not scored | no | KEEP | no |
| **`retrospective/controls_text.py`** | | | | | |
| 43 | Small-state representation not assessed: the planted check could not run | Not judged, with the reason | no | KEEP | no |
| 45 | Small-state representation not assessed: the declared control could not be judged | Not judged, with the reason | no | KEEP | no |
| 47 | The check for new kinds of {} misses the positive control | The control is missed or cannot be told apart | controls table: recognised, false alarms | NUMBER | yes |
| 48 | some fields could not be judged (missing feature values or too few fields) | Not judged, with the reason | no | KEEP | no |
| 54 | {..} / all fields (pooled) | How often the positive control is recognised | controls table | NUMBER | no |
| 70 | no {what\[:-1\]} could be judged | How often the positive control is recognised | controls table | NUMBER | yes |
| 87 | {reference} fields / reference fields | How often the positive control is recognised | controls table | NUMBER | yes |
| 89 | {positive} fields (positive control) / positive fields | How often the positive control is recognised | controls table | NUMBER | yes |
| 109 | no reference field could be judged / no reference control was declared | How often the positive control is recognised | controls table | NUMBER | no |
| 127 | planted {cells}: not measured in {named\_stratum(gap, pair\_co..}: {gap\['reason'\].replace('obj..} | Not judged, with the reason | no | KEEP | no |
| 132 | not judged after {seen} reference fields in {named\_stratum(skipped, pai..}: {skipped\['reason'\]} | Not judged, with the reason | no | KEEP | yes |
| 137 | this holds for this definition of new and these features, on these controls; a phenotype unlike the control may be seen be… | "Nothing new" holds only for what the features can see | no | HELP | no |
| 151 | {count(empty, 'positive-con..} without {cells} {was\|were} not judged: an empty field cannot show the phenotype, so it is n… | Not judged, with the reason | no | KEEP | yes |
| 169 | By {words}, positive-control fields recognized: {', '.join(parts)}. | How often the positive control is recognised | controls table | NUMBER | yes |
| 181 | pooled over all {plural(column\_word(pair\_co..} | How often the positive control is recognised | controls table | NUMBER | yes |
| 182 | pooled over all {' · '.join((column\_word(c)..} strata | How often the positive control is recognised | controls table | NUMBER | yes |
| 190 | Cannot tell the positive control from the reference with this definition of new: recognized in {percent(rate)} of checks, … | Not run, not judged or left out, with the reason (one line) | controls table: recognised, false alarms | KEEP | yes |
| 230 | ordinary fields with {planted} planted positive-control objects / fields of the declared positive control | How often the positive control is recognised | controls table | NUMBER | yes |
| 237 | {missed}: {seen} were recognized in only {percent(rate)} of checks{pooled} (below {percent(minimum\_detection)}) | The control is missed or cannot be told apart | controls table: recognised, false alarms | NUMBER | yes |
| 247 | a control was declared, but no stratum could be judged ({..}) / a control was declared, but no check could be made (missin… | Not judged, with the reason | no | KEEP | no |
| 256 | Representation sensitivity: not assessed: {why}. A 'nothing new' answer says nothing about phenotypes these features and t… | Not run, not judged or left out, with the reason (one line) | no | KEEP | no |
| 271 | Can these features see the declared phenotype{declared}? | How often the positive control is recognised | controls table | NUMBER | yes |
| 276 | recognized as different … after {seen} reference fields | How often the positive control is recognised | controls table | NUMBER | yes |
| 281 | its analysis group ({group\_columns(groups)}) / its stratum | How the check is made | no | REMOVE | yes |
| 283 | After {result.settings\['fovs\_seen'\]} reference fields with {cells}: as a stopping rule judges the next field. As inspect\_f… | How the check is made | no | REMOVE | yes |
| 350 | Per {group\_columns(result.pair\_..} (recognized/judged): | How often the positive control is recognised | controls table | NUMBER | yes |
| **`retrospective/controls.py`** | | | | | |
| 277 | assessed / positive only | Table values | no | KEEP | no |
| **`workflows/_label_control.py`** | | | | | |
| 98 | every explainable feature is left out for its missing values | Not assessable, with the reason | no | KEEP | no |
| 101 | {count(missing, unit)} with a missing feature value, which has no nearest one | Not assessable, with the reason | no | KEEP | no |
| 103 | {count(int(marked.sum()), '..}, at least {MIN\_LABELLED} needed | Not assessable, with the reason | no | KEEP | yes |
| 105 | every {unit} with a label is {label}, so none to compare | Not assessable, with the reason | no | KEEP | no |
| 149 | / no labelled {unit} has a {unit} of another field | Not assessable, with the reason | no | KEEP | yes |
| 235 | Can the features see the labelled state? {check.label.capitalize()} {units}, {check.phenotype}: declared, but not assessab… | Not run, not judged or left out, with the reason (one line) | controls table | KEEP | no |
| 241 | {check.label} declared, not assessable: {check.reason} | Not assessable, with the reason | no | KEEP | no |
| 247 | {check.label} {units} recognized by their nearest neighbour in {percent(check.recognized)} of cases ({percent(check.chance… | How often a labelled cell's nearest neighbour has the label | controls table | NUMBER | yes |
| 251 | the features see this state / the features see this state only in part: a phenotype like it may be missed | What this means for similar phenotypes | no | REMOVE | yes |
| 256 | Can the features see the labelled state? {check.label.capitalize()} {units}, {check.phenotype}: {count(check.labelled, 'la… | How often a labelled cell's nearest neighbour has the label | controls table | NUMBER | yes |
| 273 | Not assessed: {listing(check.left\_out, 6)}, left out for missing values. | Not assessable, with the reason | no | KEEP | no |
| 280 | the {check.assessed} with a {check.unit} of another field and their condition | How often a labelled cell's nearest neighbour has the label | controls table | NUMBER | no |
| **`workflows/_positive_measures.py`** | | | | | |
| 77 | yes, the features see {condition}: {of} reproducible across repeats ({listing(found, \_NAMED)}) | Which features show the positive control | differences table: its rows | NUMBER | yes |
| 84 | the features see {condition} within single repeats: {of} ({listing(shown, \_NAMED)}); not shown to be reproducible across r… | Which features show the positive control | differences table: its rows | NUMBER | yes |
| 89 | no feature shows {condition} here | Which features show the positive control | differences table: its rows | NUMBER | no |
| 102 | {said}; the separate check for new kinds (exploratory): {check} | Which features show the positive control | differences table: its rows | NUMBER | yes |

### 10. The next experiment

99 places: 25 KEEP, 13 NUMBER, 5 HELP, 56 REMOVE.

| Line | Text pattern | What it tells | Already in a table or figure | Proposal | In my reports |
| --- | --- | --- | --- | --- | --- |
| **`sampling_unit/repeat_plan_text.py`** | | | | | |
| 66 | more than {PRACTICAL} times the {fields} | "More than 4 times the fields" | no | KEEP | yes |
| 113 | declared experiment / sub-experiment | Repeats and fields for the next experiment | plan table | NUMBER | no |
| 123 | the one repeat / each of {count(held\[0\], 'repeat')} / each repeat | Repeats and fields for the next experiment | plan table | NUMBER | yes |
| 130 | Planning the next experiment on {feature} (for a new experiment, if the difference and the variation seen here recur; not … | Repeats and fields for the next experiment | plan table | NUMBER | yes |
| 151 | (a follow-up on {feature} alone) | From which values the plan starts | no | REMOVE | yes |
| 154 | when {feature} alone is tested, and when the {features} features are tested together as in this report | From which values the plan starts | no | REMOVE | yes |
| 186 | change across repeats … mean d per repeat ({words}) … repeats needed, this feature alone / repeats needed … with twice the… | Column names | no | KEEP | yes |
| 200 | one biological repeat | Why nothing can be planned | no | KEEP | yes |
| 206 | {listing(list(unestimated\['..}: fewer than two of the repeats have two {fields} a side or more, so the variation between r… | Why nothing can be planned | no | KEEP | no |
| 216 | {listing(list(single\['condi..} {was\|were} imaged in one biological repeat: a second repeat shows how much the difference v… | Why nothing can be planned | no | KEEP | yes |
| 235 | each repeat's change (its mean over its control's, a fold change; the table gives their geometric mean, as the verdict doe… | From which values the plan starts | no | REMOVE | yes |
| 248 | the change or its sampling error being undefined | The change or its error is not defined | no | KEEP | no |
| 249 | each repeat's Cohen's d for {listing(on\_d, 3)}, {why} | From which values the plan starts | no | REMOVE | no |
| 250 | each repeat's change | From which values the plan starts | no | REMOVE | yes |
| 258 | Repeats needed: for a paired t-test at p ≤ {ALPHA}/m, m the conditions of the {\_family(contrast)} (what Benjamini-Hochberg… | The plan is a guide from this data set | no | HELP | yes |
| 268 | The {fields} a side per repeat are the most any repeat needs, projected from its interval of d (narrowing as 1/sqrt of the… | The plan is a guide from this data set | no | HELP | yes |
| 275 | The {fields} a side per repeat are the most any repeat needs, projected from the part of its interval of d within wells (n… | The plan is a guide from this data set | no | HELP | yes |
| 283 | Most repeats searched: {MAX\_REPEATS}; per condition, its own experiment's m. | The plan is a guide from this data set | no | HELP | yes |
| **`sampling_unit/repeat_plan.py`** | | | | | |
| 101 | a value the plan needs is missing, so the repeats needed are not planned | Why nothing can be planned | no | KEEP | no |
| 103 | the estimated variance of the repeat effects is zero: the plan is not defined there, which is not evidence of no power | Why nothing can be planned | no | KEEP | no |
| 194 | log ratio / difference | Why nothing can be planned | no | KEEP | yes |
| 285 | one biological repeat: the variation between repeats is unknown | Why nothing can be planned | no | KEEP | no |
| 288 | {len(block)} of {len(d)} repeats with an interval of d (two fields a side): the variation between repeats is not estimated | Why nothing can be planned | no | KEEP | no |
| 317 | between repeats / within repeats | Why nothing can be planned | no | KEEP | yes |
| **`workflows/_html_plan.py`** | | | | | |
| 72 | The stopping rules, as optimise and live run them (on the readout): … The precision of each group's own mean: | What optimise and live would do, with ready-made code | docs/usage.md | REMOVE (check) | yes |
| 94 | &lt;p&gt;How the stopping rules did on these fields, on the mean of {html.escape(result.setup.r..}:&lt;/p&gt;{..} | How the stopping rules did on these fields | rules table | NUMBER (check) | yes |
| 163 | The mean of {feature} in every well | Names of the choices | no | KEEP | yes |
| 166 | These wells hold too few fields for optimise to replay: image more fields per well first, then plan the fields for {feature}. | Too few fields, or no plan possible | no | KEEP | yes |
| 171 | Optimise replays each well's fields against fields held back from it: how many fields hold the mean of {feature} within {\_… | What optimise and live would do, with ready-made code | docs/usage.md | REMOVE (check) | yes |
| 208 | A difference from the control | Names of the choices | no | KEEP | yes |
| 219 | Reproducible across repeats already: {listing(already, 6)}. / | Which conditions are already reproducible | differences table: verdict | NUMBER (check) | yes |
| 222 | with 3 or more repeats / | What optimise and live would do, with ready-made code | docs/usage.md | REMOVE (check) | yes |
| 224 | Every condition{of} is reproducible across repeats{named}. | Which conditions are already reproducible | differences table: verdict | NUMBER (check) | yes |
| 227 | Optimise plans each well's own measurements, not a comparison: a difference from the control is planned in biological repe… | What optimise and live would do, with ready-made code | docs/usage.md | REMOVE (check) | no |
| 234 | Not assessable: these data give no plan, for the reason in its row. | Not run, not judged or left out, with the reason (one line) | differences table: verdict | KEEP | no |
| 266 | target = RareTarget(fov\_incidence={round(incidence, 4)}, {share}detection\_probability={DETECTION}, min\_fov\_occurrences={OC… | What optimise and live would do, with ready-made code | docs/usage.md | REMOVE (check) | yes |
| 300 | It is planned on the condition where it is rarest{among}, {found.condition}{unseen}: {percent\_fine(incidence)} of its fiel… | What optimise and live would do, with ready-made code | docs/usage.md | REMOVE (check) | yes |
| 303 | {name} seen in at least {count(OCCURRENCES, 'field')} of every well | What optimise and live would do, with ready-made code | docs/usage.md | REMOVE (check) | yes |
| 309 | {..}from dataclasses import replace from morphocoverage import RareTarget from morphocoverage.workflows import optimise {.… | What optimise and live would do, with ready-made code | docs/usage.md | REMOVE (check) | yes |
| 322 | Once {name} is validated on the images, label its {result.setup.unit\_words} with its rule, {rule}, and declare it: optimis… | What optimise and live would do, with ready-made code | docs/usage.md | REMOVE (check) | yes |
| 334 | No live rule says "enough" before {min\_fovs\_words(setup.min\_f..} of a well, except a number of fields you chose as a rule. | What optimise and live would do, with ready-made code | docs/usage.md | REMOVE (check) | yes |
| 350 | …{name} has been seen in {count(OCCURRENCES, 'field')} | What optimise and live would do, with ready-made code | docs/usage.md | REMOVE (check) | yes |
| 356 | {..} / # field\_objects\[{name}\]: each {setup.unit\_word}'s label, True or False | What optimise and live would do, with ready-made code | docs/usage.md | REMOVE (check) | yes |
| 361 | from dataclasses import replace from morphocoverage import ObjectiveConfig, RareTarget from morphocoverage.strategies impo… | What optimise and live would do, with ready-made code | docs/usage.md | REMOVE (check) | yes |
| 380 | The acquisition labels each field's {setup.unit\_words} with {name}'s rule as it writes them.{live\_labels\_words(result)} / … | What optimise and live would do, with ready-made code | docs/usage.md | REMOVE (check) | yes |
| 387 | Each well stops once {name} has been seen in {count(OCCURRENCES, 'field')}, or once enough fields without it show it in fe… | What optimise and live would do, with ready-made code | docs/usage.md | REMOVE (check) | yes |
| 408 | {..}from morphocoverage.workflows import optimise plan = optimise(objects, fovs, result.setup, fov\_counts={counts}, reserv… | What optimise and live would do, with ready-made code | docs/usage.md | REMOVE (check) | yes |
| 421 | {label} is declared: optimise says how many fields find it in at least {count(fields, 'field')} of every well, in “How man… | What optimise and live would do, with ready-made code | docs/usage.md | REMOVE (check) | yes |
| 426 | {label} seen in at least {count(fields, 'field')} of every well | What optimise and live would do, with ready-made code | docs/usage.md | REMOVE (check) | yes |
| 452 | The fingerprint is declared: optimise judges each of its criteria on fields held back from each well, in “How many fields … | What optimise and live would do, with ready-made code | docs/usage.md | REMOVE (check) | yes |
| 456 | The fingerprint in every well | What optimise and live would do, with ready-made code | docs/usage.md | REMOVE (check) | yes |
| 469 | from dataclasses import replace / | What optimise and live would do, with ready-made code | docs/usage.md | REMOVE (check) | yes |
| 471 | setup = replace(result.setup{readout}{cleared}) / setup = result.setup | What optimise and live would do, with ready-made code | docs/usage.md | REMOVE (check) | yes |
| 476 | {..}from morphocoverage.workflows import LiveFolder, live\_session {..} # On the acquisition computer, once per completed f… | What optimise and live would do, with ready-made code | docs/usage.md | REMOVE (check) | yes |
| 486 | …the mean of {feature} is known | What optimise and live would do, with ready-made code | docs/usage.md | REMOVE (check) | yes |
| 488 | its stopping rules estimate the standard error of the mean of {feature} at no more than {rate(tolerances\[0\])} of it (a 95%… | What optimise and live would do, with ready-made code | docs/usage.md | REMOVE (check) | yes |
| 491 | The rule per field can judge its limit from {BOUND\_FIELDS} fields on. | What optimise and live would do, with ready-made code | docs/usage.md | REMOVE (check) | yes |
| 495 | …the declared stopping rules are met (readout {feature}) | What optimise and live would do, with ready-made code | docs/usage.md | REMOVE (check) | no |
| 496 | the stopping rules declared are met: {named} | What optimise and live would do, with ready-made code | docs/usage.md | REMOVE (check) | no |
| 497 | Each well stops once {stops}. {\_not\_before(setup)}{judged} Optimise, above, says how reliable each rule was on these data.… | What optimise and live would do, with ready-made code | docs/usage.md | REMOVE (check) | yes |
| 509 | &lt;p&gt;How many fields to image, and when the microscope should stop: {NO\_FIELD}.&lt;/p&gt;&lt;h3&gt;What should the next experiment get r… | What optimise and live would do, with ready-made code | docs/usage.md | REMOVE (check) | no |
| 514 | {..}&lt;p&gt;No number of repeats can be planned from these data.&lt;/p&gt; | Too few fields, or no plan possible | no | KEEP | no |
| 558 | &lt;p&gt;Pick what the next experiment should get right, or what the microscope should watch for: the code below continues the s… | What optimise and live would do, with ready-made code | docs/usage.md | REMOVE (check) | yes |
| **`workflows/_html_plan_rarest.py`** | | | | | |
| 32 | among those that show it … (not seen in {unseen}, so not planned for there) | In which condition the phenotype is rarest | plan table: planned on | NUMBER | yes |
| 39 | that shows it / | In which condition the phenotype is rarest | plan table: planned on | NUMBER | yes |
| 41 | Nothing to plan for {name}: every field of every condition{shows} holds it{self.words()\[1\]}. | In which condition the phenotype is rarest | plan table: planned on | NUMBER | yes |
| **`workflows/_html_plan_repeats.py`** | | | | | |
| 98 | &lt;th&gt;repeats needed, this feature alone&lt;/th&gt;&lt;th&gt;all features together&lt;/th&gt;&lt;th&gt;alone, with twice the {unit} per repeat&lt;/th&gt; … | Column names of the plan table | no | KEEP | yes |
| 103 | &lt;tr&gt;&lt;th&gt;feature&lt;/th&gt;&lt;th&gt;condition&lt;/th&gt;&lt;th&gt;change seen&lt;/th&gt;{needed}&lt;/tr&gt; | Column names of the plan table | no | KEEP | yes |
| 124 | Not shown yet in every condition: {listing(rest, 6)}. / | Which conditions are not shown yet | differences table | REMOVE | no |
| **`workflows/_html_next.py`** | | | | | |
| 73 | &lt;p&gt;{html.escape(line)}&lt;/p&gt;&lt;details&gt;&lt;summary&gt;Show the code&lt;/summary&gt;&lt;pre&gt;&lt;code&gt;{html.escape(code)}&lt;/code&gt;&lt;/pre&gt;&lt;/details&gt; / | "What to do next": advice and code | no | REMOVE (check) | yes |
| 82 | &lt;div class="next"&gt;&lt;h3&gt;What to do next&lt;/h3&gt;{parts}&lt;/div&gt; | "What to do next": advice and code | no | REMOVE (check) | yes |
| 86 | # In a script, run this under: if \_\_name\_\_ == "\_\_main\_\_": | "What to do next": advice and code | no | REMOVE (check) | yes |
| 107 | setup = replace(result.setup{replaced}) / setup = result.setup | "What to do next": advice and code | no | REMOVE (check) | yes |
| 109 | {..}from dataclasses import replace / from morphocoverage.workflows import optimise {..}plan = optimise(objects, fovs, set… | "What to do next": advice and code | no | REMOVE (check) | yes |
| 137 | The biological repeats could not be paired with the control ({code}), so no difference can be called reproducible across r… | Too few repeats, or repeats not paired (one line) | no | KEEP | no |
| 153 | With {have} biological repeat{plural}{named}, no difference can be assessed for reproducibility across biological repeats:… | Too few repeats, or repeats not paired (one line) | no | KEEP | yes |
| 219 | It is {what}, so it is not a rare phenotype to declare. | "What to do next": advice and code | no | REMOVE (check) | yes |
| 222 | It holds {percent\_fine(share)} of the {units}, more than {percent\_fine(RARE\_SHARE)}: not a rare phenotype to declare. | "What to do next": advice and code | no | REMOVE (check) | yes |
| 241 | Nothing to declare again for {name}: the label {label} already marks its {units}, and “Did I sample enough?” says whether … | "What to do next": advice and code | no | REMOVE (check) | yes |
| 249 | First validate {name} ({percent\_fine(share)} of the {units}; {what}): open the images of its fields{\_where(result, row, fi… | "What to do next": advice and code | no | REMOVE (check) | yes |
| 278 | , for example {listing(\[f for f, \_ in fie..} ({shown} of its {count(cells, result.setup...}) / | "What to do next": advice and code | no | REMOVE (check) | yes |
| 290 | If it is, label its {units} with its rule, {rule}, and declare it as the rare phenotype: the report then says in “Did I sa… | "What to do next": advice and code | no | REMOVE (check) | no |
| 296 | If it is, label its {units} (the clustering's labels) and declare it as the rare phenotype: the report then says in “Did I… | "What to do next": advice and code | no | REMOVE (check) | no |
| 306 | objects = objects.reset\_index(drop=True) / found = result.results\["populations"\].populations objects\[{name}\] = found.membe… | "What to do next": advice and code | no | REMOVE (check) | no |
| 316 | {..}from dataclasses import replace from morphocoverage import RareTarget from morphocoverage.workflows import report {..}… | "What to do next": advice and code | no | REMOVE (check) | no |
| 349 | # No field was recorded: each row is named, as the report named it. objects = objects.assign(position\_id=\[f"row {i + 1}" f… | "What to do next": advice and code | no | REMOVE (check) | no |
| 371 | keep = \~pd.MultiIndex.from\_frame(fovs\[key\]).isin(artefacts) | "What to do next": advice and code | no | REMOVE (check) | yes |
| 373 | {..}import pandas as pd from morphocoverage.workflows import report key = {list(key)} # Every field flagged above (one cop… | "What to do next": advice and code | no | REMOVE (check) | yes |
| 385 | Open the images of the fields above: keep those that show biology. If you confirm that some should be excluded (out of foc… | Open the images of the listed fields | no | HELP | yes |
| 396 | from morphocoverage.schema import fov\_table\_from\_observations fovs = fov\_table\_from\_observations(objects, {list(columns)}) | "What to do next": advice and code | no | REMOVE (check) | no |
| 400 | &lt;p&gt;The report was given no list of the fields, and the plan needs one: a table with a row per field imaged, the empty ones… | No list of fields was given | no | KEEP | no |
| **`workflows/_effect_plan.py`** | | | | | |
| 31 | no control fields in that repeat … fewer than two held-back fields with {units} on a side … the held-back fields leave the… | Why not judged | no | KEEP | no |
| 37 | Even many fields may not reach 100% for the size: the fields held back are a sample too, and measure the difference with a… | Why 100% may never be reached | no | REMOVE | no |
| 75 | {condition} in {repeat} (up to {most}) | Fields a side that keep the difference (optimise only) | its table | NUMBER | no |
| 84 | Too few fields for the larger numbers, whose columns rest on the other repeats: {listing(small, 6)}. | Not run, not judged or left out, with the reason (one line) | its table | KEEP | no |
| 96 | Fields that keep the difference from the control ({settings\['feature'\]}) | Fields a side that keep the difference (optimise only) | its table | NUMBER | no |
| 99 | {title}: cannot be judged here. | Not run, not judged or left out, with the reason (one line) | its table | KEEP | no |
| 109 | {title}. By fields per side, how often random fields kept its direction / its size (d within {number(settings\['tolerance..… | Fields a side that keep the difference (optimise only) | its table | NUMBER | no |
| 117 | {count(more, 'more conditio..} in results\['effect'\].table. | Fields a side that keep the difference (optimise only) | its table | NUMBER | no |

### 11. What this data set cannot tell, notes and settings

36 places: 23 KEEP, 2 NUMBER, 0 HELP, 11 REMOVE.

| Line | Text pattern | What it tells | Already in a table or figure | Proposal | In my reports |
| --- | --- | --- | --- | --- | --- |
| **`workflows/_document.py`** | | | | | |
| 85 | {analyses} not assessed: group\_cols {tuple(setup.group\_cols or ..} pool {named} (an analysis group holds several of its va… | Not assessed, with the reason | no | KEEP | no |
| 163 | Positive and reference fields were paired across the whole table (pair\_cols=()): every repeat is pooled, so a shift betwee… | Pairing across repeats can read a repeat shift as an effect (shorten) | no | KEEP | no |
| 213 | {count(len(involved), 'fiel..} in {count(len(integrity.findin..} (fields that hold another field's observations, or their … | Fields that may be copies are counted in every answer (one line) | no | KEEP | no |
| 217 | The data-integrity checks (in the overview) name {named}; every answer here counts them as independent fields, so look at … | The same warning again | data checks | REMOVE | no |
| 222 | Look first at the {count(len(involved), 'fiel..} the integrity checks name in the overview: every answer here counts them … | Fields that may be copies are counted in every answer (one line) | no | KEEP | no |
| 242 | Data integrity: the checks in the overview name {named}, and every answer counts them as independent fields. | The same warning again | data checks | REMOVE | no |
| 270 | Each analysis group pools the technical repeats of its condition and repeat ({span} per group: the analysis groups {tuple(… | General limits and what each analysis did not read | no | REMOVE (check) | no |
| 278 | Each 'enough' is for a group that pools technical repeats ({span} per group), so it counts fields, not independent technic… | General limits and what each analysis did not read | no | REMOVE (check) | no |
| 286 | Each 'enough' is per technical repeat; the condition mean also varies between technical repeats, which more fields of one … | General limits and what each analysis did not read | no | REMOVE (check) | yes |
| 296 | condition and repeat group | General limits and what each analysis did not read | no | REMOVE (check) | yes |
| 298 | ; with {few} technical repeats the spread itself is uncertain / | Spread between wells | "Your data" table: wells | NUMBER (check) | yes |
| 301 | Between technical repeats ({feature}): in {groups} with 2 or more technical repeats, their means spread {number(ratio)} ti… | Spread between wells | "Your data" table: wells | NUMBER (check) | yes |
| 324 | {named}, with one field{each}, whose field variance cannot be estimated | Not run, not judged or left out, with the reason (one line) | no | KEEP | no |
| 327 | {listing(left\['fewer'\], 4)}, with fewer than 2 technical repeats of 2 or more fields | Not run, not judged or left out, with the reason (one line) | no | KEEP | no |
| 330 | {listing(left\['flat'\], 4)}, whose fields do not vary or average 0 | Not run, not judged or left out, with the reason (one line) | no | KEEP | no |
| 346 | the representation control … the feature ranking | General limits and what each analysis did not read | no | REMOVE | yes |
| 349 | a heavy tail or a between-well spread in | General limits and what each analysis did not read | no | REMOVE | yes |
| 350 | the other declared features ({listing(others)}) | General limits and what each analysis did not read | no | REMOVE | yes |
| 351 | ; {rest} enter {uses}, so {spread} them / , so {spread} {rest} | General limits and what each analysis did not read | no | REMOVE | yes |
| 355 | The Foundation{, the stopping rules\|} and the inspection's influence and neighbour reasons read the readout ({setup.readou… | General limits and what each analysis did not read | no | REMOVE | yes |
| 364 | No stage coordinates: neighbouring fields were not compared, and spatial redundancy and dispersed orders were not assessed. | Not assessed: no stage positions, no acquisition order (one line) | no | KEEP | yes |
| 371 | No acquisition order: the recorded order was not replayed, and the random orders treat the fields as exchangeable, so a dr… | Not assessed: no stage positions, no acquisition order (one line) | no | KEEP | yes |
| 498 | the recorded order and {kinds} / {..} | Settings and random seed (one line, folded) | no | KEEP | yes |
| 499 | {permuted} random and {dispersed} dispersed orders | Settings and random seed (one line, folded) | no | KEEP | yes |
| 500 | the recorded order, {kinds} / {..} | Settings and random seed (one line, folded) | no | KEEP | no |
| 508 | no field held back ({asked}: no group had enough fields) | Settings and random seed (one line, folded) | no | KEEP | no |
| 511 | {held} of each group held back ({asked}, rounded up to whole fields) | Settings and random seed (one line, folded) | no | KEEP | no |
| 522 | 'Did I sample enough?' replays each rule in {orders} (seeded from random\_state) | Settings and random seed (one line, folded) | no | KEEP | yes |
| 524 | Settings: {replays}random\_state {settings\['random\_state'\]}. | Settings and random seed (one line, folded) | no | KEEP | yes |
| 536 | Settings: a sample counts as adequately represented at k fields when {percent(settings\['protocol..} of random acquisitions… | Settings and random seed (one line, folded) | no | KEEP | no |
| 555 | protocol reliability across samples is not assessed: group\_cols {tuple(groups)} pool {named}, so the reliability has no re… | Not assessed, with the reason | no | KEEP | no |
| 558 | ) and per stratum ({', '.join(strata)}); / ); | Not assessed, with the reason | no | KEEP | no |
| 559 | add {named} to group\_cols | Not assessed, with the reason | no | KEEP | no |
| 561 | (or pass effort\_strata=() to pool the strata explicitly) | Not assessed, with the reason | no | KEEP | no |
| 572 | group\_cols {tuple(setup.group\_cols or ..} leave {technical} out, so the technical repeats are pooled | Not assessed, with the reason | no | KEEP | no |
| 577 | not assessed: {pooled} and no sampling hierarchy is derived; add {technical} to group\_cols, or declare hierarchy to model … | Not assessed, with the reason | no | KEEP | no |

### 12. Only after optimise (not in the first report)

181 places: 41 KEEP, 109 NUMBER, 0 HELP, 31 REMOVE.

| Line | Text pattern | What it tells | Already in a table or figure | Proposal | In my reports |
| --- | --- | --- | --- | --- | --- |
| **`retrospective/reliability_text.py`** | | | | | |
| 51 | fields are treated as random draws, as random-position sampling does | How often k random fields are enough | reliability table | NUMBER | no |
| 53 | the shares are conservative by construction: the held-back fields are a sample too, and their own error counts against the… | How often k random fields are enough | reliability table | NUMBER | no |
| 57 | the held-back fields are themselves a sample, so the curve cannot be read above this | How often k random fields are enough | reliability table | NUMBER | no |
| 83 | more than the {stream} fields available | How often k random fields are enough | reliability table | NUMBER | no |
| 85 | could not be judged ({count(row.undefined\_draws,..} undefined) | How often k random fields are enough | reliability table | NUMBER | yes |
| 93 | all fields: one acquisition per {per} | How often k random fields are enough | reliability table | NUMBER | no |
| 95 | judged on {row.defined\_splits} of {n\_splits} {over\_word} | How often k random fields are enough | reliability table | NUMBER | no |
| 98 | {percent(row.undefined\_draw..} of draws not judged | How often k random fields are enough | reliability table | NUMBER | no |
| 122 | of the {defined} that could judge it / | How often k random fields are enough | reliability table | NUMBER | no |
| 126 | All {fields\_span} available fields together were enough in {percent(ceiling)} of {over\_word}{judged}: {\_CAP}. | How often k random fields are enough | reliability table | NUMBER | no |
| 134 | How often all {stream} available fields together were enough was not computed: the held-back fields are themselves a sampl… | How often k random fields are enough | reliability table | NUMBER | no |
| 145 | the {splits} splits repeat hold-outs (too few fields or blocks to hold back a different set each time): splits of the same… | Limits of the replay | no | REMOVE | no |
| 258 | (the range over {count(total, 'group')}) / | How often k random fields are enough | reliability table | NUMBER | no |
| 261 | How often that many random fields were enough, judged on held-back fields{over}: | How often k random fields are enough | reliability table | NUMBER | no |
| 334 | in every group / in the group | How often k random fields are enough | reliability table | NUMBER | yes |
| 337 | {\_counts\_text(beyond)}: more than the {most} fields available {where}. | How often k random fields are enough | reliability table | NUMBER | no |
| 364 | the row of all available fields together is the ceiling of its table: {\_CAP} | Limits of the replay | no | REMOVE | no |
| 374 | not every hold-out or draw could be judged {\_groups\_named(partial, tot..}: the shares are over those that could (the full … | Limits of the replay | no | REMOVE | no |
| 391 | {label}: could not be judged against any of the held-back fields {named}, so nothing is said there at any field count | Could not be judged (one line) | no | KEEP | no |
| 413 | {head}how many fields do you need for {curve\['label'\]}? | How often k random fields are enough | reliability table | NUMBER | no |
| 419 | Monte Carlo SE | How often k random fields are enough | reliability table | NUMBER | no |
| 459 | {stream} fields ({shortest} in some splits) / | Limits of the replay | no | REMOVE | no |
| 462 | / {smallest} or more held-back fields in | Limits of the replay | no | REMOVE | no |
| 467 | fields / {smallest} or more fields | Limits of the replay | no | REMOVE | yes |
| 469 | Held back {amount} in {over}; the criterion could not be judged against any of them, so nothing is said at any field count. | Could not be judged (one line) | no | KEEP | no |
| 472 | Judged on{held or ''} {over}; nothing is said beyond {beyond}. | Limits of the replay | no | REMOVE | no |
| **`retrospective/protocol_text.py`** | | | | | |
| 124 | at some field counts {partly} judged on only some of the hold-outs (the others could not judge it) | Fields that serve most samples | protocol table | NUMBER | no |
| 157 | {beyond} had fewer fields than that | Fields that serve most samples | protocol table | NUMBER | no |
| 159 | {undefined} could not be judged at this depth | Fields that serve most samples | protocol table | NUMBER | no |
| 163 | {partly} judged on only some of the hold-outs (the others could not judge the criterion) | Fields that serve most samples | protocol table | NUMBER | no |
| 200 | Needs more fields than could be judged: {named}. | Limits and explanations | no | REMOVE | no |
| 202 | {count(len(short), w\['sampl..} needed more fields than could be judged ({named}) | Limits and explanations | no | REMOVE | no |
| 211 | (all fields enough in {percent(float(r\['ceiling'\]))} of hold-outs) | Limits and explanations | no | REMOVE | no |
| 214 | even every available field together was enough in fewer than {w\['threshold'\]} of hold-outs: the held-back fields are thems… | Limits and explanations | no | REMOVE | no |
| 224 | for {len(reference\_capped)} of {len(hard)} {w\['samples'\]} every available field together was enough in fewer than {w\['thre… | Limits and explanations | no | REMOVE | no |
| 230 | Could not be judged at any depth: {named}. | Limits and explanations | no | REMOVE | no |
| 231 | could not be judged at any depth: {named} | Limits and explanations | no | REMOVE | no |
| 248 | Not checked on {units} whose {w\['samples'\]} had fewer fields than the number chosen on the others: {named}. | Not judged, with the reason | no | KEEP | no |
| 252 | not checked on {units} with fewer fields than the number chosen on the others ({named}) | Not judged, with the reason | no | KEEP | no |
| 262 | not checked on {units} never judged ({', '.join(never\['left\_out'\])}) | Not judged, with the reason | no | KEEP | no |
| 291 | {..} / {span(counts)} fields, by the {w\['unit'\]} left out | Limits and explanations | no | REMOVE | no |
| 296 | Choosing the number on the other {w\['units'\]} ({chosen\_at}) and checking it on the one left out: enough for {served} of {t… | Limits and explanations | no | REMOVE | no |
| 299 | {served} of {total} / (at {span(counts)} fields) | Limits and explanations | no | REMOVE | no |
| 305 | With a single {w\['unit'\]}, no number can be chosen on other {w\['units'\]} and checked on it. | Limits and explanations | no | REMOVE | no |
| 312 | For {count(unchosen, w\['unit'\],..}, the others reached no number that served enough {w\['samples'\]}, so nothing was checked… | Limits and explanations | no | REMOVE | no |
| 317 | not checked on {count(unchosen, w\['unit'\],..} | Limits and explanations | no | REMOVE | no |
| 329 | With 1 {w\['unit'\]} the field count rests on that {w\['unit'\]} alone: it covers the variation between its fields, not how ot… | Not judged, with the reason | no | KEEP | no |
| 372 | / , over all samples | Fields that serve most samples | protocol table | NUMBER | no |
| 375 | Fields per {w\['sample'\]}, for experiments like this one{pooled} ({samples} {sample\_words} in {units} {unit\_words}; a {w\['s… | Fields that serve most samples | protocol table | NUMBER | no |
| 387 | all served from … left-out check | Fields that serve most samples | protocol table | NUMBER | no |
| 404 | All served from: every {w\['sample'\]} that could be judged was served at that count and every larger one. Needed: the media… | Fields that serve most samples | protocol table | NUMBER | no |
| 424 | For every {stratum and \|}target: {shared.pop()}. | Limits and explanations | no | REMOVE | no |
| 440 | Every available field enough in fewer than {w\['threshold'\]} of hold-outs: the held-back fields are themselves a sample and… | Fields that serve most samples | protocol table | NUMBER | no |
| 446 | Not checked: on the other {w\['units'\]} no number of fields served enough {w\['samples'\]} to be tried on the one left out. | Fields that serve most samples | protocol table | NUMBER | no |
| 460 | {stratum}: fields per {w\['sample'\]} for {block\['label'\]} ({count(block\['samples'\], w\[..} in {count(block\['units'\], w\['u..}… | Fields that serve most samples | protocol table | NUMBER | no |
| 487 | Not assessed: no sample had a reliability curve to count. | Fields that serve most samples | protocol table | NUMBER | no |
| 502 | no {sample} had that many fields to judge | Not judged, with the reason | no | KEEP | no |
| 505 | no {sample} could be judged at this depth (the criterion could not be judged against their held-back fields) | Not judged, with the reason | no | KEEP | no |
| 509 | no {sample} could be judged at this depth ({beyond} had fewer fields than that; for {undefined} the criterion could not be… | Not judged, with the reason | no | KEEP | no |
| 535 | Fields needed per {sample}: median not reached within the listed counts (only {reached} got there{; {..}\|}). | Fields that serve most samples | protocol table | NUMBER | no |
| 538 | not reached ({len(known)} of {len(pool)} got there) | Fields that serve most samples | protocol table | NUMBER | no |
| 539 | ; {len(short)} needing more counted as more / | Fields that serve most samples | protocol table | NUMBER | no |
| 545 | Fields needed per {sample}: median {number(median)}, {spread}{others}. | Fields that serve most samples | protocol table | NUMBER | no |
| **`retrospective/adequacy_text.py`** | | | | | |
| 47 | 'Reliably' means every later field count, up to the last available field, also preserved it; each hold-out is a random set… | When the target was first reached, fields beyond | adequacy table | NUMBER | no |
| 55 | the same positions spread out … the recorded order | When the target was first reached, fields beyond | adequacy table | NUMBER | yes |
| 68 | not within the fields available (up to {int(streams.max())}) in half or more of runs | When the target was first reached, fields beyond | adequacy table | NUMBER | no |
| 92 | not within the fields available (up to {limit}) in more than 10% of runs | When the target was first reached, fields beyond | adequacy table | NUMBER | no |
| 93 | by field {int(tail)} in 90% of runs | When the target was first reached, fields beyond | adequacy table | NUMBER | no |
| 124 | judged on held-back fields, what you wanted could not be judged at any field count (the outcome was undefined in every run). | When the target was first reached, fields beyond | adequacy table | NUMBER | no |
| 133 | everything you wanted was not preserved {first.removeprefix('not ')} | When the target was first reached, fields beyond | adequacy table | NUMBER | no |
| 136 | everything you wanted was first preserved at {first} and {\_reached(lasting, 'reliabl..} | When the target was first reached, fields beyond | adequacy table | NUMBER | no |
| 140 | ; {int(unjudged.sum())} of {len(unjudged)} runs could not be judged and are left out / | When the target was first reached, fields beyond | adequacy table | NUMBER | no |
| 147 | ; in {int(cut.sum())} of {len(cut)} runs the last fields could not be judged, so it was not confirmed reliably there | When the target was first reached, fields beyond | adequacy table | NUMBER | no |
| 150 | judged on held-back fields, {text} (medians; {tail}{skipped}). | When the target was first reached, fields beyond | adequacy table | NUMBER | no |
| 191 | , the range over {total} groups / | When the target was first reached, fields beyond | adequacy table | NUMBER | no |
| 195 | what you wanted | When the target was first reached, fields beyond | adequacy table | NUMBER | no |
| 200 | Judged on held-back fields ({wanted}): the field from which everything wanted was preserved (medians over hold-outs and or… | When the target was first reached, fields beyond | adequacy table | NUMBER | no |
| 218 | {first}; not judged in {out} / {..} | When the target was first reached, fields beyond | adequacy table | NUMBER | yes |
| 223 | 90% of runs by | When the target was first reached, fields beyond | adequacy table | NUMBER | no |
| 239 | in {len(labels)} of {total} groups ({listing(labels, limit=3)}), | When the target was first reached, fields beyond | adequacy table | NUMBER | no |
| 263 | {\_named(unjudged, total)}{runs\_out} of {runs} runs could not be judged at any field count and are left out | Runs that could not be judged (one line) | no | KEEP | no |
| 268 | {\_named(cut, total)}in {runs\_cut} of {runs} runs the last fields could not be judged, so 'reliably' was not confirmed there | Runs that could not be judged (one line) | no | KEEP | no |
| 300 | Each target on its own, reliably preserved from: | When the target was first reached, fields beyond | adequacy table | NUMBER | no |
| 325 | When each rule would have first said stop (median field{over}; 'kept from': the field from which it kept saying stop): | When the target was first reached, fields beyond | adequacy table | NUMBER | no |
| 349 | {pad}{head}when was it enough? (medians over hold-outs and orders) | When the target was first reached, fields beyond | adequacy table | NUMBER | no |
| 367 | never (up to {int(own\['stream\_fovs'\].max..}) | When the target was first reached, fields beyond | adequacy table | NUMBER | no |
| 370 | never (up to {int(own\['stream\_fovs'\].max..}) | When the target was first reached, fields beyond | adequacy table | NUMBER | no |
| 387 | When each rule would have first said stop (medians; 'kept from': from which field it kept saying stop; never: not within t… | When the target was first reached, fields beyond | adequacy table | NUMBER | no |
| 404 | {label}: could not be judged in any run. | When the target was first reached, fields beyond | adequacy table | NUMBER | no |
| **`retrospective/calibration.py`** | | | | | |
| 270 | {percent(total)}, all too early | How often a rule stopped too early | calibration table | NUMBER | no |
| 272 | {..} ({percent(unjudged)} not judged at the end) / | How often a rule stopped too early | calibration table | NUMBER | no |
| 282 | , {percent(at\_end)} had it by the last field | How often a rule stopped too early | calibration table | NUMBER | no |
| 285 | (within {fields(row.stream\_fovs)}: fewer than the {min\_fovs} fields it waits for before deciding) | How often a rule stopped too early | calibration table | NUMBER | no |
| 334 | If you had let each rule stop the acquisition, judged on held-back fields the rule never saw, for {judged}: | How often a rule stopped too early | calibration table | NUMBER | no |
| 342 | If you had let each rule stop the acquisition, judged on held-back fields the rule never saw: | How often a rule stopped too early | calibration table | NUMBER | no |
| 359 | median (MC SE) | How often a rule stopped too early | calibration table | NUMBER | no |
| 384 | each acquisition is one hold-out and one order of the same fields, not an independent experiment | Limits of the replay | no | REMOVE | no |
| 391 | 'too early' is a range: its low end counts the stops that later fields of the stream fixed; in the rest not even every ava… | Limits of the replay | no | REMOVE | no |
| 399 | 'not judged at the end': the outcome could not be computed on the whole stream, so whether later fields fixed those stops … | The outcome could not be computed (one line) | no | KEEP | no |
| 420 | everything you wanted | How often a rule stopped too early | calibration table | NUMBER | no |
| 465 | everything you wanted | How often a rule stopped too early | calibration table | NUMBER | no |
| 480 | / , the range over {groups} groups | How often a rule stopped too early | calibration table | NUMBER | no |
| 483 | If you had let each rule stop the acquisition: the share of acquisitions that stopped where {labels.get(criterion, crit..}… | How often a rule stopped too early | calibration table | NUMBER | no |
| 494 | judged on held-back fields the rule never saw; each acquisition is one hold-out and one order of the same fields, not an i… | How often a rule stopped too early | calibration table | NUMBER | no |
| 501 | a stop counted as not preserved includes stops where not even every available field preserved it, which the held-back fiel… | How often a rule stopped too early | calibration table | NUMBER | no |
| **`retrospective/effort_text.py`** | | | | | |
| 38 | one sample per repeat | Share of variation between fields, wells, repeats | effort table | NUMBER | no |
| 47 | between fields within a {sample} … between {observations} within fields | Share of variation between fields, wells, repeats | effort table | NUMBER | no |
| 59 | no interval, as {int(failed)} of {int(n\_boot)} resamples could not be estimated | Share of variation between fields, wells, repeats | effort table | NUMBER | no |
| 72 | no interval, as {int(n\_boot - have.max())} of {int(n\_boot)} resamples gave no standard error to compare with | Share of variation between fields, wells, repeats | effort table | NUMBER | no |
| 99 | its interval includes zero | Advice on more fields or more wells | no | REMOVE | no |
| 111 | Every {repeat} holds a single {samples} here, so the repeat is not a variance level in this stratum (its variance is count… | Share of variation between fields, wells, repeats | effort table | NUMBER | no |
| 117 | Only one of the {int(acquired)} {repeat}s here holds {observations}, so the variance between repeats cannot be estimated: … | Share of variation between fields, wells, repeats | effort table | NUMBER | no |
| 122 | There is a single {repeat} here, so the variance between repeats cannot be estimated: the components describe this {repeat… | Share of variation between fields, wells, repeats | effort table | NUMBER | no |
| 165 | The acquired {unequal} differ in size: the standard error of the mean is {acquired} as acquired and would be {balanced} wi… | Share of variation between fields, wells, repeats | effort table | NUMBER | no |
| 184 | At the same total number of fields, the smallest standard error that resolved here is with {best\['samples'\]} {samples}s of… | Advice on more fields or more wells | no | REMOVE | no |
| 193 | no other allocation was compared | Advice on more fields or more wells | no | REMOVE | no |
| 195 | no allocation compared has the acquired total of fields | Advice on more fields or more wells | no | REMOVE | no |
| 199 | the intervals of the alternatives at the same total include no change | Advice on more fields or more wells | no | REMOVE | no |
| 200 | More fields or more {samples}s: cannot tell from these data ({reason}). | Cannot be told from these data, with the reason | no | KEEP | no |
| 208 | {missing} {observations} without a value were left out. | Share of variation between fields, wells, repeats | effort table | NUMBER | no |
| 213 | {empty} of {fovs} acquired fields had no {observations}; projections assume the same share would be empty again. | Share of variation between fields, wells, repeats | effort table | NUMBER | no |
| 220 | {without} of {int(acquired)} {samples}s held no {observations} with a value: their fields count as acquired effort, not as… | Share of variation between fields, wells, repeats | effort table | NUMBER | no |
| 226 | {count(int(failed), 'resamp..} of {int(first\['n\_boot'\])} could not be estimated (their levels could not be separated) and … | Share of variation between fields, wells, repeats | effort table | NUMBER | no |
| 263 | {\_label(result, rows)}: more fields or more {samples}s, for the mean {w\['feature'\]}? | Share of variation between fields, wells, repeats | effort table | NUMBER | yes |
| 275 | Most of / The largest part of | Share of variation between fields, wells, repeats | effort table | NUMBER | no |
| 277 | {lead} the uncertainty of the mean is {w\['levels'\].get(top\['level..} ({percent(top\['share'\])} of its variance with the acq… | Share of variation between fields, wells, repeats | effort table | NUMBER | no |
| 336 | Allocations compared: the standard error against the acquired design made balanced (resolved: its 95% interval excludes no… | Share of variation between fields, wells, repeats | effort table | NUMBER | no |
| 367 | more fields or more {w\['samples'\]}s, for the mean {w\['feature'\]}? Not estimable: {row.reason}. | Not estimated, with the reason | no | KEEP | yes |
| 376 | with few independent units the shares are point estimates (in a simulation with 3 samples and no variance between them, mo… | Share of variation between fields, wells, repeats | effort table | NUMBER | no |
| 388 | leans to more {samples}s (not established) | Advice on more fields or more wells | no | REMOVE | no |
| 390 | leans to more fields (not established) | Advice on more fields or more wells | no | REMOVE | no |
| 405 | {best\['samples'\]} {samples}s of about {best\['fovs\_per\_sample'\]} fields: {percent(abs(change))} {direction} SE, the smalles… | Share of variation between fields, wells, repeats | effort table | NUMBER | no |
| 410 | cannot tell from these data ( | Share of variation between fields, wells, repeats | effort table | NUMBER | no |
| 446 | more fields or {samples}s? | Share of variation between fields, wells, repeats | effort table | NUMBER | yes |
| 449 | For the mean {w\['feature'\]}: where most of the uncertainty of the mean sits (its share of the variance with the acquired d… | Share of variation between fields, wells, repeats | effort table | NUMBER | no |
| 470 | the largest share is not established … cannot tell whether more fields or more {samples}s would help | Advice on more fields or more wells | no | REMOVE | no |
| 495 | unit holds observations | Not estimated, with the reason | no | KEEP | no |
| 498 | To answer it next time, image at least 2 {samples}s of each condition in one biological repeat: the variance between them … | Not estimated, with the reason | no | KEEP | no |
| **`retrospective/effort.py`** | | | | | |
| 254 | a single {levels\[0\]} unit holds observations, so the variance at that level cannot be estimated; at least 2 units are needed | Why not estimated | no | KEEP | no |
| 259 | every FOV holds a single observation, so field-to-field and within-field variance cannot be separated | Why not estimated | no | KEEP | no |
| 265 | every {outer} holds a single {inner} with observations, so their variance cannot be separated; it needs more than one {inn… | Why not estimated | no | KEEP | no |
| 346 | the components are not identifiable | Why not estimated | no | KEEP | no |
| 401 | {', '.join(absent)} is missing for {count} fields, so they belong to no stratum; give them a value or leave them out | Why not estimated | no | KEEP | no |
| 442 | no field holds an observation with a value of {run.feature} | Why not estimated | no | KEEP | no |
| **`retrospective/order_text.py`** | | | | | |
| 34 | a null result, not a preference for any order | Fields needed by order | order table | NUMBER | no |
| 36 | Medians over hold-outs and orders; stage travel is the straight-line path between successive fields. | Fields needed by order | order table | NUMBER | no |
| 64 | for this criterion | Fields needed by order | order table | NUMBER | no |
| 65 | for all the criteria together | Fields needed by order | order table | NUMBER | no |
| 82 | between the orders that got there / | Fields needed by order | order table | NUMBER | no |
| 143 | (not judged in {count(every - len(own), 'g..}) | Fields needed by order | order table | NUMBER | no |
| 174 | {left} of {count(runs, 'run')} could not be judged at any field count (the outcome was undefined) and are left out of the … | Runs that could not be judged (one line) | no | KEEP | no |
| 188 | Fields until reliably enough {\_judged(result)}, median over hold-outs and orders, in {count(n, 'group')}{where}: | Fields needed by order | order table | NUMBER | no |
| 203 | {..}The orders differ by more than one field in {among(len(differ), n)}: | Fields needed by order | order table | NUMBER | no |
| 221 | {..}and {more} more (report\_full.txt). | Fields needed by order | order table | NUMBER | yes |
| 223 | In {among(len(same), n)} the orders do not differ by more than one field: {\_NULL}. | Fields needed by order | order table | NUMBER | no |
| 228 | Not compared in {count(len(open\_), 'group')} ({listing(labels, 3)}): some order was not reliably enough in half or more of… | Fields needed by order | order table | NUMBER | no |
| 245 | not judged (undefined in every run) | Fields needed by order | order table | NUMBER | no |
| 247 | {percent(1 - row\['reached'\])} of runs, within {\_available(row).removepref..} / – | Fields needed by order | order table | NUMBER | no |
| 252 | not in half or more of runs | Fields needed by order | order table | NUMBER | no |
| 268 | Could the same positions have been visited in a better order? Reliably enough {\_judged(result)}, per group and order: | Fields needed by order | order table | NUMBER | no |
| 282 | reliably enough after | Fields needed by order | order table | NUMBER | no |
| 291 | The orders do not differ by more than one field {\_judged(result)} in {listing(same, len(same))}: {\_NULL}. | Fields needed by order | order table | NUMBER | no |
| 303 | The orders differ by more than one field in {named}. | Fields needed by order | order table | NUMBER | no |
| **`retrospective/effect_preservation.py`** | | | | | |
| 99 | not evaluable: the held-back fields' interval of d includes 0 | Why not judged | no | KEEP | no |
| 100 | not evaluable: fewer than two held-back fields with observations on a side | Why not judged | no | KEEP | no |
| 101 | beyond the fields acquired: fewer than k fields a side outside the held-back ones | Why not judged | no | KEEP | no |
| 102 | not evaluable: no control fields in this repeat | Why not judged | no | KEEP | no |
| 494 | unclear: the held-back fields do not establish the difference (its 95% interval includes 0 in every split that holds enoug… | Why not judged | no | KEEP | no |
| 507 | Is the difference from the control preserved with fewer fields? Feature {feature}. | Why not judged | no | KEEP | no |
| 509 | {title} Every analysis group is the control: no condition to compare. | Why not judged | no | KEEP | no |
| 511 | its own control / the control {control} | Why not judged | no | KEEP | yes |
| 513 | Per {column\_word(REPEAT\_COLUMN)}, each condition against {against}: k fields a side drawn at random from the fields not he… | Why not judged | no | KEEP | no |
| 545 | Where some splits did not establish the difference, a share is over the splits that did (evaluable\_splits in the table). | Why not judged | no | KEEP | no |
| 549 | d is Cohen's d of every field. The held-back fields are a finite sample, so these shares understate how often k fields giv… | Why not judged | no | KEEP | no |
| **`retrospective/reliability.py`** | | | | | |
| 279 | only {what}: at least two are needed to hold one back and keep a stream | Why not judged | no | KEEP | no |
| **`retrospective/spatial.py`** | | | | | |
| 416 | {missing} in this group: its FOV means are undefined (missing values are never imputed) | Why not judged | no | KEEP | no |
| 423 | only {fields\_text(len(means))} with observations: the semivariogram needs pairs of fields | Why not judged | no | KEEP | no |
| 430 | no pair of fields is between {bin\_edges\[0\]} and {bin\_edges\[-1\]} {settings.stage\_unit} apart: widen bin\_edges | Why not judged | no | KEEP | no |
| 440 | the FOV means do not vary at all, so no distance at which fields become alike can be measured | Why not judged | no | KEEP | no |
| **`retrospective/_text.py`** | | | | | |
| 32 | in the recorded order … in random orders … spreading the same positions out | Words for samples and orders | no | KEEP | yes |
| 55 | technical repeat / sample | Words for samples and orders | no | KEEP | yes |

### 13. Glossary

36 places: 0 KEEP, 0 NUMBER, 13 HELP, 23 REMOVE.

| Line | Text pattern | What it tells | Already in a table or figure | Proposal | In my reports |
| --- | --- | --- | --- | --- | --- |
| **`glossary.py`** | | | | | |
| 79 | Glossary entry: Status markers | Definition of the term | docs glossary | HELP | yes |
| 89 | Glossary entry: Assumptions | Definition of the term | docs glossary | REMOVE | yes |
| 96 | Glossary entry: Field (FOV) | Definition of the term | docs glossary | HELP | yes |
| 103 | Glossary entry: Biological repeat | Definition of the term | docs glossary | HELP | yes |
| 110 | Glossary entry: Sub-experiment | Definition of the term | docs glossary | REMOVE | yes |
| 118 | Glossary entry: Unpaired design | Definition of the term | docs glossary | REMOVE | yes |
| 132 | Glossary entry: Unpaired design, declared | Definition of the term | docs glossary | REMOVE | yes |
| 145 | Glossary entry: Well (technical repeat) | Definition of the term | docs glossary | HELP | yes |
| 154 | Glossary entry: Pilot | Definition of the term | docs glossary | REMOVE | yes |
| 161 | Glossary entry: Normalised values | Definition of the term | docs glossary | HELP | yes |
| 169 | Glossary entry: Mean-precision rule | Definition of the term | docs glossary | HELP | yes |
| 178 | Glossary entry: Mean-precision count check | Definition of the term | docs glossary | REMOVE | yes |
| 186 | Glossary entry: JCS spread and plateau rules | Definition of the term | docs glossary | REMOVE | yes |
| 194 | Glossary entry: Held-back fields | Definition of the term | docs glossary | REMOVE | yes |
| 201 | Glossary entry: Resolved | Definition of the term | docs glossary | HELP | yes |
| 208 | Glossary entry: Cohen's d | Definition of the term | docs glossary | HELP | yes |
| 217 | Glossary entry: Cell-level randomization test | Definition of the term | docs glossary | HELP | yes |
| 228 | Glossary entry: Balanced test | Definition of the term | docs glossary | REMOVE | yes |
| 236 | Glossary entry: Sparse repeat | Definition of the term | docs glossary | REMOVE | yes |
| 243 | Glossary entry: Paired t-test on the repeat means | Definition of the term | docs glossary | HELP | yes |
| 254 | Glossary entry: Comparing cells | Definition of the term | docs glossary | HELP | yes |
| 264 | Glossary entry: Sign-flip test | Definition of the term | docs glossary | REMOVE | yes |
| 274 | Glossary entry: Bonferroni correction | Definition of the term | docs glossary | REMOVE | yes |
| 281 | Glossary entry: Benjamini-Hochberg q-value | Definition of the term | docs glossary | HELP | yes |
| 291 | Glossary entry: Candidate and reproducible across repeats | Definition of the term | docs glossary | REMOVE | yes |
| 308 | Glossary entry: Reagents of one target | Definition of the term | docs glossary | REMOVE | yes |
| 317 | Glossary entry: JCS effect size | Definition of the term | docs glossary | REMOVE | yes |
| 325 | Glossary entry: PlotsOfData-style plot | Definition of the term | docs glossary | REMOVE | yes |
| 335 | Glossary entry: PCA and loadings | Definition of the term | docs glossary | REMOVE | yes |
| 343 | Glossary entry: UMAP | Definition of the term | docs glossary | REMOVE | yes |
| 352 | Glossary entry: Other feature tables and the combined map | Definition of the term | docs glossary | REMOVE | yes |
| 366 | Glossary entry: Integrity checks | Definition of the term | docs glossary | REMOVE | yes |
| 374 | Glossary entry: Unusual cells | Definition of the term | docs glossary | REMOVE | yes |
| 381 | Glossary entry: 'Nothing new' | Definition of the term | docs glossary | HELP | yes |
| 388 | Glossary entry: Positive control (representation) | Definition of the term | docs glossary | REMOVE | yes |
| 395 | Glossary entry: Between-field share | Definition of the term | docs glossary | REMOVE | yes |
