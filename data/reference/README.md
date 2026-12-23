# The reference check

Runs every analysis the repository's data hold, on a commit or on the working tree, and compares
two such runs file for file. Two runs of the same code agree exactly once the run's stamps are
removed, so any other difference is a change of behaviour. Use it for any change that must not
change behaviour (a refactor, a clean-up, a move) and in audits, and to list every output a
change does alter (roadmap ENG-5; first used for PR #405).

```bash
# the reference, from main, then the change, from the working tree
python data/reference/reference.py run ../reference-main --commit main --parallel 2
python data/reference/reference.py run ../reference-change --working-tree --parallel 2
python data/reference/reference.py compare ../reference-main ../reference-change
```

`compare` prints each file that differs, or is found in one run only, then the count, and exits
with 1 when there is any difference.

## What runs

`run` exports the commit with `git archive` (or copies the working tree's tracked and untracked,
not ignored, files) to a temporary folder, and runs each job there in its own subprocess, with
that tree's package (`PYTHONPATH=<tree>/src`, checked), one BLAS thread and `PYTHONHASHSEED=0`.
The outputs go to `OUT`, which must be outside the repository: `OUT/<kind>__<name>/` per job,
its log beside it, and `reference_run.log` with each job's exit code and time.

The committed tier, [`jobs.txt`](jobs.txt), one job per line:

| job | what it writes |
|---|---|
| `idr all` | every script of `data/crick_idr/run_all.py`, in its order, stopping at the first failure; their `results/` folder, from the export, never the repository's |
| `lab <dataset>` | the 3 datasets of `data/lab`: the report, short and full, its warnings and its page |
| `synthetic synthetic` | the same for `data/synthetic`, with stopping rules and a rare target |
| `morphobricks fiberfeatures` | the same for `data/morphobricks/fiberfeatures_patches.csv` |
| `scenario <name>` | the same for each of the 50 report scenarios of `data/scenarios`, the user mistakes failing as they should |

The jobs' declarations (features, control, rules) are always those of the checkout `run` is
called from, for both commits compared, so a difference is one of the package. The log gives the
SHA-256 of `reference_job.py` and says when the commit's own copy differs.

A failure is an output like any other: `record.json` holds the stage, the error's type and
message. A job that fails where its `scenario.json` says it runs (or the reverse), or a failing
job of another committed kind, exits with 1 and is counted in the last line; an owner's job may
fail. `tests/test_reference.py` checks that `jobs.txt` lists every scenario and lab dataset.

Subsets: `--only` and `--skip` take a kind (`--skip idr`) or a `kind/name` pattern (`--only
'scenario/e*'`), and may be repeated; `--jobs FILE` reads another job list. `--parallel N` runs
N jobs at a time; the `idr` job comes first in `jobs.txt` because it takes longest, and its
scripts use every CPU in places (`n_jobs=-1`). Prefix the run with `nice` on a shared machine.

## What is compared

Every file of both runs, byte for byte, after removing these stamps and nothing else
(`reference_compare.py`):

- the page's `Generated <date> UTC` line;
- each PDF's `/CreationDate`, also in the PDFs the page carries;
- the `run time:` and `morphocoverage:` lines of a `run.txt`;
- the replay seconds `benchmark_summary.txt` prints (`replay 870 s)`).

Logs (`*.log`) and `traceback.txt` (its paths and line numbers move with any refactor) are not
compared.

## The owner's tier

Data the repository does not hold run as extra jobs from a Python file given with `--owner-jobs
FILE`, or in the variable `MORPHOCOVERAGE_OWNER_JOBS`. The file stays outside the repository; it
defines `JOBS`, a dictionary from a job name (one word) to a function without arguments returning the job's
fields:

```python
from pathlib import Path

import pandas as pd
from morphocoverage.workflows import Setup, default_novelty

DATA = Path("/path/to/the/tables")  # outside the repository


def explainable():
    objects = pd.read_csv(DATA / "objects.csv")
    fovs = pd.read_csv(DATA / "fovs.csv")
    features = ("area", "speed")
    setup = Setup(
        readout="area",
        features=features,
        control={"condition": "control"},
        novelty=default_novelty(features),
        random_state=0,
        n_jobs=1,
    )
    return {
        "objects": objects,
        "fovs": fovs,
        "setup": setup,
        "title": "MorphoCoverage report: explainable features",
        # optional:
        "feature_tables": {"embedding": pd.read_csv(DATA / "embedding.csv")},
        "extra_files": {"contrasts_used.csv": setup.contrast_table},  # written and attached
        "scan": {"fov_col": "image_file"},  # scan_design's arguments: scan.txt is written
    }


JOBS = {"explainable": explainable}
```

Each entry becomes the job `owner <name>`, run and compared like the others (`--skip owner`
leaves them out). The file is imported in the tree under test, so it uses that commit's package.

## Run time

Two runs of the whole committed tier (56 jobs) on main at 787472b, 2026-10-13, on a machine of
4 CPUs shared with other work, with `nice` and `--parallel 2`:

| run | wall clock | of which the `idr` job |
|---|---|---|
| first | 49 min (2943 s) | 42 min (2498 s) |
| second | 37 min (2198 s) | 31 min (1857 s) |

The `idr` job sets the wall clock. The 55 report jobs take 2 s (a user mistake) to 1.5 min
each, 56 and 42 min in all in these runs, so `--skip idr` should take about 25 min at
`--parallel 2` (estimated, not timed). The two runs agreed file for file: 1584 files compared,
391 of them different byte for byte before the stamps were removed, `0 differences` after.

## Notes

A `TMPDIR` path longer than about 70 characters breaks the worker pools of the `idr` scripts
(`OSError: AF_UNIX path too long`); keep the default or a short one.

## The statistics of 0.2.0 against the consolidation

[`tools/compare_statistics_0_2_0.py`](../../tools/compare_statistics_0_2_0.py) is a narrower
check for the statistics consolidation (ADR 0014 S2, PR #669, review bl): 12 seeded synthetic
datasets (ordinary, offsets of 1e3 and 1e6, few-valued Poisson counts, near-constant, with
missing values, unequal repeats, a control whose mean is rounding noise of zero, near-constant
values with outliers a balanced draw leaves out, an exact zero d and a d of rounding noise,
near-constant values with offsets of 1e3 and 1e6, a repeat with no value, effects on both
sides of the gate) and the frozen lab dataset `data/lab/cct8_cdm_morphology`, through
`feature_discovery`, `feature_ranking`, `condition_contrast`,
`contrast_cells.cell_randomization`, the balanced test and the label check. Each selected
output leaf (d, p, q, gates, flags and status strings) is written exactly, with its type.

`compare` runs 0.2.0 (3173588) and the change from two clean detached worktrees, each in its
own process in one environment, and refuses a run whose package is not the worktree's, whose
`HEAD` is not the expected commit or whose tree is not clean, and a pair recorded in different
environments. It fails on a missing column, a duplicate row key, any exception, a row on one
side only, and a changed leaf that the reasons file does not list with those exact before and
after values. The files:

- [`statistics_0_2_0_base.json`](statistics_0_2_0_base.json) and
  [`statistics_0_2_0_head.json`](statistics_0_2_0_head.json): the raw records, with commit,
  `src` tree, module path, Python, every installed distribution's version, threads and BLAS
  (threadpoolctl);
- [`statistics_0_2_0_reasons.json`](statistics_0_2_0_reasons.json): the reviewed reason of each
  changed leaf;
- [`statistics_0_2_0_exact.json`](statistics_0_2_0_exact.json): the exact reference of the
  field-level p (`python tools/compare_statistics_0_2_0.py exact`, also written by `compare`;
  review bo): for every `feature_ranking` row whose assignments are enumerated (94 rows), the
  field means as exact rationals of the stored values, every assignment enumerated, the
  zero-spread rule applied exactly, ties exact and with the tie allowance (decided in exact
  rational arithmetic), computed without the package; with the tool's and both lab tables'
  SHA-256, Python, NumPy and pandas. `diff` requires the head's p (`feature_ranking` and
  `condition_contrast`) to equal it, or to be withheld as numerically unresolved (status
  unresolved, q or Bonferroni p and gate withheld), and records the base's agreement. It
  refuses a reference that omits or adds a row against the rows the frozen datasets enumerate
  (`exact_keys`) or the head record enumerated, or that was made with another tool, lab
  tables, rules, Python, platform, NumPy or pandas than the two records (review bs);
- [`statistics_0_2_0_comparison.json`](statistics_0_2_0_comparison.json): the summary, with the
  SHA-256 of the four files above. It covers 3686 selected output leaves of 14 datasets
  (booleans and status strings included; not every number every public route produces). 68
  changed: 39 label-check d, 2 control cancellation, 25 field-level rows of the tie allowance
  (12 p, 9 q, Bonferroni p and gates following them, 4 rows of #678's near-threshold feature)
  and 2 cell-level rows (a p and its q) of the observed |d| from the centred sums. Against
  the exact reference the head agrees on all 188 field-level p (94 rows, two routes) and 0.2.0
  misses 14 (the 12 moved p and the 2 of #678); on one row the tie allowance and exact ties
  give different p (`omitted_outliers` r3, |d| apart by about 1e-15 of it), and there the
  allowance changes the raw conclusion (10/924 under exact ties, 56/924 under the allowance,
  `allowance_changes_conclusion`; owner decision 49 keeps the allowance's p). After review bs's
  fixes (power-of-two scaling, error bounds on every shuffle, one family mask) every one of the
  3686 recorded leaves is identical to the run before them.

`tests/test_compare_statistics_tool.py` checks the refusals, and that the committed summary is
the diff of the committed records made by the tool's current text.

## The entry's outputs between commits

[`tools/compare_entry_outputs.py`](../../tools/compare_entry_outputs.py) (ChatGPT review bq B5,
L47) runs the entry (`run_folder`) on fixed inputs with the package of a clean worktree and
compares two runs file by file with the Spec's comparator (`tools/gates/equivalence.py`). The
inputs, written once from the test helpers, are a MorphoFeature export (`feature_output`), the
same export with a field named `NA` (`feature_output_na`, owner decision 33), and the fiber
table with and without its FOV table (`table_fovs`, `table_rebuilt`). In
[`entry_outputs/`](entry_outputs): `fixtures.json` (the SHA-256 of every input file), one
`record_<commit>.json` per run (commit, `src` tree, module path, Python, every installed
distribution's version, the fixtures' digest and the SHA-256 of every output file, or the
refusal code of a case) and one `comparison_<base>_<head>.json` per pair (the SHA-256 of both
records; per case, every file and its first difference). The output trees are not committed:
the records' digests identify them, and the tool writes them again.
Since #689, `diff` compares only two runs of one environment, platform included, and checks
every output file against its record first; the records above were made before a run recorded
its platform, so repeating their comparison means running both commits again.

[`entry_outputs/statistics_rerun/`](entry_outputs/statistics_rerun) holds the 0.2.0 statistics
comparison run again on PR #680's combined head (`d696108`, `src` tree `f5acdfa`, merged with
main `a3d95c8`) on another machine, with `compare_statistics_0_2_0.py` unchanged: 3686 leaves,
68 changed, the same changes as `statistics_0_2_0_comparison.json` above, 0 problems; and
`run` of main `a3d95c8` on the same machine (`statistics_0_2_0_main_a3d95c8.json`), whose
leaves equal the head's. Against the committed records, 19 leaves of both 0.2.0 and the head
differ in their last digits alike (OpenBLAS kernels: Haswell here, SkylakeX there; the same
library versions), so the changes between them are the same. The records above are kept.
