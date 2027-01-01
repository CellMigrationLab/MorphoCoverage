# The benchmark (P0-P11)

The code behind [the validation protocol](../../../docs/common/validation.md): it measures the
rules MorphoCoverage ships and compares, by a fair benchmark fixed in advance, those still open.
Nothing here is part
of the package, and nothing here is wired into the reports. The protocol holds the
selection rule, the designs and the modules; this page says how the code is laid out and
run. The results of the full run are in [`results/README.md`](results/README.md).

## Layout

| File | What it holds |
|---|---|
| `design.py` | the common skeleton: repeats, conditions, wells (recorded or not), fields, cells, missingness, sessions, acquisition order |
| `scalar.py` | scalar features, with the truth of every estimand by quadrature (P1, P2, P4) |
| `embedding.py` | embeddings: spectrum, global basis, mean or covariance shifts, batches; `rotate`; `semi_synthetic` (P3) |
| `populations.py` | groups of cells: none, clear, weak, rare, split, batch-only (P7) |
| `tissue.py` | a piece of tissue with known truth (patches, a gradient, a niche) and the fields imaged in it, their size and place apart (P6, P4 in tissue, and `scout.py`) |
| `scout.py` | fields chosen from an overview at low magnification: at random, spread out, by strata, by score, or in turn; selects nothing |
| `sequential.py` | one sample acquired field by field, the looks (P4) |
| `runner.py` | seeds, the same dataset for every method, chunks, resume, workers, the cost |
| `__main__.py` | the command line: `run` and `summarise`, for any module |
| `manifest.py` | `run.json`: what a folder was run with, so two different runs are never mixed |
| `summary.py` | rates and Monte Carlo SEs, the selection rule, `summary.csv` and `summary.md` |
| `p1_repeat_inference.py` ... `p11_separation.py`, `p1_shuffles.py`, `p1_few_values.py`, `p4_tissue.py` | one module each: its points (core, stress, screening), its methods and, when it chooses, its rules, as data |
| `candidates/` | methods the package does not hold yet: the fixed-block engine and estimability, high-dimensional tests, centrings, sequential rules, intervals of a rare share |
| `real_parameters.py` | summary statistics of real tables for the provenance table; `results/real_parameters.csv` |
| `results/` | the results: one page, and one small table for each module |

P0 is a test file, `tests/test_validation_p0.py`; `tests/test_validation_smoke.py` runs
everything here at a tiny size.

## Running

From the repository root, with the extra installed (`pip install -e ".[validation]"`; P3's Harmony
needs harmonypy, which is GPL-3.0 and used only here):

```bash
python data/simulations/decisions run P0 P1 --size full --workers 20 --hours 9 --out decisions_results
```

```bash
python data/simulations/decisions summarise P1 --out decisions_results
```

- The modules: `P0`, `P1`, `P1-SHUFFLES`, `P1-FEW`, `P2`, `P3`, `P4`, `P4-TISSUE`, `P5`, `P6`,
  `P7`, `P8`, `P9`, `P10`, `P11`, `SCOUT`.
- `--size`: `smoke` (one replicate of a few points: a test of the code), `pilot` (1% of the
  replicates: timing, memory and convergence), `full` (the protocol's counts and the confirmatory
  seed, `runner.CONFIRMATORY_SEED`).
- `--workers`: processes (default every processor), each with one linear-algebra thread; the numbers
  are the same whatever their number. `--hours`: stop after this long. `--chunk`: replicates a file;
  `--seed`: a seed other than the default.
- Output: `<out>/<module>/chunks/*.csv` (one row per replicate and method), `points.csv`, `cost.csv`
  (the time of each chunk and the memory of its worker), then `summary.csv`, `summary.md` and
  `selection_<question>.csv`. The same command resumes from the chunks on disk. It resumes only with
  the same settings and code (`run.json`): with another seed, size, chunk width, design or version it
  stops and says so; use a new `--out` folder.

The real-data summaries:

    PYTHONPATH=src:data/simulations python -m decisions.real_parameters
    PYTHONPATH=src:data/simulations python -m decisions.real_parameters \
        --table ECM objects.csv fovs.csv --control VEC_SiNC --embedding-prefix dino_ \
        --out ecm_summary.csv

The first writes `results/real_parameters.csv` from the lab's datasets and idr0028
(idr0139 is held out and not read); the second reads a table outside the repository and
writes summaries only.

## Adding a method or a design

A method is a function `(data, context) -> dict of outputs` declared with
`runner.Method` in its module's `METHODS` (its role, question and simplicity rank); a
design is a `runner.Point` (its layer, whether the calibration gate reads it, its
alternative class). A module without `rules` measures and chooses nothing. Changing either after the protocol's commit is a deviation, recorded in
the protocol with its date and reason.
