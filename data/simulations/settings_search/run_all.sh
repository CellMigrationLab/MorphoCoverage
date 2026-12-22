#!/bin/sh
# The full run: about 3 hours on 4 processors. TABLES: where fetch.py wrote; OUT: outside the repository.
# Run from the repository's root, in an environment holding the package, optuna, cmaes and copairs.
set -eu
TABLES=$1
OUT=$2
export PYTHONPATH=src:data/simulations OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m settings_search.check
python -m settings_search.run_simulations scores --datasets 40 --out "$OUT"
python -m settings_search.real --tables "$TABLES" --out "$OUT"
for question in loss dims unknown repeats optuna; do
    python -m settings_search.run_simulations "$question" --datasets 40 --out "$OUT"
done
python -m settings_search.run_simulations luck --datasets 20 --out "$OUT"
python -m settings_search.run_simulations reference --datasets 60 --out "$OUT"
python -m settings_search.summarise --runs "$OUT"
