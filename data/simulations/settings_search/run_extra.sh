#!/bin/sh
# The questions added during the full run (DEVIATIONS.md, 8 and 9): about 30 minutes on 4 processors.
set -eu
OUT=$1
export PYTHONPATH=src:data/simulations OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for question in units mixed; do
    python -m settings_search.run_simulations "$question" --datasets 40 --out "$OUT"
done
python -m settings_search.summarise --runs "$OUT"
