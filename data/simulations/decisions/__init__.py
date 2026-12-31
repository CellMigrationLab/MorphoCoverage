"""The benchmark behind MorphoCoverage's rules (docs/common/validation.md).

A common design skeleton (``design``), separate outcome generators (``scalar``,
``embedding``, ``populations``, ``sequential``, ``tissue``), one runner (``runner``,
``summary``), one script per module (``p1_repeat_inference`` ... ``p6_rare_frequency``) and the
methods that the package does not hold yet (``candidates``, never wired into the reports).
Run from the repository root with ``python data/simulations/decisions run P1`` (README.md).
This is validation code, not part of the package.
"""

import os

# One linear-algebra thread a process, before numpy loads: the workers fill the processors.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"
