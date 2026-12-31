"""The benchmark's command line, on one computer (docs/common/validation.md, README.md).

From the repository root, with the package installed::

    python data/simulations/decisions run P1 --size full --workers 20 --out results
    python data/simulations/decisions summarise P1 --out results

``run`` takes one module or several, in that order; the same command goes on where it stopped.
``P0`` is the test file ``tests/test_validation_p0.py``; when it fails, nothing after it is run.
"""

from __future__ import annotations

import argparse
import math
import os
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path

if not __package__:  # run as a folder: make ``decisions`` importable, here and in the workers
    sys.path[0] = str(Path(__file__).resolve().parents[1])

from decisions import runner
from decisions.summary import summarise

MODULES = {
    "P1": "decisions.p1_repeat_inference",
    "P1-SHUFFLES": "decisions.p1_shuffles",
    "P1-FEW": "decisions.p1_few_values",
    "P2": "decisions.p2_contrasts",
    "P3": "decisions.p3_embedding",
    "P4": "decisions.p4_sequential",
    "P4-TISSUE": "decisions.p4_tissue",
    "P5": "decisions.p5_multiple_testing",
    "P6": "decisions.p6_rare_frequency",
    "P7": "decisions.p7_groups",
    "P8": "decisions.p8_fingerprint",
    "P9": "decisions.p9_beyond_mean",
    "P10": "decisions.p10_unusual",
    "P11": "decisions.p11_separation",
    "SCOUT": "decisions.scout",
}
ROOT = Path(__file__).resolve().parents[3]


def run_p0(out: Path) -> int:
    """The P0 tests, their report written to ``<out>/p0/p0.txt``; pytest's exit code (0: every
    test passed, or failed as recorded: ``xfail``)."""
    command = [sys.executable, "-m", "pytest", "-n", "0", "-q", "-rxX", "-p", "no:cacheprovider"]
    command.append("tests/test_validation_p0.py")
    found = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=False)
    folder = Path(out) / "p0"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "p0.txt").write_text(found.stdout + found.stderr)
    print(found.stdout[-3000:])
    return found.returncode


def run(names: Sequence[str], out: Path, hours: float = math.inf, **settings: object) -> None:
    """Run the modules ``names`` into ``out``, one after the other, for at most ``hours`` in all
    (``runner.run`` takes the ``settings``); a failed P0 stops here, before any module (#520)."""
    end = time.monotonic() + hours * 3600
    for name in names:
        left = (end - time.monotonic()) / 3600
        if left <= 0:
            return
        if name != "P0":
            runner.run(MODULES[name], out, hours=left, **settings)
        elif code := run_p0(out):
            raise RuntimeError(
                f"P0 failed (pytest exit {code}; {out / 'p0' / 'p0.txt'}): the modules after it "
                "were not run, and no result of this run is confirmatory"
            )


def main(argv: Sequence[str] | None = None) -> None:
    """The command line (see the module)."""
    parser = argparse.ArgumentParser(
        prog="decisions", description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("command", choices=("run", "summarise"))
    parser.add_argument("modules", nargs="+", type=str.upper, choices=("P0", *MODULES))
    parser.add_argument("--out", type=Path, default=Path("decisions_results"))
    parser.add_argument("--size", choices=runner.SIZES, default="smoke")
    parser.add_argument("--workers", type=int, default=os.cpu_count(), help="processes")
    parser.add_argument("--chunk", type=int, default=100, help="replicates a file")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--hours", type=float, default=math.inf, help="stop after this long")
    args = parser.parse_args(argv)
    if args.command == "run":
        settings = {k: getattr(args, k) for k in ("size", "workers", "chunk", "seed", "hours")}
        run(args.modules, args.out, **settings)
        return
    for name in args.modules:
        if name != "P0":
            print(summarise(MODULES[name], args.out)[1].read_text())


if __name__ == "__main__":
    main()
