"""What a run's folder holds, so that two different runs are never mixed (#512).

``runner.run`` writes ``<out>/<module>/run.json`` before its first chunk: the seed, the size,
the chunk width, every point with its parameters, the methods and the SHA-256 of the code
that makes the numbers (this folder and the package, without the scripts that only read
results). A later call into the same folder resumes only when all of them are the same;
otherwise it stops and says what differs. The versions of Python, numpy, scipy and pandas are
recorded and not compared.

``checked`` is the other side, before anything is summarised: every chunk belongs to that
run, holds the replicates its name says, each method once per replicate, and no replicate
is counted twice.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import scipy

if TYPE_CHECKING:
    from .runner import Module

NAME = "run.json"
# These read results and make none, so a change in them does not make a run another run.
READERS = frozenset({"summary.py", "__main__.py", "manifest.py", "real_parameters.py"})
_KEYS = ["point", "replicate", "method"]


def _code() -> str:
    """The SHA-256 of the code behind the numbers: the benchmark's and the package's."""
    import morphocoverage

    digest = hashlib.sha256()
    for root in (Path(__file__).parent, Path(morphocoverage.__file__).parent):
        for path in sorted(root.rglob("*.py")):
            if path.name in READERS and path.parent == Path(__file__).parent:
                continue
            digest.update(path.relative_to(root).as_posix().encode() + b"\0")
            digest.update(path.read_bytes() + b"\0")
    return digest.hexdigest()


def _design(module: Module) -> dict[str, Any]:
    """The points and methods of ``module``, as text that JSON gives back unchanged."""
    return {
        "points": {
            p.name: json.dumps(
                [p.kind, p.null, p.alternative or "", p.params], sort_keys=True, default=str
            )
            for p in module.points
        },
        "methods": {
            m.name: json.dumps([m.question, m.primary, m.max_replicates]) for m in module.methods
        },
        "alpha": module.alpha,
    }


def identity(module: Module, size: str, chunk: int, seed: int) -> dict[str, Any]:
    """What makes a run this run (see the module)."""
    return {
        "module": module.name,
        "seed": int(seed),
        "size": size,
        "chunk": int(chunk),
        **_design(module),
        "code": _code(),
    }


def _different(before: dict[str, Any], now: dict[str, Any]) -> list[str]:
    """What differs between two identities, in words: the values, or the names concerned."""
    said = []
    for key, value in now.items():
        old = before.get(key)
        if old == value:
            continue
        if isinstance(value, dict) and isinstance(old, dict):
            names = sorted(n for n in {*old, *value} if old.get(n) != value.get(n))
            said.append(f"{key} ({', '.join(names[:5])}{', ...' if len(names) > 5 else ''})")
        elif key == "code":
            said.append("the code")
        else:
            said.append(f"{key} ({old} on disk, {value} now)")
    return said


def read(folder: Path) -> dict[str, Any]:
    """The identity of the run in ``folder``; refused when its chunks have none."""
    path = folder / NAME
    if not path.exists():
        raise ValueError(
            f"{folder} holds chunks but no {NAME}, so what they were run with is unknown: "
            "run the module into a new --out folder"
        )
    return json.loads(path.read_text())["identity"]


def claim(folder: Path, now: dict[str, Any]) -> None:
    """``folder`` as the folder of the run ``now``: its ``run.json`` written, or, when it
    already holds a run, checked to be the same one (``ValueError`` otherwise)."""
    path = folder / NAME
    if path.exists() or any((folder / "chunks").glob("*.csv")):
        different = _different(read(folder), now)
        if different:
            raise ValueError(
                f"{folder} holds another run: {'; '.join(different)} differ. Its chunks are "
                "not mixed with this run's: use the same settings to resume it, or a new "
                "--out folder"
            )
        return
    folder.mkdir(parents=True, exist_ok=True)
    versions = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "pandas": pd.__version__,
    }
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps({"identity": now, "versions": versions}, indent=1) + "\n")
    os.replace(temporary, path)


def _chunk_problem(name: str, rows: pd.DataFrame, run: dict[str, Any], module: Module) -> str:
    """Why the chunk ``name`` cannot be used; empty when it can."""
    point, _, span = name.removesuffix(".csv").rpartition("__")
    first, last = (int(v) for v in span.split("_"))
    if set(rows["point"]) != {point} or point not in run["points"]:
        return f"it does not hold the point {point} alone"
    if set(rows["seed"]) != {run["seed"]}:
        return f"its seed is not the run's ({run['seed']})"
    expected = {
        (replicate, m.name)
        for replicate in range(first, last)
        for m in module.methods
        if m.max_replicates is None or replicate < m.max_replicates
    }
    if set(zip(rows["replicate"], rows["method"], strict=True)) != expected:
        return f"it does not hold every method on the replicates {first} to {last - 1}"
    return ""


def checked(folder: Path, chunks: dict[str, pd.DataFrame], module: Module) -> dict[str, Any]:
    """The identity of the run whose ``chunks`` (file name -> rows) are in ``folder``, after
    every check of the module's text; ``ValueError`` names the first problem."""
    run = read(folder)
    different = _different(
        {k: run.get(k) for k in _design(module)}, json.loads(json.dumps(_design(module)))
    )
    if different:
        raise ValueError(
            f"{folder} was run with another design: {'; '.join(different)} differ from this "
            "version's: summarise it with the version it was run with"
        )
    for name, rows in chunks.items():
        problem = _chunk_problem(name, rows, run, module)
        if problem:
            raise ValueError(f"{folder / 'chunks' / name}: {problem}; remove it and run again")
    rows = pd.concat(chunks.values(), ignore_index=True)
    twice = rows[rows.duplicated(_KEYS)]
    if len(twice):
        point, replicate, method = twice.iloc[0][_KEYS]
        raise ValueError(
            f"{folder}: {len(twice)} results are there twice (the first: {point}, replicate "
            f"{replicate}, {method}), so its chunks overlap: run into a new --out folder"
        )
    return run


__all__ = ["NAME", "checked", "claim", "identity", "read"]
