"""The code identity of an entry output (MorphoBricks-Spec ADR 0007 "The run record", ``brick``).

The same identity as preprocessing's record writer computes for the bricks that pin it
(``morphobricks_preprocessing.entry_identity`` and ``code_identity``), written here with
MorphoCoverage's own code, since it pins no MorphoBricks library (ADR 0007 "MorphoCoverage"):

- the brick: its installed ``RECORD``'s SHA-256 and Git commit, **every installed file of the
  brick hashed** against ``RECORD`` on each run (owner decision of 19 November 2026); verified
  only when the install is not editable, ``RECORD`` is there, every hashed file still has its
  hash, every ``.py`` and extension module of its import packages is in ``RECORD`` with a hash,
  and every imported module of those packages runs from a hashed entry (a source tree earlier on
  ``sys.path`` is never taken for the installation);
- the Python version and the machine;
- every library the brick may compute with (each requirement of its distribution, directly or
  through another, and every installed ``nvidia-*``), by name, version, Git commit and the
  SHA-256 of its ``RECORD``, with no per-file hashing of libraries.

An editable install, a brick or library without ``RECORD`` or a brick file that differs from its
``RECORD`` makes the identity ``uncertain`` with the first reason: such an output is never reused.
The thread setting is recorded in the record's ``execution``, not here (owner decision 3 of
1 December 2026: recorded, not identity).
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import platform
import re
import sys
from collections.abc import Mapping
from importlib import metadata
from pathlib import Path
from types import ModuleType

IDENTITY_KEYS = ("distribution", "version", "verified", "record_sha256", "vcs_commit", "reason")
CODE_KEYS = ("record_sha256", "vcs_commit", "verified", "reason")
EXECUTABLE_SUFFIXES = (".py", ".so", ".pyd")
CUDA_PREFIX = "nvidia-"
THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "NUMBA_NUM_THREADS",
)
_REQUIREMENT_NAME = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?")


def _normalized(name: str) -> str:
    """A distribution name as pip compares it (PEP 503)."""
    return re.sub(r"[-_.]+", "-", name).lower()


def _direct_url(dist: metadata.Distribution) -> dict:
    """PEP 610 ``direct_url.json`` as a dict, or an empty one."""
    try:
        text = dist.read_text("direct_url.json")
        found = json.loads(text) if text else {}
    except (OSError, ValueError):  # fallback: no direct_url.json is an ordinary install
        return {}
    return found if isinstance(found, dict) else {}


def _vcs_commit(dist: metadata.Distribution) -> str | None:
    """The commit PEP 610 records for a VCS install, else None."""
    info = _direct_url(dist).get("vcs_info")
    commit = info.get("commit_id") if isinstance(info, dict) else None
    return commit if isinstance(commit, str) else None


def _record_bytes(dist: metadata.Distribution) -> bytes | None:
    """The exact bytes of ``RECORD``, or None when it is missing or unreadable."""
    folder = getattr(dist, "_path", None)  # PathDistribution: the .dist-info folder
    try:
        return None if folder is None else (Path(folder) / "RECORD").read_bytes()
    except OSError:  # fallback: a missing RECORD makes the identity uncertain, said so
        return None


def _hash_matches(path: Path, mode: str, value: str) -> bool:
    """Whether a file still has the hash ``RECORD`` lists for it."""
    try:
        digest = hashlib.new(mode, path.read_bytes()).digest()
    except (OSError, ValueError):  # fallback: an unreadable file does not match, said so
        return False
    return base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii") == value


def _import_packages(dist: metadata.Distribution, files: list) -> list[Path]:
    """The import package folders ``RECORD`` places an ``__init__.py`` in, sorted."""
    names = sorted(
        {
            item.parts[0]
            for item in files
            if len(item.parts) == 2 and item.parts[1] == "__init__.py" and item.parts[0] != ".."
        }
    )
    return [Path(dist.locate_file(name)) for name in names]


def _hashed_files(dist: metadata.Distribution, files: list) -> tuple[dict[str, str], str | None]:
    """Every hashed ``RECORD`` file by real path, and the first one whose hash differs."""
    hashed: dict[str, str] = {}
    for item in files:
        if item.hash is None:
            continue
        location = Path(dist.locate_file(item))
        if not _hash_matches(location, item.hash.mode, item.hash.value):
            return hashed, f"hash differs: {item.as_posix()}"
        hashed[os.path.realpath(location)] = item.as_posix()
    return hashed, None


def _unlisted(packages: list[Path], listed: set[str], hashed: Mapping[str, str]) -> str | None:
    """The first code file of the import packages that ``RECORD`` does not hash."""
    for folder in packages:
        for path in sorted(folder.rglob("*")):
            if "__pycache__" in path.parts or path.suffix not in EXECUTABLE_SUFFIXES:
                continue
            real = os.path.realpath(path)
            if real not in listed:
                return f"not in RECORD: {path.as_posix()}"
            if real not in hashed:
                return f"no hash in RECORD: {path.as_posix()}"
    return None


def _module_failure(
    packages: list[Path], hashed: Mapping[str, str], modules: Mapping[str, ModuleType | None]
) -> str | None:
    """The first imported module of the packages not run from a hashed entry."""
    names = {folder.name for folder in packages}
    for name in sorted(modules):
        if name.split(".", 1)[0] not in names or modules[name] is None:
            continue
        where = getattr(modules[name], "__file__", None)
        if not where or os.path.realpath(where) not in hashed:
            return f"module not from this installation: {name}"
    return None


def _first_failure(dist: metadata.Distribution, record_bytes: bytes | None) -> str | None:
    """The reason of the first failed check, or None when the installed code is verified."""
    info = _direct_url(dist).get("dir_info")
    if isinstance(info, dict) and info.get("editable") is True:
        return "editable install"
    files = dist.files if record_bytes is not None else None
    if files is None:
        return "RECORD missing"
    hashed, differs = _hashed_files(dist, files)
    if differs is not None:
        return differs
    packages = _import_packages(dist, files)
    if not packages:  # the checks below would hold for no code at all (a .pth install)
        return "no import package in RECORD"
    listed = {os.path.realpath(dist.locate_file(item)) for item in files}
    return _unlisted(packages, listed, hashed) or _module_failure(
        packages, hashed, dict(sys.modules)
    )


def code_identity(distribution: str) -> dict[str, object]:
    """The code identity of one installed distribution: the keys of ``IDENTITY_KEYS``."""
    dist = metadata.distribution(distribution)
    record_bytes = _record_bytes(dist)
    reason = _first_failure(dist, record_bytes)
    values = (
        dist.metadata["Name"],
        dist.version,
        reason is None,
        None if record_bytes is None else hashlib.sha256(record_bytes).hexdigest(),
        _vcs_commit(dist),
        reason,
    )
    return dict(zip(IDENTITY_KEYS, values, strict=True))


def _requirements(name: str) -> set[str]:
    """Every distribution ``name`` requires, directly or through an installed one, whatever
    its extra or marker."""
    found: set[str] = set()
    pending = [_normalized(name)]
    while pending:
        try:
            requires = metadata.distribution(pending.pop()).requires or []
        except metadata.PackageNotFoundError:  # fallback: recorded as absent
            continue
        for requirement in requires:
            match = _REQUIREMENT_NAME.match(requirement.strip())
            if match and _normalized(match.group()) not in found:
                found.add(_normalized(match.group()))
                pending.append(_normalized(match.group()))
    return found


def library_identity(name: str) -> dict[str, object]:
    """One library's version, Git commit and ``RECORD`` SHA-256 (no file hashed);
    ``{"absent": true}`` when it is not installed, ``uncertain`` when editable or unrecorded."""
    try:
        dist = metadata.distribution(name)
    except metadata.PackageNotFoundError:  # fallback: an absent library is recorded absent
        return {"absent": True}
    record = _record_bytes(dist)
    found: dict[str, object] = {
        "version": dist.version,
        "vcs_commit": _vcs_commit(dist),
        "record_sha256": None if not record else hashlib.sha256(record).hexdigest(),
    }
    if (_direct_url(dist).get("dir_info") or {}).get("editable") is True:
        found["uncertain"] = "editable install"
    elif not record:
        found["uncertain"] = "RECORD missing"
    return found


def thread_setting() -> dict[str, object]:
    """The thread variables of the process, each its value or None (recorded, not identity)."""
    return {"environment": {name: os.environ.get(name) for name in THREAD_VARIABLES}}


def brick_identity(distribution: str, brick_id: str) -> dict[str, object]:
    """The ``brick`` part of a record: the code identity, the libraries, and ``uncertain``
    (None, or the first reason the identity cannot be established)."""
    try:
        code = code_identity(distribution)
    except metadata.PackageNotFoundError:  # fallback: run from a source tree, said so
        code = dict.fromkeys(IDENTITY_KEYS)
        code.update(distribution=distribution, verified=False, reason="not installed")
    cuda = {
        _normalized(found.metadata["Name"] or "")
        for found in metadata.distributions()
        if _normalized(found.metadata["Name"] or "").startswith(CUDA_PREFIX)
    }
    names = (_requirements(distribution) | cuda) - {_normalized(distribution)}
    libraries = {name: library_identity(name) for name in sorted(names)}
    uncertain = None if code["verified"] else f"{distribution}: {code['reason']}"
    if uncertain is None:
        uncertain = next(
            (
                f"{name}: {lib['uncertain']}"
                for name, lib in libraries.items()
                if "uncertain" in lib
            ),
            None,
        )
    return {
        "brick_id": brick_id,
        "distribution": code["distribution"],
        "version": code["version"],
        "code": {key: code[key] for key in CODE_KEYS},
        "python": platform.python_version(),
        "machine": platform.machine(),
        "libraries": libraries,
        "uncertain": uncertain,
    }
