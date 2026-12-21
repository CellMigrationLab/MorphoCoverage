"""The entry's outputs on fixed inputs, compared between two commits, file by file (ChatGPT
review bq B5, ledger L47).

Three steps, each recorded with a per-file manifest (the SHA-256 of every input and output
file), so a comparison can be checked and run again::

    python tools/compare_entry_outputs.py fixtures <dir>/fixtures          # with the head
    git worktree add --detach ../coverage-base <base commit>
    PYTHONPATH=../coverage-base/src python tools/compare_entry_outputs.py run \\
        <dir>/fixtures <dir>/base --worktree ../coverage-base --commit <base commit>
    PYTHONPATH=<head worktree>/src python tools/compare_entry_outputs.py run \\
        <dir>/fixtures <dir>/head --worktree <head worktree> --commit <head commit>
    python tools/compare_entry_outputs.py diff <dir>/base <dir>/head --out <comparison.json>

``fixtures`` writes the inputs of every case (``CASES``) from the test helpers, with
``fixtures.json`` (each file's SHA-256). ``run`` refuses unproven provenance (the package
imported from outside the worktree, a worktree not at the commit or not clean, fixtures that
are not those of their manifest), copies the fixtures, runs ``run_folder`` on each case (a
refusal is recorded by its code; ``SOURCE_DATE_EPOCH`` fixed, so the figures' PDF dates
agree) and writes ``record.json``: the commit, its ``src`` tree, the module path, Python,
every installed distribution's version, the fixtures' manifest SHA-256, the tool's own
SHA-256 and the SHA-256 of every output file. ``diff`` refuses two runs of different
environments (Python, platform, installed distributions), tool versions or fixtures, and output
files that are no longer those their record holds (#689); it then compares the two output trees
with the Spec's comparator (``tools/gates/equivalence.py``: tables cell for cell,
records with the volatile keys masked, text byte for byte with the run roots and timestamps
masked) and lists, per case,
every file that differs with its first difference and its detail (a record's differing leaf
paths, a text file's changed lines), and the SHA-256 of both records.

Cases (inputs, settings): ``feature_output`` (MorphoFeature export v03, ``tests/_helpers_entry``),
``feature_output_na`` (the same export with the field ``img0`` named ``NA`` in every file, its
manifest rewritten: owner decision 33), ``table_fovs`` (the fiber table with its FOV table,
``tests/_helpers_table``) and ``table_rebuilt`` (the same table without it). A case a commit
cannot run (no feature-table entry) is recorded as its refusal. The fixtures' settings are in
``[entry]`` (Spec ADR 0013); a commit before that move is given the same values in ``[common]``
and ``[table]`` (``_layout``), so both sides read one ``settings.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
CASES = ("feature_output", "feature_output_na", "table_fovs", "table_rebuilt")
SOURCE_DATE_EPOCH = "1800000000"  # matplotlib's PDF CreationDate, the same on every run
DETAIL_LINES = 80


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def manifest(folder: Path) -> dict[str, str]:
    """The SHA-256 of every file under ``folder``, by its relative path."""
    return {
        p.relative_to(folder).as_posix(): _sha256(p)
        for p in sorted(folder.rglob("*"))
        if p.is_file() and p.name != "record.json"
    }


def _git(worktree: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(worktree), *args], check=True, capture_output=True, text=True
    ).stdout.strip()


def fixtures(out: Path) -> None:
    """Write every case's input and settings under ``out`` with ``fixtures.json``."""
    sys.path.insert(0, str(ROOT / "tests"))
    from _helpers_entry import SETTINGS, feature_output, write_manifest
    from _helpers_table import TABLE_RUN, TABLE_SETTINGS, fiber_table

    out.mkdir(parents=True)
    settings: dict[str, Any] = {"feature_output": SETTINGS, "feature_output_na": SETTINGS}
    feature_output(out / "feature_output")
    na = feature_output(out / "feature_output_na")
    for path in sorted((na / "coverage").rglob("*")):
        if path.suffix in (".csv", ".json"):
            path.write_text(path.read_text(encoding="utf-8").replace("img0", "NA"), "utf-8")
    write_manifest(na)
    fiber_table(out / "table_fovs")
    settings["table_fovs"] = TABLE_SETTINGS
    rebuilt = fiber_table(out / "table_rebuilt")
    (rebuilt.parent / "fovs.csv").unlink()
    settings["table_rebuilt"] = {"entry": {**TABLE_RUN, "select": {"channel": "collagen"}}}
    (out / "settings.json").write_text(json.dumps(settings, indent=1, sort_keys=True), "utf-8")
    found = {"files": manifest(out)}
    (out / "fixtures.json").write_text(json.dumps(found, indent=1, sort_keys=True), "utf-8")


TABLE_KEYS = ("format", "fovs", "columns", "group_cols", "select")


def _layout(settings: dict[str, Any]) -> dict[str, Any]:
    """A case's settings (``[entry]``, Spec ADR 0013) as the imported package reads them: a
    package before the move (no ``morphocoverage.moved_settings``) reads the table's keys in
    ``[table]`` and the others in ``[common]``, the same values."""
    try:
        import morphocoverage.moved_settings  # noqa: F401
    except ImportError:  # fallback: a commit before ADR 0013, the old sections
        given = settings.get("entry", {})
        old = {
            "common": {k: v for k, v in given.items() if k not in TABLE_KEYS},
            "table": {k: v for k, v in given.items() if k in TABLE_KEYS},
        }
        rest = {k: v for k, v in settings.items() if k != "entry"}
        return {**rest, **{k: v for k, v in old.items() if v}}
    return settings


def _input(folder: Path, case: str) -> Path:
    """The path given to ``run_folder``: the feature output's folder, or the table's file."""
    inside = folder / case
    if case.startswith("feature_output"):
        return next(inside.iterdir())
    return inside / "features.csv"


def _provenance(worktree: Path, commit: str) -> dict[str, Any]:
    import morphocoverage

    worktree = worktree.resolve()
    module = Path(morphocoverage.__file__).resolve().parent
    if not module.is_relative_to(worktree):
        raise SystemExit(f"morphocoverage was imported from {module}, not from {worktree}")
    head = _git(worktree, "rev-parse", "HEAD")
    if head != _git(worktree, "rev-parse", f"{commit}^{{commit}}"):
        raise SystemExit(f"{worktree} is at {head}, not at {commit}")
    if _git(worktree, "status", "--porcelain", "--untracked-files=all"):
        raise SystemExit(f"{worktree} is not clean")
    versions = {
        d.metadata["Name"]: d.version
        for d in importlib.metadata.distributions()
        if d.metadata["Name"] and d.metadata["Name"].lower() != "morphocoverage"
    }
    return {
        "commit": head,
        "src_tree": _git(worktree, "rev-parse", "HEAD:src"),
        "module": str(module),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "dependencies": dict(sorted(versions.items())),
    }


def run(source: Path, out: Path, worktree: Path, commit: str) -> None:
    """Every case run with the imported package (see the module)."""
    import os
    import warnings

    os.environ["SOURCE_DATE_EPOCH"] = SOURCE_DATE_EPOCH  # the figures' PDF dates, fixed
    from morphocoverage.workflows.entry import run_folder

    provenance = _provenance(worktree, commit)
    recorded = json.loads((source / "fixtures.json").read_text(encoding="utf-8"))["files"]
    if manifest(source) != {**recorded, "fixtures.json": _sha256(source / "fixtures.json")}:
        raise SystemExit(f"{source} is not the fixtures its fixtures.json records")
    settings = json.loads((source / "settings.json").read_text(encoding="utf-8"))
    shutil.copytree(source, out / "inputs")
    results: dict[str, Any] = {}
    for case in CASES:
        output = out / "outputs" / case
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                run_folder(_input(out / "inputs", case), output, settings=_layout(settings[case]))
            results[case] = {"files": manifest(output)}
        except Exception as error:  # noqa: BLE001 - fallback: a refusal is the case result, by its code
            code = getattr(error, "code", None) or type(error).__name__
            results[case] = {"refused": code, "message": str(error)[:500]}
    record = {
        "provenance": provenance,
        "fixtures_sha256": _sha256(source / "fixtures.json"),
        "source_date_epoch": SOURCE_DATE_EPOCH,
        "tool_sha256": _sha256(Path(__file__)),
        "cases": results,
    }
    (out / "record.json").write_text(json.dumps(record, indent=1, sort_keys=True), "utf-8")


# What two runs must share for a difference to be the package's own, in their provenance.
ENVIRONMENT = ("python", "platform", "dependencies")


def _comparable(folders: dict[str, Path], records: dict[str, dict[str, Any]]) -> None:
    """Refuse (``SystemExit``) two runs whose differences would prove nothing (#689): made by
    different versions of this tool, on other fixtures or in other environments (a record that
    does not say its environment among them), or whose output files are no longer the ones
    their record holds."""
    base, head = records["base"], records["head"]
    problems = []
    if base.get("tool_sha256") != head.get("tool_sha256"):
        problems.append("the two runs were made by different versions of this tool")
    if base["fixtures_sha256"] != head["fixtures_sha256"]:
        problems.append("the two runs read different fixtures")
    for name in ENVIRONMENT:
        first, second = (r["provenance"].get(name) for r in (base, head))
        if first is None or second is None:
            problems.append(f"a run does not record its {name}: run it again")
        elif first != second:
            problems.append(f"the two runs differ in {name}: {_difference(first, second)}")
    for side, folder in folders.items():
        for case, result in records[side]["cases"].items():
            now = manifest(folder / "outputs" / case) if "files" in result else {}
            recorded = result.get("files", {})
            changed = sorted(n for n in {*now, *recorded} if now.get(n) != recorded.get(n))
            if changed:
                problems.append(
                    f"the {side} run's outputs of {case} are not those its record.json holds: "
                    + ", ".join(changed)
                )
    if problems:
        raise SystemExit("\n".join(problems))


def _difference(first: Any, second: Any) -> str:
    """Two values in words: of two mappings, only the entries that differ."""
    if not isinstance(first, dict) or not isinstance(second, dict):
        return f"{first} and {second}"
    names = sorted(n for n in {*first, *second} if first.get(n) != second.get(n))
    return ", ".join(f"{n} {first.get(n)} and {second.get(n)}" for n in names)


def diff(base: Path, head: Path) -> dict[str, Any]:
    """Every case's files compared (see the module)."""
    sys.path.insert(0, str(ROOT / "tools" / "gates"))
    from equivalence import Volatile, read_output, value_differences

    records = {
        side: json.loads((p / "record.json").read_text())
        for side, p in (("base", base), ("head", head))
    }
    _comparable({"base": base, "head": head}, records)
    volatile = Volatile().with_roots(base.resolve(), head.resolve())
    cases: dict[str, Any] = {}
    for case in CASES:
        found = {side: records[side]["cases"][case] for side in records}
        if any("refused" in r for r in found.values()):
            cases[case] = {side: r.get("refused", "ran") for side, r in found.items()}
            continue
        outputs = {
            s: read_output(p / "outputs" / case, volatile)
            for s, p in (("base", base), ("head", head))
        }
        names = sorted(set(outputs["base"]) | set(outputs["head"]))
        files = {}
        for name in names:
            if name not in outputs["base"] or name not in outputs["head"]:
                files[name] = "only in " + ("head" if name not in outputs["base"] else "base")
                continue
            differences = value_differences(outputs["base"][name], outputs["head"][name], name)
            if not differences:
                files[name] = "identical"
                continue
            files[name] = {
                "first": differences[0][:400],
                "detail": _detail(
                    outputs["base"][name], outputs["head"][name], name, volatile.text
                ),
            }
        changed = sorted(n for n, s in files.items() if s != "identical")
        cases[case] = {"files": len(names), "differ": changed, "by_file": files}
    return {
        "what": "tools/compare_entry_outputs.py: the entry's outputs on fixed inputs, file by file",
        "base": {**_summary(base, records["base"])},
        "head": {**_summary(head, records["head"])},
        "fixtures_sha256": records["base"]["fixtures_sha256"],
        "cases": cases,
    }


def _paths(first: Any, second: Any, where: str = "") -> list[str]:
    """The leaf paths at which two JSON values differ."""
    if isinstance(first, dict) and isinstance(second, dict):
        keys = sorted(set(first) | set(second))
        return [p for k in keys for p in _paths(first.get(k), second.get(k), f"{where}/{k}")]
    if isinstance(first, list) and isinstance(second, list) and len(first) == len(second):
        return [
            p for i, (a, b) in enumerate(zip(first, second)) for p in _paths(a, b, f"{where}/{i}")
        ]
    return [] if first == second else [where or "/"]


def _detail(first: Any, second: Any, name: str, masked: Any) -> list[str]:
    """What differs, read as the comparator reads it (volatile values masked): a record's
    leaf paths; a page's lines, then each embedded file (``files-data``) that differs, with
    its differing record keys; a text file's changed lines (unified diff); at most
    ``DETAIL_LINES``."""
    import difflib

    if isinstance(first, bytes) and isinstance(second, bytes):
        try:  # the comparator's text files are masked UTF-8 bytes
            first, second = first.decode("utf-8"), second.decode("utf-8")
        except UnicodeDecodeError:  # fallback: a binary file, said by its sizes
            return [f"binary: {len(first)} and {len(second)} bytes"]
    if not isinstance(first, str) or not isinstance(second, str):
        return _paths(first, second)[:DETAIL_LINES]
    lines = [
        line[:300]
        for line in difflib.unified_diff(
            _short_lines(first), _short_lines(second), "base", "head", n=0, lineterm=""
        )
    ]
    if name.endswith(".html"):
        lines += _embedded(first, second, masked)
        if not lines:  # what is left: base64 of embedded files equal once decoded and masked
            lines = ["only embedded files' base64 bytes, equal once decoded and masked"]
    return lines[:DETAIL_LINES]


def _short_lines(text: str) -> list[str]:
    """A text's lines, a page's split at its tags and its embedded files left out."""
    text = re.sub(r'(id="files-data">).*?(</script>)', r"\1...\2", text, flags=re.DOTALL)
    return re.split(r"\n|(?=<p )|(?=<td )", text)


def _embedded(first: str, second: str, masked: Any) -> list[str]:
    """The files a page embeds (``files-data``: base64) that differ, masked as text."""
    import base64

    def files(page: str) -> dict[str, str]:
        found = re.search(r'id="files-data">(.*?)</script>', page, re.DOTALL)
        data = json.loads(found.group(1)) if found else {}
        return {
            k: masked(base64.b64decode(v[1] + "=" * (-len(v[1]) % 4)).decode("utf-8", "replace"))
            for k, v in data.items()
        }

    a, b = files(first), files(second)
    return [f"embedded {k} differs" for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)]


def _summary(folder: Path, record: dict[str, Any]) -> dict[str, Any]:
    provenance = record["provenance"]
    return {
        "record_sha256": _sha256(folder / "record.json"),
        "commit": provenance["commit"],
        "src_tree": provenance["src_tree"],
        "python": provenance["python"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("fixtures").add_argument("out", type=Path)
    one = sub.add_parser("run")
    one.add_argument("fixtures", type=Path)
    one.add_argument("out", type=Path)
    one.add_argument("--worktree", type=Path, required=True)
    one.add_argument("--commit", required=True)
    two = sub.add_parser("diff")
    two.add_argument("base", type=Path)
    two.add_argument("head", type=Path)
    two.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "fixtures":
        fixtures(args.out)
    elif args.command == "run":
        run(args.fixtures, args.out, args.worktree, args.commit)
    else:
        found = diff(args.base, args.head)
        args.out.write_text(json.dumps(found, indent=1, sort_keys=True) + "\n", "utf-8")
        print(json.dumps({c: v.get("differ", v) for c, v in found["cases"].items()}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
