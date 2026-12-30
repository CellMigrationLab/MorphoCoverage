"""Sentences of the package that are written in Python and not in the text bank.

    python tools/text_outside_bank.py              # how many in each module
    python tools/text_outside_bank.py html_report  # the sentences of the modules of that name
    python tools/text_outside_bank.py --tighten    # record fewer after moving some

The report's text lives in ``src/morphocoverage/report_text/`` (AGENTS.md section 12). A string
of ``MIN_WORDS`` words or more anywhere else is listed here, except docstrings, the text of an
error or a warning (to be moved later), the help of a command and examples of code.
``tools/baselines/text_outside.json`` holds how many each module still has: the test
``tests/test_text_outside_bank.py`` lets that number fall and never rise.
"""

from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src" / "morphocoverage"
BASELINE = ROOT / "tools" / "baselines" / "text_outside.json"
MIN_WORDS = 6
# Calls whose text is an error, a warning or the help of a command.
NOT_REPORT = {"warn", "error", "add_argument", "add_parser", "ArgumentParser"}
_CODE = re.compile(r"<pre>|<script|\bimport \w|=>|[{;]\s*\n|^\s*#|\(\?[:<=!]", re.MULTILINE)
_WORD = re.compile(r"[A-Za-z]{2,}")


def _docstrings(tree: ast.AST) -> set[int]:
    """The strings that stand alone as a statement: docstrings."""
    return {
        id(node.value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)
    }


def _said_as_error(node: ast.AST) -> bool:
    if isinstance(node, ast.Raise):
        return True
    if not isinstance(node, ast.Call):
        return False
    name = ast.unparse(node.func).rsplit(".", 1)[-1]
    return name in NOT_REPORT or name.endswith(("Error", "Warning"))


def _text(node: ast.AST) -> str | None:
    """The text of a string, ``{}`` for each place of an f-string."""
    if isinstance(node, ast.JoinedStr):
        return "".join(p.value if isinstance(p, ast.Constant) else "{}" for p in node.values)
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def is_prose(text: str) -> bool:
    """Whether ``text`` reads as a sentence: ``MIN_WORDS`` words without its tags, not code."""
    return not _CODE.search(text) and len(_WORD.findall(re.sub("<[^>]*>", " ", text))) >= MIN_WORDS


def sentences(source: str) -> list[tuple[int, str]]:
    """The line and the text of each sentence written in ``source``."""
    tree = ast.parse(source)
    skipped, found, todo = _docstrings(tree), [], [tree]
    while todo:
        node = todo.pop()
        if _said_as_error(node) or id(node) in skipped:
            continue
        text = _text(node)
        if text is None:
            todo.extend(ast.iter_child_nodes(node))
        elif is_prose(text):
            found.append((node.lineno, " ".join(text.split())))
    return sorted(found)


def outside() -> dict[str, list[tuple[int, str]]]:
    """The sentences outside the text bank, by module (its path in the package)."""
    held = {
        path.relative_to(PACKAGE).as_posix(): sentences(path.read_text("utf-8"))
        for path in sorted(PACKAGE.rglob("*.py"))
    }
    return {module: said for module, said in held.items() if said}


def baseline() -> dict[str, int]:
    """How many sentences each module may still have."""
    return json.loads(BASELINE.read_text("utf-8"))


def risen(now: dict[str, int], allowed: dict[str, int]) -> dict[str, tuple[int, int]]:
    """The modules with more sentences than ``allowed``: how many now, and how many allowed."""
    return {m: (n, allowed.get(m, 0)) for m, n in now.items() if n > allowed.get(m, 0)}


def main(argv: list[str]) -> int:
    said = outside()
    now = {module: len(held) for module, held in said.items()}
    allowed = baseline() if BASELINE.exists() else now
    if argv == ["--tighten"]:
        kept = {m: min(n, allowed[m]) for m, n in now.items() if m in allowed}
        BASELINE.write_text(json.dumps(kept, indent=1) + "\n", "utf-8")
    elif argv:
        for module, held in said.items():
            if any(name in module for name in argv):
                print(module, *(f"  {line}: {text}" for line, text in held), sep="\n")
    else:
        print(*(f"{n:4} {module}" for module, n in now.items()), sep="\n")
        print(f"{sum(now.values())} sentences outside the text bank, in {len(now)} modules")
    more = risen(now, allowed)
    for module, (n, most) in more.items():
        print(f"{module}: {n} sentences, {most} allowed: write new text in report_text/")
    return int(bool(more))


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
