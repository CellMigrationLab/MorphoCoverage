"""What a long run is doing, on the error output (private).

Silent unless a caller asks (``saying``): the entry (``workflows.entry.run_folder`` and the
``morphocoverage`` command) does, a worker process never does. Nothing read by a result.
"""

from __future__ import annotations

import sys
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar

# The seconds between two lines inside one stage.
INTERVAL = 10.0
_SAID: ContextVar[bool] = ContextVar("progress_said", default=False)


@contextmanager
def saying() -> Iterator[None]:
    """The stages of the run under way said on the error output."""
    token = _SAID.set(True)
    try:
        yield
    finally:
        _SAID.reset(token)


def stage(text: str) -> None:
    """One line for a stage that begins."""
    if _SAID.get() and sys.stderr is not None:
        print(f"MorphoCoverage: {text}", file=sys.stderr, flush=True)


def steps(word: str, total: int) -> Callable[[int], None]:
    """How to say how many of the ``total`` steps of a stage are done: ``measurement 40 of 161``,
    at most once every ``INTERVAL`` seconds, the last step never."""
    said = time.monotonic()

    def done(count: int) -> None:
        nonlocal said
        now = time.monotonic()
        if count < total and now - said >= INTERVAL:
            said = now
            stage(f"  {word} {count} of {total}")

    return done


__all__ = ["saying", "stage", "steps"]
