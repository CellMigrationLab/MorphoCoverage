"""The ``ENTRY_*`` refusals of MorphoBricks-Spec ADR 0007, from morphobricks-preprocessing.

MorphoCoverage depends on preprocessing and imports its entry machinery (owner decision D5 of
21 December 2026): ``EntryError`` and the output and record refusals come from preprocessing's
public API. What is left here is a shim for the two setting refusals MorphoCoverage raises
itself, ``ENTRY_SETTING_MISSING`` and ``ENTRY_SETTING_INVALID``, whose constructors
(``entry_setting_missing``, ``entry_setting_invalid``, ``MissingSetting``, ``InvalidSetting``)
are not yet in preprocessing's ``__all__``.

TODO(GR1): import ``InvalidSetting``, ``MissingSetting``, ``entry_setting_invalid`` and
``entry_setting_missing`` from ``morphobricks_preprocessing`` once GR1 makes them public, and
delete this module. Until then their text is preprocessing's, word for word:
``tests/test_entry_conformance.py`` compares each with preprocessing's constructor for the same
arguments. Change a text only in preprocessing, then copy it here.

Each constructor returns preprocessing's ``EntryError``: a ``ValueError`` with ``code``,
``message`` (its ``str()``), ``fix`` and ``subjects``, the four keys of the one JSON object the
command line writes on stderr when it refuses (``EntryError.as_json``). The constructors' text
names ``--run-folder RUN``: the option keeps the name of the one contract (the feature output is
MorphoCoverage's run folder, ADR 0007 "MorphoCoverage").
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from morphobricks_preprocessing import EntryError

SETTING_MISSING = "ENTRY_SETTING_MISSING"
SETTING_INVALID = "ENTRY_SETTING_INVALID"
_NOTHING = "Nothing was read or written."


@dataclass(frozen=True)
class MissingSetting:
    """One setting a run needs and nobody gave: its key, allowed values and help.

    Attributes
    ----------
    key
        ``<section>.<name>``.
    allowed
        The allowed values as the message shows them (from the folder or the declaration);
        empty when any value of the type is allowed.
    help
        The declaration's one sentence.
    """

    key: str
    allowed: tuple[str, ...] = ()
    help: str = ""

    def shown(self) -> str:
        """Return ``key (allowed)``, or ``key (help)`` without a list of values."""
        detail = " | ".join(self.allowed) if self.allowed else self.help
        return f"{self.key} ({detail})" if detail else self.key


def entry_setting_missing(brick: str, missing: Sequence[MissingSetting]) -> EntryError:
    """Return ``ENTRY_SETTING_MISSING``: every required setting that no file gives, at once.

    A setting is missing when no settings file, earlier output, Spec default or single allowed
    value gives it, ``defaults.toml`` notwithstanding (ADR 0007 R2), or when the file still holds
    a ``"<CHOOSE: ...>"`` placeholder.
    """
    if not missing:
        raise ValueError("ENTRY_SETTING_MISSING names at least one setting")
    fix = (
        "Give each once (settings=, --settings FILE, or --set <section>.<key>=<value>; "
        f"{brick} settings -o FILE --run-folder RUN writes one to fill)."
    )
    listed = "; ".join(item.shown() for item in missing)
    return EntryError(
        SETTING_MISSING,
        f"{SETTING_MISSING}: {brick} needs {len(missing)} setting(s) that have no default: "
        f"{listed}. {fix} {_NOTHING}",
        fix,
        tuple(item.key for item in missing),
    )


@dataclass(frozen=True)
class InvalidSetting:
    """One problem of a given setting: its key, why, and what to do."""

    key: str
    reason: str
    fix: str

    def line(self) -> str:
        """Return the problem's line of ``ENTRY_SETTING_INVALID``."""
        return f"{SETTING_INVALID}: {self.key}: {self.reason}. {self.fix}"


def entry_setting_invalid(problems: Sequence[InvalidSetting]) -> EntryError:
    """Return ``ENTRY_SETTING_INVALID``: one line per problem, every problem at once.

    An unknown name, a value outside the allowed set or of the wrong type, a setting not
    applicable to this input, or a structure refusal of the settings file (ADR 0011
    ``SettingsError``, its message as the reason).
    """
    if not problems:
        raise ValueError("ENTRY_SETTING_INVALID names at least one problem")
    fixes = " ".join(dict.fromkeys(problem.fix for problem in problems))
    return EntryError(
        SETTING_INVALID,
        "\n".join(problem.line() for problem in problems),
        fixes,
        tuple(dict.fromkeys(problem.key for problem in problems)),
    )
