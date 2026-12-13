"""The one base of the refusals that carry a ``code`` beside their message (private).

A refusal says why by a named code a caller can test, and what to fix in its message:
``PairingRefused``, ``DescriptionRefused`` and ``FieldsJudgedRefused`` are this class, each
with its own list of codes.
"""

from __future__ import annotations


class CodedRefusal(ValueError):
    """A refusal named by ``code``; the message says what to fix and is not reworded."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


__all__ = ["CodedRefusal"]
