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

    def __reduce__(self) -> tuple:
        """Pickle with the code and the message, so a worker process can raise it to its
        parent as the same refusal (``BaseException`` alone would rebuild it from the message
        only, which this constructor cannot take)."""
        return (type(self), (self.code, str(self)))


__all__ = ["CodedRefusal"]
