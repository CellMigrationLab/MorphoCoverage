"""What each question of the report needs when it is not assessed (private; ``report``):
in a few words for its "In short" line, and in a sentence for its section."""

from ..sampling_unit._text_bank import section

_SHORT_NEEDS = section("report").needs["short"]
_NEEDS = section("report").needs["sentence"]

__all__ = ["_NEEDS", "_SHORT_NEEDS"]
