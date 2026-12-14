"""A coded refusal crosses a process boundary as itself.

Guards against a ``CodedRefusal`` that cannot be unpickled: ``BaseException`` rebuilds an
exception from its ``args`` (the message alone), which the ``(code, message)`` constructor
cannot take, so a refusal raised in a worker process (``_parallel``) reached its parent as a
``TypeError`` instead of the refusal with its code.
"""

from __future__ import annotations

import pickle

import pytest

from morphocoverage._coded_refusal import CodedRefusal
from morphocoverage._condition_ids import ID_SPLIT, PairingRefused
from morphocoverage._described_shape import EXPORT_MALFORMED, DescriptionRefused
from morphocoverage.sufficiency_null import FIELDS_JUDGED_CODES, FieldsJudgedRefused


@pytest.mark.parametrize(
    ("kind", "code"),
    [
        (PairingRefused, ID_SPLIT),
        (DescriptionRefused, EXPORT_MALFORMED),
        (FieldsJudgedRefused, FIELDS_JUDGED_CODES[0]),
    ],
)
def test_a_coded_refusal_round_trips_through_pickle(kind, code) -> None:
    refusal = kind(code, "what to fix")
    copy = pickle.loads(pickle.dumps(refusal))
    assert type(copy) is kind and isinstance(copy, (CodedRefusal, ValueError))
    assert copy.code == code
    assert str(copy) == "what to fix" and copy.args == ("what to fix",)
