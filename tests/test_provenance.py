"""The identifiers of ``morphocoverage.provenance``: a table's checksum."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from morphocoverage.provenance import table_checksum


def _table() -> pd.DataFrame:
    return pd.DataFrame(
        {"field": ["f1", None, "ü"], "area": [1.5, np.nan, -0.1], "label": [1, 2, 3]}
    )


def test_a_checksum_is_the_same_whatever_pandas_makes_of_the_table() -> None:
    # Written out, not computed: a value that moves with a version of pandas fails here (#661).
    known = "8a879e629b07c5168ed372bf3a5ab8b6bc24011a0e212eaf1e2badcc50ceb2aa"
    assert table_checksum(_table()) == known
    stored = _table()
    stored.index = [7, 7, 1]
    stored["field"] = stored["field"].astype("string")  # another storage of the same text
    assert table_checksum(stored) == known
    assert table_checksum(_table().astype({"field": "category"})) == known


def _renamed(table: pd.DataFrame) -> pd.DataFrame:
    return table.rename(columns={"area": "Area"})


@pytest.mark.parametrize(
    "change",
    [
        _renamed,
        lambda t: t.iloc[::-1],
        lambda t: t[["area", "field", "label"]],
        lambda t: t.assign(area=[1.5, np.nan, np.nextafter(-0.1, 0)]),
        lambda t: t.assign(area=[1.5, 0.0, -0.1]),
        lambda t: t.assign(field=["f1", "", "ü"]),
        lambda t: t.assign(field=["f1", "nan", "ü"]),
        lambda t: t.assign(label=["1", "2", "3"]),
        lambda t: t.iloc[:2],
    ],
)
def test_every_other_table_has_another_checksum(change) -> None:
    assert table_checksum(change(_table())) != table_checksum(_table())


def test_text_that_reads_alike_when_joined_is_told_apart() -> None:
    one = pd.DataFrame({"a": ["x", "yz"]})
    assert table_checksum(one) != table_checksum(pd.DataFrame({"a": ["xy", "z"]}))
    assert table_checksum(pd.DataFrame({"a": [1], "b": ["1"]})) != table_checksum(
        pd.DataFrame({"a": ["1"], "b": [1]})
    )
