"""The table of what was imaged: conditions as rows, repeats as columns (``_html_imaged``)."""

import pandas as pd

from morphocoverage.metadata import CONDITION_COLUMN, REPEAT_COLUMN, TECHNICAL_REPEAT_COLUMN
from morphocoverage.workflows._html_imaged import imaged_table
from morphocoverage.workflows.answers.words import Words

NUCLEI = Words("nucleus", "nuclei")


def _tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = [("ctrl", "r1", "w1"), ("ctrl", "r1", "w2"), ("ctrl", "r2", "w1"), ("drug", "r1", "w1")]
    fovs = pd.DataFrame(rows, columns=[CONDITION_COLUMN, REPEAT_COLUMN, TECHNICAL_REPEAT_COLUMN])
    return fovs.loc[fovs.index.repeat([600, 600, 1, 5])], fovs


def test_each_square_counts_the_fields_wells_and_observations():
    table = imaged_table(*_tables(), NUCLEI)
    assert "<th>condition</th><th>r1</th><th>r2</th><th>All repeats</th>" in table
    assert "<th>ctrl</th><td>2 fields<br>2 wells<br><strong>1,200 nuclei</strong></td>" in table
    assert "<td>1 field<br>1 well<br><strong>1 nucleus</strong></td>" in table
    # A condition that a repeat does not hold; then all: the wells of each repeat are its own.
    assert "<strong>5 nuclei</strong></td><td>none</td>" in table
    assert "<td>4 fields<br>4 wells<br><strong>1,206 nuclei</strong></td></tr></tbody>" in table


def test_a_table_without_fields_of_view_counts_its_observations_only():
    objects, fovs = _tables()
    table = imaged_table(objects, fovs, Words("nucleus", "nuclei", fields=False))
    assert "field" not in table and "well" not in table and "1,206 nuclei" in table
    assert imaged_table(objects.drop(columns=REPEAT_COLUMN), fovs, NUCLEI) == ""
