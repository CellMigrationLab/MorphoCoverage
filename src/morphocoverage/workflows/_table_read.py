"""The one reader of a delimited table (CSV or TSV) on every entry route (private; owner
decision 33 of 7 December 2026; ChatGPT review bq B4).

The feature-table entry (``table_input``), a feature output's export (``_entry_export``), the
guided session, its notebook and ``guide`` (``_guided_tables.read_table``) and a live folder's
object files (``live``) read a CSV or TSV with ``read_delimited``, by one rule:

- the header is read first and a column name given twice is refused (pandas would rename the
  second ``name.1``); a column without a name is ``Unnamed: <position>``, as pandas names it;
- every row has as many fields as the header: a row with more (pandas would shift the columns
  under an implicit index) or fewer (pandas would fill the missing cells) is refused, naming
  its line; quoted fields, line breaks within quotes included, are one field;
- the identity columns (``text``: the groups, the field identifiers, the description's IDs and
  the columns the caller declares) are read as text, and only an empty cell is missing there
  (``IDENTITY_MISSING``): a non-empty cell, ``NA``, ``None``, ``null`` and ``nan`` included, is
  a name, so an R-written ``NA`` is a group named "NA", never a missing value;
- every other column is read with pandas' default missing tokens (``NUMERIC_MISSING``, listed
  here, not left to the pandas version), its type as pandas reads it.

A problem is a ``ValueError`` (``MalformedTable``) whose message names the table (``where``);
each route says it with its own refusal (``coverage_table_unreadable``, ``EXPORT_MALFORMED``,
the guided session's question asked again, a live field read again on the next poll).
"""

from __future__ import annotations

import csv
import io
from collections.abc import Collection, Sequence
from typing import IO

import pandas as pd

# Only an empty cell is missing in an identity column (decision 33).
IDENTITY_MISSING = ("",)
# pandas' default missing tokens (2.x), the cells read as missing in every other column.
NUMERIC_MISSING = (
    "",
    "#N/A",
    "#N/A N/A",
    "#NA",
    "-1.#IND",
    "-1.#QNAN",
    "-NaN",
    "-nan",
    "1.#IND",
    "1.#QNAN",
    "<NA>",
    "N/A",
    "NA",
    "NULL",
    "NaN",
    "None",
    "n/a",
    "nan",
    "null",
)


class MalformedTable(ValueError):
    """A delimited table read by ``read_delimited`` that cannot be read unambiguously."""


def unique_header(names: Sequence[str], where: str) -> None:
    """Refuse a column name given twice (``MalformedTable``)."""
    twice = sorted({n for n in names if list(names).count(n) > 1})
    if twice:
        raise MalformedTable(
            f"{where} names a column twice: {twice}. Give each column one name; MorphoCoverage "
            "never chooses between two columns of one name"
        )


def _header(handle: IO[bytes], sep: str, where: str) -> list[str]:
    """The header's names as pandas names them, each once."""
    first = pd.read_csv(handle, sep=sep, header=None, nrows=1, dtype=str, keep_default_na=False)
    handle.seek(0)
    header = [str(name) for name in first.iloc[0]] if len(first) else []
    unique_header(header, where)
    return [name or f"Unnamed: {i}" for i, name in enumerate(header)]


def _widths_checked(handle: IO[bytes], sep: str, width: int, where: str) -> None:
    """Refuse a row with more or fewer fields than the header's ``width``, read as pandas
    reads the rows (quotes kept together, blank lines skipped); pandas itself would fill a
    short row and shift a long one under an implicit index."""
    text = io.TextIOWrapper(handle, encoding="utf-8-sig", newline="")
    try:
        rows = csv.reader(text, delimiter=sep)
        next(rows, None)  # the header
        for fields in rows:
            if fields and len(fields) != width:
                more = "more" if len(fields) > width else "fewer"
                raise MalformedTable(
                    f"{where}: the row ending on line {rows.line_num} has {len(fields)} fields, "
                    f"{more} than its header's {width}; MorphoCoverage never fills or shifts a "
                    "row's values to fit. Write every field of every row, and quote a value "
                    "that holds the delimiter"
                )
    except csv.Error as error:
        raise MalformedTable(f"{where} cannot be read as delimited text ({error})") from error
    finally:
        text.detach()
        handle.seek(0)


def read_delimited(
    source: IO[bytes] | bytes, *, sep: str = ",", text: Collection[str] = (), where: str
) -> pd.DataFrame:
    """The table of ``source`` (a binary handle on its bytes, or the bytes), by the rule of
    the module: ``text`` the identity columns, ``where`` the table's name in a message."""
    handle = io.BytesIO(source) if isinstance(source, bytes) else source
    names = _header(handle, sep, where)
    if not names:
        raise MalformedTable(f"{where} has no header")
    _widths_checked(handle, sep, len(names), where)
    identity = [name for name in names if name in set(text)]
    missing = {n: list(IDENTITY_MISSING if n in identity else NUMERIC_MISSING) for n in names}
    table = pd.read_csv(
        handle,
        sep=sep,
        dtype=dict.fromkeys(identity, str),
        keep_default_na=False,
        na_values=missing,
        index_col=False,
    )
    if list(map(str, table.columns)) != names:  # fallback: never read under other names
        raise MalformedTable(
            f"{where}: its columns were read as {list(table.columns)}, not {names}"
        )
    return table
