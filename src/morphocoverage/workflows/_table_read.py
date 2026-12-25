"""The one reader of a delimited table (CSV or TSV) on every entry route (private; owner
decision 33 of 7 December 2026; ChatGPT review bq B4).

The feature-table entry (``table_input``), a feature output's export (``_entry_export``), the
guided session, its notebook and ``guide`` (``_guided_tables.read_table``) and a live folder's
object files (``live``) read a CSV or TSV with ``read_delimited``, by one rule:

- a table compressed as its name says (``.gz``, ``.bz2``, ``.xz``, ``.zip`` and ``.tar``,
  ``.tar.gz`` ... of one file, ``.zst`` with ``zstandard`` installed; ``COMPRESSIONS``), as
  pandas inferred it from the name, is
  read decompressed: the caller hashes the bytes on disk, this reads the text within;
- the header is read first and a column name given twice is refused (pandas would rename the
  second ``name.1``), two columns without a name too; one column without a name is
  ``Unnamed: <position>``, as pandas names it; a header of one field holding ``;`` is refused,
  saying how to save the file (Excel writes ``;`` where the decimal mark is a comma), never read
  by guess;
- every row has as many fields as the header: a row with more (pandas would shift the columns
  under an implicit index) or fewer (pandas would fill the missing cells) is refused, naming
  its line; quoted fields, line breaks within quotes included, are one field, of any length; a
  blank physical line, or one of spaces and tabs only, is skipped, as pandas skips it, but a
  quoted record is data (``" "`` or ``""`` alone on a line of a wider table is a row too short,
  refused; in a one-column table it is a row); a NUL byte is refused, since pandas cuts a field
  at it; and the rows this check reads must be the rows pandas reads, the identity columns'
  text cell for cell, else the table is refused (review bu B1);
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

import bz2
import csv
import gzip
import io
import lzma
import shutil
import sys
import tarfile
import tempfile
import zipfile
from collections.abc import Callable, Collection, Sequence
from pathlib import PurePath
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


# The decompressed text is held in memory up to this size, in a temporary file beyond.
_SPOOL = 64 * 1024 * 1024


class MalformedTable(ValueError):
    """A delimited table read by ``read_delimited`` that cannot be read unambiguously."""


def _one_file(count: int, kind: str) -> None:
    """Refuse an archive that does not hold one file, as pandas refuses it."""
    if count != 1:
        raise MalformedTable(f"holds {count} files, not one table ({kind})")


def _zip(handle: IO[bytes]) -> IO[bytes]:
    """The one file of a zip archive."""
    archive = zipfile.ZipFile(handle, mode="r")
    names = [i.filename for i in archive.infolist() if not i.is_dir()]
    _one_file(len(names), "zip")
    return archive.open(names[0])


def _tar(handle: IO[bytes]) -> IO[bytes]:
    """The one file of a tar archive, compressed or not."""
    archive = tarfile.open(fileobj=handle, mode="r:*")  # noqa: SIM115 -- read by the caller
    files = [m for m in archive.getmembers() if m.isfile()]
    _one_file(len(files), "tar")
    member = archive.extractfile(files[0])
    assert member is not None  # a regular file
    return member


def _zstd(handle: IO[bytes]) -> IO[bytes]:
    """The bytes within a zstd stream (``zstandard``, as pandas needs it)."""
    try:
        import zstandard
    except ImportError as error:
        raise MalformedTable("is zstd, which needs zstandard, not installed") from error
    return zstandard.ZstdDecompressor().stream_reader(handle)


# The compressions pandas inferred from a name's suffix, each a reader of the bytes within.
COMPRESSIONS: dict[str, Callable[[IO[bytes]], IO[bytes]]] = {
    ".gz": lambda h: gzip.GzipFile(fileobj=h, mode="rb"),
    ".bz2": lambda h: bz2.BZ2File(h, mode="rb"),
    ".xz": lambda h: lzma.LZMAFile(h, mode="rb"),  # noqa: SIM115 -- read by the caller
    ".zip": _zip,
    ".tar": _tar,
    ".zst": _zstd,
}


def _compression(name: str | PurePath | None) -> Callable[[IO[bytes]], IO[bytes]] | None:
    """The reader of a table whose ``name`` says it is compressed (a ``.tar.gz`` is a tar)."""
    suffixes = [s.lower() for s in PurePath(str(name or "")).suffixes[-2:]]
    if len(suffixes) == 2 and suffixes[0] == ".tar" and suffixes[1] in (".gz", ".bz2", ".xz"):
        return _tar
    return COMPRESSIONS.get(suffixes[-1]) if suffixes else None


def _decompressed(handle: IO[bytes], name: str | PurePath | None, where: str) -> IO[bytes]:
    """The bytes within ``handle`` when ``name`` says it is compressed, else ``handle``."""
    reader = _compression(name)
    if reader is None:
        return handle
    within = tempfile.SpooledTemporaryFile(max_size=_SPOOL)  # noqa: SIM115 -- returned
    try:
        shutil.copyfileobj(reader(handle), within)
    except MalformedTable as error:
        raise MalformedTable(f"{where} {error}") from error
    except (OSError, EOFError, ValueError, zipfile.BadZipFile, tarfile.TarError) as error:
        raise MalformedTable(
            f"{where} cannot be decompressed as its name says ({error})"
        ) from error
    finally:
        handle.seek(0)
    within.seek(0)
    return within  # type: ignore[return-value]


def unique_header(names: Sequence[str], where: str) -> None:
    """Refuse a column name given twice, and two columns without a name
    (``MalformedTable``)."""
    unnamed = [i for i, n in enumerate(names) if n == ""]
    if len(unnamed) > 1:
        raise MalformedTable(
            f"{where} has {len(unnamed)} columns without a name (header fields "
            f"{[i + 1 for i in unnamed]} are empty). Name each column; MorphoCoverage never "
            "names two columns for you"
        )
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
    if len(header) == 1 and ";" in header[0]:
        raise MalformedTable(
            f"{where} uses ';' between its columns: save it as CSV with ',' between the columns "
            "and a decimal point in the numbers (1.25, not 1,25)"
        )
    unique_header(header, where)
    return [name or f"Unnamed: {i}" for i, name in enumerate(header)]


class _Lines:
    """The physical lines given to ``csv.reader``, each kept until its record is read, so a
    record can be told from a blank line (``csv.reader`` drops the quotes that tell them)."""

    def __init__(self, text: IO[str], where: str) -> None:
        self._text, self._where, self.lines, self.read = text, where, [], 0

    def __iter__(self) -> _Lines:
        return self

    def __next__(self) -> str:
        line = next(self._text)
        self.read += 1
        if "\x00" in line:
            raise MalformedTable(
                f"{self._where}: line {self.read} holds a NUL byte, which pandas reads as the "
                "end of its field; remove it (MorphoCoverage never cuts a value short)"
            )
        self.lines.append(line)
        return line


def _blank(lines: Sequence[str], sep: str) -> bool:
    """Whether a record is one physical line of nothing, or spaces and tabs only, unquoted:
    the line pandas skips. The delimiter is never blank: a TSV line of tabs is a row of empty
    fields, as pandas reads it."""
    return len(lines) == 1 and not lines[0].strip(" \t\r\n".replace(sep, ""))


def _widths_checked(
    handle: IO[bytes], sep: str, width: int, identity: Sequence[int], where: str
) -> list[tuple[str, ...]]:
    """Refuse a row with more or fewer fields than the header's ``width``, read as pandas
    reads the rows (quotes kept together, blank lines skipped); pandas itself would fill a
    short row and shift a long one under an implicit index. Return, row by row, the text of
    the fields at the ``identity`` positions, for ``_agreed`` to compare with pandas."""
    text = io.TextIOWrapper(handle, encoding="utf-8-sig", newline="")
    lines = _Lines(text, where)
    limit = csv.field_size_limit(min(sys.maxsize, 2**31 - 1))  # a field of any length
    records: list[tuple[str, ...]] = []
    try:
        rows = csv.reader(lines, delimiter=sep)
        header = False
        while True:
            lines.lines = []
            fields = next(rows, None)
            if fields is None:
                break
            if _blank(lines.lines, sep):
                continue  # a blank line or one of spaces, skipped as pandas skips it
            if not header:
                header = True  # the header, after any blank line pandas skips too
                continue
            if len(fields) != width:
                more = "more" if len(fields) > width else "fewer"
                raise MalformedTable(
                    f"{where}: the row ending on line {rows.line_num} has {len(fields)} fields, "
                    f"{more} than its header's {width}; MorphoCoverage never fills or shifts a "
                    "row's values to fit. Write every field of every row, and quote a value "
                    "that holds the delimiter"
                )
            records.append(tuple(fields[i] for i in identity))
    except csv.Error as error:
        raise MalformedTable(f"{where} cannot be read as delimited text ({error})") from error
    finally:
        csv.field_size_limit(limit)
        text.detach()
        handle.seek(0)
    return records


def _agreed(
    table: pd.DataFrame, records: Sequence[tuple[str, ...]], identity: Sequence[str], where: str
) -> None:
    """Refuse a table pandas read otherwise than the width check: other rows, or another
    text in an identity cell (an empty cell is missing in both)."""
    if len(table) != len(records):
        raise MalformedTable(
            f"{where}: pandas reads {len(table)} rows where the check of the rows reads "
            f"{len(records)}; the table cannot be read unambiguously (a quoted empty record, "
            "a stray quote?)"
        )
    for position, name in enumerate(identity):
        read = ["" if pd.isna(v) else str(v) for v in table[name].tolist()]
        checked = [record[position] for record in records]
        if read != checked:
            row = next(i for i, (a, b) in enumerate(zip(read, checked, strict=True)) if a != b)
            raise MalformedTable(
                f"{where}: row {row + 1} of column {name!r} reads {read[row]!r} in pandas and "
                f"{checked[row]!r} field by field; the table cannot be read unambiguously"
            )


def read_delimited(
    source: IO[bytes] | bytes,
    *,
    sep: str = ",",
    text: Collection[str] = (),
    where: str,
    name: str | PurePath | None = None,
) -> pd.DataFrame:
    """The table of ``source`` (a binary handle on its bytes, or the bytes), by the rule of
    the module: ``text`` the identity columns, ``where`` the table's name in a message,
    ``name`` its file name, whose suffix says whether it is compressed."""
    handle = io.BytesIO(source) if isinstance(source, bytes) else source
    handle = _decompressed(handle, name, where)
    names = _header(handle, sep, where)
    if not names:
        raise MalformedTable(f"{where} has no header")
    identity = [name for name in names if name in set(text)]
    positions = [names.index(name) for name in identity]
    records = _widths_checked(handle, sep, len(names), positions, where)
    missing = {n: list(IDENTITY_MISSING if n in identity else NUMERIC_MISSING) for n in names}
    table = pd.read_csv(
        handle,
        sep=sep,
        dtype=dict.fromkeys(identity, str),
        keep_default_na=False,
        na_values=missing,
        index_col=False,
    )
    _agreed(table, records, identity, where)
    if list(map(str, table.columns)) != names:  # fallback: never read under other names
        raise MalformedTable(
            f"{where}: its columns were read as {list(table.columns)}, not {names}"
        )
    return table
