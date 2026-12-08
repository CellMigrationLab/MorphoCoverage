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
  ``Unnamed: <position>``, as pandas names it;
- every row has as many fields as the header: a row with more (pandas would shift the columns
  under an implicit index) or fewer (pandas would fill the missing cells) is refused, naming
  its line; quoted fields, line breaks within quotes included, are one field, of any length; a
  blank line, or one of spaces only, is skipped, as pandas skips it;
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
    unique_header(header, where)
    return [name or f"Unnamed: {i}" for i, name in enumerate(header)]


def _widths_checked(handle: IO[bytes], sep: str, width: int, where: str) -> None:
    """Refuse a row with more or fewer fields than the header's ``width``, read as pandas
    reads the rows (quotes kept together, blank lines skipped); pandas itself would fill a
    short row and shift a long one under an implicit index."""
    text = io.TextIOWrapper(handle, encoding="utf-8-sig", newline="")
    limit = csv.field_size_limit(min(sys.maxsize, 2**31 - 1))  # a field of any length
    try:
        rows = csv.reader(text, delimiter=sep)
        next(rows, None)  # the header
        for fields in rows:
            if len(fields) == 1 and not fields[0].strip():
                continue  # a line of spaces, skipped as pandas skips it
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
        csv.field_size_limit(limit)
        text.detach()
        handle.seek(0)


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
