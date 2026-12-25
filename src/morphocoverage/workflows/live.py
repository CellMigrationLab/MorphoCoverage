"""``live``: run a stopping rule while the microscope acquires, one field at a time.

``live_session(setup)`` returns an ``OnlineSession`` for the setup's rules.
``LiveFolder`` watches a folder that the acquisition side fills, and feeds
the session each field as soon as it is complete.

**Folder layout: one file per field and an append-only manifest.** The field
is the atomic unit of MorphoCoverage (every object of a field enters
together), so it is also the unit of the files:

- ``objects/<name>.csv``: the objects of one field, written to a temporary
  name and renamed when complete (``os.replace`` is atomic), so a reader never
  sees half a field. A field with no objects has no file, or an empty one.
- ``fovs.csv``: one line per completed field, appended only after its object
  file is in place. It holds the field's metadata (identifier, condition,
  repeat, order, stage position, ...) and, in ``objects_file``, the object
  file's path relative to the folder. The manifest line is the signal that a
  field is complete; a field is never read before its line is.

**In memory.** When features are computed live and never written,
``LiveTables`` takes the two tables themselves: an object table and a FOV
table that grow by appended rows. Each ``update(objects, fovs)`` reads only
the rows appended since the last call; a value changed in a row whose field
is already added is refused, naming the field. As on disk, the FOV row is the signal
that a field is complete: its objects must be appended before (or with) it,
and wait in a buffer until it arrives.

**A field that fails is retried, never skipped.** Each source moves past a
field only once the session has accepted it. If a field raises (an infinite
value, a missing object file), the updates so far are kept, and the next poll
or update raises on the same field again, so no later field is added past it
and acquisition effort is never under-counted.

``write_fov`` does both steps for the acquisition side (it and the manifest
reader live in ``workflows._manifest``). ``LiveFolder.poll()`` reads the
manifest lines added since the last poll (it keeps its byte offset and
ignores a last line that is not yet terminated), reads each new field's
object file, and returns one update per field; ``watch()`` repeats the poll
every ``interval`` seconds, and with ``until_stop`` returns once the
objective's overall decision is stop in every group seen so far
(``"latest_group"``: in the latest field's group). The manifest may only
grow: one rewritten, truncated or replaced under the watcher (its first
bytes are no longer the ones read) raises, rather than skipping fields. A
line identical to one already read (an acquisition retry) is skipped with a
warning; a line naming an accepted field with another object file raises,
naming both lines.

**Checks on the fields.** Each field passes the session's validation and,
as ``check_tables`` warns, a warning for rows that are exact copies of
another row or a ``label_id`` twice (an object file appended twice).
``LiveTables`` refuses, before adding any field of an update, a key that
names two fields: a FOV-table group column the key leaves out that holds two
values for one key (file names that restart in each well), or a key twice.

**Why CSV, and why chunks.** One growing object table has no signal that a
field is complete, can be read while half written, and must be re-read or
tailed as it grows (a 300-field table of 60 features, 49 MB, takes about
0.8 s to read again, and the time grows with every field). Per-field files
keep every read the size of one field: about 5 ms for 300 objects x 60
features and 36 ms for 3,000, well within the seconds between fields; about
0.2 s for 3,000 objects x 400 features (embedding-sized rows). CSV is what
the feature extractors write, needs no dependency and can be inspected by
hand. A binary format (Parquet, needing ``pyarrow``) pays off only for very
wide rows; ``reader`` accepts any function from a path to a DataFrame, for
example ``pandas.read_parquet``, and ``write_fov`` any file suffix pandas
writes. No chunking within a field is needed.
"""

from __future__ import annotations

import time
import warnings
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any

import pandas as pd

from .._checks import check_flag
from .._repeat_alias import refuse_repeat_alias
from ..objectives import ObjectiveConfig
from ..online import OnlineSession
from ..strategies.base import SamplingStrategy
from ._guided_tables import TEXT_IDENTITY, session_identity
from ._live_order import _CheckedSession, embedding_columns
from ._live_record import DECISIONS, PLAN, LiveRecord
from ._live_tables import LiveTables
from ._live_update import LiveUpdate, live_update, print_update
from ._live_watch import check_watch, done
from ._manifest import (
    MANIFEST,
    OBJECTS_DIR,
    OBJECTS_FILE,
    ManifestReader,
    manifest_text,
    object_file,
    read_coordinates,
    write_fov,
)
from ._snapshot import regular_file, snapshot
from ._table_read import read_delimited
from .sampling_plan import SamplingPlan, live_parts
from .setup import Setup


def live_session(
    setup: Setup | SamplingPlan,
    rules: tuple[SamplingStrategy, ...] | None = None,
    *,
    objective: ObjectiveConfig | None = None,
) -> OnlineSession:
    """An ``OnlineSession`` for ``rules`` (default: the setup's rules) on the setup's columns,
    or for a frozen ``SamplingPlan``, which holds its own rules and objective.

    ``objective`` (default: ``setup.objective()``, every declared target) narrows what a stop
    needs, for example ``ObjectiveConfig("rare_discovery", rare=target)`` to stop each group
    once a rare phenotype is settled, its mean not waited for.

    The session also checks the acquisition order of each group's fields so
    far (``order_check``: the readout against ``acquisition_order_col``,
    neighbouring fields by ``stage_cols``), and ``LiveFolder``/``LiveTables``
    print the check's caution beside every stop; without either column, the
    stop states that it treats the fields as a random sample of the well's
    positions. The check flags; it never changes a decision.

    ``setup.watched_rules`` run beside the rules: each update shows them (``LiveUpdate.watched``)
    and they never decide; one that cannot read the fields says "no answer" and why.

    ``setup.planned_repeats`` is the number of biological repeats you plan: until all of them
    were seen and each of their wells says enough, a well is "enough", never "stop".

    Refused here (``ValueError``): a rule that counts cells among those that decide, the default
    pair apart (it can be watched), and a deciding rule on a feature the session does not read.
    A column it needs (an area, a label, an order) is looked for in the first field.
    """
    declared = setup
    setup, rules, objective = live_parts(setup, rules, objective)
    columns = embedding_columns(setup, rules)
    return _CheckedSession(
        strategies=tuple(setup.stopping_rules() if rules is None else rules),
        watched=setup.watched_rules,
        planned_repeats=setup.planned_repeats,
        declared=declared,
        feature_cols=columns or setup.columns,
        objective=setup.objective() if objective is None else objective,
        fov_col=setup.fov_col,
        group_cols=None if setup.group_cols is None else list(setup.group_cols),
        observation_unit=setup.observation_unit,
        readout=setup.readout,
        acquisition_order_col=setup.acquisition_order_col,
        stage_cols=setup.stage_cols,
    )


class LiveFolder:
    """Watch a live folder (see the module) and feed each completed field to a session.

    ``metadata_dtypes`` types manifest columns (default: every metadata value
    is read as text, so identifiers such as ``001`` keep their zeros; the
    session only compares them; the session's stage columns are read as numbers). ``reader``
    reads one object file (default ``pandas.read_csv``). An object file must be inside the
    folder unless ``outside_files=True`` (#360).

    With a ``live_session``, every answer is written beside the fields, in ``decisions.csv``,
    and the rules in force in ``sampling_plan.json`` (``_live_record``).
    """

    def __init__(
        self,
        folder: str | Path,
        session: OnlineSession,
        *,
        reader: Callable[[Path], pd.DataFrame] | None = None,
        metadata_dtypes: Mapping[str, Any] | None = None,
        outside_files: bool = False,
    ) -> None:
        if not isinstance(session, OnlineSession):
            raise TypeError("session must be an OnlineSession (see live_session)")
        self.outside_files = check_flag(outside_files, "outside_files")
        self.folder = Path(folder)
        self.session = session
        self.reader = pd.read_csv if reader is None else reader
        self.metadata_dtypes = dict(metadata_dtypes or {})
        self._manifest = ManifestReader(self.folder)
        self.updates: list[LiveUpdate] = []
        self._record = LiveRecord(self.folder, session)

    def _typed(self, row: dict[str, str]) -> dict[str, Any]:
        typed: dict[str, Any] = {}
        for key, value in row.items():
            if key == OBJECTS_FILE:
                continue
            kind = self.metadata_dtypes.get(key)
            typed[key] = value if kind is None else kind(value)
        typed.update(read_coordinates(typed, getattr(self.session, "stage_cols", None) or ()))
        return typed

    def _read(self, path: Path, row: Mapping[str, str]) -> pd.DataFrame:
        """One object file; the default reader is the one reader of every entry route
        (``read_delimited``, decision 33): the identity columns (``TEXT_IDENTITY``, the
        session's ``fov_col`` and ``group_cols``, the manifest's metadata) as text, where only
        an empty cell is missing ("NA" is a name), compressed as its name says."""
        if self.reader is not pd.read_csv:
            return self.reader(path)
        # "001" in the manifest and in the object file stay "001", not 1.
        metadata = [k for k in row if k != OBJECTS_FILE]
        identity = (*TEXT_IDENTITY, *session_identity(self.session), *metadata)
        text = [k for k in dict.fromkeys(identity) if k not in self.metadata_dtypes]
        with snapshot(path) as (_, handle):
            return read_delimited(handle, text=text, where=f"the object file {path}", name=path)

    def poll(self) -> list[LiveUpdate]:
        """Add every field completed since the last poll; one update per field, in order.

        A line identical to one already accepted (an acquisition that retried
        and wrote its line twice) is skipped with a warning. A field that
        raises is read again on the next poll; the error's note names its
        manifest line.
        """
        return list(self._fields())

    def _fields(self) -> Iterator[LiveUpdate]:
        """Add the completed fields one at a time, each only when the next is asked for.

        ``watch`` stops asking once its condition is met, so the session holds
        exactly the fields of the updates it returns; the rest wait for the
        next poll.
        """
        manifest = self._manifest
        for row, raw in manifest.new_rows():
            line = manifest.lines + 1
            repeated = manifest.repeat_of(row)
            if repeated is not None:
                warnings.warn(
                    f"{MANIFEST} line {line} repeats line {repeated} exactly "
                    f"({OBJECTS_FILE} {row.get(OBJECTS_FILE)!r}); skipped, since a field is "
                    "added once (an acquisition that retried may write its line twice).",
                    UserWarning,
                    stacklevel=3,
                )
            if not row or repeated is not None:
                manifest.skip(raw)
                continue
            update = self._add(row, line)
            # Move past the field only once the session has it: a field that raises is
            # read again on the next poll instead of being skipped.
            manifest.accept(row, raw)
            self.updates.append(update)
            self._record.write(update, len(self.updates))
            yield update

    def _add(self, row: dict[str, str], line: int) -> LiveUpdate:
        """Read one manifest line's field and add it to the session."""
        started = time.perf_counter()
        metadata = self._typed(row)
        refuse_repeat_alias(**{MANIFEST: metadata})
        same = self._manifest.same_field_as(row)
        if same is not None:
            raise ValueError(
                f"{MANIFEST} line {line} lists the field of line {same} (the same metadata) "
                f"with another object file, {row.get(OBJECTS_FILE)!r}; if it is a retry, remove "
                f"line {line} from {self.folder / MANIFEST} (the watcher reads it again on the "
                "next poll; the lines already read must stay as they are)"
            )
        entry = row.get(OBJECTS_FILE)  # inside the folder, checked before it is read (#360)
        path = object_file(self.folder, entry, line, outside=self.outside_files) if entry else None
        # A zero-byte regular file is a field without objects, never a pipe (bu B3).
        if path is not None and regular_file(path).st_size > 0:
            objects = self._read(path, row)
        else:
            objects = pd.DataFrame(columns=self.session.feature_cols)
        refuse_repeat_alias(**{str(row[OBJECTS_FILE]) if path else "objects": objects})
        read = time.perf_counter() - started
        # The manifest is the authority on metadata: an object file that repeats a
        # metadata column (say a plate number read back as an integer) is compared
        # as text, so only a real disagreement raises.
        objects = manifest_text(objects, metadata, row)  # a missing cell refused (bu B2)
        try:
            results = self.session.add_fov(objects, metadata)
        except Exception as error:
            error.add_note(
                f"While adding {MANIFEST} line {line} ({OBJECTS_FILE} "
                f"{row.get(OBJECTS_FILE)!r}): fix that field or its line in "
                f"{self.folder / MANIFEST}; the watcher reads it again on the next poll."
            )
            raise
        changes = self._record.changes(len(self.updates) + 1, metadata, results)
        return live_update(
            self.session, metadata, len(objects), results, read, rule_changes=changes
        )

    def _reached(
        self, until_stop: bool | str, latest: Mapping[tuple, bool], group_done: bool
    ) -> bool:
        """Whether ``watch(until_stop=...)`` ends: the latest group, or all and their repeats."""
        if until_stop == "latest_group":
            return group_done
        checked = self.session if isinstance(self.session, _CheckedSession) else None
        awaited = checked is not None and checked.repeats.awaited
        return bool(until_stop) and all(latest.values()) and not awaited

    def watch(
        self,
        *,
        interval: float = 1.0,
        timeout: float | None = None,
        max_fovs: int | None = None,
        until_stop: bool | str = False,
        on_update: Callable[[LiveUpdate], None] | None = print_update,
        stop_on: str = "decision",
    ) -> list[LiveUpdate]:
        """Poll every ``interval`` seconds until ``timeout``, ``max_fovs`` or ``until_stop``.

        ``until_stop=True`` (or ``"all_groups"``) returns once a group is done in
        every group seen so far, each group judged by its latest field: on a
        plate acquired well by well in turn, the watch goes on while any well
        still needs fields, and with ``Setup(planned_repeats=...)`` until every condition
        seen has them all. ``until_stop="latest_group"`` returns as soon as the
        latest field's group is done (one well done).

        A group is done when the objective's overall decision is stop, the last
        line of the update's decision view (``stop_on="decision"``, the default,
        as in ``benchmark``): a declared target that no rule decides, or one
        still continuing or undefined, keeps the watch going, so the watch and
        the live text agree (owner, 2026-10-05; from 2026-09-26 it read each
        rule's own verdict). ``stop_on="rule"`` is the lower-level stop when
        every rule's own verdict (``StrategyResult.rule_decision``) is stop,
        whatever the targets it does not decide.

        The condition is checked after each field, and fields are added one at a
        time: when it is met, the fields still waiting in the folder (a backlog,
        or a restart on a full folder) are not added, so the session holds
        exactly the fields of the returned updates; the next ``poll`` or
        ``watch`` reads the rest.

        Stop with Ctrl-C at any time; the updates so far are kept in ``updates``.
        """
        check_watch(interval, timeout, max_fovs, until_stop, stop_on)  # before any field
        if max_fovs == 0:
            return []
        started = time.monotonic()
        seen: list[LiveUpdate] = []
        latest: dict[tuple, bool] = {}  # each group's latest field: done
        try:
            while True:
                for update in self._fields():
                    seen.append(update)
                    if on_update is not None:
                        on_update(update)
                    group = tuple(update.results[0].group.items()) if update.results else ()
                    latest[group] = done(update.results, stop_on)
                    if self._reached(until_stop, latest, latest[group]):
                        return seen
                    if max_fovs is not None and len(seen) >= max_fovs:
                        return seen
                if timeout is not None and time.monotonic() - started >= timeout:
                    return seen
                time.sleep(interval)
        except KeyboardInterrupt:  # fallback: Ctrl-C stops watching; the FOVs seen are kept
            return seen


__all__ = [
    "DECISIONS",
    "MANIFEST",
    "OBJECTS_DIR",
    "OBJECTS_FILE",
    "PLAN",
    "LiveFolder",
    "LiveTables",
    "LiveUpdate",
    "live_session",
    "print_update",
    "write_fov",
]
