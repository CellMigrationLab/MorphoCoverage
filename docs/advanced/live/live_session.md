# The live session: continue or stop while the microscope acquires

LIVE answers "I am imaging now. Should I acquire another field?" from the fields
acquired so far, and nothing else. Use it on the microscope, after a report or a plan has
told you what to stop on. This page is `live_session` with its two sources of fields, a
folder and tables in memory, and its questions O1 to O9. What one update means for the
underlying `OnlineSession` is in [Online acquisition](online_acquisition.md); how a stop
is read and checked is in [Stopping rules](stopping_rules.md).

## The questions

Deliberately narrower: the microscope knows only what it has acquired, and
the question is continue or stop for representative acquisition. "Where
should I image next?" is not part of it; that is the later targeted-sampling
extension, which changes the sampling distribution and needs its own design.

| # | Question | Answered by | Status |
|---|---|---|---|
| O1 | **Should I continue or stop after this FOV?** | `OnlineSession.add_fov` | done |
| O2 | **Why?** A short explanation, such as "population representation looks adequate, but the rare-state objective is not yet met". | `StrategyResult.explain()`: the rule, its evidence and the effort in one line; every stop ends with what it rests on, the acquisition-order check (`order_check`) or the assumption that the fields are a random sample of the well's positions | partial: one line per rule; no combined sentence across objectives |
| O3 | **Which objective is driving the decision?** The population summary, the phenotypic fingerprint, the rare phenotype, or several. | `component_decisions` of each result; `rule_decision` for what the rule itself said | done |
| O4 | **If the objectives disagree, is that obvious?** For example: "Population summary: stop / Phenotypic fingerprint: continue / Overall: continue". | `results.decision_view` over the rules of one acquisition state, printed by every live update | done; a target no rule decides is printed as such |
| O5 | **How uncertain is the evidence?** A borderline quantity must not become an unconditional STOP. | upper bounds on some quantities (novelty bound, upper-95 SD) | gap: no margin or "borderline" state in the decision |
| O6 | **How does this stopping rule perform on previously acquired datasets?** When this exact rule said STOP in replayed deep datasets, how often was it adequate? This is P6 seen from the microscope. | `stopping_calibration` of the same `config_id` | partial: not attached to the live session. **Benchmark** |
| O7 | **Can the decision be made fast enough?** Is the analysis faster than the time before the next acquisition? | `Timing` on every result; measured latencies in [Online acquisition](online_acquisition.md#timing) | done |
| O8 | **Does it behave correctly in awkward real acquisitions?** Empty FOV, few objects, missing feature values, patches rather than cells, z/c/t of one position, unsupported estimators, a new condition or repeat, changed grouping or FOV identity. | input validation and the session contract; contract tests | done |
| O9 | **Is there any future-data leakage?** Scaling, PCA, thresholds and other preprocessing must use only FOVs already acquired. | transforms fitted inside `estimate`; the no-future-leakage contract | done |

## `live_session`

`live_session(setup)` returns an `OnlineSession` for the setup's rules
([Online acquisition](online_acquisition.md)), under the objective made of the declared targets
(`setup.objective()`), or the narrower `objective=` passed (for example
`ObjectiveConfig("rare_discovery", rare=target)`, to stop on a rare phenotype alone). Each update ends with one view per target: the
population summary, the phenotypic fingerprint and the rare phenotype, each
with the decision of the rules that decide it, then the overall decision. The
default rules (the mean-precision rule per object and per field; per field only for
observations that are not objects, such as patches or tracks) decide the population
summary only; declare a fingerprint or a rare target and the view says that
no rule decides it until you pass `rules=(...)` with one that does (for
example a `FOVBootstrapStrategy` on the covariance), and the overall decision
stays unsupported rather than assuming the target adequate. It has two sources of fields: files on disk, or
tables held in memory. Both give the same decisions as calling `add_fov`
yourself with the same fields.

**Spread your fields, and read "enough" as a rough guide.** In simulated patchy tissue the mean was
still more than 5% off when the session said stop: in 21% of samples with fields at random positions,
17% with fields spread out and 51% with fields side by side
([Stopping rules](stopping_rules.md)). In a second study, of six kinds of simulated wells with fields
at random positions, it was 16% (5 to 20%, by the kind of well). The report's page and a live stop print
this second number, and say that the 5% is a limit on the standard error, not the chance of being wrong.

### The minimum number of fields before "enough"

No rule of a live session says "enough" before 5 fields of a group, whatever it reads (one well, unless
you pool wells). You can change this number:

```toml
[stopping]
min_fovs = 8
```

In Python: `Setup(min_fovs=8)`; with the guided session: `guide(..., min_fovs=8)`. It is a whole number, at
least 1. With more than the fields you image, no rule ever says "enough".

A rule that counts cells can meet its limit in the first field, although the next fields
differ. The table then shows `not yet`, with `≥5 fields` beside the limit, and the text says
which minimum was used and whether it is the default or yours. This holds for the rules that
decide, for the watched ones and for the answer of a whole repeat.

- **A number of fields you choose as a rule is kept.** `FixedFOVStrategy(3)` stops after 3, and the text
  says that your own number applies, not the minimum.
- **5 and 6 are two different numbers.** 5 is the minimum of every rule. The default rule per field also
  needs 6 fields with cells, because it cannot judge its limit on fewer.
- **It is recorded** in `sampling_plan.json` and `decisions.csv`. Changing it after live has started is
  marked beside every later stop, as a changed rule is.
- **A replay (`optimise`, `benchmark`) does not apply it.** It shows what each rule says alone.
- `morphocoverage run` changes no result with it. The page's plan for the next experiment states it.

### Say how many biological repeats you plan

The rules look at one well at a time. They cannot know that other repeats are still to come, so tell them:

```toml
[stopping]
planned_repeats = 3
```

In Python: `Setup(planned_repeats=3)`. Then the session says:

| When | Words |
|---|---|
| This well has enough fields | `enough in this well, repeat 1 of 3` |
| All repeats were seen, a well still needs fields | `enough in this well, repeat 3 of 3 (not yet: drug · repeat R1 · A2)` |
| All repeats were seen and each well has enough | `stop, repeat 3 of 3` |
| You did not state the number | `enough in this well, repeat 1 (planned repeats not stated)` |

- **No rule and no decision changes.** Only the word does, and `watch(until_stop=True)` goes on until every
  condition seen so far has its planned repeats.
- **"Enough" is shown twice: for the well and for its whole repeat.** The second line takes the fields of
  all wells of the repeat together: `This well: ⏳ not yet · repeat R1 (its 2 wells together, 7 fields): ✅
  enough`. It is shown and recorded, and never decides. The rules that decide run a second time for it.
- **Keep the repeats apart.** With `group_cols` that leave out `biological_repeat`, the fields of all repeats
  are judged as one group. The session warns when the second repeat enters a group, and at every stop.
- Every field must then name its `biological_repeat`; the first field without it is refused.
- `morphocoverage run` does not use `planned_repeats`, and says so.

### Swap the stopping rule

Write the rules in the settings file, each on its class name in `morphocoverage.strategies`. The
other names are that class's own settings:

```toml
[stopping]
rules = [{rule = "FixedFOVStrategy", target_fovs = 8}]
watched = [{rule = "ScalarPrecisionStrategy", target_cv = 0.1, resampling_unit = "fov", sd_estimate = "upper_95"}]
```

- **`rules` decide.** With several, all must say enough. Leave the line out to keep the default.
- **`watched` are only shown.** They run on the same fields and never decide. One that cannot read the
  fields (a column is missing) says "no answer" and why; the other rules go on.
- **A slow watched rule delays every answer.** The text is shown once the watched rules have read the
  field too. Most take a few milliseconds. The rules that resample take longer with every field:
  `DescriptorSpreadStrategy` with 1000 resamples takes 0.5 to 1 s per field at field 40. When the
  microscope waits for the answer, try such a rule in a replay (`benchmark`) instead.
- A rule on one feature takes the readout, unless you add `feature = "..."`.
- `transform = "none"` takes several features as they are.
- A rule in `rules` that needs a feature the session does not read is refused before the first field. One
  that needs a column your tables do not have (an area, a label) is refused at the first field.

```python
from morphocoverage.settings import load_settings, stopping_rules
from morphocoverage.workflows import Setup, live_session

rules, watched = stopping_rules(load_settings("settings.toml"), readout="area")
session = live_session(Setup(readout="area", rules=rules, watched_rules=watched))
```

`morphocoverage run` reads `rules` for its report. It does not use `watched`, and says so: the report
and its identity stay the same.

**A rule that counts cells can only be watched.** The microscope samples fields. As a rule that decides,
the settings and every live session (from Python or from a plan file) refuse:

- a fixed or planned number of cells (`FixedObjectStrategy`, `FixedObservationStrategy`,
  `PlannedObjectCountStrategy`);
- the mean-precision rule per cell and the descriptor spread per cell (`resampling_unit = "object"`).

The default keeps its rule per cell, because it only decides together with the same rule per field. A
replay (`optimise`, `benchmark`) takes every rule, so that you can compare them. An `OnlineSession`
that you build yourself and give to `LiveFolder` is the low-level way: nothing is refused there, and it
can stop on a number of cells.

### What a live folder keeps

`LiveFolder` writes its answers beside the fields:

| File | What it holds |
|---|---|
| `decisions.csv` | one line per field, rule and limit: the group, the overall `answer` (`continue`, `enough`, or `stop` once all planned repeats are in), the answer for the whole repeat, the rule and its `role` (`decides` or `watched`), what it `says`, its `value` and its `limit` |
| `sampling_plan.json` | the rules in force, with every setting ([a frozen plan](#a-frozen-plan-samplingplan)) |

**You may change a rule on the way, and it is recorded.** Start a new session on the same folder with
the new rules. They judge every field again from the first. The new lines have the next `rule_set`
(another number of planned repeats gives one too, without the note at a stop).
`rule_set_after` says how many fields had been seen at that change, and `chosen_after` how many when
that rule was chosen: all those in the folder, also the ones measured but not judged yet. Every stop
then says so, because a rule chosen with the data in view can stop too early. The new rules are saved
as `sampling_plan_2.json`.

A file that cannot be written never stops the session: a warning says it, and the lines are written with
the next field.

### A frozen plan: `SamplingPlan`

The plan is often made on one computer and run on another. `sampling_plan` writes down
what the microscope may run, before the experiment starts:

```python
from morphocoverage.workflows import SamplingPlan, live_session, sampling_plan

# setup names its columns, e.g. fov_col="position_id", group_cols=("condition", "biological_repeat")
plan = sampling_plan(setup, chosen="the 5% rule of our pilot")
plan.save("plan.json")

# on the microscope's computer
session = live_session(SamplingPlan.load("plan.json"))
```

The file holds the columns to read, those that name a field and its group included, each feature
by name, the stopping rules with all their settings, and what a stop must cover. A new default in a
later version of MorphoCoverage, or another column in the incoming tables, does not change it.

- **A file with any value changed is refused.**
- **A plan made with another version is read with a warning**, because a method may count differently in
  another version. A development copy gives the warning too. Use one released version to make the plan and to
  run the experiment.
- An observation unit you did not declare stays undeclared: the rows are read as objects, in every version so far.

`optimise(...).sampling_plan()` makes the plan of the rules it replayed, with the columns of its
tables, and writes how often each rule stopped too early on held-back fields. A plan has one of
three statuses:

| Status | What it means |
|---|---|
| `candidate` | not checked on any data |
| `replayed` | replayed by `optimise` on this experiment, with the result, good or bad |
| `declared` | your own words: `sampling_plan(setup, evidence=["Right in 6 of 6 wells of ..."])` |

No decision reads the status. It is about the number of fields, and says nothing about whether a
result would repeat in another biological repeat.

### Files on disk: `LiveFolder`

```python
from morphocoverage.workflows import LiveFolder, live_session, write_fov

# acquisition side, once per completed field
write_fov(folder, field_objects, {"condition": "MOCK", "biological_repeat": "1A", "image_file": "002006-1.tif"})

# analysis side
live = LiveFolder(folder, live_session(setup))
live.watch(interval=1.0, until_stop=True)    # or live.poll() from your own loop
```

When your fields name their `biological_repeat`, every stop also says how many repeats of the condition
were seen. With or without that column, a stop is about the number of fields, and says nothing about
whether a result would repeat.

`until_stop=True` returns once the objective's overall decision is stop in
every group seen so far (and every planned repeat was seen), each group judged by its latest field: on a plate
acquired well by well, the watch goes on while any well still needs fields.
`until_stop="latest_group"` returns as soon as the latest field's group is
done. The overall decision is the last line of each update's view, as in
`benchmark`: a declared target that no rule decides is unsupported and keeps
the watch going, so the watch never stops while the view says otherwise
(owner, 2026-10-05; before, the watch read each rule's own verdict).
`watch(..., stop_on="rule")` is the lower-level stop when every rule's own
verdict is stop, whatever the targets it does not decide. Fields are added one at a time, so a backlog stops at the stop: the
fields still waiting in the folder are not added, and the next `poll` or
`watch` reads them.

The folder holds one object file per field, `objects/<name>.csv`, plus an
append-only manifest, `fovs.csv`, with one line per completed field:

1. `write_fov` writes the object file under a temporary name.
2. It renames the file into place with `os.replace`, which is atomic. A
   reader therefore never sees half a field.
3. Only then does it append the manifest line, with `fsync`.

A field is read only once its manifest line exists.

The watcher remembers its byte offset in the manifest, so each poll reads
only the new lines. A last line that is not yet terminated waits for the next
poll, as does a quoted value that is not yet closed (with a warning); a value
may hold line breaks, such as a note of two lines, when it is quoted, as
`write_fov` writes it. The manifest may only grow: one rewritten, truncated or replaced under
the watcher raises rather than skipping fields. A line identical to one
already read (an acquisition that retried) is skipped with a warning; a line
naming an accepted field with another object file raises, naming both lines.
A field whose rows repeat another row exactly, or that holds a `label_id`
twice (an object file appended twice), is added with a warning, as
`check_tables` warns.

A field with no objects is either an empty object file or an empty
`objects_file` entry. It still counts as acquisition effort. An
`objects_file` that names a missing file raises an error; it is never read as
an empty field. `objects_file` is a path relative to the watched folder: an
absolute path, a `..` that leaves the folder or a symbolic link resolving
outside it raises before the file is read, naming the line, so a typo such as
`../old_run/field.csv` cannot feed another run's field into this acquisition;
`LiveFolder(folder, session, outside_files=True)` is the explicit opt-in of an
acquisition that writes such paths on purpose (#360).

`watch()` checks its controls before reading any field: `interval` a finite
number of seconds above 0, `timeout` `None` or a finite number of at least 0,
`max_fovs` `None` or an integer of at least 0 (`0` adds no field); a boolean is
none of them. An invalid control never consumes a field.

Metadata are read as text by default, so an identifier such as `001` keeps
its leading zeros. Pass `metadata_dtypes=` to cast a column to another type.

### Tables in memory: `LiveTables`

When features are computed live and never written to disk, pass the two
growing tables instead:

```python
from morphocoverage.workflows import LiveTables, live_session

live = LiveTables(live_session(setup))
# after each field's features are computed and appended to both tables:
for update in live.update(objects, fovs):
    print(update.summary())
```

Each call reads only the rows appended since the previous call. As on disk,
the FOV row signals that a field is complete:

- **Order.** A field's objects must be appended before its FOV row, or in the
  same call. Objects that arrive before their FOV row wait in a buffer
  (`pending_objects`).
- **Late objects.** An object row for a field that has already been added
  raises an error. Accepting it would change a field the rules have already
  judged.
- **Growth only.** The tables may only grow. Removing rows that have already
  been read raises an error, and so does changing a value the session uses in
  a row of a field already added: the rules have judged that field, so the
  change would be ignored. The error names the field. Put the value back, or
  start a new session on the corrected tables. To keep each call fast, only
  the last 5 million values read are compared (100,000 rows of 50 columns);
  an earlier change is not noticed. The objects of a field still waiting for
  its FOV row, or refused with an error, may be corrected in place.

`key` names the columns that link an object row to its field. By default it
is the field identity, resolved with the validator's own resolvers: the
session's group columns, then the MorphoBricks condition, repeat and, when it
holds values, `technical_repeat` present in both tables, then the FOV column,
so well `B02` of two repeats is two fields even when `group_cols` pool the
repeats. It is resolved once the FOV table has a row, so objects appended
before the first FOV row wait without fixing it. A key that names two fields
is refused before any field of the update is added: a FOV-table group column
the key leaves out holding two values for one key (file names that restart in
each well, with no well column in the key), or a key twice. A key column holding numbers in one table and text in the other
(`1` against `"1"`) raises an error, because those values never match. Objects
still waiting for their FOV row are counted in each update's summary.

**A field that fails is retried, never skipped** (both sources). A source
moves past a field only once the session has accepted it. If a field raises
(an infinite value, a missing file), the updates so far are kept, and the next
poll or update raises on the same field again. No later field is added past it,
so acquisition effort is never under-counted.

## File format and chunks

The question: for the live folder, is CSV the right format, and must a field
be split into chunks?

**The chunk is the field.** Every object of a field enters the analysis
together (AGENTS.md section 3), so the field is also the natural unit of
writing and reading. One growing object table would be a poor alternative, for
three reasons:

- it gives no signal that a field is complete;
- it can be read while half written;
- it must be read again, or tailed, as it grows. Reading a 300-field table of
  60 features (49 MB) again takes about 0.8 s, and that time grows with every
  field.

With one file per field, each read stays the size of one field. The read
times below were measured in this container with `pandas.read_csv`:

| One field | CSV read |
| --- | --- |
| 300 objects x 60 features | about 5 ms |
| 3,000 objects x 60 features | about 36 ms |
| 3,000 objects x 400 features (embedding-sized) | about 190 ms |

All of these fit comfortably in the seconds between fields, so no chunking
within a field is needed.

**CSV is enough.** It is what the feature extractors write, it needs no new
dependency, and you can open it by hand. A binary format such as Parquet
(which needs `pyarrow`, not a dependency) pays off only for very wide rows:

- `write_fov(..., suffix=".parquet")` writes Parquet, and
  `LiveFolder(..., reader=pandas.read_parquet)` reads it;
- `suffix=".csv.gz"` writes compressed CSV.

In memory, `LiveTables` reads nothing from disk, so the format question does
not arise there.

## Run time

In the live runs, one field took about 1 ms to read and a few milliseconds to
decide.
