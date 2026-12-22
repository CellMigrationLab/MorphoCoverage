- **A stopping rule on the covariance of a wide feature table no longer runs out of memory** (#423).
  `FOVBootstrapStrategy` with the covariance, eigenspectrum or subspace summary held one matrix of
  columns x columns for every cell at once: 9,000 cells with 384 embedding columns needed 9.9 GiB
  and stopped with an error. The matrices are now added up in blocks. The numbers are identical.
- **`optimise` no longer stops when a condition has cells in only one or two of its fields** (#429).
  With a fingerprint on a wide feature table (more columns than a fifth of the cells of a typical
  group) and, for example, a toxic drug, a replay could start on fields without a cell and ended
  with an `IndexError`. That condition is now not judged on this fingerprint, as a condition with
  too few cells already was; every other condition is judged as before.
- **A cell plan made on samples named by real dates can be used** (#432). With a sample column of
  dates (not text), `plan_objects_to_average` gave a plan that `PlannedObjectCountStrategy` could
  not use ("Timestamp is not JSON serializable"). The plan's settings now record a date as its text
  and its type. Plans on text or numbers are recorded as before, with the same config id.
- **A live session no longer loses a field whose stage position or acquisition order had to be
  corrected** (#464). With text, True or an infinite value in a stage column, the error came after
  the field was already in the session: the corrected field was then ignored (`LiveTables`) or
  refused on every poll as already added (`LiveFolder`). The field is now refused before it is
  added, and the corrected one is counted. A stage value True after other fields, until now read
  as the position 1, is refused too.
- **A live folder reads a note of several lines** (#466). `write_fov` writes a value holding a line
  break as one quoted record, but the reader took each line for a field and every poll then
  failed. The record is now read as written, and the default file name counts fields, not lines.
  `write_fov` always writes the manifest as UTF-8, the encoding the reader reads.
- **`LiveTables` refuses a changed value of a field already judged** (#465). A row corrected after
  its field was added was ignored without a word, and the decision stayed on the old value. The
  update now stops with an error naming the field, the row and the column; put the value back, or
  start a new session on the corrected tables. Only columns the session uses count, and only the
  last 5 million values read are compared, so an update stays fast. The objects of a field that was
  refused (for example for an infinite value) can now be corrected in place.
