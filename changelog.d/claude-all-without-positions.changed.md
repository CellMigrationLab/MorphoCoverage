- `features = "all"` leaves out the columns that are no biology: positions, bounding box limits, identifiers,
  labels and the size of the image itself. The report says how many were left out. A feature you name is
  always tested. The tests and corrections are unchanged; with fewer features in them, the adjusted p
  values of `"all"` change.
- `morphocoverage check` says when a condition has fewer than 5 fields in a biological repeat, the least
  that "Did I sample enough?" needs. The guide has a section on choosing the main measurements first.
