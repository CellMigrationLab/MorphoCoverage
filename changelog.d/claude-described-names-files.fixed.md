- **Names, files and tables that could be mixed up are kept apart.** No statistic changes, but **the identity of a table changes when it has a column of objects that are not all text** (pandas `object` dtype holding numbers, True/False, dates or a mix), as each value is now read with its type. `html_report` then refuses a result `report()` returned under an older version, as if its tables had changed: run `report()` again. Tables with only text and plain number columns keep their identity.
  - `find_populations` on a table whose row labels repeat (tables joined without `ignore_index`)
    counted a cell once for every row of its label; each cell now counts once (#480).
  - The Python rule of a group of cells writes its thresholds in full, so it picks the very cells
    the report counted; with 6 digits it could pick others on large or close values (#342).
  - Two feature tables or features whose names make one file name (`A B` and `A_B`, `Area` and
    `area`) now write two files each, and characters that Windows refuses are replaced (#478, #356).
  - `html_report` refuses feature tables other than those the report was run on, as it already did
    for the observation and FOV tables (#359).
  - The fields to open for a group no longer merge field `1` with field `"1"` (#338).
  - A rare label that is neither 0 nor 1 is refused also when another label is missing (#344).
  - `embed` and `distribution_contrast` refuse `features="area"`, which they read letter by
    letter; pass `["area"]` (#222).
