- **The example notebook installs one commit on Colab.** It cloned and installed whatever
  `main` held, so a saved notebook could run another version than the one it was written for.
  It now installs the commit named in its first cell, in place of any other version, stops when
  a step fails, takes the example data from the same commit, and prints that commit (#641). Its
  text no longer says that a table with the former column name `repeat` is read.
- **`main` is checked after every merge** (#638): `tests.yml` runs the checks and tests of a
  pull request on each push to `main` too. The whole suite stays weekly and on demand.
- **`tools/compare_entry_outputs.py diff` refuses runs it cannot compare** (#689): of two
  environments (Python, platform, installed distributions), or whose output files are no longer
  those their record holds. A run now records its platform; an earlier record must be made again.
