- **Worker processes leave the caller's environment alone** (#662). The one-thread settings of
  the workers stayed in the caller's `os.environ` while a pool was open, where other threads
  and the programs they launch read them; they are now there only while the worker server starts
  (on Windows, which has no server, until the last open pool closes). The settings include
  `NUMEXPR_NUM_THREADS`.
- **`n_jobs=-1` means the CPUs this process may run on** (#662), not every CPU of the machine:
  a cluster job given 4 of 64 CPUs starts 4 workers. Results do not depend on `n_jobs`.
- **Only the warnings said elsewhere are silenced** (#658). The design scan ignored every
  `UserWarning` raised while it checked the tables, a library's among them, and a Setup remade
  for one observation per field ignored every warning. Each now leaves out only this package's own
  warning that the user already sees. `check_tables` reported any other warning raised while it
  validated, a library's too, as planes counted as fields; it now passes it on as a warning.
- **An input file replaced between its check and its opening is refused before it is read**, and
  one that grows as soon as it passes its size, instead of after it was read whole (#729).
