- **A stopping rule on the covariance of a wide feature table no longer runs out of memory** (#423).
  `FOVBootstrapStrategy` with the covariance, eigenspectrum or subspace summary held one matrix of
  columns x columns for every cell at once: 9,000 cells with 384 embedding columns needed 9.9 GiB
  and stopped with an error. The matrices are now added up in blocks. The numbers are identical.
- **`optimise` no longer stops when a condition has cells in only one or two of its fields** (#429).
  With a fingerprint on a wide feature table (more columns than a fifth of the cells of a typical
  group) and, for example, a toxic drug, a replay could start on fields without a cell and ended
  with an `IndexError`. That condition is now not judged on this fingerprint, as a condition with
  too few cells already was; every other condition is judged as before.
