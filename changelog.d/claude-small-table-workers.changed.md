- A report on a small table (fewer than 10,000 values, a field counting as 100) runs in one process
  on every computer, not only on Windows: starting others took longer than they saved. The results
  are the same for any number of processes, and `n_jobs` is still used as given.
