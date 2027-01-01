- A report with a few worker processes (`n_jobs` 2 to 4) draws its page faster: while the
  program itself only waits for the UMAP maps and the figures, one more worker takes its place,
  so the number of processes at work stays the one asked for. Every coordinate, figure and file
  is the same as before.
