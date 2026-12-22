- Parameter-search scores: `max_over_trials_reference` with the `neighbour` score is faster (2.4
  times on a synthetic search with named wells, 1.2 times without), with identical results: the well
  names are joined without pandas, and the cells with a possible neighbour are counted (#807).
