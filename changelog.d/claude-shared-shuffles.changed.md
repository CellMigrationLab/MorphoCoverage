- **The feature screen draws the shuffles of a condition once, for the features tested together**, not
  anew for each feature. With 30,000 cells and 36 features, a report takes about half the time on one
  core. Nothing gets faster for a balanced test (repeats with unequal numbers of cells), nor for a
  feature with missing values of its own. The test is the same. Its p values change a little, as with
  another seed, so a feature close to p = 0.05 can change sides. The tests across biological repeats,
  the balanced tests and d do not change.
