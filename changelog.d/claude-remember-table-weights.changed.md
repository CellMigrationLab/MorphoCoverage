- **Reports with a wide feature table are faster:** the weight of each table in the combined space is computed
  once for the same values instead of once per map, grouping and separation score. It is kept under a digest
  of the values, so a table changed in place is weighed again. Every result is the same.
