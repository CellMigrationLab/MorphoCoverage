- **Repeated row labels no longer stop a report, or mix cells on its maps** (#480). With an
  observation table concatenated without `ignore_index`, `report` stopped ("cannot reindex on an
  axis with duplicate labels") once it found a group of cells; without one, the PCA and UMAP of each
  other feature table drew every observation once for each row sharing its label, coloured by the
  other rows' values (180 cells gave 1620 points). `report` and `html_report` now label the rows by
  position when labels repeat (`settings["rows_by_position"]`), as does the code the page gives.
  Nothing changes for a table whose labels are unique.
- **A field named by a date no longer stops the page** (#338). With a repeat column read as dates,
  `html_report` raised `TypeError` once a field was flagged; its code now writes the date as
  `pd.Timestamp(...)`.
