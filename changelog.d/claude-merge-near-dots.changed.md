- **Maps of large datasets show every observation.** The UMAP is now made on every observation up
  to 200,000, not on a sample of 5,000. The UMAP of a dataset above 5,000 observations therefore
  looks different from before, and takes longer (about a minute for 50,000, a quarter of an hour for 180,000). The groups and the
  tests do not change.
- **On a map of more than 5,000 observations, those of one condition closer than a dot are drawn as
  one dot**, larger the more it holds. Zooming in separates them. Counts, selections and files
  read the observations, not the dots. The maps' data are also stored compressed, so the page is
  smaller; it needs a browser of 2023 or later.
- **The guided session's estimate of the run time counts the observations.**
