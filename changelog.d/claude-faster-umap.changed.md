- **Above 200,000 observations, the PCA and the UMAP of the page show the same sample**, and the page
  says so. It holds the same share of each condition, but at least 1,000 observations of each, or all
  it has (fewer with more than 100 conditions; the page says how many). The PCA is still calculated on
  every observation. Smaller datasets do not change. `embed` and `embedding_plots` with a smaller
  `max_points` keep small conditions in the same way, so their UMAP can show other observations.
