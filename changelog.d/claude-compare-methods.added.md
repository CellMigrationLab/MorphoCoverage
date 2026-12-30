- "Do the conditions look different overall?" shows the sets of features (the named features, each image
  model, all together) side by side, and a tab ranks them by two questions, is each condition like itself and are the
  conditions different from each other, then by both together (`figures/method_scores.csv`).
- `score_parameter_trial(method="neighbour_all")`: the neighbours of each condition among all of them.
- `score_parameter_trial(method="both")`: one score for a parameter search, from how much each condition is like
  itself and how far apart the conditions are.
- `score_parameter_trial(method="distance")`: how far apart the conditions are, in SD along the direction the
  other repeats show. It keeps rising when the neighbour score has reached 1.
- `Setup(table_models=...)`: tables made by one model with other settings share the weight of one model
  in "Combined", and the report says so. Read from a MorphoFeature run that holds several versions.
- "Each embedding against the control" can be enlarged and shown in clustered order: the embeddings and
  channels that place the same observations close together stand side by side.
