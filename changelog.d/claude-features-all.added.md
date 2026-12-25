- `features = "all"` in the settings file names every explainable feature of a feature output's object
  set; the output records the full list of names. The tests and the correction for many tests are
  unchanged. A feature name that is not there is refused with the closest names.
- With `features = "all"`, or a typed list of every feature, a feature with no value for more than 1% of
  the observations is left out of the maps, the populations and the whole-table tests, and the
  observations stay (the rule of features taken whole). It keeps its own test.
