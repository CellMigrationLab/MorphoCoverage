- **A group's rule is applied to the values it was fitted on.** With `normalize="control_mean"`, or when each experiment
  has its own control, a rule reads values divided by their control's mean, but "What to do next" and "Plan the next
  experiment" applied it to the values as given: the share of cells and of fields they declared, and the code that labels
  the cells, could be anything from none to all of them. They now divide the values first, also in the code shown; a cell
  whose repeat has no control is unknown. Rules on the values as given are unchanged.
- **A group that every field holds gets a plain sentence, not code that stops.** "Plan the next experiment" gave
  `fov_incidence=1.0`, which `RareTarget` refuses; it now says that there is nothing to plan for that group.
