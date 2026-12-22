- **Tables that carry `condition_id` no longer have experiment design guessed from condition names**
  (#633). The scan no longer calls two conditions "reagents of one target" because their names
  look alike (`siA#1`, `siA#2`). The guided session with several controls no longer proposes the
  conditions of each control, a parent, or treatment keys from the names: it asks, and takes the
  treatment keys from the experiment description when there is one. Tables without `condition_id`
  keep the same proposals, still to be confirmed. No statistic changes.
