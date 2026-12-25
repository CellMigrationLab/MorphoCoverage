- The guided session no longer lists positions, identifiers and other columns that are no biology among
  the features, as `features = "all"` leaves them out. It names every one; type a name to assess it.
- A column is taken for a position only when its name says so (`center_x`, `bounding_box_minimum_y`).
  `features = "all"` tests `velocity_x`, `displacement_x` and `number` again, and the report names every
  column left out.
- A sentence that stands under every feature figure of the report page is said once, above the figures.
  The text to paste as a figure legend and the PDF figures stay whole.
- A column named `repeat` is refused in one place, with the other misspelt column names, and the check
  gives it the code `column_misspelt` (before `former_repeat_column`). The message is slightly different.
