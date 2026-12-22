- **Two different stains are no longer compared when the channel order differs between images**
  (#776). `planes_as_features(..., axes=("c",))` made one feature per channel number, so with DNA
  as channel 0 in the control and actin as channel 0 in a drug condition, `mean_c0` compared DNA
  with actin without a word. Features can now be split by the channel's name,
  `axes=("channel_id",)` (`mean_DNA`, `mean_ACTIN`), and a split by `c` is refused when the
  table's `channel_id` shows that one number is several channels. The message for a field with
  several channels advises `channel_id` when every row has it. Tables with one channel order, or
  without `channel_id`, give the same result as before.
