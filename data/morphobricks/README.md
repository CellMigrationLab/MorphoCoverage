# MorphoBricks-shaped tables

Small tables as the other MorphoBricks tools write them, for MorphoCoverage's tests
(`tests/test_morphobricks_tables.py`, `tests/test_made_up_patches.py`).

- `fiberfeatures_patches.csv`: 96 grid patches of 6 images (3 per condition) from
  fiberfeatures' reference patch table, `data/experiment_001/reference/patches.csv` at
  fiberfeatures `87d18d0` (2026-10-01, MIT licence), with every metadata and patch column in
  the order fiberfeatures writes them and 5 of its about 110 features (`nematic_order`,
  `linearity_mean`, `entropy_mean`, `bundle_evidence_mean`,
  `pixel_category_network_fraction`), rounded to 6 decimals. One row is one patch; an image is
  one field (`image_file`); the folders had no repeat levels, so `biological_repeat` and
  `technical_repeat` are `single`. The `patch_*` columns say where each patch was cut, not what
  it shows.
- `made_up_patches.csv`, `made_up_fovs.csv` and `made_up_settings.toml`: **made-up values, no real
  image**, written by `make_made_up.py`. The patches have the columns of `fiberfeatures_patches.csv`.
  A patch is a square of the image, not a cell; the image is the field. The FOV table lists all 24
  images imaged, one of them without a patch, in 3 biological repeats of `made_up_control` and
  `made_up_treated`. `made_up_treated` was given a higher `nematic_order`; nothing else differs. It
  is an example of the whole route, run from the repository's folder; the report goes to
  `morphocoverage_output`, which git ignores:

  ```bash
  cd data/morphobricks
  ```

  ```bash
  morphocoverage run made_up_patches.csv --settings made_up_settings.toml --output ../../morphocoverage_output/made_up
  ```
