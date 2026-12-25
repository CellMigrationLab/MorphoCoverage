# A golden fiberfeatures output

`cells/` holds what `fiberfeatures run` (processor only, CSV) wrote for 18 drawn images, none
from a microscope: two conditions, three biological repeats, three fields each and one to three
square cells of one side per field, with no cell in `ctrl/rep2/f2` and a failing all-NaN image at
`treated/rep3/f2`. Only the tables the test reads are kept, each with the columns this repository
already names, beside `provenance.json`; the script that draws the images and makes them is kept
with the maintainers' test kit (`work/fiberfeatures-example/make_exports.py`), not here.
