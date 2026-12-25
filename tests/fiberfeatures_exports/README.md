# A golden fiberfeatures output

**Do not edit these files by hand.** `cells/` holds the four tables and the run record that
`fiberfeatures run` wrote (cellular mode, processor only, CSV) for drawn images, none from a
microscope, beside a `provenance.json` with the fiberfeatures commit and version and the
installed packages. The one change: the temporary folder's path in the record reads `<run>`.
The record also lists `settings_used.toml`, which is not kept.

[`make_exports.py`](make_exports.py) draws the images and runs the two command lines; it is not
run by the test suite. Two conditions, three biological repeats, three fields each, one to three
square cells per field, all of one side within a field (`SIDES`): `ctrl/rep2/f2` holds no cell
and no fibre, and `treated/rep3/f2` is all NaN, so its measurement fails. In an environment
holding fiberfeatures' pinned dependencies:

    python -I <MorphoCoverage>/tests/fiberfeatures_exports/make_exports.py \
        --fiberfeatures <clean fiberfeatures checkout> \
        --out <MorphoCoverage>/tests/fiberfeatures_exports

Re-make it, in a reviewed pull request, when fiberfeatures' tables change.
