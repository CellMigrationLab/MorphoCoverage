"""Where a phenotype is rarest, for "How should I plan the next experiment?" (private;
``_html_plan``): the share of fields that hold it in the condition where it is hardest to find,
which both the number of fields (``optimise``) and the live stop are planned on."""

from __future__ import annotations

from typing import Any, NamedTuple

import pandas as pd

from .._identity import typed_frame, typed_labels
from .._wording import listing
from ..data_check import validate_input_tables
from ..sampling_unit._text_bank import section
from ._feature_space import table_columns
from ._pairing import paired_inputs

TEXT = section("next_time").rarest


class _Rarest(NamedTuple):
    """Where a phenotype is planned: the share of fields holding it in the condition where it
    is rarest among those that show it, and the conditions no field of which shows it."""

    incidence: float
    condition: str
    absent: tuple[str, ...]

    def words(self) -> tuple[str, str]:
        """What follows "rarest" and the condition's name when other conditions never show it:
        nothing is planned for those (#343); both empty when every condition shows it."""
        if not self.absent:
            return "", ""
        unseen = listing(list(self.absent), 4)
        return TEXT["among"], TEXT["unseen"].format(names=unseen)

    def everywhere(self, name: str) -> str:
        """Why there is nothing to plan when every field of those conditions holds ``name``: a
        ``RareTarget`` needs a share below 1 (written with 4 decimals); empty otherwise."""
        if round(self.incidence, 4) < 1:
            return ""
        said = TEXT["nothing, some" if self.absent else "nothing"]
        return said.format(name=name, unseen=self.words()[1])


def _incidence(
    result: Any, objects: pd.DataFrame, fovs: pd.DataFrame, labelled: pd.Series
) -> _Rarest | None:
    """The share of fields holding at least one labelled observation in the condition where
    it is rarest among those that show it (the hardest well to find it in), that condition and
    the conditions that never show it; ``None`` when no field holds it. Every acquired field
    counts, a field without observations as one without it; a missing label is unknown (owner,
    2026-10-05), so a field whose observations all lack one was not looked at and is left out,
    as ``fov_clustering`` does."""
    # Validated by one column; an embedding-only report has no explainable one.
    columns = list(result.setup.columns) or table_columns(result.setup)
    data = validate_input_tables(
        objects, fovs=fovs, feature_cols=columns[:1], **result.setup.common
    )
    key = [c for c in data.fov_key if c in data.objects]
    if "condition" not in key:
        return None
    flags = labelled.reindex(data.objects.index)
    known = flags.notna().to_numpy()
    positive = known & (flags.where(flags.notna(), False).astype(bool)).to_numpy()
    observed = typed_frame(data.objects, key)  # field 1 is not field "1" (#420)
    held = pd.MultiIndex.from_frame(observed.loc[positive])
    unknown = pd.MultiIndex.from_frame(observed).difference(
        pd.MultiIndex.from_frame(observed.loc[known])
    )
    index = pd.MultiIndex.from_frame(typed_frame(data.fovs, key))
    fields = pd.DataFrame({"condition": typed_labels(data.fovs["condition"])})
    fields = fields.assign(_held=index.isin(held))[~index.isin(unknown)]
    by = fields.groupby("condition", sort=False)["_held"].mean()
    # Named by its ID, as everywhere on the page, never by its folder.
    named = paired_inputs(objects, fovs, result.setup).fovs["condition"]
    ids = dict(zip(typed_labels(fovs["condition"]), named, strict=True))
    by.index = [str(ids.get(c, c)) for c in by.index]
    absent = tuple(by.index[by == 0])
    by = by[by > 0]
    if by.empty:
        return None
    return _Rarest(float(by.min()), str(by.idxmin()), absent)
