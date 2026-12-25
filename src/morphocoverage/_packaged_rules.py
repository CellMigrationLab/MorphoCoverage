"""The packaged stopping rules and transforms as plain values and back: how a file names a rule.

One form for the sampling plan (``workflows.sampling_plan``, JSON) and the settings
(``_stopping_settings``, TOML): a component is its class name and its settings, the fields of
its dataclass; a component inside another one (a transform) is ``{type, settings}``.

Shared-private: used by ``workflows.sampling_plan`` and ``_stopping_settings``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from typing import Any

import numpy as np

from . import strategies, transforms

# Every component that a file may name: not the base class, whose parts its fields do not hold.
PACKAGED = {
    name: getattr(module, name) for module in (strategies, transforms) for name in module.__all__
}
del PACKAGED["SamplingStrategy"]
RULES = {
    name: kind
    for name, kind in PACKAGED.items()
    if isinstance(kind, type) and issubclass(kind, strategies.SamplingStrategy)
}


def settings_of(component: Any) -> dict[str, Any]:
    """A packaged rule's or transform's settings: its dataclass fields, as JSON values."""
    if isinstance(component, transforms.Chain):
        return {"transforms": [saved(step) for step in component.transforms]}
    if not is_dataclass(component):
        return {}
    return {f.name: saved(getattr(component, f.name)) for f in fields(component) if f.init}


def saved(value: Any) -> Any:
    """``value`` as JSON holds it: a packaged component as its class and settings."""
    if PACKAGED.get(type(value).__name__) is type(value):
        return {"type": type(value).__name__, "settings": settings_of(value)}
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {str(key): saved(item) for key, item in value.items()}
    if isinstance(value, tuple | list):
        return [saved(item) for item in value]
    if value is None or isinstance(value, str | bool | int | float):
        return value
    raise TypeError(
        f"{type(value).__name__} cannot be saved in a sampling plan: only the packaged rules "
        "(morphocoverage.strategies) and their settings can"
    )


def loaded(value: Any) -> Any:
    """``saved`` undone: lists are tuples, as the packaged components hold them."""
    if isinstance(value, dict):
        if set(value) == {"type", "settings"} and value["type"] in PACKAGED:
            settings = {name: loaded(item) for name, item in value["settings"].items()}
            return PACKAGED[value["type"]](**settings)
        return {key: loaded(item) for key, item in value.items()}
    if isinstance(value, list):
        return tuple(loaded(item) for item in value)
    return value


__all__ = ["PACKAGED", "RULES", "loaded", "saved", "settings_of"]
