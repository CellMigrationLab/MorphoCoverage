"""Simulated searches whose best setting is known (PLAN.md, section 2).

``Dataset`` draws one experiment's cells once: a hidden biology of ``BIOLOGY`` dimensions, the
brightness and the cell density around each cell. ``features(setting)`` is what one extraction
setting measures on those same cells, and ``truth(setting)`` how well an ideal reader could
separate each condition from the control on the biology it carries. A setting is six numbers
between 0 and 1: the scale (which biology is seen), the threshold (how noisy), how much
brightness and how much density leak in, and two that change nothing.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.stats import norm

BIOLOGY = 8
PARAMETERS = ("scale", "threshold", "brightness", "density", "idle_a", "idle_b")
# Between-field, between-well and between-repeat SDs of the biology, in cell SDs.
FIELD, WELL, REPEAT = 0.3, 0.2, 0.5


@dataclass(frozen=True)
class Design:
    """One experiment: its size, its effects (one a condition, in cell SDs) and its traps."""

    kind: str = "named"  # or "embedding"
    dims: int = 30
    effects: tuple[float, ...] = (0.8, 1.2, 1.6)
    repeats: int = 3
    wells: int = 1
    fields: int = 6
    cells: int = 40
    repeat_shift: float = REPEAT
    plate_shift: float = 0.0
    brightness_wells: float = 0.2
    density_effect: float = 0.0
    cell_loss: float = 0.0
    responders: float = 1.0
    new_wells: int = 0  # another draw of wells, fields and cells of the same experiment
    new_repeats: int = 0  # another draw of its repeats


CLEAN = Design()
NULL = replace(CLEAN, effects=(0.0, 0.0, 0.0))
SCENARIOS = {
    "clean": CLEAN,
    "null": NULL,
    "batch": replace(NULL, repeat_shift=4 * REPEAT),
    "split": replace(NULL, plate_shift=1.5),
    "brightness": replace(CLEAN, brightness_wells=1.5),
    "density": replace(CLEAN, density_effect=1.0),
    "cell loss": replace(CLEAN, cell_loss=0.8),
    "hard one": replace(CLEAN, effects=(0.8, 3.0, 3.0, 3.0, 3.0)),
    "subgroup": replace(CLEAN, effects=(2.4, 3.0, 3.6), responders=0.25),
}


def of_kind(design: Design, kind: str) -> Design:
    """``design`` measured by named features (30) or by an embedding (128 dimensions)."""
    return replace(design, kind=kind, dims=30 if kind == "named" else 128)


@dataclass(frozen=True)
class Table:
    """One trial's cells: ``values``, each cell's ``condition`` (0 the control), ``repeat``,
    ``field`` and ``well`` (numbers unique in the experiment)."""

    values: np.ndarray
    condition: np.ndarray
    repeat: np.ndarray
    field: np.ndarray
    well: np.ndarray

    def rows(self, kept: np.ndarray) -> Table:
        """The cells ``kept``."""
        return Table(*(getattr(self, name)[kept] for name in self.__dataclass_fields__))


class Dataset:
    """One simulated experiment (see the module), reproducible from ``seed``."""

    def __init__(self, design: Design, seed: int) -> None:
        self.design, self.seed = design, seed
        fixed = np.random.default_rng([seed, 1])
        between = np.random.default_rng([seed, 4, design.new_repeats])
        rng = np.random.default_rng([seed, 2, design.new_wells])
        d = design
        conditions = len(d.effects) + 1
        shape = (conditions, d.repeats, d.wells, d.fields)
        grid = np.stack(np.meshgrid(*map(np.arange, shape), indexing="ij"), -1).reshape(-1, 4)
        condition, repeat, well, _ = grid.T
        # Each condition acts on the hidden biology in its own sparse direction.
        direction = fixed.normal(size=(conditions, BIOLOGY)) * (
            fixed.random((conditions, BIOLOGY)) < 0.4
        )
        direction[np.arange(conditions), fixed.integers(BIOLOGY, size=conditions)] += 1.0
        direction /= np.linalg.norm(direction, axis=1, keepdims=True)
        self.shift = direction * np.array([0.0, *d.effects])[:, None]
        response = 1 + 0.2 * between.normal(size=(conditions, d.repeats, 1))
        well_code = (condition * d.repeats + repeat) * d.wells + well
        n_wells = well_code.max() + 1
        field_biology = (
            d.repeat_shift * between.normal(size=(d.repeats, BIOLOGY))[repeat]
            + d.plate_shift
            * between.normal(size=(conditions, d.repeats, BIOLOGY))[condition, repeat]
            + WELL * rng.normal(size=(n_wells, BIOLOGY))[well_code]
            + FIELD * rng.normal(size=(len(grid), BIOLOGY))
        )
        repeat_bright = d.repeat_shift * between.normal(size=d.repeats)[repeat]
        field_bright = (
            repeat_bright
            + d.brightness_wells * rng.normal(size=n_wells)[well_code]
            + 0.3 * rng.normal(size=len(grid))
        )
        # A condition that lowers the density by one unit halves its cells a field.
        density = 0.5 * rng.normal(size=len(grid)) - d.density_effect * (condition > 0)
        counts = np.maximum(4, rng.poisson(d.cells * 0.5 ** (d.density_effect * (condition > 0))))
        self.field = np.repeat(np.arange(len(grid)), counts)
        self.condition, self.repeat = condition[self.field], repeat[self.field]
        self.well = well_code[self.field]
        n = len(self.field)
        responds = rng.random(n) < d.responders
        moved = (self.shift[:, None] * response)[self.condition, self.repeat]
        self.biology = (
            rng.normal(size=(n, BIOLOGY)) + field_biology[self.field] + moved * responds[:, None]
        )
        self.bright = field_bright[self.field] + 0.3 * rng.normal(size=n)
        self.density = density[self.field] + 0.3 * rng.normal(size=n)
        self.noise = rng.normal(size=(n, d.dims))
        self._layout(np.random.default_rng([seed, 5]))

    def _layout(self, rng: np.random.Generator) -> None:
        """How the hidden numbers reach the features: loadings, unequal noise, units."""
        d = self.design
        loadings = rng.normal(size=(BIOLOGY + 2, d.dims))
        self.loadings = 3.0 * loadings / np.linalg.norm(loadings, axis=1, keepdims=True)
        self.centres = rng.permutation(np.linspace(0.1, 0.9, BIOLOGY))
        self.spread = np.ones(d.dims)
        if d.kind == "embedding":
            spectrum = np.arange(1, d.dims + 1) ** -0.7
            self.spread = 2.0 * np.sqrt(spectrum / spectrum.mean())
            self.basis = np.linalg.qr(rng.normal(size=(d.dims, d.dims)))[0]
        self.units = np.exp(rng.normal(0, 2, size=d.dims))
        self.skewed = rng.random(d.dims) < 1 / 3

    def _gains(self, setting: np.ndarray) -> tuple[np.ndarray, float, float, float]:
        """The gain of each biology dimension, of brightness and of density, and the noise."""
        scale, threshold, bright, density = setting[:4]
        gain = np.exp(-(((scale - self.centres) / 0.3) ** 2))
        return gain, 1.2 * bright, 1.2 * density, 0.6 + 4.0 * (threshold - 0.35) ** 2

    def _carried(self, setting: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """What each hidden number (biology, brightness, density) adds to each feature, and the
        variance of each feature's own noise."""
        gain, bright, density, noise = self._gains(setting)
        return np.array([*gain, bright, density])[:, None] * self.loadings, (
            noise * self.spread
        ) ** 2

    def truth(
        self, setting: np.ndarray, other: tuple[Dataset, np.ndarray] | None = None
    ) -> np.ndarray:
        """Per condition, ``2 Phi(D / 2) - 1`` on biology alone, D the Mahalanobis distance of the
        shift given everything that varies within a condition and a repeat; with ``other`` (the
        same cells measured by a second table, and its setting), of both tables together."""
        d = self.design
        carried, noise = self._carried(setting)
        if other is not None:
            second = other[0]._carried(other[1])
            carried, noise = np.hstack([carried, second[0]]), np.append(noise, second[1])
        hidden = [1 + FIELD**2 + WELL**2] * BIOLOGY + [d.brightness_wells**2 + 0.18, 0.25 + 0.09]
        variance = carried.T @ (np.array(hidden)[:, None] * carried) + np.diag(noise)
        moved = self.shift[1:] @ carried[:BIOLOGY]
        distance = np.sqrt(np.einsum("ij,ij->i", moved, np.linalg.solve(variance, moved.T).T))
        return 2 * norm.cdf(distance / 2) - 1

    def features(self, setting: np.ndarray) -> Table:
        """The cells as ``setting`` measures them (see the module)."""
        d = self.design
        rng = np.random.default_rng([self.seed, 3, *(np.asarray(setting) * 1e6).astype(int)])
        gain, bright, density, noise = self._gains(setting)
        hidden = np.column_stack(
            [self.biology * gain, bright * self.bright, density * self.density]
        )
        own = rng.normal(size=self.noise.shape)
        values = hidden @ self.loadings + noise * self.spread * (self.noise + own) / np.sqrt(2)
        if d.kind == "embedding":
            # A network has its own axes and its own overall scale.
            values = values @ self.basis * np.exp(0.5 * rng.normal())
        else:
            values = np.where(self.skewed, np.exp(values / 3), values) * self.units
        table = Table(values, self.condition, self.repeat, self.field, self.well)
        if d.cell_loss:
            kept = rng.random(len(values)) > rng.uniform(0, d.cell_loss)
            # A field never loses its last cells: every trial scores the same fields.
            first = np.unique(self.field, return_index=True)[1]
            kept[np.concatenate([first, first + 1])] = True
            table = table.rows(kept)
        return table


def settings(n: int, rng: np.random.Generator) -> np.ndarray:
    """``n`` settings drawn at random."""
    return rng.random((n, len(PARAMETERS)))
