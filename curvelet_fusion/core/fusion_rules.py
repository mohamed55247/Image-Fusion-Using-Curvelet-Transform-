"""Coefficient fusion rules operating on curvelet coefficient sets.

Notation: ``a`` and ``b`` are corresponding coefficient arrays (same scale,
direction, wedge and shape) of source images A and B; ``F`` is the fused band.

Low-frequency band (scale 0, one band)
    average   :  F = (a + b) / 2
    max_abs   :  F = a if |a| >= |b| else b

High-frequency bands (scales >= 1, directional)
    max_abs      :  F = a if |a| >= |b| else b
    local_energy :  E_a = mean_{N x N window}( |a|^2 ),  E_b likewise,
                    F = a if E_a >= E_b else b

Choosing by *local energy* instead of by single coefficients makes the decision
region-based: an isolated noise spike cannot win by itself, and neighbouring
coefficients (which describe the same edge) are taken from the same source.
The window is applied on each band's own coefficient grid with periodic
(wrap-around) borders, which matches the periodic nature of the FFT-based
transform.  Ties go to image A (deterministic).

Coefficients are complex in the "real" UDCT, so ``|.|`` is the complex modulus.
Both rules always pick one *original* coefficient, never mixing amplitudes, so
the structure and dimensions of every band are preserved exactly.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import uniform_filter

from .curvelet_types import BandIndex, CurveletCoefficients

LOW_RULES = ("average", "max_abs")
HIGH_RULES = ("max_abs", "local_energy")

RULE_LABELS = {
    "average": "Average",
    "max_abs": "Maximum absolute value",
    "local_energy": "Local energy (region-based)",
}


@dataclass(frozen=True)
class FusionRules:
    low: str = "average"
    high: str = "max_abs"
    window: int = 3          # odd window size used by 'local_energy'

    def __post_init__(self) -> None:
        if self.low not in LOW_RULES:
            raise ValueError(f"low rule must be one of {LOW_RULES}, got {self.low!r}")
        if self.high not in HIGH_RULES:
            raise ValueError(f"high rule must be one of {HIGH_RULES}, got {self.high!r}")
        if not isinstance(self.window, (int, np.integer)) or self.window < 1 or self.window % 2 == 0:
            raise ValueError(f"window must be an odd integer >= 1, got {self.window!r}")

    @property
    def label(self) -> str:
        high = f"local energy {self.window}x{self.window}" if self.high == "local_energy" else "max-abs"
        low = "average" if self.low == "average" else "max-abs"
        return f"low: {low} | high: {high}"


# ------------------------------------------------------------- primitives
def local_energy(band: np.ndarray, window: int) -> np.ndarray:
    """Mean of ``|c|^2`` over a ``window x window`` neighbourhood (periodic borders).

    The window is shrunk (keeping it odd) if it would exceed the band's smaller side.
    """
    w = int(window)
    limit = min(band.shape)
    if w > limit:
        w = limit if limit % 2 == 1 else limit - 1
    w = max(w, 1)
    return uniform_filter(np.abs(band) ** 2, size=w, mode="wrap")


def choose_a_max_abs(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Boolean mask, True where source A's coefficient is selected (|a| >= |b|)."""
    return np.abs(a) >= np.abs(b)


def choose_a_local_energy(a: np.ndarray, b: np.ndarray, window: int) -> np.ndarray:
    """Boolean mask, True where A has the larger local energy."""
    return local_energy(a, window) >= local_energy(b, window)


def selection_mask(a: np.ndarray, b: np.ndarray, rule: str, window: int = 3) -> np.ndarray | None:
    """Mask of where A is chosen for a selection rule; ``None`` for 'average'."""
    if rule == "average":
        return None
    if rule == "max_abs":
        return choose_a_max_abs(a, b)
    if rule == "local_energy":
        return choose_a_local_energy(a, b, window)
    raise ValueError(f"unknown rule {rule!r}")


def fuse_band(a: np.ndarray, b: np.ndarray, rule: str, window: int = 3) -> np.ndarray:
    """Fuse one pair of coefficient arrays with the named rule."""
    if a.shape != b.shape:
        raise ValueError(f"band shapes differ: {a.shape} vs {b.shape}")
    if rule == "average":
        return 0.5 * (a + b)
    mask = selection_mask(a, b, rule, window)
    return np.where(mask, a, b)


def fuse_coefficients(
    coeffs_a: CurveletCoefficients, coeffs_b: CurveletCoefficients, rules: FusionRules
) -> CurveletCoefficients:
    """Fuse two compatible decompositions band by band.

    Scale 0 uses ``rules.low``; every other scale uses ``rules.high``.  The
    result has exactly the structure of the inputs, so it can be passed straight
    to the backend's inverse transform.
    """

    def per_band(idx: BandIndex, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        rule = rules.low if idx.scale == 0 else rules.high
        return fuse_band(a, b, rule, rules.window)

    return coeffs_a.map_bands(per_band, coeffs_b)
