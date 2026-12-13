"""Data structures shared by every Curvelet backend.

Nothing in this module performs a transform and nothing in it imports a UI
library, so it can be used from tests, scripts or Streamlit alike.

Coefficient layout
------------------
A 2-D curvelet decomposition is a nested structure::

    bands[scale][direction][wedge] -> 2-D complex ndarray

* ``scale`` 0 is the coarsest (low-pass) scale. It holds exactly one band.
* ``scale`` 1 .. S-1 are the band-pass scales, from coarse to fine.
* ``direction`` selects the dominant orientation axis (2 directions in 2-D:
  wedges whose normal is closer to the vertical or to the horizontal axis).
* ``wedge`` selects one angular sector inside that direction.  The number of
  wedges per direction doubles at every finer scale (parabolic scaling):
  ``wedges(s) = wedges_per_direction * 2**(s-1)``.

The structure is preserved verbatim so that the inverse transform can be
applied after the coefficients have been modified (e.g. fused).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterator

import numpy as np

Shape2D = tuple[int, int]


@dataclass(frozen=True)
class CurveletConfig:
    """User-facing transform parameters.

    Attributes
    ----------
    num_scales:
        Total number of scales *including* the low-pass scale (>= 2).
    wedges_per_direction:
        Angular wedges per direction at the coarsest band-pass scale: a multiple
        of 3 (3, 6, 9, ...).  Doubles at each finer scale.
    """

    num_scales: int = 4
    wedges_per_direction: int = 3

    def __post_init__(self) -> None:
        for name in ("num_scales", "wedges_per_direction"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
                raise ValueError(f"{name} must be an integer, got {value!r}")
        if self.num_scales < 2:
            raise ValueError("num_scales must be >= 2 (one low-pass + one band-pass scale)")
        if self.wedges_per_direction < 3 or self.wedges_per_direction % 3 != 0:
            # The UDCT decimation-ratio formula divides by 3 (Nguyen & Chauris, 2010); the
            # library rejects other values, so we fail early with a clear message.
            raise ValueError(
                "wedges_per_direction must be a multiple of 3 (3, 6, 9, 12, ...), "
                f"got {self.wedges_per_direction}"
            )

    def wedges_at_scale(self, scale: int) -> int:
        """Wedges per direction at ``scale`` (scale 0 has a single band)."""
        if not 0 <= scale < self.num_scales:
            raise IndexError(f"scale {scale} out of range 0..{self.num_scales - 1}")
        return 1 if scale == 0 else self.wedges_per_direction * 2 ** (scale - 1)

    def expected_band_count(self) -> int:
        """Total number of bands: 1 + sum over band-pass scales of 2 * wedges."""
        return 1 + sum(2 * self.wedges_at_scale(s) for s in range(1, self.num_scales))


@dataclass(frozen=True)
class BandIndex:
    """Address of one coefficient array inside :class:`CurveletCoefficients`."""

    scale: int
    direction: int
    wedge: int


@dataclass
class CurveletCoefficients:
    """A complete curvelet decomposition plus everything needed to invert it."""

    bands: list[list[list[np.ndarray]]]
    original_shape: Shape2D
    padded_shape: Shape2D
    config: CurveletConfig
    backend_key: str

    # ------------------------------------------------------------------ views
    @property
    def num_scales(self) -> int:
        return len(self.bands)

    def iter_bands(self) -> Iterator[tuple[BandIndex, np.ndarray]]:
        """Yield ``(BandIndex, array)`` for every band, coarse to fine."""
        for s, scale in enumerate(self.bands):
            for d, direction in enumerate(scale):
                for w, band in enumerate(direction):
                    yield BandIndex(s, d, w), band

    def band(self, index: BandIndex) -> np.ndarray:
        return self.bands[index.scale][index.direction][index.wedge]

    @property
    def n_bands(self) -> int:
        return sum(1 for _ in self.iter_bands())

    @property
    def n_coefficients(self) -> int:
        return int(sum(b.size for _, b in self.iter_bands()))

    def structure(self) -> list[list[list[tuple[int, ...]]]]:
        """Nested list of band shapes (the 'skeleton' of the decomposition)."""
        return [[[b.shape for b in d] for d in s] for s in self.bands]

    def energy(self) -> float:
        """Sum of squared coefficient magnitudes, ``sum |c|^2``."""
        return float(sum(np.sum(np.abs(b) ** 2) for _, b in self.iter_bands()))

    def scale_energies(self) -> list[float]:
        """``sum |c|^2`` per scale, useful for sanity checks and plots."""
        return [
            float(sum(np.sum(np.abs(b) ** 2) for d in s for b in d)) for s in self.bands
        ]

    # ------------------------------------------------------------- operations
    def is_compatible_with(self, other: "CurveletCoefficients") -> bool:
        """True if ``other`` has the same backend, config, shapes and band layout.

        Two images can only be fused band-by-band when this holds.
        """
        return (
            self.backend_key == other.backend_key
            and self.config == other.config
            and self.original_shape == other.original_shape
            and self.padded_shape == other.padded_shape
            and self.structure() == other.structure()
        )

    def copy(self) -> "CurveletCoefficients":
        return self.map_bands(lambda _idx, band: band.copy())

    def map_bands(
        self,
        fn: Callable[..., np.ndarray],
        *others: "CurveletCoefficients",
    ) -> "CurveletCoefficients":
        """Build a new decomposition by applying ``fn`` to every band.

        ``fn(index, band, *other_bands)`` must return an array with the same
        shape as ``band``.  ``others`` are additional decompositions that must
        be compatible with ``self`` (this is how two sources get fused).
        """
        for o in others:
            if not self.is_compatible_with(o):
                raise ValueError(
                    "Coefficient sets are not compatible (different image size, "
                    "configuration, backend or band layout)."
                )
        new_bands: list[list[list[np.ndarray]]] = []
        for s, scale in enumerate(self.bands):
            new_scale = []
            for d, direction in enumerate(scale):
                new_dir = []
                for w, band in enumerate(direction):
                    idx = BandIndex(s, d, w)
                    out = np.asarray(fn(idx, band, *(o.bands[s][d][w] for o in others)))
                    if out.shape != band.shape:
                        raise ValueError(
                            f"fn changed the shape of band {idx}: {band.shape} -> {out.shape}"
                        )
                    new_dir.append(out)
                new_scale.append(new_dir)
            new_bands.append(new_scale)
        return CurveletCoefficients(
            bands=new_bands,
            original_shape=self.original_shape,
            padded_shape=self.padded_shape,
            config=self.config,
            backend_key=self.backend_key,
        )
