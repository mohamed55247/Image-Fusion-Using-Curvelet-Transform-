"""Backend interface, input validation and backend registry.

The rest of the application (fusion rules, metrics, UI) only talks to
:class:`CurveletBackend`.  Adding another genuine curvelet implementation (for
example CurveLab's FDCT through ``curvelops``) means writing one subclass and
calling :func:`register_backend` - nothing else changes.
"""
from __future__ import annotations

import abc
from typing import Callable

import numpy as np

from .curvelet_types import CurveletCoefficients, CurveletConfig, Shape2D

MIN_IMAGE_SIZE = 8  # smallest accepted height / width, in pixels


# ----------------------------------------------------------------- exceptions
class CurveletEngineError(Exception):
    """Base class for all engine errors (messages are written for end users)."""


class InvalidImageError(CurveletEngineError, ValueError):
    """The input array cannot be decomposed."""


class CurveletConfigError(CurveletEngineError, ValueError):
    """The requested configuration cannot be built for this image size."""


class BackendUnavailableError(CurveletEngineError, RuntimeError):
    """The requested backend is unknown or its library is not installed."""


# ----------------------------------------------------------------- validation
def as_float_image(image: np.ndarray) -> np.ndarray:
    """Validate a grayscale image and return it as a C-contiguous float64 array.

    No rescaling is performed: the transform is linear, so any intensity range
    ([0,1], [0,255], ...) is handled identically.
    """
    arr = np.asarray(image)
    if arr.ndim != 2:
        raise InvalidImageError(
            f"Expected a 2-D grayscale image, got an array with {arr.ndim} dimension(s) "
            f"and shape {arr.shape}. Convert colour images to one channel first."
        )
    if arr.dtype == bool or not (
        np.issubdtype(arr.dtype, np.integer) or np.issubdtype(arr.dtype, np.floating)
    ):
        raise InvalidImageError(f"Unsupported pixel type {arr.dtype}; use integer or float pixels.")
    h, w = arr.shape
    if h < MIN_IMAGE_SIZE or w < MIN_IMAGE_SIZE:
        raise InvalidImageError(
            f"Image is too small ({w}x{h}); both sides must be at least {MIN_IMAGE_SIZE} pixels."
        )
    out = np.ascontiguousarray(arr, dtype=np.float64)
    if not np.all(np.isfinite(out)):
        raise InvalidImageError("Image contains NaN or infinite values.")
    return out


# ------------------------------------------------------------------ interface
class CurveletBackend(abc.ABC):
    """Abstract curvelet transform engine for 2-D grayscale images."""

    key: str = ""             # short registry id, e.g. "udct"
    display_name: str = ""    # shown in the UI and written into reports
    algorithm: str = ""       # exact algorithm name, never a generic label
    is_curvelab_fdct: bool = False  # True only for the original CurveLab FDCT

    def __init__(self, config: CurveletConfig | None = None) -> None:
        self.config = config or CurveletConfig()

    @abc.abstractmethod
    def padded_shape_for(self, shape: Shape2D) -> Shape2D:
        """Size an image of ``shape`` is extended to before decomposition."""

    @abc.abstractmethod
    def decompose(self, image: np.ndarray) -> CurveletCoefficients:
        """Forward transform  ``c = T x``  (pad, then analyse)."""

    @abc.abstractmethod
    def reconstruct(self, coefficients: CurveletCoefficients) -> np.ndarray:
        """Inverse transform  ``x = T^{-1} c``  (synthesise, then crop)."""

    def describe(self) -> dict[str, object]:
        """Machine-readable identity, to be stored with every result."""
        return {
            "key": self.key,
            "display_name": self.display_name,
            "algorithm": self.algorithm,
            "is_curvelab_fdct": self.is_curvelab_fdct,
            "num_scales": self.config.num_scales,
            "wedges_per_direction": self.config.wedges_per_direction,
        }


# ------------------------------------------------------------------- registry
_REGISTRY: dict[str, Callable[[CurveletConfig | None], CurveletBackend]] = {}


def register_backend(key: str, factory: Callable[[CurveletConfig | None], CurveletBackend]) -> None:
    _REGISTRY[key] = factory


def available_backends() -> list[str]:
    """Keys of the backends that are registered (importable) right now."""
    _load_builtin_backends()
    return sorted(_REGISTRY)


def get_backend(key: str = "udct", config: CurveletConfig | None = None) -> CurveletBackend:
    """Create a backend by key.  Raises :class:`BackendUnavailableError`."""
    _load_builtin_backends()
    if key not in _REGISTRY:
        hint = ""
        if key in ("curvelab", "fdct", "curvelops"):
            hint = (
                " The original CurveLab FDCT needs CurveLab (free academic registration) "
                "and the 'curvelops' wrapper built from source; no such backend is "
                "installed here. Use 'udct'."
            )
        raise BackendUnavailableError(
            f"Unknown or unavailable backend '{key}'. Available: {', '.join(sorted(_REGISTRY)) or 'none'}.{hint}"
        )
    return _REGISTRY[key](config)


def _load_builtin_backends() -> None:
    try:
        from . import backends  # noqa: F401  (import registers the backends)
    except ImportError:
        pass
