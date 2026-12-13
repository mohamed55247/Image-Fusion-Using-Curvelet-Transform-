"""Curvelet engine public API (UI-independent)."""
from .curvelet_backend import (
    BackendUnavailableError,
    CurveletBackend,
    CurveletConfigError,
    CurveletEngineError,
    InvalidImageError,
    available_backends,
    get_backend,
)
from .curvelet_types import BandIndex, CurveletCoefficients, CurveletConfig
from .reconstruction import (
    ReconstructionReport,
    mse,
    psnr,
    synthetic_test_image,
    validate_reconstruction,
)

__all__ = [
    "BackendUnavailableError", "CurveletBackend", "CurveletConfigError", "CurveletEngineError",
    "InvalidImageError", "available_backends", "get_backend", "BandIndex",
    "CurveletCoefficients", "CurveletConfig", "ReconstructionReport", "mse", "psnr",
    "synthetic_test_image", "validate_reconstruction",
]
