"""Reconstruction validation: decompose -> reconstruct (no fusion) -> measure error.

Definitions (``x`` = original, ``x_hat`` = reconstruction, ``N`` = pixel count)
-----------------------------------------------------------------------------
Mean squared error::

    MSE = (1/N) * sum_{i,j} (x[i,j] - x_hat[i,j])^2

Peak signal-to-noise ratio, in decibels::

    PSNR = 10 * log10( R^2 / MSE )

where ``R`` is the data range (peak-to-peak span of the signal).  ``MSE == 0``
gives ``PSNR = +inf``.  For a correct transform in float64 the MSE sits near
1e-30 (PSNR of roughly 300-320 dB): rounding noise only.

Parseval energy ratio::

    E = sum |c|^2 / sum |x_padded|^2

``E == 1`` shows the transform is a tight frame, i.e. coefficients are an
energy-preserving representation (a property the real curvelet transform has,
and one that a fake or truncated transform would not).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .curvelet_backend import CurveletBackend, as_float_image
from .padding import pad_to_shape


def mse(reference: np.ndarray, test: np.ndarray) -> float:
    """Mean squared error between two equally sized arrays."""
    a, b = np.asarray(reference, dtype=np.float64), np.asarray(test, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    return float(np.mean((a - b) ** 2))


def psnr(reference: np.ndarray, test: np.ndarray, data_range: float | None = None) -> float:
    """PSNR in dB.  ``data_range`` defaults to ``max(reference) - min(reference)``."""
    err = mse(reference, test)
    if data_range is None:
        ref = np.asarray(reference, dtype=np.float64)
        data_range = float(ref.max() - ref.min())
    if data_range <= 0:
        raise ValueError("data_range must be > 0 (is the reference image constant?)")
    if err == 0.0:
        return float("inf")
    return float(10.0 * np.log10(data_range**2 / err))


@dataclass(frozen=True)
class ReconstructionReport:
    backend: str
    algorithm: str
    image_shape: tuple[int, int]
    padded_shape: tuple[int, int]
    num_scales: int
    n_bands: int
    n_coefficients: int
    redundancy: float            # coefficients / padded pixels
    mse: float
    psnr_db: float
    max_abs_error: float
    energy_ratio: float          # Parseval check, ideally 1.0
    mse_threshold: float
    passed: bool

    def summary(self) -> str:
        h, w = self.image_shape
        ph, pw = self.padded_shape
        pad = "" if (h, w) == (ph, pw) else f" (padded to {pw}x{ph})"
        return (
            f"{self.algorithm}\n"
            f"  image {w}x{h}{pad}, {self.num_scales} scales, {self.n_bands} bands, "
            f"{self.n_coefficients} coefficients (redundancy {self.redundancy:.2f}x)\n"
            f"  MSE = {self.mse:.3e}   PSNR = {self.psnr_db:.1f} dB   "
            f"max|error| = {self.max_abs_error:.3e}\n"
            f"  Parseval energy ratio = {self.energy_ratio:.12f}\n"
            f"  -> {'PASS' if self.passed else 'FAIL'} (MSE threshold {self.mse_threshold:.0e})"
        )


def validate_reconstruction(
    backend: CurveletBackend,
    image: np.ndarray,
    max_mse: float = 1e-20,
    data_range: float | None = None,
) -> ReconstructionReport:
    """Decompose ``image``, reconstruct it without any modification, report the error."""
    img = as_float_image(image)
    coeffs = backend.decompose(img)
    rec = backend.reconstruct(coeffs)

    padded = pad_to_shape(img, coeffs.padded_shape)
    src_energy = float(np.sum(padded**2))
    err = mse(img, rec)
    return ReconstructionReport(
        backend=backend.display_name,
        algorithm=backend.algorithm,
        image_shape=coeffs.original_shape,
        padded_shape=coeffs.padded_shape,
        num_scales=coeffs.num_scales,
        n_bands=coeffs.n_bands,
        n_coefficients=coeffs.n_coefficients,
        redundancy=coeffs.n_coefficients / float(coeffs.padded_shape[0] * coeffs.padded_shape[1]),
        mse=err,
        psnr_db=psnr(img, rec, data_range),
        max_abs_error=float(np.max(np.abs(img - rec))),
        energy_ratio=coeffs.energy() / src_energy if src_energy > 0 else float("nan"),
        mse_threshold=max_mse,
        passed=bool(err <= max_mse and rec.shape == img.shape),
    )


def synthetic_test_image(shape: tuple[int, int] = (256, 256), seed: int = 0) -> np.ndarray:
    """Deterministic test image in [0, 1] with smooth areas, edges, lines and texture.

    Contents: diagonal gradient, a bright disk, a thin diagonal line, a sharp
    rectangle and fine sinusoidal texture - structures that excite every scale
    and many orientations.
    """
    h, w = shape
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    v, u = yy / max(h - 1, 1), xx / max(w - 1, 1)

    img = 0.3 * (u + v) / 2
    img += 0.35 * (((u - 0.3) ** 2 + (v - 0.35) ** 2) < 0.04)
    img += 0.25 * (np.abs((u - v) - 0.2) < 0.012)
    img += 0.3 * ((u > 0.6) & (u < 0.9) & (v > 0.55) & (v < 0.85))
    img += 0.05 * np.sin(2 * np.pi * 18 * (u * 0.7 + v * 0.3))
    img += 0.01 * rng.standard_normal((h, w))
    img -= img.min()
    return img / img.max()
