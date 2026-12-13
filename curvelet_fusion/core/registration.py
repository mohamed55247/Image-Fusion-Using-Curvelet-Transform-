"""Alignment check and automatic registration (no UI code).

Fusion combines the two images coefficient-by-coefficient, so a pixel in A must
show the same scene point as the same pixel in B.  This module

1. estimates how far B is from A (:func:`check_alignment`), and
2. optionally warps B onto A (:func:`register`).

Method
------
Both images are reduced to a *gradient-magnitude* map (Gaussian blur, then
Sobel magnitude).  Edges are far more similar across sensors than intensities
(e.g. infrared vs visible), so this works for multi-modal pairs as well.

* Coarse translation: phase correlation (``cv2.phaseCorrelate``).  Both signs
  of the shift are tried and the one that correlates better is kept, so the
  result does not depend on a sign convention.
* Refinement: Enhanced Correlation Coefficient maximisation
  (``cv2.findTransformECC``) with a translation, Euclidean (rotation +
  translation) or affine model, starting from the coarse estimate.

The estimated warp ``W`` (2x3) maps coordinates of A to coordinates of B:
``B(W x) ~ A(x)``.  Misalignment is summarised as the mean displacement
``mean_x |W x - x|`` over a regular grid, in pixels:

====================  ==================
displacement          status
====================  ==================
< 0.5 px              ``aligned``
0.5 - 2 px            ``minor_shift``
> 2 px                ``misaligned``
====================  ==================

Limits: ECC needs a reasonably similar structure in both images and converges
only for moderate rotation (a few degrees); a very low similarity score yields
status ``unknown`` instead of a confident claim.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

MOTIONS = {
    "translation": cv2.MOTION_TRANSLATION,
    "euclidean": cv2.MOTION_EUCLIDEAN,
    "affine": cv2.MOTION_AFFINE,
}
ALIGNED_PX = 0.5
MINOR_PX = 2.0
MIN_RELIABLE_SCORE = 0.05
_WORK_SIDE = 512


@dataclass(frozen=True)
class AlignmentReport:
    status: str                      # aligned | minor_shift | misaligned | unknown
    mean_displacement_px: float
    shift_xy: tuple[float, float]    # translation part of the warp, pixels
    rotation_deg: float
    scale: float
    similarity_identity: float       # gradient NCC with no warp
    similarity_estimated: float      # gradient NCC with the estimated warp
    method: str
    message: str
    warp: np.ndarray                 # 2x3, A coords -> B coords

    @property
    def needs_registration(self) -> bool:
        return self.status in ("minor_shift", "misaligned")


# --------------------------------------------------------------- helpers
def _gradient_map(gray: np.ndarray, scale: float) -> np.ndarray:
    g = gray.astype(np.float32)
    if scale != 1.0:
        g = cv2.resize(g, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    g = cv2.GaussianBlur(g, (0, 0), 1.5)
    mag = cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3))
    m = float(mag.max())
    return mag / m if m > 0 else mag


def _ncc(a: np.ndarray, b: np.ndarray) -> float:
    a0, b0 = a - a.mean(), b - b.mean()
    den = float(np.sqrt(np.sum(a0 * a0) * np.sum(b0 * b0)))
    return float(np.sum(a0 * b0) / den) if den > 0 else 0.0


def _warp(img: np.ndarray, warp: np.ndarray, size_wh: tuple[int, int]) -> np.ndarray:
    return cv2.warpAffine(
        img, warp.astype(np.float32), size_wh,
        flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE,
    )


def _mean_displacement(warp: np.ndarray, shape: tuple[int, int]) -> float:
    h, w = shape
    ys, xs = np.mgrid[0:h:max(h // 16, 1), 0:w:max(w // 16, 1)]
    pts = np.stack([xs.ravel(), ys.ravel(), np.ones(xs.size)], axis=0).astype(np.float64)
    moved = warp.astype(np.float64) @ pts
    return float(np.mean(np.hypot(moved[0] - pts[0], moved[1] - pts[1])))


def _decompose_warp(warp: np.ndarray) -> tuple[tuple[float, float], float, float]:
    a = warp[:, :2]
    scale = float(np.sqrt(abs(np.linalg.det(a))))
    rot = float(np.degrees(np.arctan2(a[1, 0], a[0, 0])))
    return (float(warp[0, 2]), float(warp[1, 2])), rot, scale


def _identity() -> np.ndarray:
    return np.array([[1, 0, 0], [0, 1, 0]], dtype=np.float32)


# ------------------------------------------------------------------ public
def estimate_warp(
    reference: np.ndarray, moving: np.ndarray, motion: str = "euclidean"
) -> tuple[np.ndarray, float, float, str]:
    """Return ``(warp, ncc_identity, ncc_estimated, method)`` for two grayscale images."""
    if motion not in MOTIONS:
        raise ValueError(f"motion must be one of {sorted(MOTIONS)}")
    if reference.shape != moving.shape:
        raise ValueError("reference and moving images must have the same shape")
    h, w = reference.shape
    s = min(1.0, _WORK_SIDE / max(h, w))
    ref, mov = _gradient_map(reference, s), _gradient_map(moving, s)
    sh, sw = ref.shape
    ncc_id = _ncc(ref, mov)

    # coarse translation by phase correlation; try both signs, keep the better
    candidates = [_identity()]
    try:
        win = cv2.createHanningWindow((sw, sh), cv2.CV_32F)
        (dx, dy), _ = cv2.phaseCorrelate(ref.astype(np.float32), mov.astype(np.float32), win)
        for sign in (1.0, -1.0):
            c = _identity()
            c[0, 2], c[1, 2] = sign * dx, sign * dy
            candidates.append(c)
    except cv2.error:
        pass
    best = max(candidates, key=lambda c: _ncc(ref, _warp(mov, c, (sw, sh))))
    method = "phase-correlation" if best is not candidates[0] else "identity"

    # ECC refinement
    init = np.eye(2, 3, dtype=np.float32) if motion != "translation" else _identity()
    init[:, 2] = best[:, 2]
    try:
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6)
        _, refined = cv2.findTransformECC(ref, mov, init.copy(), MOTIONS[motion], criteria, None, 5)
        if _ncc(ref, _warp(mov, refined, (sw, sh))) >= _ncc(ref, _warp(mov, best, (sw, sh))) - 1e-6:
            best, method = refined, f"ECC-{motion}"
    except cv2.error:
        pass  # keep the phase-correlation / identity estimate

    ncc_est = _ncc(ref, _warp(mov, best, (sw, sh)))
    warp = best.astype(np.float64).copy()
    warp[:, 2] /= s                      # back to full-resolution pixel units
    return warp, ncc_id, ncc_est, method


def check_alignment(reference: np.ndarray, moving: np.ndarray, motion: str = "euclidean") -> AlignmentReport:
    """Estimate and classify the misalignment between two grayscale images in [0, 1]."""
    warp, ncc_id, ncc_est, method = estimate_warp(reference, moving, motion)
    disp = _mean_displacement(warp, reference.shape)
    shift, rot, scale = _decompose_warp(warp)
    if max(ncc_id, ncc_est) < MIN_RELIABLE_SCORE:
        status = "unknown"
        msg = "The images share too little edge structure to verify alignment automatically. Please check them visually."
    elif disp < ALIGNED_PX:
        status = "aligned"
        msg = f"Images are aligned (estimated offset {disp:.2f} px)."
    elif disp < MINOR_PX:
        status = "minor_shift"
        msg = f"Small misalignment detected ({disp:.2f} px). Auto-alignment is recommended."
    else:
        status = "misaligned"
        msg = f"Images are misaligned by about {disp:.1f} px (shift {shift[0]:+.1f}, {shift[1]:+.1f} px, rotation {rot:+.1f} deg)."
    return AlignmentReport(status, disp, shift, rot, scale, ncc_id, ncc_est, method, msg, warp)


def apply_warp(moving: np.ndarray, warp: np.ndarray) -> np.ndarray:
    """Resample ``moving`` (H x W or H x W x C, float) onto the reference grid."""
    h, w = moving.shape[:2]
    out = _warp(moving.astype(np.float32), warp, (w, h))
    return np.clip(out.astype(np.float64), 0.0, 1.0)


def register(
    reference: np.ndarray, moving: np.ndarray, motion: str = "euclidean", moving_full: np.ndarray | None = None
) -> tuple[np.ndarray, AlignmentReport]:
    """Align ``moving`` to ``reference`` (both grayscale).  ``moving_full`` (e.g. RGB) is warped instead if given.

    If the estimated displacement is below ``ALIGNED_PX`` the image is returned
    untouched, so already-aligned inputs are never needlessly resampled.
    """
    report = check_alignment(reference, moving, motion)
    target = moving if moving_full is None else moving_full
    if report.status in ("aligned", "unknown"):
        return target, report
    return apply_warp(target, report.warp), report
