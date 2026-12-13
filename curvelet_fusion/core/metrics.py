"""Objective image-quality metrics for fusion (no UI code).

All metrics take float images in [0, 1] and internally work on the 0-255 scale
(entropy and mutual information on 8-bit quantised values, 256 histogram bins).
Let ``F`` be the fused image, ``A``, ``B`` the sources, ``M x N`` the size.

No-reference (describe F alone; higher = more information / detail)
    Entropy  EN = - sum_k p_k log2 p_k                       (bits)
    Std dev  SD = sqrt( mean( (F - mean F)^2 ) )              (contrast)
    Spatial frequency  SF = sqrt( RF^2 + CF^2 ),
        RF = sqrt( sum_{i,j>=1} (F[i,j]-F[i,j-1])^2 / (M N) ),
        CF = sqrt( sum_{i>=1,j} (F[i,j]-F[i-1,j])^2 / (M N) )
    Average gradient  AG = mean_{i<M-1, j<N-1} sqrt( (dx^2 + dy^2) / 2 ),
        dx = F[i,j+1]-F[i,j],  dy = F[i+1,j]-F[i,j]

Source-based (how much of A and B survives in F)
    Mutual information  MI(X;F) = sum p(x,f) log2( p(x,f) / (p(x) p(f)) )
        MI_total = MI(A;F) + MI(B;F)
    SSIM(X,F) = mean over windows of
        (2 mu_x mu_f + C1)(2 sigma_xf + C2) / ((mu_x^2 + mu_f^2 + C1)(sigma_x^2 + sigma_f^2 + C2)),
        Gaussian window 11x11, sigma 1.5, C1=(0.01*255)^2, C2=(0.03*255)^2.
        Reported as SSIM_A, SSIM_B and their mean SSIM_avg.

Reference-based (only when a ground-truth image G is supplied)
    PSNR(G,F) = 10 log10( 255^2 / MSE ),   SSIM(G,F),   RMSE
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

from .reconstruction import mse as _mse

FULL = 255.0
NO_REF_METRICS = ("Entropy", "Std Dev", "Spatial Freq", "Avg Gradient")
SRC_METRICS = ("MI", "SSIM")
LOWER_IS_BETTER = ("RMSE vs ref",)   # every other reported metric: higher is better


def _as_255(img: np.ndarray) -> np.ndarray:
    a = np.asarray(img, dtype=np.float64)
    if a.ndim != 2:
        raise ValueError(f"metrics need 2-D grayscale images, got shape {a.shape}")
    if not np.all(np.isfinite(a)):
        raise ValueError("image contains NaN or infinite values")
    return np.clip(a, 0.0, 1.0) * FULL


def _quantise(a255: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(a255), 0, 255).astype(np.int64)


def entropy(img: np.ndarray) -> float:
    q = _quantise(_as_255(img))
    p = np.bincount(q.ravel(), minlength=256).astype(np.float64)
    p = p[p > 0] / q.size
    return float(-np.sum(p * np.log2(p)))


def std_dev(img: np.ndarray) -> float:
    return float(np.std(_as_255(img)))


def spatial_frequency(img: np.ndarray) -> float:
    a = _as_255(img)
    m, n = a.shape
    rf2 = np.sum(np.diff(a, axis=1) ** 2) / (m * n)
    cf2 = np.sum(np.diff(a, axis=0) ** 2) / (m * n)
    return float(np.sqrt(rf2 + cf2))


def average_gradient(img: np.ndarray) -> float:
    a = _as_255(img)
    dx = a[:-1, 1:] - a[:-1, :-1]
    dy = a[1:, :-1] - a[:-1, :-1]
    return float(np.mean(np.sqrt((dx**2 + dy**2) / 2.0)))


def mutual_information(x: np.ndarray, y: np.ndarray) -> float:
    qx, qy = _quantise(_as_255(x)), _quantise(_as_255(y))
    if qx.shape != qy.shape:
        raise ValueError("images must have the same shape")
    joint = np.bincount((qx * 256 + qy).ravel(), minlength=256 * 256).reshape(256, 256).astype(np.float64)
    joint /= joint.sum()
    px, py = joint.sum(axis=1, keepdims=True), joint.sum(axis=0, keepdims=True)
    nz = joint > 0
    return float(np.sum(joint[nz] * np.log2(joint[nz] / (px @ py)[nz])))


def ssim(x: np.ndarray, y: np.ndarray, sigma: float = 1.5, radius: int = 5) -> float:
    """Mean SSIM with a Gaussian window (Wang et al. 2004), valid region only."""
    a, b = _as_255(x), _as_255(y)
    if a.shape != b.shape:
        raise ValueError("images must have the same shape")
    if min(a.shape) < 2 * radius + 1:
        raise ValueError(f"images must be at least {2 * radius + 1}px on each side for SSIM")
    c1, c2 = (0.01 * FULL) ** 2, (0.03 * FULL) ** 2
    trunc = radius / sigma

    def blur(z: np.ndarray) -> np.ndarray:
        return gaussian_filter(z, sigma=sigma, truncate=trunc, mode="reflect")

    mu_a, mu_b = blur(a), blur(b)
    s_aa, s_bb, s_ab = blur(a * a) - mu_a**2, blur(b * b) - mu_b**2, blur(a * b) - mu_a * mu_b
    smap = ((2 * mu_a * mu_b + c1) * (2 * s_ab + c2)) / ((mu_a**2 + mu_b**2 + c1) * (s_aa + s_bb + c2))
    return float(smap[radius:-radius, radius:-radius].mean())


def psnr_255(reference: np.ndarray, test: np.ndarray) -> float:
    err = _mse(_as_255(reference), _as_255(test))
    return float("inf") if err == 0 else float(10 * np.log10(FULL**2 / err))


def evaluate_fusion(
    a: np.ndarray, b: np.ndarray, fused: np.ndarray, reference: np.ndarray | None = None
) -> dict[str, float]:
    """All metrics for one fused image (grayscale / luminance, floats in [0, 1])."""
    out = {
        "Entropy": entropy(fused),
        "Std Dev": std_dev(fused),
        "Spatial Freq": spatial_frequency(fused),
        "Avg Gradient": average_gradient(fused),
    }
    mi_a, mi_b = mutual_information(a, fused), mutual_information(b, fused)
    s_a, s_b = ssim(a, fused), ssim(b, fused)
    out.update({"MI (A,F)": mi_a, "MI (B,F)": mi_b, "MI total": mi_a + mi_b,
                "SSIM (A,F)": s_a, "SSIM (B,F)": s_b, "SSIM avg": 0.5 * (s_a + s_b)})
    if reference is not None:
        out["PSNR vs ref (dB)"] = psnr_255(reference, fused)
        out["SSIM vs ref"] = ssim(reference, fused)
        out["RMSE vs ref"] = float(np.sqrt(_mse(_as_255(reference), _as_255(fused))))
    return out


def evaluate_source(img: np.ndarray, reference: np.ndarray | None = None) -> dict[str, float]:
    """No-reference metrics of a single (source) image; reference metrics if ground truth is given."""
    out = {"Entropy": entropy(img), "Std Dev": std_dev(img),
           "Spatial Freq": spatial_frequency(img), "Avg Gradient": average_gradient(img)}
    if reference is not None:
        out["PSNR vs ref (dB)"] = psnr_255(reference, img)
        out["SSIM vs ref"] = ssim(reference, img)
        out["RMSE vs ref"] = float(np.sqrt(_mse(_as_255(reference), _as_255(img))))
    return out


def metrics_table(rows: dict[str, dict[str, float]]) -> pd.DataFrame:
    """Rows -> float DataFrame (metrics a row does not have become NaN)."""
    return pd.DataFrame.from_dict(rows, orient="index").astype(float)


def _better(col: str, x: float, y: float) -> bool:
    """True if value ``x`` is strictly better than ``y`` for metric ``col``."""
    return x < y if col in LOWER_IS_BETTER else x > y


def best_per_metric(table: pd.DataFrame, candidates: list[str]) -> dict[str, str]:
    """For every metric column, the candidate row label with the best value (direction-aware)."""
    best = {}
    sub = table.loc[candidates]
    for col in sub.columns:
        vals = sub[col].dropna()
        if not vals.empty:
            best[col] = str(vals.idxmin() if col in LOWER_IS_BETTER else vals.idxmax())
    return best


def compare_rows(table: pd.DataFrame, row: str, baseline: str, tol: float = 1e-9) -> tuple[list[str], list[str]]:
    """Metrics on which ``row`` is better / worse than ``baseline`` (direction-aware; ties ignored)."""
    better, worse = [], []
    for col in table.columns:
        x, y = table.at[row, col], table.at[baseline, col]
        if pd.isna(x) or pd.isna(y) or abs(x - y) <= tol:
            continue
        (better if _better(col, x, y) else worse).append(col)
    return better, worse
