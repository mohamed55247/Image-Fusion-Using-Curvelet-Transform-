"""All figures used by the dashboard and the experiment scripts.

Every function returns a ``matplotlib.figure.Figure`` built without pyplot, so
nothing leaks between Streamlit reruns and the functions are safe to test.
"""
from __future__ import annotations

import io

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from core.curvelet_types import BandIndex, CurveletCoefficients
from core.fusion_rules import selection_mask
from core.metrics import LOWER_IS_BETTER

C_A, C_B, C_F = "#1f77b4", "#ff7f0e", "#2ca02c"   # colour-blind-safe trio
_DPI = 110


def _show(ax, img: np.ndarray, title: str = "") -> None:
    if img.ndim == 2:
        ax.imshow(img, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    else:
        ax.imshow(np.clip(img, 0, 1), interpolation="nearest")
    ax.set_title(title, fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])


def fig_to_png(fig: Figure) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=_DPI, bbox_inches="tight")
    return buf.getvalue()


# ------------------------------------------------------------ image panels
def fig_comparison(a: np.ndarray, b: np.ndarray, fused: np.ndarray, names=("Image A", "Image B", "Fused")) -> Figure:
    fig = Figure(figsize=(12, 4.2), dpi=_DPI)
    for ax, img, name in zip(fig.subplots(1, 3), (a, b, fused), names):
        _show(ax, img, name)
    fig.tight_layout()
    return fig


def fig_difference(fused_y: np.ndarray, src_y: np.ndarray, title: str) -> Figure:
    diff = np.abs(fused_y - src_y)
    fig = Figure(figsize=(5.5, 4.2), dpi=_DPI)
    ax = fig.subplots()
    im = ax.imshow(diff, cmap="magma", vmin=0, vmax=max(float(diff.max()), 1e-6))
    ax.set_title(title, fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    return fig


def fig_histograms(a_y: np.ndarray, b_y: np.ndarray, f_y: np.ndarray) -> Figure:
    fig = Figure(figsize=(12, 3.4), dpi=_DPI)
    axes = fig.subplots(1, 4)
    for ax, (img, label, col) in zip(axes[:3], ((a_y, "Image A", C_A), (b_y, "Image B", C_B), (f_y, "Fused", C_F))):
        ax.hist(np.clip(img, 0, 1).ravel() * 255, bins=64, range=(0, 255), color=col)
        ax.set_title(label, fontsize=10)
        ax.set_xlim(0, 255)
        ax.set_xlabel("intensity")
    axes[0].set_ylabel("pixels")
    for img, label, col in ((a_y, "A", C_A), (b_y, "B", C_B), (f_y, "Fused", C_F)):
        axes[3].hist(np.clip(img, 0, 1).ravel() * 255, bins=64, range=(0, 255), histtype="step", color=col, label=label, linewidth=1.5)
    axes[3].set_title("Overlay", fontsize=10)
    axes[3].set_xlim(0, 255)
    axes[3].legend(fontsize=8)
    fig.tight_layout()
    return fig


# ----------------------------------------------------------- metric charts
def fig_metrics_bars(table: pd.DataFrame, columns: list[str], title: str = "") -> Figure:
    """One small bar chart per metric; the best bar is outlined."""
    cols = [c for c in columns if c in table.columns and table[c].notna().any()]
    n = max(len(cols), 1)
    ncols = min(n, 3)
    nrows = -(-n // ncols)
    fig = Figure(figsize=(5.2 * ncols, 3.6 * nrows), dpi=_DPI)
    axes = np.atleast_1d(fig.subplots(nrows, ncols, squeeze=False)).ravel()
    labels = [str(i).replace("Curvelet | ", "").replace("low: ", "L:").replace(" | high: ", " H:") for i in table.index]
    colours = [C_A if "Source" in str(i) else "#7f7f7f" if "baseline" in str(i) else C_F for i in table.index]
    for ax, col in zip(axes, cols):
        vals = table[col].astype(float)
        bars = ax.barh(range(len(vals)), vals.fillna(0), color=colours)
        ax.set_yticks(range(len(vals)))
        ax.set_yticklabels(labels if ax in axes[::ncols] else [], fontsize=7)
        ax.invert_yaxis()
        low = col in LOWER_IS_BETTER
        ax.set_title(col + (" (lower is better)" if low else ""), fontsize=10)
        if vals.notna().any():
            best = int(np.nanargmin(vals.values) if low else np.nanargmax(vals.values))
            bars[best].set_edgecolor("black")
            bars[best].set_linewidth(2)
            lo, hi = float(np.nanmin(vals)), float(np.nanmax(vals))
            if hi > lo:
                pad = 0.15 * (hi - lo)
                ax.set_xlim(max(0, lo - pad * 2) if lo > 0 else lo, hi + pad)
    for ax in axes[len(cols):]:
        ax.axis("off")
    if title:
        fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    return fig


# --------------------------------------------------- curvelet visualisations
def _mag(band: np.ndarray) -> np.ndarray:
    m = np.abs(band)
    top = float(np.percentile(m, 99.5)) or 1.0
    return np.clip(m / top, 0, 1)


def fig_scale_montage(coeffs: CurveletCoefficients, scale: int, title: str = "", max_panels: int = 24) -> Figure:
    """Magnitude of every band at one scale (direction-major order)."""
    bands = [(i, b) for i, b in coeffs.iter_bands() if i.scale == scale]
    shown = bands[:max_panels]
    ncols = min(len(shown), 6)
    nrows = -(-len(shown) // ncols)
    fig = Figure(figsize=(2.3 * ncols, 2.3 * nrows + 0.5), dpi=_DPI)
    axes = np.atleast_1d(fig.subplots(nrows, ncols, squeeze=False)).ravel()
    for ax, (idx, band) in zip(axes, shown):
        ax.imshow(_mag(band), cmap="viridis", vmin=0, vmax=1, aspect="equal")
        ax.set_title(f"dir {idx.direction} / wedge {idx.wedge}\n{band.shape[1]}x{band.shape[0]}", fontsize=7)
        ax.set_xticks([])
        ax.set_yticks([])
    for ax in axes[len(shown):]:
        ax.axis("off")
    suffix = f" (first {max_panels} of {len(bands)} bands)" if len(bands) > max_panels else ""
    fig.suptitle((title or f"Scale {scale}") + suffix, fontsize=11)
    fig.tight_layout()
    return fig


def fig_band_decision(
    ca: CurveletCoefficients, cb: CurveletCoefficients, cf: CurveletCoefficients,
    idx: BandIndex, rule: str, window: int = 3,
) -> Figure:
    """|coef| of A, B, the source-selection map and |coef| of the fused band."""
    a, b, f = ca.band(idx), cb.band(idx), cf.band(idx)
    mask = selection_mask(a, b, rule, window)
    fig = Figure(figsize=(13, 3.4), dpi=_DPI)
    axes = fig.subplots(1, 4)
    top = max(float(np.percentile(np.abs(a), 99.5)), float(np.percentile(np.abs(b), 99.5)), 1e-12)
    for ax, band, name in zip(axes[[0, 1, 3]], (a, b, f), ("|coef| A", "|coef| B", "|coef| fused")):
        ax.imshow(np.clip(np.abs(band) / top, 0, 1), cmap="viridis", vmin=0, vmax=1)
        ax.set_title(name, fontsize=10)
    if mask is None:
        axes[2].imshow(np.full(a.shape, 0.5), cmap="gray", vmin=0, vmax=1)
        axes[2].set_title("Average: 50% A + 50% B", fontsize=10)
    else:
        axes[2].imshow(mask.astype(float), cmap="coolwarm", vmin=0, vmax=1, interpolation="nearest")
        axes[2].set_title(f"Chosen source ({100 * mask.mean():.0f}% A, red=A / blue=B)", fontsize=10)
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    return fig


def fig_scale_energy(ca: CurveletCoefficients, cb: CurveletCoefficients, cf: CurveletCoefficients) -> Figure:
    ea, eb, ef = ca.scale_energies(), cb.scale_energies(), cf.scale_energies()
    x = np.arange(len(ea))
    fig = Figure(figsize=(7, 3.6), dpi=_DPI)
    ax = fig.subplots()
    for off, vals, lab, col in ((-0.27, ea, "A", C_A), (0.0, eb, "B", C_B), (0.27, ef, "Fused", C_F)):
        ax.bar(x + off, vals, width=0.27, label=lab, color=col)
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(["0 (low-pass)"] + [f"{s}" for s in x[1:]])
    ax.set_xlabel("scale")
    ax.set_ylabel(r"$\sum |c|^2$ (log)")
    ax.set_title("Coefficient energy per scale", fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def fig_decomposition_overview(image: np.ndarray, coeffs: CurveletCoefficients) -> Figure:
    """Source image, low-pass band and the strongest band of each detail scale."""
    n = coeffs.num_scales
    fig = Figure(figsize=(3.0 * (n + 1), 3.4), dpi=_DPI)
    axes = fig.subplots(1, n + 1)
    _show(axes[0], image, "Input image")
    low = coeffs.bands[0][0][0]
    axes[1].imshow(np.real(low), cmap="gray")
    axes[1].set_title(f"Scale 0: low-pass\n{low.shape[1]}x{low.shape[0]}", fontsize=9)
    for s in range(1, n):
        cands = [(i, b) for i, b in coeffs.iter_bands() if i.scale == s]
        idx, band = max(cands, key=lambda ib: float(np.sum(np.abs(ib[1]) ** 2)))
        axes[s + 1].imshow(_mag(band), cmap="viridis", vmin=0, vmax=1)
        axes[s + 1].set_title(f"Scale {s}: strongest of {len(cands)}\n(dir {idx.direction}, wedge {idx.wedge})", fontsize=9)
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    return fig


def _mirror(a: np.ndarray) -> np.ndarray:
    """Point reflection w -> -w for a centred (fftshift) frequency grid."""
    return np.roll(np.flip(a, (0, 1)), 1, axis=(0, 1))


def fig_frequency_tiling(windows: list[tuple[BandIndex, np.ndarray]], num_scales: int) -> Figure:
    """The real frequency windows of the transform, coloured by scale.

    The transform is "real": each band-pass window U covers a wedge and its
    mirror image -w, so the mirror is drawn too.  Right panel: the total
    ``sum |U|^2`` (low-pass + band-pass + mirrored band-pass), which is exactly 1
    everywhere (partition of unity -> tight frame).
    """
    import colorsys

    shape = windows[0][1].shape
    energies, colours = [], []
    total = np.zeros(shape)
    per_dir = {}
    for idx, _ in windows:
        per_dir[(idx.scale, idx.direction)] = per_dir.get((idx.scale, idx.direction), 0) + 1
    for idx, w in windows:
        e = np.abs(w) ** 2
        if idx.scale > 0:
            e = e + _mirror(e)
        total += e
        energies.append(e)
        if idx.scale == 0:
            colours.append((0.25, 0.25, 0.25))
        else:
            n = per_dir[(idx.scale, idx.direction)]
            hue = (0.0 if idx.direction == 0 else 0.5) + 0.45 * (idx.wedge + 0.5) / n
            colours.append(colorsys.hsv_to_rgb(hue % 1.0, 0.85, 0.55 + 0.15 * min(idx.scale, 3)))
    winner = np.argmax(np.stack(energies), axis=0)
    rgb = np.array(colours)[winner]
    fig = Figure(figsize=(11, 4.0), dpi=_DPI)
    axes = fig.subplots(1, 2)
    axes[0].imshow(np.clip(rgb, 0, 1), extent=(-0.5, 0.5, -0.5, 0.5))
    axes[0].set_title("Frequency tiling (rings = scales, rays = wedges)", fontsize=10)
    axes[0].set_xlabel("horizontal frequency (cycles/pixel)")
    axes[0].set_ylabel("vertical frequency")
    im = axes[1].imshow(total, cmap="viridis", vmin=0, vmax=1.2, extent=(-0.5, 0.5, -0.5, 0.5))
    axes[1].set_title(r"$\sum |U|^2$ over all bands (= 1 everywhere)", fontsize=10)
    axes[1].set_xlabel("horizontal frequency (cycles/pixel)")
    fig.colorbar(im, ax=axes[1], fraction=0.046)
    fig.tight_layout()
    return fig
