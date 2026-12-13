"""Reusable dashboard widgets: settings sidebar, input panels, results display."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import streamlit as st

from core import get_backend
from core.curvelet_types import BandIndex
from core.export import encode_png, metrics_to_csv, settings_to_json, to_uint8
from core.io_validation import ImageValidationError, LoadedImage, load_image
from core.metrics import LOWER_IS_BETTER, best_per_metric, compare_rows
from core.pipeline import (
    FusionPipeline,
    FusionResult,
    FusionSettings,
    comparison_table,
    match_reference,
)
from viz import plots

from .figcache import show_figure

UPLOAD_TYPES = ["png", "jpg", "jpeg", "bmp", "tif", "tiff", "webp"]

DEFAULTS = {
    "num_scales": 4, "wedges": 3, "low_rule": "average", "high_rule": "max_abs", "window": 3,
    "alignment": "auto", "size_policy": "resize", "motion": "euclidean",
    "normalization": "clip", "keep_color": True, "max_side": 1024,
}
LOW_LABELS = {"average": "Average (smooth, stable)", "max_abs": "Maximum absolute value"}
HIGH_LABELS = {"max_abs": "Maximum absolute value (sharpest detail)",
               "local_energy": "Local energy (region-based, noise-robust)"}
ALIGN_LABELS = {"auto": "Check and auto-align", "check": "Check only", "off": "Off"}
SIZE_LABELS = {"resize": "Resize image B to match A", "crop": "Centre-crop both to common area"}
NORM_LABELS = {"clip": "Clip to the valid range", "stretch": "Stretch to the full range"}
MOTION_LABELS = {"translation": "Shift only", "euclidean": "Shift + rotation", "affine": "Shift + rotation + scale/shear"}

METRIC_HELP = {
    "Entropy": "Information content of the fused image (bits, max 8).",
    "Std Dev": "Contrast: spread of the intensities.",
    "Spatial Freq": "Overall activity / detail level from pixel differences.",
    "Avg Gradient": "Sharpness: mean local intensity change.",
    "MI total": "Mutual information of the fused image with A plus with B: how much source information is kept.",
    "SSIM avg": "Structural similarity of the fused image to A and to B, averaged.",
    "PSNR vs ref (dB)": "Only with a ground-truth image: fidelity to the truth.",
    "SSIM vs ref": "Only with a ground-truth image: structural similarity to the truth.",
    "RMSE vs ref": "Only with a ground-truth image: root-mean-square error (LOWER is better).",
}


# ------------------------------------------------------------------ settings
def reset_defaults() -> None:
    for k, v in DEFAULTS.items():
        st.session_state[f"set_{k}"] = v


def sidebar_settings() -> tuple[FusionSettings, int]:
    """Draw the settings sidebar; return the chosen settings and the max image side."""
    for k, v in DEFAULTS.items():
        st.session_state.setdefault(f"set_{k}", v)
    ss = st.session_state
    with st.sidebar:
        st.header("⚙️ Settings")
        st.caption("The defaults work well for most image pairs.")
        st.button("↺ Reset to recommended", on_click=reset_defaults, width="stretch", key="btn_reset")

        st.subheader("Fusion strategy")
        st.selectbox("Low-frequency rule", list(LOW_LABELS), format_func=LOW_LABELS.get, key="set_low_rule",
                     help="How the coarse, smooth content (overall brightness and shapes) is combined.")
        st.selectbox("High-frequency rule", list(HIGH_LABELS), format_func=HIGH_LABELS.get, key="set_high_rule",
                     help="How the fine detail (edges, textures, in every direction) is combined.")
        if ss["set_high_rule"] == "local_energy":
            st.select_slider("Local-energy window", [3, 5, 7, 9, 11], key="set_window",
                             help="Neighbourhood size. Larger = smoother decisions, smaller = finer.")

        st.subheader("Curvelet parameters")
        st.slider("Number of scales", 3, 6, key="set_num_scales",
                  help="Scale 0 is the low-pass band; the others are detail scales. More scales = finer frequency separation.")
        st.select_slider("Directions (wedges per direction)", [3, 6, 9, 12], key="set_wedges",
                         help="Angular resolution at the coarsest detail scale; it doubles at every finer scale. Must be a multiple of 3.")

        st.subheader("Input handling")
        st.radio("Alignment", list(ALIGN_LABELS), format_func=ALIGN_LABELS.get, key="set_alignment",
                 help="Fusion needs both images to show the same scene points at the same pixels.")
        st.selectbox("If sizes differ", list(SIZE_LABELS), format_func=SIZE_LABELS.get, key="set_size_policy")

        with st.expander("Advanced options"):
            st.selectbox("Alignment model", list(MOTION_LABELS), format_func=MOTION_LABELS.get, key="set_motion")
            st.selectbox("Output range", list(NORM_LABELS), format_func=NORM_LABELS.get, key="set_normalization",
                         help="Clip keeps original brightness; stretch uses the full black-to-white range.")
            st.checkbox("Keep colour (fuse brightness, blend colour)", key="set_keep_color")
            st.select_slider("Largest image side (px)", [512, 768, 1024, 1536, 2048], key="set_max_side",
                             help="Bigger images are shrunk to keep fusion fast.")

    settings = FusionSettings(
        num_scales=ss["set_num_scales"], wedges_per_direction=ss["set_wedges"],
        low_rule=ss["set_low_rule"], high_rule=ss["set_high_rule"], window=ss["set_window"],
        size_policy=ss["set_size_policy"], alignment=ss["set_alignment"], motion=ss["set_motion"],
        normalization=ss["set_normalization"], keep_color=ss["set_keep_color"],
    )
    return settings, int(ss["set_max_side"])


# ------------------------------------------------------------------- inputs
@st.cache_data(show_spinner=False, max_entries=16)
def cached_load(data: bytes, name: str, max_side: int) -> LoadedImage:
    return load_image(data, name=name, max_side=max_side)


def _digest(data: bytes | None) -> str:
    return hashlib.sha1(data).hexdigest()[:12] if data else "-"


def input_panel(slot: str, title: str, max_side: int, sample_path=None, caption: str = ""):
    """One upload panel (or a fixed sample).  Returns ``(LoadedImage | None, raw bytes | None)``."""
    st.markdown(f"<div class='step'>{title}</div>", unsafe_allow_html=True)
    if sample_path is not None:
        data, name = sample_path.read_bytes(), sample_path.name
    else:
        up = st.file_uploader(f"{title} - drop a file or browse", type=UPLOAD_TYPES, key=f"upload_{slot}",
                              label_visibility="collapsed", help="PNG, JPG, BMP, TIFF or WebP, up to 50 MB.")
        data, name = (up.getvalue(), up.name) if up is not None else (None, "")
    if data is None:
        st.info("No image yet. Drop a file above or switch to the sample pairs.")
        return None, None
    try:
        img = cached_load(data, name, max_side)
    except ImageValidationError as exc:
        st.error(str(exc))
        return None, None
    prev = to_uint8(img.rgb if img.is_color else img.rgb[..., 0])
    st.image(prev, caption=caption or name, width="stretch")
    h, w = img.shape
    st.caption(f"{w} x {h} px | {'colour' if img.is_color else 'grayscale'} | {img.bit_depth}-bit")
    for msg in img.warnings:
        st.caption(f"⚠️ {msg}")
    return img, data


# ------------------------------------------------------------------- running
@dataclass
class ResultBundle:
    key: str
    results: dict[str, FusionResult]
    selected: str
    table: pd.DataFrame
    reference_y: np.ndarray | None
    downloads: dict[str, bytes]
    notes: list[str] = field(default_factory=list)

    @property
    def result(self) -> FusionResult:
        return self.results[self.selected]


def make_key(settings: FusionSettings, a: bytes | None, b: bytes | None, gt: bytes | None, max_side: int) -> str:
    return "|".join([_digest(a), _digest(b), _digest(gt), repr(settings), str(max_side)])


def get_pipeline(settings: FusionSettings) -> FusionPipeline:
    """One pipeline (and curvelet window cache) per session and configuration."""
    cache = st.session_state.setdefault("_pipelines", {})
    cfg = settings.curvelet_config
    if cfg not in cache:
        if len(cache) >= 3:
            cache.pop(next(iter(cache)))
        cache[cfg] = get_backend("udct", cfg)
    return FusionPipeline(settings, cache[cfg])


def run_fusion(a: LoadedImage, b: LoadedImage, gt: LoadedImage | None, settings: FusionSettings, key: str) -> ResultBundle:
    pipeline = get_pipeline(settings)
    prepared = pipeline.prepare(a, b)
    notes: list[str] = []
    ref_y = None
    if gt is not None:
        ref_y, notes = match_reference(gt, prepared.y_a.shape)
    results = pipeline.compare_strategies(prepared, ref_y)
    selected = settings.rules.label
    sel = results[selected]
    table = comparison_table(results, ref_y)

    fig_cmp = plots.fig_comparison(prepared.rgb_a if prepared.is_color else prepared.y_a,
                                   prepared.rgb_b if prepared.is_color else prepared.y_b, sel.fused_display,
                                   ("Image A", "Image B", "Fused (curvelet)"))
    downloads = {
        "png8": encode_png(sel.fused_display, 8),
        "png16": encode_png(sel.fused_display, 16),
        "csv": metrics_to_csv(table),
        "comparison": plots.fig_to_png(fig_cmp),
        "json": settings_to_json(settings, {"transform": pipeline.backend.describe(),
                                            "alignment": sel.prepared.alignment_before.status if sel.prepared.alignment_before else "not checked",
                                            "metrics": sel.metrics}),
    }
    return ResultBundle(key, results, selected, table, ref_y, downloads, notes)


# ------------------------------------------------------------------- results
def render_alignment(bundle: ResultBundle) -> None:
    p = bundle.result.prepared
    st.markdown("<div class='step'>Alignment check</div>", unsafe_allow_html=True)
    before, after = p.alignment_before, p.alignment_after
    if before is None:
        st.info("Alignment check was switched off.")
        return
    rep = after if after is not None else before
    if p.registered:
        (st.success if after.status == "aligned" else st.warning)(
            f"Image B was auto-aligned to A: offset {before.mean_displacement_px:.2f} px before, "
            f"{after.mean_displacement_px:.2f} px after.")
    elif before.status == "aligned":
        st.success(before.message)
    elif before.status == "unknown":
        st.info(before.message)
    else:
        st.warning(before.message + " (auto-alignment is off)")
    with st.expander("Alignment details"):
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Shift (x, y)", f"{before.shift_xy[0]:+.2f}, {before.shift_xy[1]:+.2f} px")
        c2.metric("Rotation", f"{before.rotation_deg:+.2f} deg")
        c3.metric("Edge similarity before", f"{before.similarity_identity:.3f}")
        c4.metric("Edge similarity after" if p.registered else "Estimated fit", f"{rep.similarity_estimated:.3f}")
        st.caption(f"Method: {before.method}. Similarity is the normalised correlation of gradient-magnitude maps.")


def _blend_source(p, choice: str) -> np.ndarray:
    ra = p.rgb_a if p.is_color else p.y_a
    rb = p.rgb_b if p.is_color else p.y_b
    return {"Image A": ra, "Image B": rb}.get(choice, 0.5 * (ra + rb))


def render_results(bundle: ResultBundle) -> None:
    res = bundle.result
    p = res.prepared
    st.divider()
    st.header("Results")
    for n in bundle.notes:
        st.caption(f"ℹ️ {n}")

    render_alignment(bundle)
    if res.warnings:
        with st.expander(f"Notes ({len(res.warnings)})"):
            for w in res.warnings:
                st.write("- " + w)
    if res.clipped_fraction > 0.001:
        st.caption(f"Clipping adjusted {100 * res.clipped_fraction:.2f}% of pixels "
                   f"(raw range {res.raw_range[0]:.3f} to {res.raw_range[1]:.3f}).")

    # ---- fused image + downloads
    left, right = st.columns([3, 2])
    with left:
        st.markdown("<div class='step'>Fused image</div>", unsafe_allow_html=True)
        st.image(to_uint8(res.fused_display), caption=f"Curvelet fusion - {res.rules.label}", width="stretch")
    with right:
        st.markdown("<div class='step'>Download</div>", unsafe_allow_html=True)
        d = bundle.downloads
        st.download_button("⬇ Fused image (PNG, 8-bit)", d["png8"], "fused_curvelet.png", "image/png", width="stretch", key="dl_png8")
        st.download_button("⬇ Fused image (PNG, 16-bit)", d["png16"], "fused_curvelet_16bit.png", "image/png", width="stretch", key="dl_png16")
        st.download_button("⬇ Comparison figure (PNG)", d["comparison"], "comparison.png", "image/png", width="stretch", key="dl_cmp")
        st.download_button("⬇ Metrics table (CSV)", d["csv"], "metrics.csv", "text/csv", width="stretch", key="dl_csv")
        st.download_button("⬇ Settings and metrics (JSON)", d["json"], "fusion_report.json", "application/json", width="stretch", key="dl_json")
        t = res.timings
        st.caption(f"Computed in {sum(v for k, v in t.items()):.2f} s "
                   f"(decompose {t.get('decompose', 0):.2f} s, fuse {t.get('fuse', 0):.3f} s, reconstruct {t.get('reconstruct', 0):.2f} s).")

    # ---- before / after
    st.markdown("<div class='step'>Before / after comparison</div>", unsafe_allow_html=True)
    tab_side, tab_blend, tab_diff = st.tabs(["Side by side", "Blend slider", "Difference map"])
    with tab_side:
        show_figure(bundle, "side", lambda: plots.fig_comparison(
            p.rgb_a if p.is_color else p.y_a, p.rgb_b if p.is_color else p.y_b,
            res.fused_display, ("Image A", "Image B", "Fused")))
    with tab_blend:
        c1, c2 = st.columns([1, 3])
        with c1:
            src = st.radio("Compare the fused image with", ["Image A", "Image B", "Pixel average"], key="blend_src")
            alpha = st.slider("Original  ←→  Fused", 0, 100, 100, key="blend_alpha")
        with c2:
            mix = (1 - alpha / 100) * _blend_source(p, src) + (alpha / 100) * res.fused_display
            st.image(to_uint8(mix), caption=f"{100 - alpha}% {src} + {alpha}% fused", width="stretch")
    with tab_diff:
        which = st.radio("Difference from", ["Image A", "Image B"], horizontal=True, key="diff_src")
        show_figure(bundle, f"diff-{which}", lambda: plots.fig_difference(
            res.fused_y, p.y_a if which == "Image A" else p.y_b, f"|Fused - {which}| (brighter = larger change)"))

    # ---- histograms
    st.markdown("<div class='step'>Intensity histograms</div>", unsafe_allow_html=True)
    show_figure(bundle, "hist", lambda: plots.fig_histograms(p.y_a, p.y_b, res.fused_y))

    render_metrics(bundle)
    render_inspector(bundle)


def render_metrics(bundle: ResultBundle) -> None:
    st.markdown("<div class='step'>Quality assessment</div>", unsafe_allow_html=True)
    table = bundle.table.copy()
    selected_row = f"Curvelet | {bundle.selected}"
    baseline = "Pixel average (baseline)"
    curvelet_rows = [r for r in table.index if str(r).startswith("Curvelet")]

    better, worse = compare_rows(table, selected_row, baseline)
    n = len(better) + len(worse)
    msg = f"Your selected strategy (★) beats simple pixel averaging on **{len(better)} of {n}** metrics."
    if worse:
        msg += (f" It is lower on: {', '.join(worse)}. "
                "(Metrics measured against the two *sources* (MI, SSIM) reward results that stay close to both inputs, which a plain average does well. "
                "Read them together with the sharpness metrics, the ground-truth metrics when available, and the pictures.)")
    st.write(msg)
    wins = best_per_metric(table, curvelet_rows)
    counts: dict[str, int] = {}
    for row in wins.values():
        counts[row] = counts.get(row, 0) + 1
    if len(curvelet_rows) > 1 and counts:
        top = max(counts, key=counts.get)
        st.caption(f"Best of the four curvelet strategies: {top.replace('Curvelet | ', '')} "
                   f"(top on {counts[top]} of {len(wins)} metrics).")

    show = table.rename(index=lambda r: f"★ {r}" if r == selected_row else r)
    show = show.rename(columns=lambda c: f"{c} ↓" if c in LOWER_IS_BETTER else c)
    rows_idx = [r for r in show.index if not str(r).startswith("Source")]
    low_cols = [c for c in show.columns if c.rstrip(" ↓") in LOWER_IS_BETTER and c.endswith("↓")]
    # Pre-formatted strings: the dataframe widget would print NaN as "None" otherwise.
    disp = show.apply(lambda col: col.map(lambda v: "-" if pd.isna(v) else f"{v:.4f}"))
    colours = pd.DataFrame("", index=show.index, columns=show.columns)
    for col in show.columns:
        vals = show.loc[rows_idx, col].dropna()
        if vals.empty:
            continue
        best = vals.min() if col in low_cols else vals.max()
        for r in vals.index[vals == best]:
            colours.loc[r, col] = "background-color: #cfe8cf"
    styler = disp.style.apply(lambda _: colours, axis=None).set_properties(**{"text-align": "right"})
    st.dataframe(styler, width="stretch")
    st.caption("Higher is better, except columns marked ↓ (lower is better). Green = best fused row in that column. "
               "Source rows are shown for reference; source-based metrics do not apply to them.")
    cols = [c for c in ("Entropy", "Std Dev", "Spatial Freq", "Avg Gradient", "MI total", "SSIM avg",
                        "PSNR vs ref (dB)", "SSIM vs ref", "RMSE vs ref") if c in table.columns]
    show_figure(bundle, "bars", lambda: plots.fig_metrics_bars(table, cols))
    with st.expander("What do these metrics mean?"):
        for k in cols:
            st.markdown(f"- **{k}**: {METRIC_HELP.get(k, '')}")
        st.caption("All metrics are computed on the luminance (brightness) of the images.")


def render_inspector(bundle: ResultBundle) -> None:
    res = bundle.result
    p = res.prepared
    with st.expander("🔬 Look inside the curvelet transform"):
        show_figure(bundle, "energy", lambda: plots.fig_scale_energy(p.coeffs_a, p.coeffs_b, res.coeffs_fused))
        nscales = p.coeffs_a.num_scales
        which = st.radio("Coefficients of", ["Image A", "Image B", "Fused"], horizontal=True, key="insp_which")
        scale = st.select_slider("Scale", list(range(nscales)), value=min(2, nscales - 1), key="insp_scale",
                                 help="0 = low-pass (coarse); higher = finer detail.")
        coeffs = {"Image A": p.coeffs_a, "Image B": p.coeffs_b, "Fused": res.coeffs_fused}[which]
        show_figure(bundle, f"montage-{which}-{scale}", lambda: plots.fig_scale_montage(
            coeffs, scale, f"{which} - scale {scale} coefficient magnitudes"))
        if nscales > 1:
            st.markdown("**Which source won each coefficient?**")
            c1, c2, c3 = st.columns(3)
            s = c1.select_slider("Detail scale", list(range(1, nscales)), value=min(2, nscales - 1), key="insp_dscale")
            d = c2.select_slider("Direction", [0, 1], key="insp_dir")
            nw = len(p.coeffs_a.bands[s][d])
            w = c3.slider("Wedge", 0, nw - 1, 0, key="insp_wedge")
            show_figure(bundle, f"decision-{s}-{d}-{w}", lambda: plots.fig_band_decision(
                p.coeffs_a, p.coeffs_b, res.coeffs_fused, BandIndex(s, d, w), res.rules.high, res.rules.window))
