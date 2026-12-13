"""The 'How It Works' tab.

Everything displayed here is computed live by the real engine (real windows, real
coefficients, a real reconstruction test); the only static content is the text
and the equations.
"""
from __future__ import annotations

import pandas as pd
import streamlit as st

from core import CurveletConfig, get_backend, validate_reconstruction
from core.curvelet_types import BandIndex
from core.io_validation import load_image
from core.pipeline import FusionPipeline, FusionResult, FusionSettings
from viz import plots
from .figcache import show_figure
from .samples import list_samples

PIPELINE_DOT = """
digraph G {
  rankdir=LR; bgcolor="transparent";
  node [shape=box, style="rounded,filled", fillcolor="#e3eef8", color="#12486b", fontname="Helvetica", fontsize=11];
  edge [color="#12486b"];
  A [label="Image A"]; B [label="Image B"];
  V [label="1. Validate\\n& align"];
  DA [label="2. Curvelet\\ndecompose A"]; DB [label="2. Curvelet\\ndecompose B"];
  F [label="3. Fuse\\ncoefficients", fillcolor="#fde8cf"];
  R [label="4. Inverse\\ncurvelet"]; N [label="5. Normalise\\n& export"]; Q [label="6. Quality\\nmetrics"];
  A -> V; B -> V; V -> DA; V -> DB; DA -> F; DB -> F; F -> R -> N -> Q;
}
"""


@st.cache_resource(show_spinner="Preparing a live demonstration...")
def demo_result() -> FusionResult | None:
    samples = list_samples()
    if not samples:
        return None
    s = samples.get("multifocus_gray") or next(iter(samples.values()))
    pipeline = FusionPipeline(FusionSettings(alignment="off"))
    return pipeline.run(load_image(s.path_a, max_side=512), load_image(s.path_b, max_side=512))


@st.cache_resource(show_spinner=False)
def tiling_figure(num_scales: int, wedges: int, shape: tuple[int, int]):
    backend = get_backend("udct", CurveletConfig(num_scales, wedges))
    return plots.fig_frequency_tiling(backend.frequency_windows(shape), num_scales)


def _structure_table(res: FusionResult) -> pd.DataFrame:
    c = res.prepared.coeffs_a
    rows = []
    for s in range(c.num_scales):
        bands = [b for i, b in c.iter_bands() if i.scale == s]
        shapes = sorted({b.shape for b in bands})
        rows.append({
            "Scale": s,
            "Role": "low-pass (smooth content)" if s == 0 else "detail (edges, textures)",
            "Directions": len(c.bands[s]),
            "Wedges / direction": len(c.bands[s][0]),
            "Bands": len(bands),
            "Band sizes (WxH)": ", ".join(f"{w}x{h}" for h, w in shapes[:2]) + (" ..." if len(shapes) > 2 else ""),
            "Coefficients": int(sum(b.size for b in bands)),
        })
    return pd.DataFrame(rows).set_index("Scale")


def render(user_result: FusionResult | None) -> None:
    res = user_result or demo_result()
    st.header("How it works")
    if res is None:
        st.warning("Sample images are missing, so the live demonstrations are unavailable.")
        return
    src = "your fusion result" if user_result is not None else "a built-in sample pair (multi-focus, grayscale)"
    st.caption(f"Every picture below is computed live by the curvelet engine from {src}.")
    cfg = res.prepared.coeffs_a.config
    p = res.prepared

    st.subheader("The pipeline")
    st.graphviz_chart(PIPELINE_DOT, width="stretch")

    st.subheader("1. What is a curvelet?")
    st.markdown(
        "Wavelets describe *points* well but need many coefficients to follow a smooth *edge*. "
        "**Curvelets** are elongated, oriented, needle-like atoms whose shape obeys **parabolic scaling**: "
        "at every finer scale the atom becomes much longer than it is wide, so a few of them can trace a curved edge."
    )
    st.latex(r"\text{width} \;\approx\; \text{length}^{2}")
    st.markdown("An image $f$ is described by the coefficients $c_{j,\\ell,k}$, where $j$ is the **scale**, "
                "$\\ell$ the **orientation** and $k$ the **position** of the atom $\\varphi_{j,\\ell,k}$:")
    st.latex(r"c_{j,\ell,k} = \langle f,\varphi_{j,\ell,k}\rangle = \int f(x)\,\overline{\varphi_{j,\ell,k}(x)}\,dx"
             r"\qquad\qquad f = \sum_{j,\ell,k} c_{j,\ell,k}\,\varphi_{j,\ell,k}")
    st.markdown("The system is a **tight frame**, so energy is preserved (Parseval):")
    st.latex(r"\sum_{j,\ell,k}\left|c_{j,\ell,k}\right|^{2} = \lVert f\rVert^{2}")

    st.subheader("2. Scales and directions: the frequency tiling")
    st.markdown(
        "In the frequency domain each curvelet owns one **wedge-shaped window** "
        "$U_{j,\\ell}(\\omega)=W_j(|\\omega|)\\,V_{j,\\ell}(\\theta)$: a ring picks the scale, an angular sector picks the direction. "
        "The windows overlap smoothly and add up to exactly one, which is what makes perfect reconstruction possible:"
    )
    st.latex(r"|U_{0}(\omega)|^{2}+\sum_{j\ge1,\ell}\Big(|U_{j,\ell}(\omega)|^{2}+|U_{j,\ell}(-\omega)|^{2}\Big)=1")
    st.markdown(f"Below are the **real windows** of this engine for your configuration "
                f"({cfg.num_scales} scales, {cfg.wedges_per_direction} wedges per direction at the coarsest detail scale). "
                "The number of wedges doubles at every finer scale:")
    st.latex(r"n_{\text{wedges}}(s)=w\cdot 2^{\,s-1}\ \text{per direction}\quad (s\ge1)")
    show_figure(res, f"tiling-{cfg.num_scales}-{cfg.wedges_per_direction}", lambda: tiling_figure(
        cfg.num_scales, cfg.wedges_per_direction, p.coeffs_a.padded_shape))
    st.markdown("Actual structure of the decomposition just computed:")
    st.dataframe(_structure_table(res), width="stretch")

    st.subheader("3. Decomposition: low- and high-frequency coefficients")
    st.markdown(
        "**Scale 0 (low-pass)** holds the smooth, large-scale content: overall brightness and shapes. "
        "**Scales 1 and up (high-frequency)** hold edges and textures, separated by direction. "
        "In the Fourier domain, with $\\hat f=\\mathrm{FFT}(f)$, each band is obtained by windowing and decimating:"
    )
    st.latex(r"c_{j,\ell}=\mathrm{IFFT}\Big(\mathrm{fold}_{j,\ell}\big(U_{j,\ell}\cdot\hat f\big)\Big)")
    show_figure(res, "overview", lambda: plots.fig_decomposition_overview(p.y_a, p.coeffs_a))
    scale = st.select_slider("Show every band of scale", list(range(cfg.num_scales)),
                             value=min(2, cfg.num_scales - 1), key="hiw_scale")
    show_figure(res, f"hiw-montage-{scale}", lambda: plots.fig_scale_montage(p.coeffs_a, scale, f"Image A - scale {scale}"))
    st.caption("Bright = large coefficient = a strong edge in that band's direction at that position.")

    st.subheader("4. Fusion rules")
    st.markdown("Both images are decomposed with the same transform, so band $(j,\\ell)$ of A and of B line up "
                "coefficient by coefficient. Let $C^{A}$, $C^{B}$ be corresponding coefficients.")
    st.markdown("**Low-frequency band** (scale 0):")
    st.latex(r"\text{average: } C^{F}=\tfrac12\left(C^{A}+C^{B}\right)\qquad"
             r"\text{max-abs: } C^{F}=\begin{cases}C^{A}&|C^{A}|\ge|C^{B}|\\ C^{B}&\text{otherwise}\end{cases}")
    st.markdown("**High-frequency bands** (scales $\\ge1$): a large coefficient means a strong edge, so keep the stronger source. "
                "Max-abs decides coefficient by coefficient; **local energy** decides over a neighbourhood $\\mathcal N$, "
                "which is more robust to isolated noise spikes:")
    st.latex(r"E^{X}(k)=\frac{1}{|\mathcal N|}\sum_{m\in\mathcal N(k)}\left|C^{X}(m)\right|^{2},\qquad "
             r"C^{F}(k)=\begin{cases}C^{A}(k)&E^{A}(k)\ge E^{B}(k)\\ C^{B}(k)&\text{otherwise}\end{cases}")
    st.markdown(f"Live example from {src}: the map shows **which source supplied each coefficient** "
                f"under the high-frequency rule *{res.rules.high.replace('_', ' ')}*.")
    nscales = p.coeffs_a.num_scales
    c1, c2, c3 = st.columns(3)
    s = c1.select_slider("Detail scale", list(range(1, nscales)), value=min(2, nscales - 1), key="hiw_dscale")
    d = c2.select_slider("Direction", [0, 1], key="hiw_dir")
    w = c3.slider("Wedge", 0, len(p.coeffs_a.bands[s][d]) - 1, 0, key="hiw_wedge")
    show_figure(res, f"hiw-decision-{s}-{d}-{w}", lambda: plots.fig_band_decision(
        p.coeffs_a, p.coeffs_b, res.coeffs_fused, BandIndex(s, d, w), res.rules.high, res.rules.window))
    st.caption("Red = coefficient taken from image A, blue = from image B. In a multi-focus pair each source wins where it is sharp.")

    st.subheader("5. Inverse reconstruction")
    st.markdown("The fused coefficients are summed back into an image by the inverse transform "
                "(unfold, multiply by the windows, add all bands, inverse FFT):")
    st.latex(r"F=\mathcal C^{-1}\{C^{F}\}=\sum_{j,\ell,k} C^{F}_{j,\ell,k}\,\varphi_{j,\ell,k}")
    st.markdown("Without fusion the round trip is exact. Live test on this image (decompose, then reconstruct, nothing changed):")
    rep = res.__dict__.get("_recon_report")
    if rep is None:
        rep = res.__dict__["_recon_report"] = validate_reconstruction(get_backend("udct", cfg), p.y_a)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("MSE", f"{rep.mse:.1e}")
    m2.metric("PSNR", f"{rep.psnr_db:.0f} dB")
    m3.metric("Energy ratio (Parseval)", f"{rep.energy_ratio:.6f}")
    m4.metric("Result", "PASS" if rep.passed else "FAIL")
    st.latex(r"\mathrm{MSE}=\frac1{MN}\sum_{i,j}\big(f_{ij}-\hat f_{ij}\big)^{2}\qquad"
             r"\mathrm{PSNR}=10\log_{10}\frac{R^{2}}{\mathrm{MSE}}")

    st.subheader("6. Normalisation and colour")
    st.markdown("The reconstruction can leave the displayable range slightly. It is either **clipped** or **stretched**:")
    st.latex(r"F_{\text{clip}}=\min(\max(F,0),1)\qquad F_{\text{stretch}}=\frac{F-\min F}{\max F-\min F}")
    st.markdown("For colour inputs the transform is applied to the **luminance** only; the colour (chroma) of the two images "
                "is blended per pixel, weighted by how colourful each source is:")
    st.latex(r"Y=0.299R+0.587G+0.114B\qquad w_A=\frac{|Cb_A-\tfrac12|+|Cr_A-\tfrac12|}{\text{same for A and B}}")

    st.subheader("7. Quality metrics")
    st.latex(r"\mathrm{EN}=-\sum_k p_k\log_2 p_k\qquad \mathrm{SF}=\sqrt{RF^{2}+CF^{2}}\qquad "
             r"\mathrm{MI}(X;F)=\sum p(x,f)\log_2\frac{p(x,f)}{p(x)p(f)}")
    st.latex(r"\mathrm{SSIM}(x,f)=\frac{(2\mu_x\mu_f+C_1)(2\sigma_{xf}+C_2)}{(\mu_x^{2}+\mu_f^{2}+C_1)(\sigma_x^{2}+\sigma_f^{2}+C_2)}")
    st.caption("Full definitions: docs/METRICS.md.")
