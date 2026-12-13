"""Curvelet image fusion dashboard.   Run:  streamlit run app.py"""
from __future__ import annotations

import platform
from importlib import metadata

import streamlit as st

from core import CurveletEngineError
from core.io_validation import ImageValidationError
from ui import components as C
from ui import how_it_works
from ui.samples import list_samples
from ui.styles import CSS

st.set_page_config(page_title="Curvelet Image Fusion", page_icon="🔀", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)
st.markdown(
    "<div class='hero'><h1>Image Fusion with the Discrete Curvelet Transform</h1>"
    "<p>Combine two images into one that keeps the best detail of both. "
    "Upload a pair (or try a sample), press <b>Start Fusion</b>, and inspect the result.</p></div>",
    unsafe_allow_html=True,
)

settings, max_side = C.sidebar_settings()
SECTIONS = ["🔀 Fusion", "📖 How It Works", "ℹ️ About"]
# A section selector (not st.tabs): Streamlit executes every tab on every interaction, which made
# slider moves slow; with a selector only the visible section is computed.
section = st.radio("Section", SECTIONS, horizontal=True, key="nav", label_visibility="collapsed")

if section == SECTIONS[0]:
    samples = list_samples()
    mode = st.radio("Input", ["Upload my images", "Use a sample pair"], horizontal=True, key="input_mode",
                    index=0, help="Samples are simulated pairs made from one sharp photo, so a ground truth exists.")
    use_sample = mode == "Use a sample pair" and bool(samples)
    sample = None
    if mode == "Use a sample pair":
        if not samples:
            st.error("No sample images were found in the samples/ folder.")
        else:
            key = st.selectbox("Sample", list(samples), format_func=lambda k: samples[k].title, key="sample_key")
            sample = samples[key]
            st.caption(sample.note)

    col_a, col_b = st.columns(2)
    with col_a:
        img_a, raw_a = C.input_panel("a", "Image A", max_side, sample.path_a if sample else None, "Image A")
    with col_b:
        img_b, raw_b = C.input_panel("b", "Image B", max_side, sample.path_b if sample else None, "Image B")

    img_gt, raw_gt = None, None
    if sample is not None and sample.path_gt is not None:
        raw_gt = sample.path_gt.read_bytes()
        img_gt = C.cached_load(raw_gt, sample.path_gt.name, max_side)
        st.caption("✅ Ground truth available for this sample: PSNR / SSIM against it will be reported.")
    else:
        with st.expander("Optional: ground-truth image (enables PSNR / SSIM against the truth)"):
            gt_file = st.file_uploader("Ground truth", type=C.UPLOAD_TYPES, key="upload_gt")
            if gt_file is not None:
                try:
                    raw_gt = gt_file.getvalue()
                    img_gt = C.cached_load(raw_gt, gt_file.name, max_side)
                except ImageValidationError as exc:
                    st.error(str(exc))

    ready = img_a is not None and img_b is not None
    current_key = C.make_key(settings, raw_a, raw_b, raw_gt, max_side)
    go = st.button("▶ Start Fusion", type="primary", disabled=not ready, width="stretch", key="btn_start",
                   help=None if ready else "Add both images first.")
    if not ready:
        st.caption("Add Image A and Image B to enable fusion.")

    if go and ready:
        try:
            with st.spinner("Fusing... (first run of a new image size builds the transform windows)"):
                st.session_state["bundle"] = C.run_fusion(img_a, img_b, img_gt, settings, current_key)
        except (ImageValidationError, CurveletEngineError, ValueError) as exc:
            st.session_state.pop("bundle", None)
            st.error(f"Fusion could not be completed: {exc}")

    bundle = st.session_state.get("bundle")
    if bundle is not None:
        if bundle.key != current_key:
            st.warning("Images or settings changed since this result was made. Press **Start Fusion** to update it.")
        C.render_results(bundle)

elif section == SECTIONS[1]:
    bundle = st.session_state.get("bundle")
    how_it_works.render(bundle.result if bundle is not None else None)

else:
    st.header("About this project")
    st.markdown(
        "**Image fusion with the Discrete Curvelet Transform** - a Digital Image Processing project.\n\n"
        "**Transform used.** The curvelet engine is the *Uniform Discrete Curvelet Transform (UDCT)* of Nguyen and Chauris (2010), "
        "from the open-source `curvelets` package. It is a genuine curvelet transform (multi-scale, multi-directional, parabolic scaling, "
        "tight frame, exact reconstruction) but it is **not** the 'wrapping' FDCT of CurveLab; the two use different frequency tilings. "
        "No wavelet or plain Fourier transform is substituted anywhere.\n\n"
        "**Limitations.** Fusion assumes both images show the same scene; automatic alignment handles small shifts, rotations of a few degrees "
        "and (optionally) mild affine distortion, not large viewpoint changes. Quality metrics are objective proxies and should be read together with the pictures."
    )
    def ver(pkg: str) -> str:
        try:
            return metadata.version(pkg)
        except metadata.PackageNotFoundError:
            return "not installed"
    st.table({"Component": ["Python", "NumPy", "SciPy", "OpenCV", "curvelets", "Streamlit", "Matplotlib"],
              "Version": [platform.python_version(), ver("numpy"), ver("scipy"), ver("opencv-python-headless") if ver("opencv-python-headless") != "not installed" else ver("opencv-python"),
                          ver("curvelets"), ver("streamlit"), ver("matplotlib")]})
