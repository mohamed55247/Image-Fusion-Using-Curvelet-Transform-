# Limitations

1. **Transform**: UDCT, not CurveLab's wrapping FDCT. Different tiling and coefficient layout; the conclusions of
   curvelet-based fusion carry over qualitatively, but numbers would differ with the original FDCT.
2. **Test data**: the bundled pairs are *simulated* from sharp photographs (Gaussian blur, gain/clipping, a warp).
   They provide ground truth but are not real multi-focus or infrared/visible captures. Real data (noise,
   parallax, sensor differences) was not evaluated.
3. **Registration**: gradient-based ECC handles shifts, rotations of a few degrees and mild affine distortion; large
   viewpoint changes, parallax or non-rigid motion are not handled. Reliability is reported (`unknown` when the images
   share too little structure). Border pixels exposed by warping are filled by replication.
4. **Multi-exposure**: max-abs on the low band copies one exposure's brightness; no tone-mapping or exposure weighting
   is implemented, so fusion fidelity there is below plain averaging (see `docs/EXPERIMENTS.md`).
5. **Size**: images above 1024 px on the longer side are downscaled by default (adjustable up to 2048). Memory use is
   roughly 2 complex coefficient sets per image.
6. **Boundaries**: the FFT-based transform assumes periodic borders; mirror padding reduces but does not remove
   border effects in modified (fused) coefficients.
7. **Metrics** are objective proxies (see `docs/METRICS.md`); no perceptual user study was done.
8. **Colour**: only luminance is fused with the curvelet rules; chroma uses a simple colourfulness-weighted blend.
9. **UI testing**: the Streamlit app was exercised with Streamlit's `AppTest` runner and a headless Chromium session;
   it has not been tested on many browsers or on mobile.
10. **Wedge counts** must be multiples of 3 (library constraint); only 3, 6, 9, 12 are offered.
