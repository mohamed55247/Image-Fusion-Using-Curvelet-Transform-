# Image Fusion with the Discrete Curvelet Transform

A Digital Image Processing project: fuse two images (multi-focus, multi-exposure, or any
registered pair) in the **curvelet domain**, evaluate the result with objective metrics, and
explore everything in a Streamlit dashboard.

> **Which curvelet transform?** The engine uses the **Uniform Discrete Curvelet Transform (UDCT)**
> (Nguyen & Chauris, 2010) from the open-source `curvelets` package. It is a genuine curvelet
> transform (multi-scale, multi-directional, parabolic scaling, tight frame, exact reconstruction),
> but it is **not** the "wrapping" FDCT of CurveLab (Candès et al., 2006). CurveLab needs a separate
> registration/download and a source build, so it is not bundled. Name the transform **UDCT** in
> reports. No wavelet or plain Fourier transform is substituted anywhere. See `docs/CURVELET_MATH.md`.

## Features

| Area | What is implemented (all covered by automated tests) |
|---|---|
| Input | PNG/JPG/BMP/TIFF/WebP, 8/16-bit, grayscale or colour, size-mismatch handling (resize / crop / error), corrupt-file errors |
| Alignment | Edge-based alignment check (shift, rotation, scale) and automatic registration (phase correlation + ECC) |
| Transform | Curvelet decomposition / exact inverse, any image size (mirror padding), 3-6 scales, 3-12 wedges |
| Fusion | Low band: **average** or **max-abs**; detail bands: **max-abs** or **local energy**; colour via luminance + chroma blend |
| Output | Clip or stretch normalisation, 8/16-bit PNG, metrics CSV, JSON report, comparison figure |
| Metrics | Entropy, Std Dev, Spatial Frequency, Average Gradient, Mutual Information, SSIM (+ PSNR/SSIM/RMSE with ground truth) |
| Dashboard | Two upload panels, sample pairs, settings, Start Fusion, before/after (side-by-side, blend slider, difference), histograms, metric table + charts, coefficient inspector, downloads, **How It Works** with live equations/figures |

## Quick start

Requires **Python 3.11 or newer** (a requirement of the `curvelets` package).

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py                 # opens http://localhost:8501
```

1. Choose **Use a sample pair** (or upload your own Image A and Image B).
2. Leave the settings on their defaults, press **Start Fusion**.
3. Scroll down: fused image, comparisons, histograms, metrics, downloads.

Developers / examiners:

```bash
pip install -r requirements-dev.txt
python -m pytest tests               # full suite (about 1.5-3 minutes)
python validate_engine.py            # transform round-trip: MSE / PSNR
python scripts/run_experiments.py    # regenerates docs/EXPERIMENTS.md and results/
```

## Use it from Python

```python
from core.io_validation import load_image
from core.pipeline import FusionPipeline, FusionSettings

a, b = load_image("a.png"), load_image("b.png")
pipe = FusionPipeline(FusionSettings(low_rule="average", high_rule="local_energy", window=5))
result = pipe.run(a, b)
print(result.metrics)                       # Entropy, SD, SF, AG, MI, SSIM ...
from core.export import save_png
save_png("fused.png", result.fused_display)
```

## Project layout

```
app.py                  Streamlit entry point
core/                   algorithms, no UI code
  curvelet_*.py, backends/   curvelet engine (decompose / reconstruct), UDCT backend
  io_validation.py      loading, validation, colour spaces, size matching
  registration.py       alignment check + registration
  fusion_rules.py       coefficient fusion rules
  pipeline.py           end-to-end workflow, strategy comparison
  metrics.py            quality metrics      export.py   PNG/CSV/JSON export
viz/plots.py            all Matplotlib figures
ui/                     dashboard components, How It Works, samples loader
samples/                simulated demo pairs with ground truth (+ manifest.json)
scripts/                make_samples.py, run_experiments.py
tests/                  pytest suite
docs/                   architecture, mathematics, rules, metrics, results, limitations, viva
```

## Results in one paragraph

On the simulated multi-focus pairs, curvelet fusion reaches about 39 dB PSNR against the ground truth versus
about 30 dB for plain pixel averaging (and 26-29 dB for the sources). On the simulated multi-exposure pair it
produces much more detail but is **less faithful** than pixel averaging (22.4 vs 23.4 dB), and the max-abs
low-band rule is a poor choice there. Full tables and honest discussion: `docs/EXPERIMENTS.md`.

## Limitations (short)

Simulated sample pairs only; alignment handles small shifts/rotations, not large viewpoint changes; images
larger than 1024 px are downscaled by default; UDCT is not CurveLab FDCT; objective metrics are proxies.
Details: `docs/LIMITATIONS.md`.

## Troubleshooting

* `pip` cannot find `curvelets`: check `python --version` (needs 3.11+).
* Port in use: `streamlit run app.py --server.port 8600`.
* "Cannot build a ... curvelet transform": use fewer scales for very small images.

## References

* Candès, Demanet, Donoho, Ying. *Fast Discrete Curvelet Transforms.* Multiscale Model. Simul. 5(3), 2006.
* Nguyen, Chauris. *Uniform Discrete Curvelet Transform.* IEEE Trans. Signal Processing, 2010.
* Wang, Bovik, Sheikh, Simoncelli. *Image Quality Assessment: From Error Visibility to Structural Similarity.* IEEE TIP 13(4), 2004.
* Evangelidis, Psarakis. *Parametric Image Alignment Using Enhanced Correlation Coefficient Maximization.* IEEE TPAMI 30(10), 2008.
