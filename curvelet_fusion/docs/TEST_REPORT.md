# Test report

Environment: fresh virtualenv, `pip install -r requirements-dev.txt`, Python 3.12.3, Linux; exact versions in
`requirements-lock.txt`. Command: `python -m pytest tests`. **Result: 190 passed, 0 failed** (about 5 s without the UI tests,
about 65 s for the UI tests).

| File | Tests | What is verified (with real transforms and real images, no mocks) |
|---|---:|---|
| `test_curvelet_engine.py` | 48 | Band structure and parabolic scaling; finest scale is directional (not wavelet); directional selectivity of plane waves; linearity; Parseval; determinism; perfect reconstruction for 7 shapes x 4 configs; padding/cropping; coefficient compatibility; input validation; MSE/PSNR values; validator fails when reconstruction is damaged |
| `test_fusion_rules.py` | 34 | Each rule's definition (incl. complex values, ties, brute-force local energy); spike-robustness claim; all 4 strategies preserve structure/dimensions; fuse(A,A)=A; zero-partner cases; low/high rules touch only their scales; commutativity of averaging; strategies beat sources and pixel average on a real multi-focus pair; amplitude scales 1e-8 to 1e6; constant/zero images |
| `test_io_validation.py` | 19 | PNG 8/16-bit, colour order, path/bytes/file-like loading, alpha, corrupt/empty/unsupported/too-small/NaN input, downscaling, constant-image warning, YCbCr round trip, three size policies |
| `test_registration.py` | 16 | Recovery of known shifts (to 0.15 px) and rotation; minor-shift class; registration lowers error; aligned images untouched; contrast-inverted pair; colour warping; all motion models; invalid arguments |
| `test_metrics.py` | 17 | Entropy, SD, SF, AG hand-computed; MI(X,X)=H(X), symmetry, independence up to the known estimator bias; SSIM properties and equality with scikit-image (1e-9); PSNR; bad input; direction-aware best/compare helpers; NaN handling |
| `test_pipeline_export.py` | 38 | Settings validation; every strategy end to end; odd/small sizes; identical inputs; auto-alignment recovers >3 dB; size policies; colour and mixed grey/colour; both normalisations; constant inputs; determinism; strategy table; 6 scale/wedge configs up to 6 scales and 12 wedges; PNG 8/16-bit round trip, CSV, JSON |
| `test_ui.py` | 18 | The real `app.py` run by Streamlit `AppTest`: clean load, sample flow and downloads, all 4 strategies through the widgets, parameter flow-through, stale-result warning and reset, real file uploads (size mismatch, ground truth), corrupt upload error, misaligned sample auto-aligned, colour samples, How It Works and About sections, interaction speed |

## Bugs found and fixed during testing

1. `CurveletConfig` accepted wedge counts that the library rejects (only multiples of 3 work): now validated early with a clear message.
2. Metrics table treated RMSE as higher-is-better: made direction-aware everywhere (table, highlighting, charts, summary).
3. Missing metric values displayed as "None": table is now pre-formatted ("-").
4. Summary sentence over-credited the pixel-average baseline: replaced by a direction-aware comparison with an explanation of why MI/SSIM-to-sources favour averages.
5. Dashboard slider interactions took about 5 s (all tabs and figures re-rendered): section selector + cached figures, now about 0.3 s.
6. Hero banner clipped under Streamlit's header: padding fixed (verified in a browser).
7. Wrong test premises corrected (spike vs 3x3 window; MI estimator bias) - the code was right, the expectations were not.

## Not covered by automated tests (be aware)

* Visual layout in browsers other than headless Chromium; mobile layout.
* Real-world datasets (only simulated pairs were used).
* Very large images (>2048 px), long-run memory behaviour.
* The optional CurveLab backend does not exist, so it is untested by definition.

Manual check: the app was started with `streamlit run app.py` from the clean environment, the health endpoint returned `ok`, and a
headless Chromium session selected a sample, pressed Start Fusion and opened the results and How It Works pages with 0 page
exceptions and 0 console errors.
