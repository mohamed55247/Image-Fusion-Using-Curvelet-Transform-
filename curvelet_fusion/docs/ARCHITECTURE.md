# Architecture

## Layers

```
 app.py ──► ui/ (widgets, How It Works, figure cache)      Streamlit only
              │
              ▼
          viz/plots.py (Matplotlib figures)                 no Streamlit
              │
              ▼
          core/  ── pipeline ─► registration, fusion_rules, metrics, export, io_validation
                       │
                       ▼
                 curvelet engine: curvelet_backend (interface) ─► backends/udct_backend ─► `curvelets` library
```

Rule: **`core` never imports Streamlit or Matplotlib**; `viz` never imports Streamlit; only `ui` and `app.py` do.
Consequently the whole algorithm is testable, scriptable and reusable without the dashboard.

## Modules

| Module | Responsibility |
|---|---|
| `core/curvelet_types.py` | `CurveletConfig`, `CurveletCoefficients` (`bands[scale][direction][wedge]`), `map_bands` (apply a function band by band, optionally across two sources) |
| `core/curvelet_backend.py` | Backend interface, input validation, error types, registry (`get_backend`) |
| `core/backends/udct_backend.py` | UDCT engine: finds the valid padded size, mirror-pads, decomposes, validates structure, inverts, crops; `frequency_windows()` for visualisation |
| `core/padding.py` | Mirror extension / crop |
| `core/reconstruction.py` | MSE, PSNR, round-trip validation, synthetic test image |
| `core/io_validation.py` | Decode and validate files, normalise bit depth, colour spaces, size matching |
| `core/registration.py` | Gradient-based alignment check, phase-correlation + ECC registration |
| `core/fusion_rules.py` | Low/high rules, selection masks, `fuse_coefficients` |
| `core/pipeline.py` | `FusionSettings`, `FusionPipeline.prepare/fuse/run/compare_strategies`, `comparison_table` |
| `core/metrics.py` | All quality metrics, direction-aware comparison helpers |
| `core/export.py` | PNG (8/16-bit), CSV, JSON |
| `viz/plots.py` | Every figure |
| `ui/components.py` | Sidebar, upload panels, results, metrics, inspector |
| `ui/how_it_works.py` | Explanation page driven by real data |
| `ui/figcache.py` | Renders each figure once, caches PNG bytes (keeps interaction fast) |

## Data flow

1. `load_image` → `LoadedImage` (RGB float [0,1], metadata, warnings).
2. `FusionPipeline.prepare`: size-match → luminance → alignment check / registration → curvelet decomposition of both luminances → `PreparedInputs`.
3. `FusionPipeline.fuse`: `fuse_coefficients` → `backend.reconstruct` → normalise → colour re-assembly → metrics → `FusionResult`.
4. `compare_strategies` re-runs step 3 for all 4 rule combinations on the *same* decomposition.

## Design decisions

* **Backend abstraction**: a second genuine curvelet implementation (e.g. CurveLab through `curvelops`) only needs a subclass + `register_backend`.
* **Structure preservation**: fusion can only go through `map_bands`, which refuses incompatible inputs and shape changes; the inverse re-validates the layout.
* **Fail early, clearly**: invalid parameters (e.g. wedges not a multiple of 3) are rejected at construction with user-readable messages.
* **Honest labelling**: every result carries the backend's exact algorithm name.
* **Section selector instead of tabs** in the dashboard: Streamlit executes all tabs on each interaction, which made sliders slow.
