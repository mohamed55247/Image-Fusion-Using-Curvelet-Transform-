# Fusion rules

Both images are decomposed with the same transform, so band `(j, l)` of A and B correspond coefficient by
coefficient. `a`, `b` = coefficients of A and B, `F` = fused.

## Low-frequency band (scale 0)

| Rule | Definition | Behaviour |
|---|---|---|
| `average` | `F = (a + b) / 2` | Smooth, preserves overall brightness; the safe default |
| `max_abs` | `F = a if |a| >= |b| else b` | Takes the source with the stronger low-pass energy; can copy one image's brightness wholesale |

## High-frequency bands (scales >= 1)

| Rule | Definition | Behaviour |
|---|---|---|
| `max_abs` | `F = a if |a| >= |b| else b` | Keeps the strongest edge at every coefficient; sharpest, but a single noise spike can win |
| `local_energy` | `E_X = mean over N x N window of |X|^2`; `F = a if E_a >= E_b else b` | Region-based: neighbouring coefficients (same edge) come from the same source; more robust to isolated noise |

Details: coefficients are complex in the real UDCT, so `|.|` is the modulus. The window works on each band's own
(periodic) coefficient grid and shrinks if it is larger than the band. Ties go to image A. Every rule *selects or
averages existing coefficients*, so band shapes and the band structure are preserved exactly.

## Colour

Fusion runs on luminance `Y = 0.299 R + 0.587 G + 0.114 B`. Chroma is blended per pixel with weights
`w_X = |Cb_X - 0.5| + |Cr_X - 0.5|` (a grey source has weight 0, so a grey + colour pair keeps the colour).
The result is converted back to RGB and clipped.

## Normalisation

`clip`: `F' = min(max(F, 0), 1)` (keeps brightness; reports how many pixels were changed).
`stretch`: `F' = (F - min F) / (max F - min F)` (full range; changes brightness).

## Choosing a strategy (from `docs/EXPERIMENTS.md`, simulated data)

* Multi-focus: `average + max_abs` gave the best fidelity (about 39 dB PSNR); `local_energy` was within about 0.4 dB.
* Multi-exposure: `max_abs` on the low band reproduced the over-exposed image's brightness (10.8 dB PSNR);
  `average` for the low band is the right choice there.
* These are results on simulated pairs, not universal rankings. Noisy real data may favour `local_energy`.
