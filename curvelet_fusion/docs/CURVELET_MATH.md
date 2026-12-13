# Mathematics of the curvelet engine

## 1. What a curvelet transform is
Curvelets are multi-scale, multi-directional atoms obeying **parabolic scaling**
(length ~ width^2). At scale j, orientation l and position k the coefficient is

    c(j,l,k) = < f , phi_{j,l,k} >

and, because the system is a tight frame, `f = sum c(j,l,k) phi_{j,l,k}`.
Edges and curves in images are represented by few large coefficients, which is
why curvelets suit image fusion.

## 2. Frequency-domain construction
Each atom is defined by a frequency window `U_{j,l}(w) = W_j(|w|) * V_{j,l}(angle(w))`:
a radial window (picks the scale, an annulus) times an angular window (picks the
orientation, a wedge). Windows are built so that

    sum_{j,l} |U_{j,l}(w)|^2 = 1   for all w            (partition of unity)

which gives **Parseval**:  `sum |c|^2 = sum |f|^2`.

## 3. The Uniform Discrete Curvelet Transform (this project's backend)
For a `P x Q` image, `X = FFT2(x)`:

* **Analysis**, per band: `c_{j,l} = IFFT2( fold_{j,l}( U_{j,l} * X ) )`.
  `fold` periodises the compactly supported windowed spectrum onto a smaller
  grid (uniform decimation). Fine-scale wedges are long and thin, so their
  coefficient grids are long and thin.
* **Synthesis**: unfold, multiply by `U_{j,l}`, sum all bands, `IFFT2`.
* **Parameter rule**: `wedges_per_direction` must be a multiple of 3 (the decimation-ratio formula divides by 3); 3, 6, 9, 12 were verified.
* **Layout**: `bands[scale][direction][wedge]`. Scale 0 = one low-pass band.
  Scale s >= 1 has 2 directions with `wedges_per_direction * 2^(s-1)` wedges each.
  Total bands = `1 + sum_{s>=1} 2 * wedges_per_direction * 2^(s-1)`
  (4 scales, 3 wedges: `1 + 2(3+6+12) = 43`).
* **Redundancy**: about 2x (measured 2.03x): there are about twice as many
  complex coefficients as pixels.
* Linear, so for fusion weights `T(a x + b y) = a T x + b T y` (tested).

Source: Nguyen & Chauris, "Uniform Discrete Curvelet Transform", IEEE Trans.
Signal Processing, 2010. Reference FDCT: Candes, Demanet, Donoho & Ying,
"Fast Discrete Curvelet Transforms", Multiscale Model. Simul. 5(3), 2006.

**UDCT is not CurveLab's wrapping FDCT.** Both are genuine curvelet transforms
but tile the frequency plane and arrange coefficients differently. Name the
transform "UDCT" in any report.

## 4. Handling arbitrary image sizes
Exact inversion needs each side divisible by a transform-specific multiple
(4 scales / 3 wedges: 8; 4 scales / 6 wedges: 16). With `E` = mirror extension
(bottom/right) and `C` = crop (`C E = I`):

    x_hat = C( T^{-1}( T( E x ) ) ) = x

The multiple is discovered from the library itself, not hard-coded.
Note the FFT assumes periodic borders; reflection reduces, but does not remove,
border effects in *modified* (e.g. fused) coefficients.

## 5. Error measures
    MSE  = (1/N) sum (x - x_hat)^2
    PSNR = 10 log10( R^2 / MSE ),  R = max(x) - min(x)   (+inf if MSE = 0)
    Parseval ratio = sum |c|^2 / sum |x_padded|^2   (expected 1.0)

Float64 rounding gives MSE of about 1e-32 and PSNR above 300 dB; the pass
threshold is MSE <= 1e-20 (PSNR above roughly 200 dB for unit-range images).
