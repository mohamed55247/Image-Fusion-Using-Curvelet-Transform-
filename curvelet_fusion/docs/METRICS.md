# Quality metrics

All metrics work on the luminance scaled to 0-255 (entropy and MI on 8-bit quantised values).
`F` = fused, `A`, `B` = sources, `M x N` = image size. **Higher is better, except RMSE.**

| Metric | Formula | Meaning |
|---|---|---|
| Entropy | `EN = -sum_k p_k log2 p_k` | Information content (bits, max 8) |
| Std Dev | `SD = sqrt(mean((F - mean F)^2))` | Contrast |
| Spatial Frequency | `SF = sqrt(RF^2 + CF^2)`, `RF^2 = sum (F[i,j]-F[i,j-1])^2 / (MN)`, `CF^2` likewise vertically | Overall activity / detail |
| Average Gradient | `AG = mean sqrt(((F[i,j+1]-F[i,j])^2 + (F[i+1,j]-F[i,j])^2) / 2)` | Sharpness |
| Mutual Information | `MI(X;F) = sum p(x,f) log2(p(x,f)/(p(x)p(f)))`, `MI total = MI(A;F)+MI(B;F)` | Source information retained in F |
| SSIM | Gaussian window 11x11, sigma 1.5, `C1=(0.01*255)^2`, `C2=(0.03*255)^2`; reported for (A,F), (B,F) and their mean | Structural similarity |
| PSNR vs ref | `10 log10(255^2 / MSE)` | Only with ground truth |
| SSIM vs ref | as SSIM | Only with ground truth |
| RMSE vs ref | `sqrt(MSE)` | Only with ground truth; **lower is better** |

Verification: SSIM equals `scikit-image` to 1e-9; `MI(X;X) = H(X)`; SF and AG are hand-checked in the tests.

## How to read them (known pitfalls, observed in the experiments)

* **Source-based MI and SSIM reward averages.** A pixel average sits "between" A and B, so it is similar to both;
  in the experiments it beats curvelet fusion on MI and SSIM(A,F)/(B,F) while being 9 dB *worse* against ground truth.
  Trust ground-truth metrics when you have them.
* **SF/AG reward any edge, including artefacts.** With alignment switched off on a misaligned pair, SF went *up*
  (16.3 vs 15.0) while PSNR fell from 32.9 to 21.2 dB, because ghost edges add gradient.
* **MI estimator bias.** The histogram (plug-in) estimator is biased upward by about `(Kx-1)(Ky-1)/(2 N ln 2)` bits
  (about 0.56 bit for a 256x256 image, 0.045 bit for 1 megapixel). Compare MI only between results of the same size.
* Entropy and SD say nothing about correctness: noise raises both.
* All metrics are computed on luminance only.
