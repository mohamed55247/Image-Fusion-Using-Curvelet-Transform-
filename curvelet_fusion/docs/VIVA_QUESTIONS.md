# Viva questions and answers (30)

**1. What is image fusion and why is it useful?**
Combining two or more images of the same scene into one that carries the useful information of all inputs: for
example two photos with different focus depths, or different exposures. The result is more informative than any single input.

**2. Why not just average the two images?**
Averaging halves the contrast of every feature that exists in only one image and blurs sharp content with blurred
content. In my multi-focus experiment averaging gave about 30 dB PSNR against ground truth, curvelet fusion about 39 dB.

**3. What is a curvelet?**
A multi-scale, multi-directional, elongated atom that obeys parabolic scaling (width ~ length^2). Because of this shape,
a small number of curvelets can follow a smooth curved edge.

**4. Why curvelets instead of wavelets for fusion?**
Separable 2-D wavelets see only horizontal, vertical and diagonal directions and need many coefficients along a curved
edge. Curvelets have many orientations at fine scales and represent edges sparsely, so choosing "the stronger edge" per
coefficient is more meaningful.

**5. What is parabolic scaling?**
At scale `2^-j` the atom has length ~ `2^(-j/2)` and width ~ `2^-j`, i.e. width ~ length^2. The wedge count therefore
doubles every second dyadic scale in the continuous theory; in this UDCT implementation it doubles at each finer scale.

**6. How is a curvelet transform defined in the frequency domain?**
Each band has a window `U_{j,l}(w) = W_j(|w|) V_{j,l}(angle(w))`: a radial window selecting the scale and an angular
window selecting the direction. The windows form a partition of unity, `sum |U|^2 = 1` (with each band-pass wedge paired
with its mirror), which makes the transform a tight frame.

**7. What is a tight frame and why does it matter here?**
A redundant system with `sum |c|^2 = ||f||^2` (Parseval) and exact reconstruction by the adjoint. It means the energy of
the coefficients equals the image energy, and decomposing then reconstructing returns the original. I verified the energy
ratio is 1.000000000000 and MSE about 1e-32.

**8. Which transform did you actually use? Is it the FDCT?**
The Uniform Discrete Curvelet Transform (UDCT, Nguyen & Chauris 2010) from the `curvelets` package. It is a genuine
curvelet transform but not CurveLab's wrapping FDCT (Candes et al. 2006), which needs a separate licensed download and a
source build. I state this in the README, the app and the reports.

**9. How does the FDCT by wrapping differ from UDCT?**
Wrapping FDCT tiles the frequency plane with shears of a Cartesian window and "wraps" each parallelogram onto a rectangle;
its redundancy is considerably higher (several-fold; see the paper for exact figures). UDCT uses uniform decimation of
each band and has about 2x redundancy (measured 2.03x here). Both are tight-frame curvelet constructions.

**10. What is the structure of the coefficients?**
`bands[scale][direction][wedge]`: scale 0 is one low-pass band; scales 1..S-1 each have 2 directions with
`w * 2^(s-1)` wedges. With 4 scales and w = 3 there are `1 + 2(3+6+12) = 43` bands.

**11. What are low- and high-frequency coefficients?**
Scale 0 (low-pass) holds smooth content: overall brightness and large shapes. Scales >= 1 hold edges and texture,
separated by orientation and scale.

**12. Why must wedges per direction be a multiple of 3?**
The UDCT decimation-ratio formula divides by 3; the library rejects other values (I found this by experiment: 4, 5, 8
failed and 3, 6, 9, 12 worked) and the code now validates it up front.

**13. Why does the image need padding?**
Exact inversion requires each side to be a multiple of a size determined by the scales/wedges (8 for 4 scales, 3 wedges).
I mirror-pad up to that size, transform, invert, and crop; `crop(T^-1 T pad(x)) = x` so exactness is preserved.

**14. Describe your fusion pipeline.**
Load/validate, match sizes, check alignment (register if needed), curvelet-decompose both luminances, fuse
coefficients band by band, inverse transform, normalise, restore colour, compute metrics.

**15. Which fusion rules did you implement?**
Low band: average and max-abs. Detail bands: max-abs and local energy. Four combinations; all four can be compared in one run.

**16. Why use max-abs for detail bands?**
A large coefficient magnitude means a strong edge/texture in that direction at that position, so the sharper source
wins. In a multi-focus pair each source is sharp in a different region.

**17. What does the local-energy rule add?**
It decides over a neighbourhood using the mean squared magnitude, so a noise spike alone cannot win and neighbouring
coefficients of one edge come from the same source. A test shows an isolated spike wins under max-abs but loses under an
11x11 local energy window (a 3x3 window is not enough to dilute it).

**18. Why is averaging the usual low-band rule?**
The low band carries overall brightness; both sources describe the same illumination, so averaging keeps it stable.
Max-abs copies whichever source is brighter: in my multi-exposure test that reproduced the over-exposed image (10.8 dB).

**19. Why is image alignment important, and how do you check it?**
Coefficients are combined at identical positions, so misalignment creates ghost edges. I compute gradient-magnitude maps,
estimate a warp with phase correlation + ECC, and report mean displacement in pixels (aligned < 0.5, minor < 2, else misaligned).

**20. Why use gradient maps for alignment?**
Edges are more consistent across sensors than intensities (even under contrast inversion, which is tested), so the
check also works for multi-modal pairs.

**21. What happens if alignment is not corrected?**
On the misaligned sample PSNR against ground truth fell from 32.9 dB (auto-aligned) to 21.2 dB (off), although spatial
frequency was higher because ghost edges add gradient.

**22. How do you handle colour images?**
The transform runs on luminance Y; chroma (Cb, Cr) is blended per pixel with weights proportional to colourfulness, then
converted back to RGB. Grey inputs have neutral chroma and so contribute no colour.

**23. What does normalisation do?**
The reconstruction can slightly exceed [0, 1]. `clip` truncates (and reports the share of pixels changed); `stretch`
rescales to the full range at the cost of changing brightness.

**24. Which metrics did you implement and what do they measure?**
Entropy (information), standard deviation (contrast), spatial frequency and average gradient (detail/sharpness), mutual
information (source information retained), SSIM (structural similarity to the sources), and with ground truth PSNR, SSIM
and RMSE.

**25. Why can metrics disagree?**
Source-based MI/SSIM favour averages, SF/AG favour any edges including artefacts, entropy rises with noise. Therefore I
report several metrics, mark the lower-is-better RMSE correctly, and use ground-truth metrics where available.

**26. How did you verify SSIM?**
My implementation matches `scikit-image` (Gaussian window, population covariance) to 1e-9 in a test, and SSIM(x, x) = 1.

**27. What results did you obtain?**
Multi-focus: about 39 dB PSNR / 0.99 SSIM against truth versus about 30 dB / 0.93 for averaging. Multi-exposure:
sharper (SF 27 vs 16.5) but less faithful than averaging (22.4 vs 23.4 dB). See `docs/EXPERIMENTS.md`.

**28. How did you test the system?**
An automated pytest suite covering the transform (round trip, Parseval, linearity, directionality, all sizes/configs),
all fusion rules, registration, metrics (hand-computed values), the pipeline (all strategies, colour, size mismatch,
constant images, amplitude scaling), export, and the Streamlit app through its real script via `AppTest`.

**29. What are the main limitations?**
UDCT instead of CurveLab FDCT; simulated test pairs; limited registration range; no exposure-specific weighting;
periodic-boundary effects; metrics are proxies. See `docs/LIMITATIONS.md`.

**30. How would you extend the project?**
Add the CurveLab backend through `curvelops` behind the existing backend interface; add noise-aware or
consistency-verified fusion rules; evaluate on real benchmark datasets (e.g. Lytro multi-focus, TNO infrared/visible);
add Qabf and perceptual metrics; add non-rigid registration.
