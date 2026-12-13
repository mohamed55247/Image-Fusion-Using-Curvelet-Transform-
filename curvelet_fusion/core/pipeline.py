"""End-to-end fusion pipeline (no UI code).

Stages
------
1. validate / size-match the two inputs (``io_validation``)
2. alignment check, optional automatic registration (``registration``)
3. curvelet decomposition of the luminance of both images (existing engine)
4. coefficient fusion (``fusion_rules``)
5. inverse curvelet reconstruction (existing engine)
6. normalisation to the displayable range [0, 1]
7. colour re-assembly (optional) and quality metrics

The decomposition (stage 3) is reusable: :meth:`FusionPipeline.prepare`
returns a :class:`PreparedInputs`; :meth:`FusionPipeline.fuse` can then be
called several times with different rules, which is how the "compare all
strategies" feature avoids repeating the expensive steps.
"""
from __future__ import annotations

import itertools
import time
from dataclasses import dataclass, field

import cv2
import numpy as np
import pandas as pd

from . import metrics as M
from .curvelet_backend import CurveletBackend, get_backend
from .curvelet_types import CurveletCoefficients, CurveletConfig
from .fusion_rules import HIGH_RULES, LOW_RULES, FusionRules, fuse_coefficients
from .io_validation import (
    SIZE_POLICIES,
    ImageValidationError,
    LoadedImage,
    match_sizes,
    rgb_to_ycbcr,
    ycbcr_to_rgb,
)
from .registration import MOTIONS, AlignmentReport, check_alignment, register

ALIGNMENT_MODES = ("off", "check", "auto")
NORMALIZATIONS = ("clip", "stretch")


@dataclass(frozen=True)
class FusionSettings:
    # curvelet parameters
    num_scales: int = 4
    wedges_per_direction: int = 3
    # fusion strategy
    low_rule: str = "average"
    high_rule: str = "max_abs"
    window: int = 3
    # input handling
    size_policy: str = "resize"
    alignment: str = "auto"           # off | check | auto
    motion: str = "euclidean"
    # output
    normalization: str = "clip"       # clip | stretch
    keep_color: bool = True

    def __post_init__(self) -> None:
        CurveletConfig(self.num_scales, self.wedges_per_direction)  # validates
        FusionRules(self.low_rule, self.high_rule, self.window)     # validates
        for name, value, allowed in (
            ("size_policy", self.size_policy, SIZE_POLICIES),
            ("alignment", self.alignment, ALIGNMENT_MODES),
            ("motion", self.motion, tuple(MOTIONS)),
            ("normalization", self.normalization, NORMALIZATIONS),
        ):
            if value not in allowed:
                raise ValueError(f"{name} must be one of {allowed}, got {value!r}")

    @property
    def curvelet_config(self) -> CurveletConfig:
        return CurveletConfig(self.num_scales, self.wedges_per_direction)

    @property
    def rules(self) -> FusionRules:
        return FusionRules(self.low_rule, self.high_rule, self.window)


@dataclass
class PreparedInputs:
    """Aligned inputs and their curvelet decompositions."""
    rgb_a: np.ndarray
    rgb_b: np.ndarray
    y_a: np.ndarray
    y_b: np.ndarray
    is_color: bool
    coeffs_a: CurveletCoefficients
    coeffs_b: CurveletCoefficients
    alignment_before: AlignmentReport | None
    alignment_after: AlignmentReport | None
    registered: bool
    warnings: list[str]
    timings: dict[str, float]
    names: tuple[str, str] = ("A", "B")


@dataclass
class FusionResult:
    fused_rgb: np.ndarray            # (H, W, 3) in [0, 1]; gray replicated if not colour
    fused_y: np.ndarray              # (H, W) luminance in [0, 1] used for metrics
    is_color: bool
    coeffs_fused: CurveletCoefficients
    rules: FusionRules
    prepared: PreparedInputs
    metrics: dict[str, float]
    normalization: str
    clipped_fraction: float          # share of pixels changed by clipping (0 for 'stretch')
    raw_range: tuple[float, float]   # min / max of the reconstruction before normalisation
    timings: dict[str, float]
    warnings: list[str] = field(default_factory=list)

    @property
    def fused_display(self) -> np.ndarray:
        """Array to show / export: RGB if colour, else 2-D grayscale."""
        return self.fused_rgb if self.is_color else self.fused_y


def _normalise(x: np.ndarray, mode: str) -> tuple[np.ndarray, float]:
    """Map a reconstruction to [0, 1].  Returns (image, fraction of pixels altered by clipping)."""
    if mode == "clip":
        out = np.clip(x, 0.0, 1.0)
        return out, float(np.mean(out != x))
    lo, hi = float(x.min()), float(x.max())
    if hi - lo < 1e-12:                       # constant image: nothing to stretch
        return np.clip(x, 0.0, 1.0), 0.0
    return (x - lo) / (hi - lo), 0.0


def _fuse_chroma(cb_a, cr_a, cb_b, cr_b) -> tuple[np.ndarray, np.ndarray]:
    """Per-pixel chroma blend weighted by colourfulness |C - 0.5| (neutral grey has weight 0)."""
    w_a = np.abs(cb_a - 0.5) + np.abs(cr_a - 0.5)
    w_b = np.abs(cb_b - 0.5) + np.abs(cr_b - 0.5)
    tot = w_a + w_b
    wa = np.where(tot > 1e-9, w_a / np.where(tot > 1e-9, tot, 1.0), 0.5)
    return wa * cb_a + (1 - wa) * cb_b, wa * cr_a + (1 - wa) * cr_b


class FusionPipeline:
    def __init__(self, settings: FusionSettings | None = None, backend: CurveletBackend | None = None):
        self.settings = settings or FusionSettings()
        self.backend = backend or get_backend("udct", self.settings.curvelet_config)
        if self.backend.config != self.settings.curvelet_config:
            raise ValueError("backend configuration does not match the settings")

    # --------------------------------------------------------------- prepare
    def prepare(self, image_a: LoadedImage, image_b: LoadedImage) -> PreparedInputs:
        s, t = self.settings, {}
        warns = list(image_a.warnings) + list(image_b.warnings)

        t0 = time.perf_counter()
        rgb_a, rgb_b, size_warns = match_sizes(image_a, image_b, s.size_policy)
        warns += size_warns
        y_a, y_b = rgb_to_ycbcr(rgb_a)[0], rgb_to_ycbcr(rgb_b)[0]
        t["validate"] = time.perf_counter() - t0

        before = after = None
        registered = False
        t0 = time.perf_counter()
        if s.alignment != "off":
            before = check_alignment(y_a, y_b, s.motion)
            if before.needs_registration and s.alignment == "auto":
                rgb_b, _ = register(y_a, y_b, s.motion, moving_full=rgb_b)
                y_b = rgb_to_ycbcr(rgb_b)[0]
                after = check_alignment(y_a, y_b, s.motion)
                registered = True
                warns.append(
                    f"Image B was automatically aligned to A (offset {before.mean_displacement_px:.2f} px "
                    f"-> {after.mean_displacement_px:.2f} px)."
                )
                if after.status in ("misaligned", "unknown"):
                    warns.append("Residual misalignment remains; fusion quality may suffer.")
            elif before.status in ("minor_shift", "misaligned"):
                warns.append(before.message + " Auto-alignment is off, so the images are fused as they are.")
            elif before.status == "unknown":
                warns.append(before.message)
        t["alignment"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        coeffs_a = self.backend.decompose(y_a)
        coeffs_b = self.backend.decompose(y_b)
        t["decompose"] = time.perf_counter() - t0
        if coeffs_a.padded_shape != coeffs_a.original_shape:
            ph, pw = coeffs_a.padded_shape
            warns.append(f"Image mirror-padded to {pw}x{ph} for the transform and cropped back afterwards.")

        return PreparedInputs(
            rgb_a, rgb_b, y_a, y_b, bool(s.keep_color and (image_a.is_color or image_b.is_color)),
            coeffs_a, coeffs_b, before, after, registered, warns, t,
            (image_a.name, image_b.name),
        )

    # ------------------------------------------------------------------ fuse
    def fuse(
        self, prepared: PreparedInputs, rules: FusionRules | None = None, reference: np.ndarray | None = None
    ) -> FusionResult:
        rules = rules or self.settings.rules
        t = dict(prepared.timings)

        t0 = time.perf_counter()
        fused_coeffs = fuse_coefficients(prepared.coeffs_a, prepared.coeffs_b, rules)
        t["fuse"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        recon = self.backend.reconstruct(fused_coeffs)
        t["reconstruct"] = time.perf_counter() - t0
        if not np.all(np.isfinite(recon)):
            raise ImageValidationError("Fusion produced non-finite values; check the input images.")

        fused_y, clipped = _normalise(recon, self.settings.normalization)

        if prepared.is_color:
            _, cb_a, cr_a = rgb_to_ycbcr(prepared.rgb_a)
            _, cb_b, cr_b = rgb_to_ycbcr(prepared.rgb_b)
            cb, cr = _fuse_chroma(cb_a, cr_a, cb_b, cr_b)
            fused_rgb = np.clip(ycbcr_to_rgb(fused_y, cb, cr), 0.0, 1.0)
        else:
            fused_rgb = np.repeat(fused_y[..., None], 3, axis=2)

        t0 = time.perf_counter()
        m = M.evaluate_fusion(prepared.y_a, prepared.y_b, fused_y, reference)
        t["metrics"] = time.perf_counter() - t0

        return FusionResult(
            fused_rgb, fused_y, prepared.is_color, fused_coeffs, rules, prepared, m,
            self.settings.normalization, clipped, (float(recon.min()), float(recon.max())),
            t, list(prepared.warnings),
        )

    def run(self, image_a: LoadedImage, image_b: LoadedImage, reference: np.ndarray | None = None) -> FusionResult:
        return self.fuse(self.prepare(image_a, image_b), reference=reference)

    # ----------------------------------------------------- strategy comparison
    def compare_strategies(
        self, prepared: PreparedInputs, reference: np.ndarray | None = None
    ) -> dict[str, FusionResult]:
        """Run every (low rule x high rule) combination on the same decomposition."""
        out = {}
        for low, high in itertools.product(LOW_RULES, HIGH_RULES):
            rules = FusionRules(low, high, self.settings.window)
            out[rules.label] = self.fuse(prepared, rules, reference)
        return out


# ---------------------------------------------------------------- reporting
def pixel_average_baseline(prepared: PreparedInputs) -> np.ndarray:
    """Simple spatial-domain average, used only as a reference row in tables."""
    return 0.5 * (prepared.y_a + prepared.y_b)


def comparison_table(
    results: dict[str, FusionResult], reference: np.ndarray | None = None
) -> pd.DataFrame:
    """Metrics table: sources, a pixel-average baseline and every given fusion result."""
    first = next(iter(results.values()))
    p = first.prepared
    rows: dict[str, dict[str, float]] = {
        "Source A": M.evaluate_source(p.y_a, reference),
        "Source B": M.evaluate_source(p.y_b, reference),
        "Pixel average (baseline)": M.evaluate_fusion(p.y_a, p.y_b, pixel_average_baseline(p), reference),
    }
    for label, r in results.items():
        rows[f"Curvelet | {label}"] = r.metrics
    return M.metrics_table(rows)


def match_reference(reference: LoadedImage, shape: tuple[int, int]) -> tuple[np.ndarray, list[str]]:
    """Luminance of an optional ground-truth image, resampled to ``shape`` (H, W) if needed."""
    y = reference.gray
    if y.shape == tuple(shape):
        return y, []
    h, w = shape
    interp = cv2.INTER_AREA if y.size > h * w else cv2.INTER_LINEAR
    out = np.clip(cv2.resize(y.astype(np.float32), (w, h), interpolation=interp).astype(np.float64), 0, 1)
    return out, [f"Ground-truth image was resized from {y.shape[1]}x{y.shape[0]} to {w}x{h} to match the inputs."]
