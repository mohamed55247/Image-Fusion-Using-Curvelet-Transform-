"""Image loading, validation and colour handling (no UI code).

Everything the pipeline accepts is converted to a :class:`LoadedImage`:
an RGB float64 array in [0, 1] (grayscale inputs are replicated to 3 channels)
plus metadata and human-readable warnings.

Colour model
------------
Fusion is carried out on luminance only.  With ``R, G, B`` in [0, 1]::

    Y  = 0.299 R + 0.587 G + 0.114 B
    Cb = 0.564 (B - Y) + 0.5            Cr = 0.713 (R - Y) + 0.5

and the exact inverse::

    R = Y + (Cr - 0.5) / 0.713          B = Y + (Cb - 0.5) / 0.564
    G = (Y - 0.299 R - 0.114 B) / 0.587
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

SUPPORTED_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")
MIN_SIDE = 16
MAX_FILE_BYTES = 50 * 1024 * 1024
DEFAULT_MAX_SIDE = 1024
SIZE_POLICIES = ("resize", "crop", "error")


class ImageValidationError(ValueError):
    """Raised for unusable input; the message is written for end users."""


@dataclass
class LoadedImage:
    name: str
    rgb: np.ndarray                 # (H, W, 3) float64 in [0, 1]
    is_color: bool
    original_shape: tuple[int, int]  # (H, W) before any downscaling
    bit_depth: int
    warnings: list[str] = field(default_factory=list)

    @property
    def shape(self) -> tuple[int, int]:
        return self.rgb.shape[0], self.rgb.shape[1]

    @property
    def gray(self) -> np.ndarray:
        """Luminance Y, float64 in [0, 1]."""
        return rgb_to_ycbcr(self.rgb)[0]


# ------------------------------------------------------------- colour spaces
def rgb_to_ycbcr(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    return y, 0.564 * (b - y) + 0.5, 0.713 * (r - y) + 0.5


def ycbcr_to_rgb(y: np.ndarray, cb: np.ndarray, cr: np.ndarray) -> np.ndarray:
    r = y + (cr - 0.5) / 0.713
    b = y + (cb - 0.5) / 0.564
    g = (y - 0.299 * r - 0.114 * b) / 0.587
    return np.stack([r, g, b], axis=-1)


# ------------------------------------------------------------------- loading
def _read_bytes(source: Any) -> tuple[bytes, str]:
    if isinstance(source, (str, os.PathLike)):
        p = Path(source)
        if not p.is_file():
            raise ImageValidationError(f"File not found: {p}")
        if p.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise ImageValidationError(
                f"Unsupported file type '{p.suffix}'. Use: {', '.join(SUPPORTED_EXTENSIONS)}."
            )
        return p.read_bytes(), p.name
    if isinstance(source, (bytes, bytearray)):
        return bytes(source), "image"
    name = getattr(source, "name", "image")
    if hasattr(source, "getvalue"):
        return bytes(source.getvalue()), name
    if hasattr(source, "read"):
        return bytes(source.read()), name
    raise ImageValidationError(f"Cannot read an image from object of type {type(source).__name__}.")


def _normalise_dtype(arr: np.ndarray, warns: list[str]) -> tuple[np.ndarray, int]:
    if arr.dtype == np.uint8:
        return arr.astype(np.float64) / 255.0, 8
    if arr.dtype == np.uint16:
        return arr.astype(np.float64) / 65535.0, 16
    if np.issubdtype(arr.dtype, np.floating):
        a = arr.astype(np.float64)
        if not np.all(np.isfinite(a)):
            raise ImageValidationError("Image contains NaN or infinite values.")
        top = float(a.max())
        if top > 1.0 + 1e-6:
            scale = 255.0 if top <= 255.0 else top
            warns.append(f"Float image had values up to {top:g}; divided by {scale:g} to reach [0, 1].")
            a = a / scale
        return np.clip(a, 0.0, 1.0), 32
    raise ImageValidationError(f"Unsupported pixel type: {arr.dtype}.")


def load_image(
    source: Any,
    name: str | None = None,
    max_side: int | None = DEFAULT_MAX_SIDE,
) -> LoadedImage:
    """Load and validate an image from a path, bytes, file-like object or ndarray."""
    warns: list[str] = []
    if isinstance(source, np.ndarray):
        arr, label = source, name or "array"
        if arr.ndim == 3 and arr.shape[2] in (3, 4):
            arr = arr[..., :3]            # ndarray input is taken to be RGB already
        elif arr.ndim not in (2, 3):
            raise ImageValidationError(f"Expected a 2-D or 3-channel array, got shape {arr.shape}.")
    else:
        data, label = _read_bytes(source)
        label = name or label
        if len(data) == 0:
            raise ImageValidationError(f"'{label}' is empty.")
        if len(data) > MAX_FILE_BYTES:
            raise ImageValidationError(f"'{label}' is larger than {MAX_FILE_BYTES // 2**20} MB.")
        suffix = Path(label).suffix.lower()
        if suffix and suffix not in SUPPORTED_EXTENSIONS:
            raise ImageValidationError(
                f"Unsupported file type '{suffix}'. Use: {', '.join(SUPPORTED_EXTENSIONS)}."
            )
        arr = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        if arr is None:
            raise ImageValidationError(f"'{label}' is not a readable image (corrupt or wrong format).")
        if arr.ndim == 3:
            if arr.shape[2] == 4:
                warns.append("Transparency channel ignored.")
            arr = cv2.cvtColor(arr[..., :3], cv2.COLOR_BGR2RGB)

    arr, depth = _normalise_dtype(np.asarray(arr), warns)
    if arr.ndim == 3 and arr.shape[2] == 1:
        arr = arr[..., 0]
    h, w = arr.shape[:2]
    if min(h, w) < MIN_SIDE:
        raise ImageValidationError(f"'{label}' is too small ({w}x{h}); each side must be >= {MIN_SIDE} px.")

    if arr.ndim == 2:
        rgb, is_color = np.repeat(arr[..., None], 3, axis=2), False
    else:
        rgb = arr
        is_color = bool(np.max(np.abs(rgb[..., 0] - rgb[..., 1])) > 0.5 / 255
                        or np.max(np.abs(rgb[..., 1] - rgb[..., 2])) > 0.5 / 255)

    if max_side and max(h, w) > max_side:
        f = max_side / max(h, w)
        new = (max(1, round(w * f)), max(1, round(h * f)))
        rgb = np.clip(cv2.resize(rgb, new, interpolation=cv2.INTER_AREA), 0, 1)
        warns.append(f"Image downscaled from {w}x{h} to {new[0]}x{new[1]} (limit {max_side}px) to keep fusion fast.")

    if float(np.std(rgb)) < 1e-3:
        warns.append("Image has almost no contrast; fusion results will be uninformative.")
    return LoadedImage(label, np.ascontiguousarray(rgb), is_color, (h, w), depth, warns)


# ------------------------------------------------------------ pair handling
def match_sizes(
    a: LoadedImage, b: LoadedImage, policy: str = "resize"
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Return RGB arrays of identical size for the two images, plus warnings.

    ``resize``: B is resampled to A's size (A is the reference).
    ``crop``:   both are centre-cropped to the common area.
    ``error``:  differing sizes raise :class:`ImageValidationError`.
    """
    if policy not in SIZE_POLICIES:
        raise ValueError(f"size policy must be one of {SIZE_POLICIES}")
    if a.shape == b.shape:
        return a.rgb, b.rgb, []
    (ha, wa), (hb, wb) = a.shape, b.shape
    if policy == "error":
        raise ImageValidationError(f"Image sizes differ: A is {wa}x{ha}, B is {wb}x{hb}.")
    if policy == "crop":
        h, w = min(ha, hb), min(wa, wb)

        def crop(img: np.ndarray) -> np.ndarray:
            y0, x0 = (img.shape[0] - h) // 2, (img.shape[1] - w) // 2
            return np.ascontiguousarray(img[y0:y0 + h, x0:x0 + w])

        return crop(a.rgb), crop(b.rgb), [f"Sizes differ ({wa}x{ha} vs {wb}x{hb}); both centre-cropped to {w}x{h}."]
    warns = [f"Sizes differ ({wa}x{ha} vs {wb}x{hb}); B was resized to match A."]
    if abs((wa / ha) / (wb / hb) - 1) > 0.02:
        warns.append("Aspect ratios differ, so B was stretched. Consider the 'crop' option.")
    interp = cv2.INTER_AREA if wb * hb > wa * ha else cv2.INTER_LINEAR
    b_rgb = np.clip(cv2.resize(b.rgb, (wa, ha), interpolation=interp), 0, 1)
    return a.rgb, np.ascontiguousarray(b_rgb), warns
