"""Curvelet backend built on the ``curvelets`` package (Uniform Discrete Curvelet Transform).

Which transform is this?
------------------------
It is the **Uniform Discrete Curvelet Transform (UDCT)** of Nguyen & Chauris
(IEEE Trans. Signal Processing, 2010), implemented in the open-source
``curvelets`` package.  It is a genuine curvelet transform - multi-scale,
multi-directional, with parabolic scaling (wedge count doubling per finer
scale) - but it is **not** the "wrapping" FDCT of Candes, Demanet, Donoho & Ying
(Multiscale Model. Simul., 2006) that ships with CurveLab.  Reports must say
"UDCT", not "FDCT/wrapping".

Mathematics (Fourier-domain implementation)
-------------------------------------------
Let ``X = FFT2(x)`` for a ``P x Q`` image.  For scale ``j`` and wedge ``l`` the
transform has a frequency window ``U_{j,l}(w) = W_j(|w|) * V_{j,l}(angle(w))``
(radial window times angular window) built so that, over all bands,

    sum_{j,l} |U_{j,l}(w)|^2 = 1   for every frequency w        (partition of unity)

Analysis (``decompose``) for each band::

    c_{j,l} = IFFT2( fold_{j,l}( U_{j,l} * X ) )

where ``fold`` periodises the (compactly supported) windowed spectrum onto a
smaller grid, i.e. the band is *decimated* by a uniform factor per axis.  A
wedge at a finer scale is long in one direction and short in the other, so its
coefficient grid is long/short accordingly (parabolic scaling).

Synthesis (``reconstruct``) reverses each step (unfold, multiply by ``U``,
sum over bands, IFFT2).  Because of the partition of unity the frame is
**tight** (Parseval):  ``sum |c_{j,l}|^2 = sum |x|^2``, and ``T^{-1} T = I``
up to floating-point rounding.  We verify both numerically in the tests.

Settings pinned by this backend
-------------------------------
* ``high_frequency_mode="curvelet"``: the finest scale is directional.  The
  library's alternative ``"wavelet"`` mode would silently replace the finest
  curvelet scale by an isotropic ring, which this project must never do.
* ``transform_kind="real"``: one band covers a wedge and its mirror
  (+/- frequencies), the natural choice for real images.

Size constraint
---------------
Exact inversion needs each image side to be a multiple of a size that depends
on ``num_scales`` and ``wedges_per_direction`` (the library logs a warning
otherwise).  The backend discovers that multiple from the library itself,
mirror-pads to it in :meth:`decompose`, and crops in :meth:`reconstruct`.
"""
from __future__ import annotations

import logging
import re
import threading
import warnings
from contextlib import contextmanager
from typing import Iterator

import numpy as np

from ..curvelet_backend import (
    CurveletBackend,
    CurveletConfigError,
    InvalidImageError,
    BackendUnavailableError,
    as_float_image,
    register_backend,
)
from ..curvelet_types import BandIndex, CurveletCoefficients, CurveletConfig, Shape2D
from ..padding import crop_to_shape, next_multiple, pad_to_shape

try:  # pragma: no cover - exercised implicitly
    from curvelets.numpy import UDCT
except ImportError as exc:  # the backend simply does not get registered
    UDCT = None
    _IMPORT_ERROR: Exception | None = exc
else:
    _IMPORT_ERROR = None

_log = logging.getLogger(__name__)
_MULTIPLE_RE = re.compile(r"shape\[(\d+)\]=(\d+) is not a multiple of (\d+)")
_LOG_LOCK = threading.Lock()


class _ListHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=logging.WARNING)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


@contextmanager
def _capture_root_warnings() -> Iterator[list[str]]:
    """Capture (and mute) the root-logger warnings the library emits."""
    with _LOG_LOCK:
        root = logging.getLogger()
        old_handlers, old_level = root.handlers[:], root.level
        handler = _ListHandler()
        root.handlers = [handler]
        root.setLevel(logging.WARNING)
        try:
            yield handler.messages
        finally:
            root.handlers = old_handlers
            root.setLevel(old_level)


class UDCTBackend(CurveletBackend):
    key = "udct"
    display_name = "Curvelet (UDCT, curvelets package)"
    algorithm = "Uniform Discrete Curvelet Transform (Nguyen & Chauris, 2010)"
    is_curvelab_fdct = False

    def __init__(self, config: CurveletConfig | None = None) -> None:
        if UDCT is None:
            raise BackendUnavailableError(
                "The 'curvelets' package is not installed. Run: pip install curvelets"
            ) from _IMPORT_ERROR
        super().__init__(config)
        self._padded_for: dict[Shape2D, Shape2D] = {}
        self._transforms: dict[Shape2D, "UDCT"] = {}

    # ------------------------------------------------------------ internals
    def _build(self, shape: Shape2D) -> tuple["UDCT", list[str]]:
        try:
            with _capture_root_warnings() as logs, warnings.catch_warnings():
                warnings.simplefilter("ignore")
                transform = UDCT(
                    shape=shape,
                    num_scales=self.config.num_scales,
                    wedges_per_direction=self.config.wedges_per_direction,
                    high_frequency_mode="curvelet",  # never fall back to wavelet
                    transform_kind="real",
                )
        except Exception as exc:
            raise CurveletConfigError(
                f"Cannot build a {self.config.num_scales}-scale / "
                f"{self.config.wedges_per_direction}-wedge curvelet transform for an image of "
                f"{shape[1]}x{shape[0]} pixels. Try fewer scales or a larger image. ({exc})"
            ) from exc
        return transform, list(logs)

    def _resolve(self, shape: Shape2D) -> tuple[Shape2D, "UDCT"]:
        """Find the smallest valid padded size >= ``shape`` and its transform."""
        if shape in self._padded_for:
            padded = self._padded_for[shape]
            return padded, self._transforms[padded]

        candidate = shape
        for _ in range(4):
            if candidate in self._transforms:
                transform, logs = self._transforms[candidate], []
            else:
                transform, logs = self._build(candidate)
            bad = {
                int(m.group(1)): int(m.group(3))
                for msg in logs
                if (m := _MULTIPLE_RE.search(msg))
            }
            for msg in logs:
                if not _MULTIPLE_RE.search(msg):
                    _log.warning("curvelets: %s", msg)
            if not bad:
                self._transforms[candidate] = transform
                self._padded_for[shape] = candidate
                return candidate, transform
            candidate = (
                next_multiple(candidate[0], bad.get(0, 1)),
                next_multiple(candidate[1], bad.get(1, 1)),
            )
        raise CurveletConfigError(
            f"Could not find a valid transform size for an image of {shape[1]}x{shape[0]} pixels."
        )

    # ------------------------------------------------------------ public API
    def padded_shape_for(self, shape: Shape2D) -> Shape2D:
        return self._resolve((int(shape[0]), int(shape[1])))[0]

    def decompose(self, image: np.ndarray) -> CurveletCoefficients:
        img = as_float_image(image)
        padded_shape, transform = self._resolve(img.shape)
        padded = pad_to_shape(img, padded_shape)

        raw = transform.forward(padded)
        bands = [[[np.asarray(w) for w in d] for d in s] for s in raw]

        expected = transform.coefficient_shapes()
        got = [[[b.shape for b in d] for d in s] for s in bands]
        if [[[tuple(x) for x in d] for d in s] for s in expected] != got:
            raise CurveletConfigError("Library returned an unexpected coefficient layout.")

        return CurveletCoefficients(
            bands=bands,
            original_shape=(img.shape[0], img.shape[1]),
            padded_shape=padded_shape,
            config=self.config,
            backend_key=self.key,
        )

    def frequency_windows(self, shape: Shape2D) -> list[tuple[BandIndex, np.ndarray]]:
        """Dense frequency-domain window ``U`` of every band for an image of ``shape``.

        Windows are returned in centred (``fftshift``) layout on the *padded*
        grid and are used only to visualise the real frequency tiling.
        """
        padded, transform = self._resolve((int(shape[0]), int(shape[1])))
        out = []
        for s, scale in enumerate(transform.windows):
            for d, direction in enumerate(scale):
                for w, window in enumerate(direction):
                    out.append((BandIndex(s, d, w), np.fft.fftshift(window.to_dense())))
        return out

    def reconstruct(self, coefficients: CurveletCoefficients) -> np.ndarray:
        if coefficients.backend_key != self.key or coefficients.config != self.config:
            raise InvalidImageError(
                "These coefficients were produced by a different backend or configuration "
                "and cannot be inverted by this engine."
            )
        padded_shape, transform = self._resolve(coefficients.original_shape)
        if padded_shape != coefficients.padded_shape:
            raise InvalidImageError("Coefficient padded size does not match the engine.")

        expected = [[[tuple(x) for x in d] for d in s] for s in transform.coefficient_shapes()]
        if coefficients.structure() != expected:
            raise InvalidImageError(
                "Coefficient structure was changed (band count or band sizes differ); "
                "fusion must keep every band's shape."
            )

        nested = [
            [[np.asarray(b, dtype=np.complex128) for b in d] for d in s]
            for s in coefficients.bands
        ]
        padded_rec = np.real(transform.backward(nested))
        return crop_to_shape(padded_rec, coefficients.original_shape).astype(np.float64, copy=True)


if UDCT is not None:
    register_backend("udct", lambda cfg=None: UDCTBackend(cfg))
