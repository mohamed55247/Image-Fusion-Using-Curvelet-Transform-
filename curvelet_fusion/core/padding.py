"""Padding / cropping helpers.

The curvelet transform tiles the 2-D frequency plane with windows whose
decimation factors must divide the image size.  When they do not, the
transform is no longer exactly invertible.  We therefore extend the image to a
valid size ``P x Q`` before decomposing, and crop back afterwards.

With ``E`` the extension operator and ``C`` the crop operator (``C E = I``):

    x_hat = C( T^{-1}( T( E x ) ) )  =  C E x  =  x          (T^{-1} T = I)

so padding never changes the exact-reconstruction property.  Extension is by
mirror reflection (no new edges are invented), added at the bottom / right so
cropping is a plain slice.
"""
from __future__ import annotations

import numpy as np

from .curvelet_types import Shape2D


def next_multiple(n: int, multiple: int) -> int:
    """Smallest integer >= ``n`` that is divisible by ``multiple``."""
    if multiple < 1:
        raise ValueError("multiple must be >= 1")
    return -(-int(n) // multiple) * multiple


def pad_to_shape(image: np.ndarray, target: Shape2D) -> np.ndarray:
    """Mirror-extend ``image`` (bottom/right) up to ``target`` shape."""
    h, w = image.shape
    th, tw = target
    if th < h or tw < w:
        raise ValueError(f"target {target} is smaller than image {image.shape}")
    if (th, tw) == (h, w):
        return image
    return np.pad(image, ((0, th - h), (0, tw - w)), mode="reflect")


def crop_to_shape(image: np.ndarray, shape: Shape2D) -> np.ndarray:
    """Inverse of :func:`pad_to_shape`: keep the top-left ``shape`` block."""
    h, w = shape
    if image.shape[0] < h or image.shape[1] < w:
        raise ValueError(f"cannot crop {image.shape} to larger shape {shape}")
    return image[:h, :w]
