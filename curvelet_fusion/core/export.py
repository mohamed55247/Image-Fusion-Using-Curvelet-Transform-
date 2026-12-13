"""Exporting results: PNG bytes / files, metrics CSV and a settings record."""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


def to_uint8(img: np.ndarray) -> np.ndarray:
    """Float image in [0, 1] -> uint8 (clipped, rounded)."""
    return np.clip(np.rint(np.asarray(img, dtype=np.float64) * 255.0), 0, 255).astype(np.uint8)


def to_uint16(img: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(np.asarray(img, dtype=np.float64) * 65535.0), 0, 65535).astype(np.uint16)


def encode_png(img: np.ndarray, bit_depth: int = 8) -> bytes:
    """Encode a grayscale (H, W) or RGB (H, W, 3) float image as PNG bytes."""
    if bit_depth not in (8, 16):
        raise ValueError("bit_depth must be 8 or 16")
    a = np.asarray(img)
    if a.ndim not in (2, 3) or (a.ndim == 3 and a.shape[2] != 3):
        raise ValueError(f"expected (H, W) or (H, W, 3), got {a.shape}")
    if not np.all(np.isfinite(a)):
        raise ValueError("image contains NaN or infinite values")
    q = to_uint8(a) if bit_depth == 8 else to_uint16(a)
    if q.ndim == 3:
        q = cv2.cvtColor(q, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", q)
    if not ok:
        raise RuntimeError("PNG encoding failed")
    return buf.tobytes()


def save_png(path: str | Path, img: np.ndarray, bit_depth: int = 8) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(encode_png(img, bit_depth))
    return p


def metrics_to_csv(table: pd.DataFrame) -> bytes:
    return table.round(6).to_csv(index_label="Image").encode("utf-8")


def settings_to_json(settings, extra: dict | None = None) -> bytes:
    """Serialise a dataclass of settings (plus optional extra info) as pretty JSON."""
    payload = {"settings": asdict(settings)}
    if extra:
        payload.update(extra)
    return json.dumps(payload, indent=2, default=str).encode("utf-8")
