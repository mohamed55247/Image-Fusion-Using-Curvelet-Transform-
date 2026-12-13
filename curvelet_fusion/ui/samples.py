"""Access to the bundled demo image pairs (see samples/manifest.json)."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

SAMPLES_DIR = Path(__file__).resolve().parent.parent / "samples"


@dataclass(frozen=True)
class Sample:
    key: str
    title: str
    note: str
    path_a: Path
    path_b: Path
    path_gt: Path | None


def list_samples() -> dict[str, Sample]:
    manifest_path = SAMPLES_DIR / "manifest.json"
    if not manifest_path.is_file():
        return {}
    out: dict[str, Sample] = {}
    for key, meta in json.loads(manifest_path.read_text()).items():
        a, b, gt = (SAMPLES_DIR / f"{key}_{s}.png" for s in ("A", "B", "GT"))
        if a.is_file() and b.is_file():
            out[key] = Sample(key, meta["title"], meta["note"], a, b, gt if gt.is_file() else None)
    return out
