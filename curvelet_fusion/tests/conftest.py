"""Shared fixtures: small deterministic real images (no mocks, no fake data)."""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.io_validation import load_image  # noqa: E402
from core.reconstruction import synthetic_test_image  # noqa: E402

SAMPLES = Path(__file__).resolve().parent.parent / "samples"


@pytest.fixture(scope="session")
def sharp():
    """A real photograph (bundled sample ground truth), float [0, 1], 256x256 crop."""
    img = cv2.imread(str(SAMPLES / "multifocus_gray_GT.png"), cv2.IMREAD_GRAYSCALE).astype(np.float64) / 255
    return img[:256, :256].copy()


@pytest.fixture(scope="session")
def multifocus(sharp):
    """Complementary-blur pair (left / right) with its ground truth."""
    h, w = sharp.shape
    blurred = cv2.GaussianBlur(sharp, (0, 0), 3)
    a, b = sharp.copy(), sharp.copy()
    a[:, w // 2:] = blurred[:, w // 2:]
    b[:, : w // 2] = blurred[:, : w // 2]
    return a, b, sharp


@pytest.fixture(scope="session")
def pair_loaded(multifocus):
    a, b, _ = multifocus
    return load_image(a, "A"), load_image(b, "B")


@pytest.fixture(scope="session")
def synth():
    return synthetic_test_image((96, 96))
