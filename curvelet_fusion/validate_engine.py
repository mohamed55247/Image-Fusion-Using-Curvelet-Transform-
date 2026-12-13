"""One-command check of the curvelet engine:  python validate_engine.py [image_path]

Decomposes an image (or a built-in synthetic one), reconstructs it with no
fusion, and prints MSE, PSNR and the other checks.
"""
import sys

import numpy as np

from core import CurveletConfig, get_backend, synthetic_test_image, validate_reconstruction


def load(path):
    import cv2  # only needed when a file is given (OpenCV is part of the full project)
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        sys.exit(f"Could not read image: {path}")
    return img.astype(np.float64) / 255.0


if __name__ == "__main__":
    image = load(sys.argv[1]) if len(sys.argv) > 1 else synthetic_test_image((256, 256))
    backend = get_backend("udct", CurveletConfig(num_scales=4, wedges_per_direction=3))
    print(validate_reconstruction(backend, image).summary())
