"""Generate the demo image pairs in ./samples (development helper; needs scikit-image).

Every pair is SIMULATED from a single sharp photograph so that a ground truth
exists.  The fusion results are computed for real; only the inputs are synthetic.

  multifocus_gray    left half blurred in A, right half blurred in B (Gaussian sigma 3)
  multifocus_color   diagonal split, complementary blur (colour)
  multiexposure      A under-exposed (x0.35), B over-exposed (x2.2, clipped)
  misaligned_gray    like multifocus_gray, but B is shifted (7, -5) px and rotated 1.5 deg
"""
import json
from pathlib import Path

import cv2
import numpy as np
from skimage import data

OUT = Path(__file__).resolve().parent.parent / "samples"
SIGMA = 3.0


def blur(img):
    return cv2.GaussianBlur(img, (0, 0), SIGMA)


def save(name, img):
    arr = np.clip(np.rint(img * 255), 0, 255).astype(np.uint8)
    if arr.ndim == 3:
        arr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(OUT / name), arr)


def main():
    OUT.mkdir(exist_ok=True)
    cam = data.camera().astype(np.float32) / 255
    h, w = cam.shape
    a, b = cam.copy(), cam.copy()
    a[:, w // 2:] = blur(cam)[:, w // 2:]
    b[:, : w // 2] = blur(cam)[:, : w // 2]
    save("multifocus_gray_A.png", a); save("multifocus_gray_B.png", b); save("multifocus_gray_GT.png", cam)

    # misaligned variant: warp B by a known similarity transform
    m = cv2.getRotationMatrix2D((w / 2, h / 2), 1.5, 1.0)
    m[:, 2] += (7, -5)
    b_mis = cv2.warpAffine(b, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    save("misaligned_gray_A.png", a); save("misaligned_gray_B.png", b_mis); save("misaligned_gray_GT.png", cam)

    col = data.coffee().astype(np.float32) / 255
    h, w = col.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    diag = (xx / w + yy / h) > 1.0
    bl = blur(col)
    ca, cb = col.copy(), col.copy()
    ca[diag] = bl[diag]
    cb[~diag] = bl[~diag]
    save("multifocus_color_A.png", ca); save("multifocus_color_B.png", cb); save("multifocus_color_GT.png", col)

    rk = data.rocket().astype(np.float32) / 255
    save("multiexposure_A.png", np.clip(rk * 0.35, 0, 1)); save("multiexposure_B.png", np.clip(rk * 2.2, 0, 1))
    save("multiexposure_GT.png", rk)

    manifest = {
        "multifocus_gray": {"title": "Multi-focus (grayscale, simulated)", "ground_truth": True,
            "note": "Left/right complementary Gaussian blur of a sharp photo."},
        "multifocus_color": {"title": "Multi-focus (colour, simulated)", "ground_truth": True,
            "note": "Diagonal complementary blur of a colour photo."},
        "multiexposure": {"title": "Multi-exposure (colour, simulated)", "ground_truth": True,
            "note": "Under-exposed (x0.35) and over-exposed (x2.2, clipped) versions of one photo."},
        "misaligned_gray": {"title": "Misaligned pair (grayscale, simulated)", "ground_truth": True,
            "note": "B is shifted by (7,-5) px and rotated 1.5 deg: use it to see alignment detection."},
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print("samples written to", OUT)


if __name__ == "__main__":
    main()
