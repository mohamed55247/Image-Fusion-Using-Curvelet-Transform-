import io

import cv2
import numpy as np
import pytest

from core.io_validation import (
    ImageValidationError, load_image, match_sizes, rgb_to_ycbcr, ycbcr_to_rgb, MIN_SIDE,
)


def png_bytes(arr_u8):
    ok, buf = cv2.imencode(".png", arr_u8)
    assert ok
    return buf.tobytes()


def test_load_gray_png_bytes_and_range():
    arr = (np.linspace(0, 255, 64 * 64).reshape(64, 64)).astype(np.uint8)
    img = load_image(png_bytes(arr), "x.png")
    assert img.shape == (64, 64) and not img.is_color and img.bit_depth == 8
    assert img.rgb.min() == 0.0 and img.rgb.max() == 1.0
    np.testing.assert_allclose(img.gray, arr / 255.0, atol=1e-12)


def test_load_colour_png_is_rgb_ordered():
    bgr = np.zeros((32, 32, 3), np.uint8)
    bgr[..., 2] = 255                      # pure red in BGR
    img = load_image(png_bytes(bgr), "red.png")
    assert img.is_color
    assert img.rgb[0, 0].tolist() == [1.0, 0.0, 0.0]


def test_load_16bit_png_scales_to_unit_range():
    arr = (np.arange(32 * 32).reshape(32, 32) * 60).astype(np.uint16)
    img = load_image(png_bytes(arr), "deep.png")
    assert img.bit_depth == 16 and img.rgb.max() <= 1.0
    np.testing.assert_allclose(img.gray, arr / 65535.0, atol=1e-12)


def test_load_file_like_and_path(tmp_path):
    arr = np.random.default_rng(0).integers(0, 255, (40, 40), dtype=np.uint8)
    p = tmp_path / "a.png"
    p.write_bytes(png_bytes(arr))
    assert load_image(p).shape == (40, 40)
    assert load_image(io.BytesIO(png_bytes(arr))).shape == (40, 40)


def test_alpha_channel_dropped_with_warning():
    rgba = np.full((32, 32, 4), 128, np.uint8)
    img = load_image(png_bytes(rgba), "a.png")
    assert any("Transparency" in w for w in img.warnings)


@pytest.mark.parametrize("bad,match", [
    (b"", "empty"),
    (b"not an image at all", "not a readable image"),
])
def test_bad_bytes_rejected(bad, match):
    with pytest.raises(ImageValidationError, match=match):
        load_image(bad, "x.png")


def test_unsupported_extension_and_missing_file(tmp_path):
    with pytest.raises(ImageValidationError, match="Unsupported file type"):
        load_image(b"abc", "doc.gif")
    with pytest.raises(ImageValidationError, match="not found"):
        load_image(tmp_path / "nope.png")


def test_too_small_rejected():
    with pytest.raises(ImageValidationError, match="too small"):
        load_image(np.zeros((MIN_SIDE - 1, 64), np.uint8), "tiny")


def test_nan_float_rejected():
    arr = np.full((32, 32), np.nan)
    with pytest.raises(ImageValidationError, match="NaN"):
        load_image(arr, "nan")


def test_large_image_is_downscaled_with_warning():
    img = load_image(np.zeros((300, 600), np.uint8) + 7, "big", max_side=200)
    assert max(img.shape) == 200 and any("downscaled" in w for w in img.warnings)


def test_constant_image_warns():
    img = load_image(np.full((32, 32), 100, np.uint8), "flat")
    assert any("no contrast" in w for w in img.warnings)


def test_ycbcr_roundtrip_is_exact():
    rng = np.random.default_rng(1)
    rgb = rng.random((20, 20, 3))
    y, cb, cr = rgb_to_ycbcr(rgb)
    np.testing.assert_allclose(ycbcr_to_rgb(y, cb, cr), rgb, atol=1e-12)


def test_gray_input_has_neutral_chroma():
    gray = np.random.default_rng(2).random((16, 16))
    _, cb, cr = rgb_to_ycbcr(np.repeat(gray[..., None], 3, axis=2))
    np.testing.assert_allclose(cb, 0.5, atol=1e-12)
    np.testing.assert_allclose(cr, 0.5, atol=1e-12)


# ---- size matching
def _img(h, w, seed=0):
    return load_image(np.random.default_rng(seed).integers(0, 255, (h, w), dtype=np.uint8), f"{h}x{w}")


def test_equal_sizes_untouched():
    a, b = _img(40, 50), _img(40, 50, 1)
    ra, rb, warns = match_sizes(a, b)
    assert ra.shape == rb.shape == (40, 50, 3) and warns == []


def test_resize_policy_matches_a():
    a, b = _img(40, 50), _img(80, 100, 1)
    ra, rb, warns = match_sizes(a, b, "resize")
    assert rb.shape == ra.shape == (40, 50, 3) and warns


def test_crop_policy_common_area():
    a, b = _img(40, 50), _img(60, 30, 1)
    ra, rb, _ = match_sizes(a, b, "crop")
    assert ra.shape == rb.shape == (40, 30, 3)


def test_error_policy_raises():
    with pytest.raises(ImageValidationError, match="sizes differ"):
        match_sizes(_img(40, 50), _img(41, 50, 1), "error")


def test_aspect_ratio_warning_on_resize():
    _, _, warns = match_sizes(_img(40, 40), _img(40, 80, 1), "resize")
    assert any("Aspect" in w for w in warns)
