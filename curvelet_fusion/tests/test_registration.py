import cv2
import numpy as np
import pytest

from core.registration import apply_warp, check_alignment, register


def shifted(img, dx, dy):
    m = np.array([[1, 0, dx], [0, 1, dy]], np.float32)
    return cv2.warpAffine(img.astype(np.float32), m, img.shape[::-1], borderMode=cv2.BORDER_REPLICATE).astype(np.float64)


def rotated(img, deg):
    m = cv2.getRotationMatrix2D((img.shape[1] / 2, img.shape[0] / 2), deg, 1.0)
    return cv2.warpAffine(img.astype(np.float32), m, img.shape[::-1], borderMode=cv2.BORDER_REPLICATE).astype(np.float64)


def test_identical_images_are_aligned(sharp):
    r = check_alignment(sharp, sharp)
    assert r.status == "aligned" and r.mean_displacement_px < 0.05


@pytest.mark.parametrize("dx,dy", [(6, -4), (-9, 3), (3, 0)])
def test_translation_is_recovered(sharp, dx, dy):
    r = check_alignment(sharp, shifted(sharp, dx, dy))
    assert r.status == "misaligned"
    assert r.shift_xy[0] == pytest.approx(dx, abs=0.15) and r.shift_xy[1] == pytest.approx(dy, abs=0.15)


def test_small_shift_flagged_as_minor(sharp):
    r = check_alignment(sharp, shifted(sharp, 1.0, 0.5))
    assert r.status == "minor_shift" and 0.5 <= r.mean_displacement_px < 2.0


def test_rotation_is_recovered(sharp):
    r = check_alignment(sharp, rotated(sharp, 2.5))
    assert abs(abs(r.rotation_deg) - 2.5) < 0.2 and r.status == "misaligned"


def test_register_fixes_shift_and_rotation(sharp):
    for bad in (shifted(sharp, 7, -5), rotated(sharp, 2.0)):
        before = np.mean(np.abs(sharp - bad))
        aligned, rep = register(sharp, bad)
        after_rep = check_alignment(sharp, aligned)
        assert after_rep.status == "aligned"
        assert np.mean(np.abs(sharp - aligned)) < 0.5 * before


def test_register_leaves_aligned_image_untouched(sharp):
    out, rep = register(sharp, sharp.copy())
    assert rep.status == "aligned"
    np.testing.assert_array_equal(out, sharp)


def test_register_warps_colour_array_with_gray_estimate(sharp):
    rgb = np.repeat(shifted(sharp, 5, 5)[..., None], 3, axis=2)
    out, rep = register(sharp, rgb[..., 0], moving_full=rgb)
    assert out.shape == rgb.shape and check_alignment(sharp, out[..., 0]).status == "aligned"


def test_multimodal_like_pair_contrast_inverted(sharp):
    """Edges survive contrast inversion, so the gradient-based check still finds the shift."""
    inv = 1.0 - shifted(sharp, 5, -3)
    r = check_alignment(sharp, inv)
    assert r.shift_xy[0] == pytest.approx(5, abs=0.4) and r.shift_xy[1] == pytest.approx(-3, abs=0.4)


def test_unrelated_images_report_unknown_or_misaligned_never_aligned(sharp):
    noise = np.random.default_rng(0).random(sharp.shape)
    r = check_alignment(sharp, noise)
    assert r.status in ("unknown", "misaligned", "minor_shift")


def test_invalid_arguments(sharp):
    with pytest.raises(ValueError):
        check_alignment(sharp, sharp[:100])
    with pytest.raises(ValueError):
        check_alignment(sharp, sharp, motion="projective")


@pytest.mark.parametrize("motion", ["translation", "euclidean", "affine"])
def test_all_motion_models_handle_pure_shift(sharp, motion):
    r = check_alignment(sharp, shifted(sharp, 4, -2), motion)
    assert r.shift_xy[0] == pytest.approx(4, abs=0.3) and r.shift_xy[1] == pytest.approx(-2, abs=0.3)


def test_apply_warp_identity_is_noop(sharp):
    out = apply_warp(sharp, np.array([[1.0, 0, 0], [0, 1, 0]]))
    np.testing.assert_allclose(out, sharp, atol=1e-6)
