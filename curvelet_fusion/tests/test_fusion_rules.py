import itertools

import numpy as np
import pytest

from core import CurveletConfig, get_backend, mse, psnr
from core.fusion_rules import (
    HIGH_RULES, LOW_RULES, FusionRules, fuse_band, fuse_coefficients, local_energy, selection_mask,
)

COMBOS = list(itertools.product(LOW_RULES, HIGH_RULES))


@pytest.fixture(scope="module")
def be():
    return get_backend("udct", CurveletConfig(4, 3))


def test_average_rule():
    a, b = np.array([[1 + 1j, 2]]), np.array([[3 - 1j, 4]])
    np.testing.assert_allclose(fuse_band(a, b, "average"), [[2 + 0j, 3]])


def test_max_abs_uses_complex_modulus_and_keeps_sign():
    a = np.array([-5.0, 1.0, 2j])
    b = np.array([3.0, -4.0, 1.0])
    np.testing.assert_array_equal(fuse_band(a, b, "max_abs"), [-5.0, -4.0, 2j])


def test_ties_go_to_a():
    a, b = np.array([2.0, -2.0]), np.array([-2.0, 2.0])
    np.testing.assert_array_equal(fuse_band(a, b, "max_abs"), a)


def test_local_energy_matches_bruteforce_periodic_mean():
    rng = np.random.default_rng(0)
    band = rng.standard_normal((12, 15)) + 1j * rng.standard_normal((12, 15))
    for w in (1, 3, 5):
        r = w // 2
        ref = np.zeros(band.shape)
        for dy, dx in itertools.product(range(-r, r + 1), repeat=2):
            ref += np.abs(np.roll(band, (dy, dx), axis=(0, 1))) ** 2
        np.testing.assert_allclose(local_energy(band, w), ref / w**2, atol=1e-12)


def test_local_energy_can_reject_isolated_spike_unlike_max_abs():
    """Spike energy is diluted by the window: 100/121 = 0.83 < 1 for an 11x11 window."""
    a = np.zeros((16, 16)); a[8, 8] = 10.0           # single spike (noise-like)
    b = np.full((16, 16), 1.0)                       # broad moderate structure
    assert selection_mask(a, b, "max_abs")[8, 8]                 # max-abs is fooled
    assert not selection_mask(a, b, "local_energy", 11)[8, 8]    # region-based rule is not
    assert selection_mask(a, b, "local_energy", 3)[8, 8]         # ...but a 3x3 window still is


def test_window_larger_than_band_is_clamped_not_crashing():
    band = np.random.default_rng(0).standard_normal((8, 6))
    out = local_energy(band, 11)
    assert out.shape == band.shape and np.all(np.isfinite(out))


def test_selection_mask_none_for_average():
    assert selection_mask(np.ones(3), np.ones(3), "average") is None


def test_fuse_band_shape_mismatch_and_unknown_rule():
    with pytest.raises(ValueError, match="shapes differ"):
        fuse_band(np.zeros((2, 2)), np.zeros((3, 3)), "average")
    with pytest.raises(ValueError):
        fuse_band(np.zeros(2), np.zeros(2), "median")


@pytest.mark.parametrize("kwargs", [{"low": "x"}, {"high": "average"}, {"window": 4}, {"window": 0}, {"window": 2.5}])
def test_invalid_rules_rejected(kwargs):
    with pytest.raises(ValueError):
        FusionRules(**kwargs)


# ---- whole-decomposition behaviour (real transform)
@pytest.mark.parametrize("low,high", COMBOS)
def test_fusing_image_with_itself_returns_it(be, sharp, low, high):
    c = be.decompose(sharp)
    rec = be.reconstruct(fuse_coefficients(c, c, FusionRules(low, high, 5)))
    assert mse(sharp, rec) < 1e-24


@pytest.mark.parametrize("low,high", COMBOS)
def test_structure_and_dimensions_preserved(be, multifocus, low, high):
    a, b, _ = multifocus
    ca, cb = be.decompose(a), be.decompose(b)
    cf = fuse_coefficients(ca, cb, FusionRules(low, high, 3))
    assert cf.structure() == ca.structure() == cb.structure()
    assert cf.n_bands == be.config.expected_band_count()
    assert cf.padded_shape == ca.padded_shape and cf.original_shape == a.shape
    assert all(np.all(np.isfinite(band)) for _, band in cf.iter_bands())
    assert be.reconstruct(cf).shape == a.shape


def test_max_abs_everywhere_with_zero_partner_returns_source(be, sharp):
    c, z = be.decompose(sharp), be.decompose(np.zeros_like(sharp))
    for high in HIGH_RULES:
        rec = be.reconstruct(fuse_coefficients(c, z, FusionRules("max_abs", high, 3)))
        assert mse(sharp, rec) < 1e-24


def test_average_low_rule_halves_lowpass_only(be, sharp):
    c, z = be.decompose(sharp), be.decompose(np.zeros_like(sharp))
    cf = fuse_coefficients(c, z, FusionRules("average", "max_abs", 3))
    np.testing.assert_allclose(cf.bands[0][0][0], 0.5 * c.bands[0][0][0])
    np.testing.assert_array_equal(cf.bands[2][0][1], c.bands[2][0][1])


def test_low_rule_only_touches_scale_zero_high_rule_only_detail(be, multifocus):
    a, b, _ = multifocus
    ca, cb = be.decompose(a), be.decompose(b)
    base = fuse_coefficients(ca, cb, FusionRules("average", "max_abs", 3))
    low_changed = fuse_coefficients(ca, cb, FusionRules("max_abs", "max_abs", 3))
    for idx, band in base.iter_bands():
        same = np.array_equal(band, low_changed.band(idx))
        assert same == (idx.scale != 0) or (idx.scale == 0 and not same)


def test_average_is_commutative(be, multifocus):
    a, b, _ = multifocus
    ca, cb = be.decompose(a), be.decompose(b)
    r = FusionRules("average", "max_abs", 3)
    x = be.reconstruct(fuse_coefficients(ca, cb, r)); y = be.reconstruct(fuse_coefficients(cb, ca, r))
    assert np.max(np.abs(x - y)) < 1e-9


@pytest.mark.parametrize("low,high", COMBOS)
def test_fusion_beats_sources_and_pixel_average_on_multifocus(be, multifocus, low, high):
    """Real result on a real photo with ground truth (regression test, not a guarantee for all data)."""
    a, b, gt = multifocus
    rec = np.clip(be.reconstruct(fuse_coefficients(be.decompose(a), be.decompose(b), FusionRules(low, high, 3))), 0, 1)
    p = psnr(gt, rec, 1.0)
    assert p > psnr(gt, a, 1.0) + 5 and p > psnr(gt, b, 1.0) + 5
    assert p > psnr(gt, 0.5 * (a + b), 1.0) + 3


def test_incompatible_decompositions_rejected(be, sharp):
    ca, cb = be.decompose(sharp), be.decompose(sharp[:200, :200])
    with pytest.raises(ValueError, match="not compatible"):
        fuse_coefficients(ca, cb, FusionRules())


@pytest.mark.parametrize("scale", [1e-8, 1.0, 1e6])
def test_numerical_stability_across_amplitude_scales(be, multifocus, scale):
    a, b, _ = multifocus
    ca, cb = be.decompose(a * scale), be.decompose(b * scale)
    ref = be.reconstruct(fuse_coefficients(be.decompose(a), be.decompose(b), FusionRules("average", "local_energy", 3)))
    out = be.reconstruct(fuse_coefficients(ca, cb, FusionRules("average", "local_energy", 3)))
    assert np.all(np.isfinite(out))
    np.testing.assert_allclose(out / scale, ref, atol=1e-8)   # the whole chain is amplitude-equivariant


def test_constant_and_zero_images_fuse_without_nan(be):
    z, c = np.zeros((64, 64)), np.full((64, 64), 0.5)
    for low, high in COMBOS:
        out = be.reconstruct(fuse_coefficients(be.decompose(z), be.decompose(c), FusionRules(low, high, 3)))
        assert np.all(np.isfinite(out))
