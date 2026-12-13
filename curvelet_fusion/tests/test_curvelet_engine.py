"""Unit tests for the curvelet engine (decomposition, reconstruction, validation)."""
import numpy as np
import pytest

from core import (
    BackendUnavailableError,
    CurveletConfig,
    InvalidImageError,
    available_backends,
    get_backend,
    mse,
    psnr,
    synthetic_test_image,
    validate_reconstruction,
)
from core.padding import crop_to_shape, next_multiple, pad_to_shape

CONFIGS = [(3, 3), (4, 3), (4, 6), (5, 3)]
SHAPES = [(64, 64), (100, 75), (97, 131), (33, 200), (16, 16), (10, 12), (8, 8)]


@pytest.fixture(scope="module")
def backend():
    return get_backend("udct", CurveletConfig(num_scales=4, wedges_per_direction=3))


# --------------------------------------------------------------- registry
def test_udct_backend_registered_and_honestly_labelled(backend):
    assert "udct" in available_backends()
    info = backend.describe()
    assert info["is_curvelab_fdct"] is False
    assert "Uniform Discrete Curvelet" in info["algorithm"]


def test_unknown_and_curvelab_backends_raise_clear_errors():
    with pytest.raises(BackendUnavailableError, match="CurveLab"):
        get_backend("curvelab")
    with pytest.raises(BackendUnavailableError):
        get_backend("wavelet")


# ------------------------------------------------------------ decomposition
@pytest.mark.parametrize("scales,wedges", CONFIGS)
def test_band_structure_follows_parabolic_scaling(scales, wedges):
    cfg = CurveletConfig(scales, wedges)
    c = get_backend("udct", cfg).decompose(synthetic_test_image((64, 64)))
    assert c.num_scales == scales
    assert len(c.bands[0]) == 1 and len(c.bands[0][0]) == 1       # one low-pass band
    for s in range(1, scales):
        assert len(c.bands[s]) == 2                                # 2 directions in 2-D
        for d in range(2):
            assert len(c.bands[s][d]) == cfg.wedges_at_scale(s)    # doubles per scale
    assert c.n_bands == cfg.expected_band_count()


def test_finest_scale_is_directional_not_wavelet(backend):
    c = backend.decompose(synthetic_test_image((64, 64)))
    finest = c.bands[-1]
    assert sum(len(d) for d in finest) > 2   # many angular wedges at the finest scale


def test_coefficients_are_genuinely_directional(backend):
    """A plane wave along one axis lands in one direction; along the other axis, the other."""
    n = 128
    u = np.arange(n)
    wave = np.cos(2 * np.pi * 0.2 * u)
    along0 = np.tile(wave[:, None], (1, n))
    along1 = np.tile(wave[None, :], (n, 1))

    def direction_share(img):
        c = backend.decompose(img)
        per_dir = np.zeros(2)
        for idx, band in c.iter_bands():
            if idx.scale > 0:
                per_dir[idx.direction] += np.sum(np.abs(band) ** 2)
        return per_dir / per_dir.sum()

    s0, s1 = direction_share(along0), direction_share(along1)
    assert s0[0] > 0.95 and s1[1] > 0.95


def test_lowpass_captures_constant_image(backend):
    c = backend.decompose(np.full((64, 64), 5.0))
    energies = c.scale_energies()
    assert energies[0] / sum(energies) > 0.999


def test_decomposition_is_linear(backend):
    rng = np.random.default_rng(1)
    x, y = rng.random((48, 40)), rng.random((48, 40))
    cx, cy, cz = backend.decompose(x), backend.decompose(y), backend.decompose(2.5 * x - 0.5 * y)
    for (_, bx), (_, by), (_, bz) in zip(cx.iter_bands(), cy.iter_bands(), cz.iter_bands()):
        np.testing.assert_allclose(bz, 2.5 * bx - 0.5 * by, atol=1e-10)


def test_parseval_energy_is_preserved(backend):
    x = synthetic_test_image((64, 64))   # 64 needs no padding for this config
    c = backend.decompose(x)
    assert c.padded_shape == (64, 64)
    assert c.energy() == pytest.approx(np.sum(x**2), rel=1e-10)


def test_decomposition_is_deterministic(backend):
    x = synthetic_test_image((48, 48))
    a, b = backend.decompose(x), backend.decompose(x)
    assert all(np.array_equal(p, q) for (_, p), (_, q) in zip(a.iter_bands(), b.iter_bands()))


# ---------------------------------------------------- reconstruction (no fusion)
@pytest.mark.parametrize("shape", SHAPES)
def test_perfect_reconstruction_any_shape(backend, shape):
    x = synthetic_test_image(shape)
    rec = backend.reconstruct(backend.decompose(x))
    assert rec.shape == x.shape
    assert mse(x, rec) < 1e-25
    assert np.max(np.abs(x - rec)) < 1e-12


@pytest.mark.parametrize("scales,wedges", CONFIGS)
def test_perfect_reconstruction_all_configs(scales, wedges):
    be = get_backend("udct", CurveletConfig(scales, wedges))
    x = synthetic_test_image((70, 90))
    assert mse(x, be.reconstruct(be.decompose(x))) < 1e-25


@pytest.mark.parametrize("scale_factor", [1.0, 255.0])
def test_intensity_range_does_not_matter(backend, scale_factor):
    x = synthetic_test_image((50, 60)) * scale_factor
    rec = backend.reconstruct(backend.decompose(x))
    assert np.max(np.abs(x - rec)) < 1e-10 * scale_factor


def test_integer_and_float32_inputs_accepted(backend):
    u8 = (synthetic_test_image((40, 56)) * 255).astype(np.uint8)
    f32 = synthetic_test_image((40, 56)).astype(np.float32)
    assert np.max(np.abs(backend.reconstruct(backend.decompose(u8)) - u8)) < 1e-9
    assert np.max(np.abs(backend.reconstruct(backend.decompose(f32)) - f32)) < 1e-9


def test_reconstruction_after_identity_map_bands(backend):
    x = synthetic_test_image((60, 60))
    c = backend.decompose(x)
    rec = backend.reconstruct(c.map_bands(lambda idx, b: b))
    assert mse(x, rec) < 1e-25


def test_modifying_coefficients_changes_the_image(backend):
    """Coefficients carry the image: removing the detail bands must visibly alter it."""
    x = synthetic_test_image((64, 64))
    c = backend.decompose(x)
    lowpass_only = c.map_bands(lambda idx, b: b if idx.scale == 0 else np.zeros_like(b))
    rec = backend.reconstruct(lowpass_only)
    assert mse(x, rec) > 1e-4
    assert rec.shape == x.shape


# ------------------------------------------------------------------- padding
def test_padding_roundtrip_and_multiples(backend):
    shape = (97, 131)
    ph, pw = backend.padded_shape_for(shape)
    assert ph >= shape[0] and pw >= shape[1]
    assert ph % 8 == 0 and pw % 8 == 0          # 4 scales, 3 wedges -> multiples of 8
    x = synthetic_test_image(shape)
    np.testing.assert_array_equal(crop_to_shape(pad_to_shape(x, (ph, pw)), shape), x)


def test_next_multiple():
    assert next_multiple(97, 8) == 104 and next_multiple(96, 8) == 96


def test_already_valid_size_is_not_padded(backend):
    assert backend.padded_shape_for((64, 64)) == (64, 64)


def test_coefficients_record_original_and_padded_shape(backend):
    c = backend.decompose(synthetic_test_image((97, 131)))
    assert c.original_shape == (97, 131) and c.padded_shape == backend.padded_shape_for((97, 131))


# ----------------------------------------------- structure safety for fusion
def test_same_size_images_are_compatible_different_sizes_are_not(backend):
    a = backend.decompose(synthetic_test_image((64, 64), seed=1))
    b = backend.decompose(synthetic_test_image((64, 64), seed=2))
    c = backend.decompose(synthetic_test_image((64, 72)))
    assert a.is_compatible_with(b) and not a.is_compatible_with(c)
    with pytest.raises(ValueError, match="not compatible"):
        a.map_bands(lambda i, x, y: x, c)


def test_map_bands_with_two_sources_can_pick_max_abs(backend):
    a = backend.decompose(synthetic_test_image((64, 64), seed=1))
    b = backend.decompose(synthetic_test_image((64, 64), seed=2))
    fused = a.map_bands(lambda i, x, y: np.where(np.abs(x) >= np.abs(y), x, y), b)
    assert fused.structure() == a.structure()
    assert backend.reconstruct(fused).shape == (64, 64)


def test_map_bands_rejects_shape_changes(backend):
    c = backend.decompose(synthetic_test_image((32, 32)))
    with pytest.raises(ValueError, match="changed the shape"):
        c.map_bands(lambda i, b: b[:-1])


def test_reconstruct_rejects_foreign_or_damaged_coefficients(backend):
    c = backend.decompose(synthetic_test_image((64, 64)))
    other = get_backend("udct", CurveletConfig(3, 3))
    with pytest.raises(InvalidImageError):
        other.reconstruct(c)
    c.bands[1][0].pop()
    with pytest.raises(InvalidImageError, match="structure"):
        backend.reconstruct(c)


def test_backend_instance_is_reused_for_same_shape(backend):
    backend.decompose(synthetic_test_image((64, 64)))
    n = len(backend._transforms)
    backend.decompose(synthetic_test_image((64, 64), seed=3))
    assert len(backend._transforms) == n


# ------------------------------------------------------- input validation
@pytest.mark.parametrize(
    "bad,match",
    [
        (np.zeros((10, 10, 3)), "2-D"),
        (np.zeros(50), "2-D"),
        (np.zeros((4, 64)), "too small"),
        (np.full((16, 16), np.nan), "NaN"),
        (np.zeros((16, 16), dtype=bool), "Unsupported"),
        (np.zeros((16, 16), dtype=complex), "Unsupported"),
    ],
)
def test_invalid_images_are_rejected_with_clear_messages(backend, bad, match):
    with pytest.raises(InvalidImageError, match=match):
        backend.decompose(bad)


def test_invalid_config_values_rejected():
    for kwargs in ({"num_scales": 1}, {"wedges_per_direction": 2}, {"num_scales": 2.5},
                   {"wedges_per_direction": 4}, {"wedges_per_direction": 8}):
        with pytest.raises(ValueError):
            CurveletConfig(**kwargs)


# ------------------------------------------------------- MSE / PSNR / report
def test_mse_psnr_known_values():
    a = np.zeros((4, 4))
    b = a + 0.1
    assert mse(a, b) == pytest.approx(0.01)
    assert psnr(a, b, data_range=1.0) == pytest.approx(20.0)
    assert psnr(a, a, data_range=1.0) == float("inf")
    with pytest.raises(ValueError):
        mse(a, np.zeros((3, 3)))


@pytest.mark.parametrize("shape", [(128, 128), (150, 201)])
def test_validate_reconstruction_passes_with_high_psnr(backend, shape):
    r = validate_reconstruction(backend, synthetic_test_image(shape))
    assert r.passed and r.mse < 1e-25 and r.psnr_db > 250
    assert r.energy_ratio == pytest.approx(1.0, abs=1e-9)
    assert r.n_bands == backend.config.expected_band_count()
    assert "PASS" in r.summary()


def test_validator_is_not_vacuous(backend, monkeypatch):
    """If reconstruction were damaged, the validator must report FAIL."""
    x = synthetic_test_image((64, 64))
    real = backend.reconstruct
    monkeypatch.setattr(backend, "reconstruct", lambda c: real(c) + 1e-3)
    r = validate_reconstruction(backend, x)
    assert not r.passed and r.psnr_db < 100
