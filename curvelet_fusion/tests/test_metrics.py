import numpy as np
import pandas as pd
import pytest

from core import metrics as M


def test_entropy_known_values():
    assert M.entropy(np.zeros((32, 32))) == 0.0
    ramp = np.tile(np.arange(256) / 255.0, (4, 1))             # every level equally often
    assert M.entropy(ramp) == pytest.approx(8.0, abs=1e-12)
    two = np.zeros((10, 10)); two[:, 5:] = 1.0                 # two equally likely levels
    assert M.entropy(two) == pytest.approx(1.0)


def test_std_dev_known():
    img = np.zeros((10, 10)); img[:, 5:] = 1.0                 # 0 and 255, equal share
    assert M.std_dev(img) == pytest.approx(127.5)
    assert M.std_dev(np.full((8, 8), 0.3)) == 0.0


def test_spatial_frequency_and_average_gradient_hand_computed():
    img = np.array([[0.0, 1.0], [0.0, 1.0]])
    assert M.spatial_frequency(img) == pytest.approx(255 / np.sqrt(2))
    assert M.average_gradient(img) == pytest.approx(255 / np.sqrt(2))
    assert M.spatial_frequency(np.full((8, 8), 0.5)) == 0.0
    assert M.average_gradient(np.full((8, 8), 0.5)) == 0.0


def test_sharper_image_scores_higher_sf_ag(sharp):
    import cv2
    blur = cv2.GaussianBlur(sharp, (0, 0), 2)
    assert M.spatial_frequency(sharp) > M.spatial_frequency(blur)
    assert M.average_gradient(sharp) > M.average_gradient(blur)


def test_mutual_information_properties(sharp):
    assert M.mutual_information(sharp, sharp) == pytest.approx(M.entropy(sharp), abs=1e-9)
    rng = np.random.default_rng(0)
    other = rng.random(sharp.shape)
    assert M.mutual_information(sharp, other) == pytest.approx(M.mutual_information(other, sharp))
    noisy = np.clip(sharp + 0.1 * rng.standard_normal(sharp.shape), 0, 1)
    assert M.mutual_information(sharp, sharp) > M.mutual_information(sharp, noisy) > M.mutual_information(sharp, other)


def test_mi_independent_is_near_zero_up_to_known_estimator_bias():
    """Plug-in MI bias ~ (Kx-1)(Ky-1)/(2 N ln2): ~0.045 bit for N=1e6, K=256."""
    rng = np.random.default_rng(1)
    x, y = rng.random((1024, 1024)), rng.random((1024, 1024))
    mi = M.mutual_information(x, y)
    expected_bias = 255 * 255 / (2 * x.size * np.log(2))
    assert 0 <= mi < 2 * expected_bias


def test_ssim_properties(sharp):
    rng = np.random.default_rng(0)
    noisy = np.clip(sharp + 0.05 * rng.standard_normal(sharp.shape), 0, 1)
    assert M.ssim(sharp, sharp) == pytest.approx(1.0)
    assert M.ssim(sharp, noisy) == pytest.approx(M.ssim(noisy, sharp))
    assert 0 < M.ssim(sharp, noisy) < 1
    assert M.ssim(sharp, noisy) > M.ssim(sharp, np.clip(sharp + 0.15 * rng.standard_normal(sharp.shape), 0, 1))


def test_ssim_matches_scikit_image(sharp):
    sk = pytest.importorskip("skimage.metrics")
    noisy = np.clip(sharp + 0.04 * np.random.default_rng(3).standard_normal(sharp.shape), 0, 1)
    ref = sk.structural_similarity(sharp * 255, noisy * 255, data_range=255, gaussian_weights=True,
                                   sigma=1.5, use_sample_covariance=False, K1=0.01, K2=0.03)
    assert M.ssim(sharp, noisy) == pytest.approx(ref, abs=1e-9)


def test_psnr_255_known():
    a = np.zeros((16, 16)); b = a + 10 / 255
    assert M.psnr_255(a, b) == pytest.approx(20 * np.log10(255 / 10))
    assert M.psnr_255(a, a) == float("inf")


@pytest.mark.parametrize("fn", [M.entropy, M.std_dev, M.spatial_frequency, M.average_gradient])
def test_bad_input_rejected(fn):
    with pytest.raises(ValueError):
        fn(np.zeros((4, 4, 3)))
    with pytest.raises(ValueError):
        fn(np.full((8, 8), np.nan))


def test_shape_mismatch_rejected():
    with pytest.raises(ValueError):
        M.mutual_information(np.zeros((8, 8)), np.zeros((9, 9)))
    with pytest.raises(ValueError):
        M.ssim(np.zeros((16, 16)), np.zeros((17, 17)))
    with pytest.raises(ValueError, match="at least"):
        M.ssim(np.zeros((8, 8)), np.zeros((8, 8)))


def test_evaluate_fusion_keys_and_reference(multifocus):
    a, b, gt = multifocus
    m = M.evaluate_fusion(a, b, gt)
    assert {"Entropy", "Std Dev", "Spatial Freq", "Avg Gradient", "MI total", "SSIM avg"} <= set(m)
    assert "PSNR vs ref (dB)" not in m
    mr = M.evaluate_fusion(a, b, gt, reference=gt)
    assert mr["PSNR vs ref (dB)"] == float("inf") and mr["SSIM vs ref"] == pytest.approx(1.0)
    assert mr["MI total"] == pytest.approx(mr["MI (A,F)"] + mr["MI (B,F)"])


def test_direction_aware_comparison_helpers():
    t = M.metrics_table({"x": {"SSIM avg": 0.9, "RMSE vs ref": 5.0}, "y": {"SSIM avg": 0.8, "RMSE vs ref": 2.0}})
    assert t.dtypes.eq(float).all()
    best = M.best_per_metric(t, ["x", "y"])
    assert best == {"SSIM avg": "x", "RMSE vs ref": "y"}          # RMSE: lower wins
    better, worse = M.compare_rows(t, "y", "x")
    assert better == ["RMSE vs ref"] and worse == ["SSIM avg"]


def test_missing_metrics_become_nan_not_none():
    t = M.metrics_table({"s": {"Entropy": 1.0}, "f": {"Entropy": 2.0, "MI total": 3.0}})
    assert pd.isna(t.at["s", "MI total"]) and t["MI total"].dtype == float
