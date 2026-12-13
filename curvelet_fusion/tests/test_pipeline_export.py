import json

import cv2
import numpy as np
import pandas as pd
import pytest

from core import psnr
from core.export import encode_png, metrics_to_csv, save_png, settings_to_json, to_uint8, to_uint16
from core.fusion_rules import HIGH_RULES, LOW_RULES
from core.io_validation import ImageValidationError, load_image
from core.pipeline import (
    FusionPipeline, FusionSettings, comparison_table, match_reference,
)

COMBOS = [(l, h) for l in LOW_RULES for h in HIGH_RULES]


def shifted(img, dx, dy):
    m = np.array([[1, 0, dx], [0, 1, dy]], np.float32)
    return cv2.warpAffine(img.astype(np.float32), m, img.shape[::-1], borderMode=cv2.BORDER_REPLICATE).astype(np.float64)


# ------------------------------------------------------------- settings
@pytest.mark.parametrize("kw", [
    {"num_scales": 1}, {"wedges_per_direction": 4}, {"low_rule": "x"}, {"high_rule": "average"},
    {"window": 4}, {"alignment": "maybe"}, {"size_policy": "stretch"}, {"normalization": "gamma"}, {"motion": "homography"},
])
def test_invalid_settings_rejected(kw):
    with pytest.raises(ValueError):
        FusionSettings(**kw)


# ------------------------------------------------------------- pipeline
@pytest.mark.parametrize("low,high", COMBOS)
def test_pipeline_all_strategies_grayscale(pair_loaded, multifocus, low, high):
    a, b, gt = multifocus
    res = FusionPipeline(FusionSettings(low_rule=low, high_rule=high, alignment="check")).run(*pair_loaded, reference=gt)
    assert res.fused_y.shape == a.shape and res.fused_rgb.shape == a.shape + (3,)
    assert np.all(np.isfinite(res.fused_y)) and 0.0 <= res.fused_y.min() and res.fused_y.max() <= 1.0
    assert not res.is_color and res.fused_display.ndim == 2
    assert res.prepared.alignment_before.status == "aligned"
    assert res.metrics["PSNR vs ref (dB)"] > psnr(gt, 0.5 * (a + b), 1.0) + 3
    assert res.coeffs_fused.structure() == res.prepared.coeffs_a.structure() == res.prepared.coeffs_b.structure()


@pytest.mark.parametrize("shape", [(97, 131), (64, 64), (33, 200), (20, 20)])
def test_pipeline_handles_arbitrary_sizes(shape):
    rng = np.random.default_rng(0)
    a = load_image((rng.random(shape) * 255).astype(np.uint8), "a")
    b = load_image((rng.random(shape) * 255).astype(np.uint8), "b")
    res = FusionPipeline(FusionSettings(alignment="off")).run(a, b)
    assert res.fused_y.shape == shape


def test_fusing_identical_images_returns_the_image(sharp):
    a = load_image(sharp, "a")
    for low, high in COMBOS:
        res = FusionPipeline(FusionSettings(low_rule=low, high_rule=high, alignment="check")).run(a, a)
        assert np.max(np.abs(res.fused_y - sharp)) < 1e-9


def test_auto_alignment_recovers_quality(multifocus):
    a, b, gt = multifocus
    b_shift = shifted(b, 6, -4)
    A, B = load_image(a, "a"), load_image(b_shift, "b")
    off = FusionPipeline(FusionSettings(alignment="off")).run(A, B, reference=gt)
    auto_pipe = FusionPipeline(FusionSettings(alignment="auto"))
    auto = auto_pipe.run(A, B, reference=gt)
    assert auto.prepared.registered and auto.prepared.alignment_before.status == "misaligned"
    assert auto.prepared.alignment_after.status == "aligned"
    assert auto.metrics["PSNR vs ref (dB)"] > off.metrics["PSNR vs ref (dB)"] + 3
    assert any("automatically aligned" in w for w in auto.warnings)


def test_check_only_warns_but_does_not_register(multifocus):
    a, b, _ = multifocus
    res = FusionPipeline(FusionSettings(alignment="check")).run(load_image(a, "a"), load_image(shifted(b, 6, -4), "b"))
    assert not res.prepared.registered and any("Auto-alignment is off" in w for w in res.warnings)


def test_size_mismatch_policies(multifocus):
    a, b, _ = multifocus
    A, B = load_image(a, "a"), load_image(cv2.resize(b, (200, 180)), "b")
    r = FusionPipeline(FusionSettings(alignment="off", size_policy="resize")).run(A, B)
    assert r.fused_y.shape == a.shape and any("resized" in w for w in r.warnings)
    c = FusionPipeline(FusionSettings(alignment="off", size_policy="crop")).run(A, B)
    assert c.fused_y.shape == (180, 200)
    with pytest.raises(ImageValidationError):
        FusionPipeline(FusionSettings(alignment="off", size_policy="error")).run(A, B)


def test_colour_pipeline_and_chroma(multifocus):
    a, b, _ = multifocus
    tint = np.stack([a * 1.0, a * 0.6, a * 0.3], axis=-1)            # orange-ish
    tint2 = np.stack([b * 0.3, b * 0.6, b * 1.0], axis=-1)           # blue-ish
    res = FusionPipeline(FusionSettings(alignment="off")).run(load_image(tint, "a"), load_image(tint2, "b"))
    assert res.is_color and res.fused_display.shape == a.shape + (3,)
    assert 0 <= res.fused_rgb.min() and res.fused_rgb.max() <= 1 and np.all(np.isfinite(res.fused_rgb))
    # luminance of the colour result equals the fused luminance (where no clipping occurred)
    from core.io_validation import rgb_to_ycbcr
    y = rgb_to_ycbcr(res.fused_rgb)[0]
    assert np.mean(np.abs(y - res.fused_y)) < 0.02


def test_gray_plus_colour_uses_colour_source_chroma(multifocus):
    a, b, _ = multifocus
    colour = np.stack([b, b * 0.5, b * 0.2], axis=-1)
    res = FusionPipeline(FusionSettings(alignment="off")).run(load_image(a, "g"), load_image(colour, "c"))
    assert res.is_color
    assert res.fused_rgb[..., 0].mean() > res.fused_rgb[..., 2].mean() + 0.1    # keeps the warm tint


def test_keep_colour_off_gives_gray(multifocus):
    a, b, _ = multifocus
    col = np.stack([a, a * 0.5, a * 0.2], axis=-1)
    res = FusionPipeline(FusionSettings(alignment="off", keep_color=False)).run(load_image(col, "c"), load_image(b, "g"))
    assert not res.is_color and res.fused_display.ndim == 2


@pytest.mark.parametrize("norm", ["clip", "stretch"])
def test_normalisation_modes(pair_loaded, norm):
    res = FusionPipeline(FusionSettings(alignment="off", normalization=norm, low_rule="max_abs")).run(*pair_loaded)
    assert res.fused_y.min() >= 0 and res.fused_y.max() <= 1
    if norm == "stretch":
        assert res.fused_y.min() == pytest.approx(0.0, abs=1e-12) and res.fused_y.max() == pytest.approx(1.0, abs=1e-12)
        assert res.clipped_fraction == 0.0


def test_constant_inputs_do_not_crash_or_produce_nan():
    flat0 = load_image(np.full((48, 48), 0, np.uint8), "z")
    flat1 = load_image(np.full((48, 48), 255, np.uint8), "w")
    for norm in ("clip", "stretch"):
        for low, high in COMBOS:
            res = FusionPipeline(FusionSettings(low_rule=low, high_rule=high, normalization=norm, alignment="auto")).run(flat0, flat1)
            assert np.all(np.isfinite(res.fused_y)) and np.all(np.isfinite(list(res.metrics.values())))


def test_pipeline_is_deterministic(pair_loaded):
    p = FusionPipeline(FusionSettings(alignment="off", high_rule="local_energy"))
    r1, r2 = p.run(*pair_loaded), p.run(*pair_loaded)
    np.testing.assert_array_equal(r1.fused_y, r2.fused_y)


def test_compare_strategies_and_table(pair_loaded, multifocus):
    _, _, gt = multifocus
    pipe = FusionPipeline(FusionSettings(alignment="off"))
    prep = pipe.prepare(*pair_loaded)
    results = pipe.compare_strategies(prep, gt)
    assert len(results) == 4
    table = comparison_table(results, gt)
    assert len(table) == 3 + 4 and table.dtypes.eq(float).all()
    assert pd.isna(table.at["Source A", "MI total"]) and not pd.isna(table.at["Source A", "PSNR vs ref (dB)"])
    best = max(table.loc[[i for i in table.index if i.startswith("Curvelet")], "PSNR vs ref (dB)"])
    assert best > table.at["Pixel average (baseline)", "PSNR vs ref (dB)"] + 3


def test_backend_config_mismatch_rejected():
    from core import CurveletConfig, get_backend
    with pytest.raises(ValueError, match="does not match"):
        FusionPipeline(FusionSettings(num_scales=4), get_backend("udct", CurveletConfig(3, 3)))


def test_match_reference_resizes(sharp):
    ref = load_image(sharp, "gt")
    out, notes = match_reference(ref, (100, 120))
    assert out.shape == (100, 120) and notes
    same, notes = match_reference(ref, sharp.shape)
    assert notes == [] and same.shape == sharp.shape


def test_all_curvelet_configs_work_in_pipeline(pair_loaded):
    for scales, wedges in [(3, 3), (4, 6), (5, 3), (4, 9), (4, 12), (6, 3)]:
        res = FusionPipeline(FusionSettings(num_scales=scales, wedges_per_direction=wedges, alignment="off")).run(*pair_loaded)
        assert res.prepared.coeffs_a.num_scales == scales and np.all(np.isfinite(res.fused_y))


def test_timings_recorded(pair_loaded):
    res = FusionPipeline(FusionSettings(alignment="check")).run(*pair_loaded)
    assert {"validate", "alignment", "decompose", "fuse", "reconstruct", "metrics"} <= set(res.timings)


# --------------------------------------------------------------- export
def test_png_roundtrip_8bit_gray_and_colour(multifocus):
    a, _, _ = multifocus
    data = encode_png(a, 8)
    back = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    np.testing.assert_array_equal(back, to_uint8(a))
    rgb = np.stack([a, a * 0.5, a * 0.2], axis=-1)
    back = cv2.cvtColor(cv2.imdecode(np.frombuffer(encode_png(rgb), np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    np.testing.assert_array_equal(back, to_uint8(rgb))


def test_png_16bit_roundtrip(multifocus):
    a, _, _ = multifocus
    back = cv2.imdecode(np.frombuffer(encode_png(a, 16), np.uint8), cv2.IMREAD_UNCHANGED)
    assert back.dtype == np.uint16
    np.testing.assert_array_equal(back, to_uint16(a))
    assert np.max(np.abs(back / 65535.0 - a)) < 1 / 65535 + 1e-12


def test_export_input_validation():
    with pytest.raises(ValueError):
        encode_png(np.zeros((4, 4, 2)))
    with pytest.raises(ValueError):
        encode_png(np.full((4, 4), np.nan))
    with pytest.raises(ValueError):
        encode_png(np.zeros((4, 4)), bit_depth=12)
    assert to_uint8(np.array([-1.0, 0.5, 2.0])).tolist() == [0, 128, 255]


def test_save_png_and_reload_through_loader(tmp_path, multifocus):
    a, _, _ = multifocus
    p = save_png(tmp_path / "sub" / "out.png", a)
    again = load_image(p)
    assert np.max(np.abs(again.gray - a)) <= 0.5 / 255 + 1e-12


def test_csv_and_json_exports(pair_loaded):
    pipe = FusionPipeline(FusionSettings(alignment="off"))
    res = pipe.run(*pair_loaded)
    table = comparison_table({"x": res})
    df = pd.read_csv(__import__("io").BytesIO(metrics_to_csv(table)), index_col="Image")
    assert list(df.index) == list(table.index) and df.at["Curvelet | x", "Entropy"] == pytest.approx(res.metrics["Entropy"], abs=1e-6)
    payload = json.loads(settings_to_json(pipe.settings, {"note": "t"}))
    assert payload["settings"]["low_rule"] == "average" and payload["note"] == "t"
