"""UI integration tests: the real app.py is executed by Streamlit's AppTest runner."""
from pathlib import Path

import cv2
import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
APP = str(ROOT / "app.py")
SAMPLES = ROOT / "samples"


def fresh() -> AppTest:
    return AppTest.from_file(APP, default_timeout=180).run()


def no_problems(at: AppTest) -> None:
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]


def sample_mode(at: AppTest, key: str = "multifocus_gray") -> AppTest:
    at.radio(key="input_mode").set_value("Use a sample pair").run()
    at.selectbox(key="sample_key").set_value(key).run()
    return at


def png(arr):
    ok, buf = cv2.imencode(".png", arr)
    assert ok
    return buf.tobytes()


def test_app_loads_cleanly_and_start_is_disabled_without_images():
    at = fresh()
    no_problems(at)
    assert at.button(key="btn_start").disabled
    assert at.radio(key="nav").value.endswith("Fusion")
    assert len(at.sidebar.selectbox) >= 3


def test_sample_flow_produces_results_and_downloads():
    at = sample_mode(fresh())
    assert not at.button(key="btn_start").disabled
    at.button(key="btn_start").click().run()
    no_problems(at)
    bundle = at.session_state["bundle"]
    assert len(bundle.results) == 4 and bundle.reference_y is not None
    labels = {b.proto.label for b in at.get("download_button")}
    assert {"⬇ Fused image (PNG, 8-bit)", "⬇ Metrics table (CSV)", "⬇ Settings and metrics (JSON)"} <= labels
    assert at.get("dataframe")                                   # metrics table was rendered
    d = bundle.downloads
    assert cv2.imdecode(np.frombuffer(d["png8"], np.uint8), cv2.IMREAD_UNCHANGED).shape[:2] == (512, 512)
    assert d["csv"].startswith(b"Image,")


@pytest.mark.parametrize("low,high", [("average", "max_abs"), ("average", "local_energy"),
                                      ("max_abs", "max_abs"), ("max_abs", "local_energy")])
def test_every_strategy_runs_through_the_ui(low, high):
    at = sample_mode(fresh(), "multifocus_gray")
    at.selectbox(key="set_low_rule").set_value(low).run()
    at.selectbox(key="set_high_rule").set_value(high).run()
    if high == "local_energy":
        at.select_slider(key="set_window").set_value(5).run()
    at.button(key="btn_start").click().run()
    no_problems(at)
    bundle = at.session_state["bundle"]
    assert f"low: {'average' if low == 'average' else 'max-abs'}" in bundle.selected
    assert bundle.result.metrics["PSNR vs ref (dB)"] > 30


def test_window_slider_only_for_local_energy():
    at = fresh()
    assert not [s for s in at.sidebar.select_slider if s.key == "set_window"]
    at.selectbox(key="set_high_rule").set_value("local_energy").run()
    assert [s for s in at.sidebar.select_slider if s.key == "set_window"]


def test_curvelet_parameters_flow_through():
    at = sample_mode(fresh())
    at.slider(key="set_num_scales").set_value(5).run()
    at.select_slider(key="set_wedges").set_value(6).run()
    at.button(key="btn_start").click().run()
    no_problems(at)
    c = at.session_state["bundle"].result.prepared.coeffs_a
    assert c.num_scales == 5 and c.config.wedges_per_direction == 6


def test_stale_result_warning_and_reset_button():
    at = sample_mode(fresh())
    at.button(key="btn_start").click().run()
    assert not [w for w in at.warning if "changed since" in w.value]
    at.selectbox(key="set_high_rule").set_value("local_energy").run()
    assert [w for w in at.warning if "changed since" in w.value]
    at.button(key="btn_reset").click().run()
    assert at.selectbox(key="set_high_rule").value == "max_abs"


def test_upload_path_with_real_files_and_size_mismatch():
    a = cv2.imread(str(SAMPLES / "multifocus_gray_A.png"), cv2.IMREAD_GRAYSCALE)
    b = cv2.resize(cv2.imread(str(SAMPLES / "multifocus_gray_B.png"), cv2.IMREAD_GRAYSCALE), (300, 280))
    at = fresh()
    at.file_uploader(key="upload_a").set_value(("a.png", png(a), "image/png")).run()
    at.file_uploader(key="upload_b").set_value(("b.png", png(b), "image/png")).run()
    no_problems(at)
    assert not at.button(key="btn_start").disabled
    at.button(key="btn_start").click().run()
    no_problems(at)
    res = at.session_state["bundle"].result
    assert res.fused_y.shape == a.shape and any("resized" in w for w in res.warnings)


def test_upload_ground_truth_enables_reference_metrics():
    gt = cv2.imread(str(SAMPLES / "multifocus_gray_GT.png"), cv2.IMREAD_GRAYSCALE)
    a = cv2.imread(str(SAMPLES / "multifocus_gray_A.png"), cv2.IMREAD_GRAYSCALE)
    b = cv2.imread(str(SAMPLES / "multifocus_gray_B.png"), cv2.IMREAD_GRAYSCALE)
    at = fresh()
    at.file_uploader(key="upload_a").set_value(("a.png", png(a), "image/png")).run()
    at.file_uploader(key="upload_b").set_value(("b.png", png(b), "image/png")).run()
    at.file_uploader(key="upload_gt").set_value(("gt.png", png(gt), "image/png")).run()
    at.button(key="btn_start").click().run()
    no_problems(at)
    assert "PSNR vs ref (dB)" in at.session_state["bundle"].table.columns


def test_corrupt_upload_shows_friendly_error_and_blocks_start():
    at = fresh()
    at.file_uploader(key="upload_a").set_value(("broken.png", b"this is not a png", "image/png")).run()
    assert not at.exception
    assert any("not a readable image" in e.value for e in at.error)
    assert at.button(key="btn_start").disabled


def test_misaligned_sample_is_detected_and_auto_aligned():
    at = sample_mode(fresh(), "misaligned_gray")
    at.button(key="btn_start").click().run()
    no_problems(at)
    p = at.session_state["bundle"].result.prepared
    assert p.alignment_before.status == "misaligned" and p.registered
    assert p.alignment_after.status == "aligned"
    assert any("auto-aligned" in s.value for s in list(at.success) + list(at.warning))


def test_colour_samples_run_and_produce_colour_output():
    for key in ("multifocus_color", "multiexposure"):
        at = sample_mode(fresh(), key)
        at.button(key="btn_start").click().run()
        no_problems(at)
        r = at.session_state["bundle"].result
        assert r.is_color and r.fused_display.shape[2] == 3


def test_how_it_works_tab_renders_equations_and_live_figures():
    at = fresh()
    at.radio(key="nav").set_value("📖 How It Works").run()
    no_problems(at)
    assert len(at.get("latex")) >= 10
    assert any("The pipeline" in s.value for s in at.subheader)
    assert any("Inverse reconstruction" in s.value for s in at.subheader)
    metric_labels = [m.label for m in at.metric]
    assert {"MSE", "PSNR", "Result"} <= set(metric_labels)
    assert [m for m in at.metric if m.label == "Result"][0].value == "PASS"


def test_how_it_works_uses_the_users_result_after_fusion():
    at = sample_mode(fresh())
    at.button(key="btn_start").click().run()
    no_problems(at)
    at.radio(key="nav").set_value("📖 How It Works").run()
    no_problems(at)
    assert any("your fusion result" in c.value for c in at.caption)


def test_about_section_lists_versions_and_transform_note():
    at = fresh()
    at.radio(key="nav").set_value("ℹ️ About").run()
    no_problems(at)
    assert any("UDCT" in m.value or "Uniform Discrete Curvelet" in m.value for m in at.markdown)


def test_interactions_after_fusion_are_fast_thanks_to_figure_cache():
    import time
    at = sample_mode(fresh())
    at.button(key="btn_start").click().run()
    at.select_slider(key="insp_scale").set_value(1).run()          # warm the montage for scale 1
    t = time.perf_counter()
    at.select_slider(key="insp_scale").set_value(2).run()
    at.select_slider(key="insp_scale").set_value(1).run()          # cached
    assert (time.perf_counter() - t) < 8.0
    no_problems(at)
