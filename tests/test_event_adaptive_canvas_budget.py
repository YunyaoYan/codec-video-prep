import numpy as np

from codec_selector.core.config import BitcostReadinessConfig
from codec_selector.plugins.packers.event_sparse_gop import _adaptive_canvas_budget


def _cfg(**overrides):
    values = dict(
        video="sample.mp4", out_dir="/tmp/event-adaptive-test",
        event_adaptive_canvas_budget=True,
        event_canvas_base_count=64, event_canvas_min_count=32,
        event_canvas_max_count=160, event_canvas_ref_duration_sec=180.0,
        event_canvas_duration_power=0.5, event_canvas_complexity_alpha=1.0,
        event_anchor_max_count=40,
    )
    values.update(overrides)
    return BitcostReadinessConfig(**values).normalized()


def test_adaptive_budget_clamps_and_anchor_budget_obeys_user_cap():
    cfg = _cfg()
    frame_sums = np.asarray([1.0, 2.0, 3.0, 100.0])
    high_ratios = np.asarray([0.0, 0.1, 0.5, 0.8])
    debug = _adaptive_canvas_budget(frame_sums, high_ratios, 7200.0, 3.0, 16, cfg)
    assert debug["adaptive_target_canvas_before_unique_cap"] == 160
    assert debug["adaptive_target_canvas"] == 4
    assert debug["unique_candidate_canvas_cap"] == 4
    assert debug["adaptive_anchor_min"] <= 40
    assert debug["adaptive_anchor_target"] <= 40
    assert debug["adaptive_anchor_max"] <= 40


def test_short_low_complexity_video_receives_minimum_budget():
    cfg = _cfg()
    debug = _adaptive_canvas_budget(
        np.zeros(8), np.zeros(8), 1.0, 0.0, 16, cfg,
    )
    assert debug["adaptive_target_canvas_before_unique_cap"] == 32
    assert debug["adaptive_target_canvas"] == 8
    assert debug["duration_factor"] < 1.0


def test_adaptive_budget_increases_with_duration_and_complexity():
    cfg = _cfg(event_canvas_max_count=1000)
    low = _adaptive_canvas_budget(
        np.ones(20), np.zeros(20), 45.0, 2.0, 16, cfg,
    )
    high = _adaptive_canvas_budget(
        np.asarray([1.0, 10.0] * 10), np.asarray([0.0, 0.5] * 10),
        180.0, 5.0, 16, cfg,
    )
    assert high["adaptive_target_canvas_before_unique_cap"] > low["adaptive_target_canvas_before_unique_cap"]
    assert high["complexity_score"] > low["complexity_score"]
