import numpy as np

from codec_selector.core.config import BitcostReadinessConfig
from codec_selector.plugins.packers.event_sparse_gop import _select_budgeted_anchors


def _cfg(**overrides):
    cfg = BitcostReadinessConfig(video="dummy.mp4", out_dir="out", **overrides)
    return cfg.normalized()


def _select(n, cfg, *, fps=30.0, frame_step=30):
    frame_ids = [i * frame_step for i in range(n)]
    scores = np.linspace(1.0, 2.0, n, dtype=np.float64)
    high_ratios = np.zeros(n, dtype=np.float64)
    return _select_budgeted_anchors(frame_ids, scores, high_ratios, cfg, fps, 1e9)


def test_default_flag_preserves_legacy_seconds_gap():
    anchors, _, stats = _select(80, _cfg(event_max_anchor_gap_sec=8.0))
    assert stats["strategy"] == "legacy_sec_gap"
    assert [x["sample_index"] for x in anchors.values()] == list(range(0, 80, 8))
    assert all(x["reason"] in {"first_frame", "max_anchor_gap"} for x in anchors.values())


def test_sampled_gap_is_independent_of_video_time_scale():
    cfg = _cfg(
        event_use_sampled_gap_anchor=True,
        event_anchor_budget_mode="sampled_gap",
        event_max_anchor_gap_sampled=16,
    )
    short, _, _ = _select(80, cfg, frame_step=5)
    long, _, _ = _select(80, cfg, frame_step=500)
    assert list(short) == list(long) == [0, 16, 32, 48, 64]


def test_budget_fill_raises_sparse_anchor_set_to_target():
    cfg = _cfg(
        event_use_sampled_gap_anchor=True,
        event_anchor_budget_mode="sampled_gap_budget",
        event_max_anchor_gap_sampled=1000,
        event_anchor_min_count=24,
        event_anchor_target_count=32,
        event_anchor_max_count=40,
    )
    anchors, _, stats = _select(512, cfg)
    assert stats["num_anchors_before_budget"] == 1
    assert len(anchors) == 32
    assert sum(x["reason"] == "budget_fill" for x in anchors.values()) == 31


def test_budget_pruning_caps_gap_anchor_explosion_and_records_pruned_reasons():
    cfg = _cfg(
        event_use_sampled_gap_anchor=True,
        event_anchor_budget_mode="sampled_gap_budget",
        event_max_anchor_gap_sampled=1,
        event_anchor_min_count=24,
        event_anchor_target_count=32,
        event_anchor_max_count=40,
    )
    anchors, pruned, stats = _select(512, cfg)
    assert stats["num_anchors_before_budget"] == 512
    assert len(anchors) == 40
    assert len(pruned) == 472
    assert all(x["reason"] == "sampled_gap" and x["status"] == "pruned" for x in pruned)
