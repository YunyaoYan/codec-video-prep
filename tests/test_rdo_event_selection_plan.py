import json
from pathlib import Path

import numpy as np
import pytest

from codec_selector.core.cli import build_parser
from codec_selector.core.config import BitcostReadinessConfig
from codec_selector.plugins.packers.rdo_event_canvas_packer import pack_rdo_event_candidates
from codec_selector.plugins.packers.event_sparse_gop import build_event_sparse_gop_outputs
from codec_selector.strategies.rdo_event_sparse_gop import (
    RdoEventSparseGopStrategy,
    materialize_rdo_event_plan,
)


def _strict_candidates():
    candidates = []
    for group_id, base_frame in [(0, 0), (1, 10)]:
        for frame_offset, unit_type, base_score in [
            (0, "anchor", 100.0),
            (1, "filler", 10.0),
            (2, "p_core", 80.0),
            (3, "p_reservoir", 60.0),
        ]:
            for y in range(6):
                for x in range(6):
                    candidates.append({
                        "frame_id": base_frame + frame_offset,
                        "frame_index": base_frame + frame_offset,
                        "y": y,
                        "x": x,
                        "group_id": group_id,
                        "unit_type": unit_type,
                        "score": base_score + y + x,
                    })
    return candidates


def _kwargs():
    return {
        "canvas_shape": (6, 6),
        "block_size": 3,
        "global_max_canvas": 8,
        "max_canvas_per_group": 4,
        "anchor_canvas_count": 2,
        "strict_group_order": True,
        "layout_order": "source_time",
        "lambda_threshold": 0.0,
        "objective": "absolute_gain",
    }


def test_rdo_selection_plan_round_trip_matches_legacy_packer():
    candidates = _strict_candidates()
    legacy_packed, legacy_stats = pack_rdo_event_candidates(candidates, **_kwargs())
    strategy = RdoEventSparseGopStrategy(packer=pack_rdo_event_candidates)
    plan = strategy.build_plan(candidates, **_kwargs())
    planned_packed, planned_stats = materialize_rdo_event_plan(plan)

    assert planned_packed == legacy_packed
    assert planned_stats == legacy_stats
    assert json.dumps(plan.to_dict(), sort_keys=True) == json.dumps(plan.to_dict(), sort_keys=True)
    assert plan.requirements["full_pixels_before_plan"] is False
    assert plan.requirements["bitcost"] is True


def test_rdo_plan_reports_all_high_risk_invariants():
    strategy = RdoEventSparseGopStrategy(packer=pack_rdo_event_candidates)
    plan = strategy.build_plan(_strict_candidates(), **_kwargs())
    report = plan.diagnostics["invariant_report"]

    assert report["objective_is_absolute_gain"] is True
    assert report["selected_unit_materialization_closure"] is True
    assert report["strict_gop_no_cross_group_filler"] is True
    assert report["reservoir_selection_materialization_closure"] is True
    assert report["p_tail_is_independent_unit_type"] is True
    assert report["total_canvas_shortfall_consistent"] is True
    assert report["p_canvas_shortfall_consistent"] is True
    assert report["anchor_canvas_shortfall_consistent"] is True
    assert report["post_merge_source_time_monotonic"] is True
    selected_types = {
        unit["unit_type"]
        for unit in plan.diagnostics["packer_stats"]["selected_units"]
    }
    assert {"anchor", "p_core", "p_reservoir", "p_tail"} <= selected_types


def test_rdo_plan_rejects_pixels_and_non_absolute_gain():
    strategy = RdoEventSparseGopStrategy(packer=pack_rdo_event_candidates)
    candidates = _strict_candidates()
    candidates[0]["rgb"] = np.zeros((2, 2, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="must not contain decoded pixel arrays"):
        strategy.build_plan(candidates, **_kwargs())

    kwargs = _kwargs()
    kwargs["objective"] = "relative_gain"
    with pytest.raises(ValueError, match="unsupported event RDO objective"):
        strategy.build_plan(_strict_candidates(), **kwargs)


def test_rdo_legacy_bypass_is_not_configurable():
    cfg = BitcostReadinessConfig(video="fixture.mp4", out_dir="out").normalized()
    assert not hasattr(cfg, "event_rdo_selection_plan")
    assert "event_rdo_selection_plan" not in build_parser().format_help()
    with pytest.raises(TypeError, match="event_rdo_selection_plan"):
        BitcostReadinessConfig(
            video="fixture.mp4",
            out_dir="out",
            event_rdo_selection_plan=False,
        )


def test_event_builder_plan_path_is_deterministic_and_writes_audit_artifacts(tmp_path: Path):
    patch = 2
    grid = 6
    frame_ids = list(range(8))
    frames = []
    scores = []
    for frame_index in frame_ids:
        pixels = np.arange(grid * patch * grid * patch * 3, dtype=np.uint16)
        frames.append(((pixels.reshape(grid * patch, grid * patch, 3) + frame_index * 19) % 256).astype(np.uint8))
        y, x = np.mgrid[: grid * patch, : grid * patch]
        scores.append((((frame_index + 2) * (x + 1) + y * 3) % 37 + 1).astype(np.float32))

    base_cfg = BitcostReadinessConfig(
        video="fixture.mp4",
        out_dir="out",
        grouping_mode="event_sparse_gop",
        target_canvas=4,
        patch=patch,
        block_size=3,
        event_sparse_dense_pack=True,
        event_rdo_pack=True,
        event_rdo_global_max_canvas=4,
        event_rdo_max_canvas_per_group=2,
        event_rdo_anchor_canvas_count=2,
        event_rdo_temporal_order="strict_gop",
        event_rdo_layout_order="source_time",
        event_anchor_budget_mode="sampled_gap_budget",
        event_anchor_target_count=2,
        event_anchor_min_count=2,
        event_anchor_max_count=2,
        event_use_sampled_gap_anchor=True,
        event_min_anchor_gap_sampled=2,
        event_max_anchor_gap_sampled=4,
        event_p_skip_patch_ratio=0.0,
        event_p_keep_min_patches=9,
        event_p_keep_max_patches=18,
        event_p_dilate_radius=0,
        event_p_reservoir_enable=True,
        event_p_reservoir_multiplier=1.0,
        event_p_reservoir_max_patches=18,
        event_sparse_dense_debug=True,
        save_lost_info_report=False,
    ).normalized()

    planned_dir = tmp_path / "planned"
    rerun_dir = tmp_path / "rerun"
    planned_dir.mkdir()
    rerun_dir.mkdir()
    planned = build_event_sparse_gop_outputs(
        frame_ids, frames, scores,
        base_cfg,
        fps=4.0, out_dir=planned_dir, total_frames=len(frame_ids),
    )
    rerun = build_event_sparse_gop_outputs(
        frame_ids, frames, scores,
        base_cfg,
        fps=4.0, out_dir=rerun_dir, total_frames=len(frame_ids),
    )

    assert planned[0] == rerun[0]
    for planned_arrays, rerun_arrays in zip(planned[1:5], rerun[1:5]):
        assert len(planned_arrays) == len(rerun_arrays)
        for planned_array, rerun_array in zip(planned_arrays, rerun_arrays):
            np.testing.assert_array_equal(planned_array, rerun_array)
    assert planned[5] == rerun[5]
    for filename in ["rdo_selected_units.json", "rdo_event_slot_manifest.json"]:
        assert json.loads((planned_dir / filename).read_text()) == json.loads((rerun_dir / filename).read_text())
    plan_payload = json.loads((planned_dir / "rdo_event_selection_plan.json").read_text())
    assert plan_payload["strategy"] == "rdo_event_sparse_gop"
    assert plan_payload["diagnostics"]["invariant_report"]["post_merge_source_time_monotonic"] is True
