import json

import numpy as np
import pytest

from codec_selector.core.cli import build_parser
from codec_selector.core.config import BitcostReadinessConfig
from codec_selector.core.pipeline import _build_pwindow_outputs
from codec_selector.core.requirements import negotiate_pipeline_requirements
from codec_selector.media import h264_cv_reader_capabilities
from codec_selector.strategies.pwindow import (
    PWindowStrategy,
    allocate_adaptive_pwindow_windows,
    materialize_pwindow_plan,
)


def _fixture(target_canvas: int):
    frame_count = 48
    patch = 2
    hb = 4
    wb = 4
    frame_ids = [100 + (3 * i) for i in range(frame_count)]
    frames = []
    scores = []
    for i in range(frame_count):
        pixels = np.arange(hb * patch * wb * patch * 3, dtype=np.uint16)
        frames.append(((pixels.reshape(hb * patch, wb * patch, 3) + 17 * i) % 256).astype(np.uint8))
        y, x = np.mgrid[: hb * patch, : wb * patch]
        scores.append((((i + 1) * (x + 2) + (y * y)) % 31).astype(np.float32))
    cfg = BitcostReadinessConfig(
        video="fixture.mp4",
        out_dir="out",
        grouping_mode="pwindow",
        target_canvas=int(target_canvas),
        patch=patch,
        block_size=2,
        pwindow_windows=2,
        pwindow_min_groups=1,
        pwindow_max_groups=3,
        pwindow_dilate_radius=1,
        pwindow_fill_canvas=False,
        pwindow_decay=0.85,
        pwindow_order="time_order",
        pwindow_window_mode="energy",
        pwindow_compress_filler_timestamps=True,
    ).normalized()
    return frame_ids, frames, scores, cfg, hb, wb


def _assert_output_equal(left, right):
    assert left[0] == right[0]
    for left_list, right_list in zip(left[1:], right[1:]):
        assert len(left_list) == len(right_list)
        for left_array, right_array in zip(left_list, right_list):
            np.testing.assert_array_equal(left_array, right_array)


@pytest.mark.parametrize("target_canvas", [64, 128])
def test_pipeline_wiring_matches_plan_materialization_tc64_tc128(target_canvas):
    frame_ids, frames, scores, cfg, hb, wb = _fixture(target_canvas)
    plan = PWindowStrategy().build_plan(frame_ids, scores, cfg, hb=hb, wb=wb)
    expected = materialize_pwindow_plan(
        plan=plan,
        frame_ids=frame_ids,
        frames_bgr=frames,
        patch=int(cfg.patch),
        block_size=int(cfg.block_size),
        hb=hb,
        wb=wb,
    )
    actual = _build_pwindow_outputs(
        frame_ids=frame_ids,
        frames_bgr=frames,
        score_maps=scores,
        cfg=cfg,
        hb=hb,
        wb=wb,
    )
    _assert_output_equal(expected, actual)


def test_pwindow_plan_is_metadata_only_serializable_and_declares_requirements():
    frame_ids, _frames, scores, cfg, hb, wb = _fixture(64)
    strategy = PWindowStrategy()
    plan = strategy.build_plan(frame_ids, scores, cfg, hb=hb, wb=wb)

    assert plan.requirements == {
        "bitcost": True,
        "motion_vectors": False,
        "residuals": False,
        "preview_pixels": False,
        "full_pixels_before_plan": False,
        "planning_scope": "sampled_frames",
    }
    required = plan.required_pixel_frames()
    assert required
    assert all(ref.frame_id_compat == frame_ids[ref.sample_index] for ref in required)
    encoded = json.dumps(plan.to_dict(), sort_keys=True, separators=(",", ":"))
    assert encoded == json.dumps(plan.to_dict(), sort_keys=True, separators=(",", ":"))
    assert "uint8" not in encoded


def test_pwindow_plan_materializes_from_deduplicated_required_pixels():
    frame_ids, frames, scores, cfg, hb, wb = _fixture(64)
    plan = PWindowStrategy().build_plan(frame_ids, scores, cfg, hb=hb, wb=wb)
    required = plan.required_pixel_frames()
    pixels_by_sample_index = {
        int(ref.sample_index): frames[int(ref.sample_index)]
        for ref in required
        if ref.sample_index is not None
    }

    full = materialize_pwindow_plan(
        plan=plan,
        frame_ids=frame_ids,
        frames_bgr=frames,
        patch=int(cfg.patch),
        block_size=int(cfg.block_size),
        hb=hb,
        wb=wb,
    )
    selected = materialize_pwindow_plan(
        plan=plan,
        frame_ids=frame_ids,
        frames_bgr=pixels_by_sample_index,
        patch=int(cfg.patch),
        block_size=int(cfg.block_size),
        hb=hb,
        wb=wb,
    )

    assert len(pixels_by_sample_index) <= len(frame_ids)
    _assert_output_equal(full, selected)


def test_requirement_negotiation_does_not_mutate_pwindow_plan_or_config():
    frame_ids, _frames, scores, cfg, hb, wb = _fixture(64)
    config_before = cfg.to_dict()
    plan_before = PWindowStrategy().build_plan(
        frame_ids,
        scores,
        cfg,
        hb=hb,
        wb=wb,
    ).to_dict()

    resolved = negotiate_pipeline_requirements(
        cfg,
        codec_name="h264",
        frame_ids=frame_ids,
        total_frames=frame_ids[-1] + 1,
        capabilities=h264_cv_reader_capabilities("fixture-build"),
    )
    plan_after = PWindowStrategy().build_plan(
        frame_ids,
        scores,
        cfg,
        hb=hb,
        wb=wb,
    ).to_dict()

    assert resolved is not None
    assert resolved["status"] == "resolved"
    assert cfg.to_dict() == config_before
    assert plan_after == plan_before


def test_pwindow_legacy_bypass_is_not_configurable():
    cfg = BitcostReadinessConfig(video="fixture.mp4", out_dir="out").normalized()
    assert not hasattr(cfg, "pwindow_selection_plan")
    assert "pwindow_selection_plan" not in build_parser().format_help()
    with pytest.raises(TypeError, match="pwindow_selection_plan"):
        BitcostReadinessConfig(
            video="fixture.mp4",
            out_dir="out",
            pwindow_selection_plan=False,
        )


def test_adaptive_pwindow_equal_energy_recovers_fixed4_tc64():
    allocation, debug = allocate_adaptive_pwindow_windows(
        segment_energies=[1.0] * 16,
        total_windows=48,
        min_windows=0,
        max_windows=7,
        allocation_power=1.0,
        energy_floor=1e-6,
    )

    assert allocation == [3] * 16
    assert debug["total_windows"] == 48


def test_adaptive_pwindow_varies_group_lengths_with_exact_tc64_budget():
    frame_ids, frames, scores, cfg, hb, wb = _fixture(64)
    base_frames = list(frames)
    base_scores = list(scores)
    frame_ids = [100 + (3 * index) for index in range(128)]
    frames = [base_frames[index % len(base_frames)] for index in range(128)]
    scores = [base_scores[index % len(base_scores)].copy() for index in range(128)]
    cfg.grouping_mode = "adaptive_pwindow"
    cfg.pwindow_segments = 16
    cfg.adaptive_pwindow_min_windows = 0
    cfg.adaptive_pwindow_max_windows = 7
    cfg.adaptive_pwindow_allocation_power = 1.0
    for index in range(len(scores)):
        segment = min(15, index // 8)
        scores[index] = scores[index] * float(1 + segment * segment)

    plan = PWindowStrategy().build_plan(frame_ids, scores, cfg, hb=hb, wb=wb)
    lengths = [len(group.canvases) for group in plan.groups]

    assert plan.strategy == "adaptive_pwindow"
    assert len(lengths) == 16
    assert sum(lengths) == 64
    assert all(1 <= length <= 8 for length in lengths)
    assert len(set(lengths)) > 1
    assert plan.diagnostics["group_canvas_lengths"] == lengths

    materialized = materialize_pwindow_plan(
        plan=plan,
        frame_ids=frame_ids,
        frames_bgr=frames,
        patch=int(cfg.patch),
        block_size=int(cfg.block_size),
        hb=hb,
        wb=wb,
    )
    assert len(materialized[2]) == 64
    assert [group["num_canvases"] for group in materialized[0]] == lengths


def test_adaptive_pwindow_rejects_infeasible_canvas_budget():
    frame_ids, _frames, scores, cfg, hb, wb = _fixture(64)
    cfg.grouping_mode = "adaptive_pwindow"
    cfg.pwindow_segments = 16
    cfg.adaptive_pwindow_min_windows = 4
    cfg.adaptive_pwindow_max_windows = 7

    with pytest.raises(ValueError, match="budget is infeasible"):
        PWindowStrategy().build_plan(frame_ids, scores, cfg, hb=hb, wb=wb)
