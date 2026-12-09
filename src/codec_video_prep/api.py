"""Python API for codec-aware video preprocessing."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from codec_selector.core.config import BitcostReadinessConfig
from codec_selector.core.pipeline import run_bitcost_readiness

from .config import PreinferConfig
from typing import Dict, List, Tuple


@dataclass
class PreinferResult:
    out_dir: str
    meta_path: str
    canvas_files: List[str]
    summary: Dict[str, Any]

    @property
    def timings(self) -> Dict[str, Any]:
        return dict(self.summary.get("timings") or self.summary.get("timing_sec") or {})


def _configure_native_threads(config: PreinferConfig) -> None:
    thread_type = str(config.thread_type).lower().strip()
    if thread_type and thread_type != "auto":
        os.environ["CV_READER_FAST_THREAD_TYPE"] = thread_type
    # Preserve an existing CV_READER_FAST_THREAD_TYPE when thread_type=auto.
    os.environ["CV_READER_FAST_THREAD_COUNT"] = str(int(config.thread_count))
    if bool(config.disable_target_only):
        os.environ["CVR_DISABLE_TARGET_ONLY"] = "1"


def run_preinfer(
    video: str,
    out_dir: str,
    num_sampled_frames: int = 1024,
    group_size: int = 32,
    target_canvas: int = 0,
    images_per_group: int = 4,
    patch: int = 14,
    max_pixels: int = 153664,
    block_size: int = 2,
    min_group_frames: int = 8,
    max_group_frames: int = 64,
    thread_type: str = "slice",
    thread_count: int = 1,
    disable_target_only: bool = False,
    bitcost_grid: str = "adaptive",
    canvas_format: str = "jpg",
    grouping_mode: str = "readiness",
    frame_sampling_mode: str = "uniform_count",
    sample_fps: float = 4.0,
    pkt_peak_bin_sec: float = 0.5,
    pkt_peak_cap: int = 128,
    pkt_peak_per_sec: float = 1.0,
    pkt_peak_neighbor: int = 0,
    pkt_peak_smooth_bins: int = 1,
    readiness_sum_threshold: float = 0.0,
    readiness_sum_threshold_mode: str = "legacy",
    readiness_norm_sum_threshold: float = 2250000.0,
    iframe_score_clip_mode: str = "none",
    iframe_score_clip_percentile: float = 95.0,
    avoid_keyframes: bool = True,
    save_mask_video: bool = False,
    verbose: bool = False,
    adaptive_anchor: bool = False,
    adaptive_anchor_w_center: float = 0.7,
    adaptive_anchor_w_low_bc: float = 0.3,
    adaptive_gop: bool = False,
    adaptive_gop_gamma: float = 0.0,
    adaptive_gop_percentile: float = 75.0,
    event_aggregation: bool = False,
    event_aggregation_bins: int = 4,
    event_aggregation_min_blocks: int = 8,
    temporal_pack_order: bool = False,
    pwindow_segments: int = 0,
    pwindow_windows: int = 3,
    pwindow_min_groups: int = 24,
    pwindow_max_groups: int = 240,
    pwindow_dilate_radius: int = 1,
    pwindow_decay: float = 0.85,
    pwindow_score_agg: str = "max",
    pwindow_norm_low: float = 1.0,
    pwindow_norm_high: float = 99.0,
    pwindow_fill_canvas: bool = True,
    pwindow_compress_filler_timestamps: bool = False,
    pwindow_order: str = "anchor_first",
    pwindow_anchor_policy: str = "mid",
    pwindow_window_mode: str = "uniform",
    pwindow_energy_floor: float = 1e-6,
    hybrid_anchor_ratio: float = 0.5,
    hybrid_anchors_per_segment: int = 1,
    hybrid_anchor_policy: str = "mid",
    parallel_decode_cv_reader: bool = False,
    decode_backend: str = "cv_reader_pixels",
    decode_mode: str = "sequential",
    decode_index_cache_dir: str = "",
    decode_sparse_switch_margin: float = 0.90,
    decode_sparse_seek_overhead_packets: float = 64.0,
    decode_sparse_merge_gap_packets: int = 0,
    two_stage_pixels: bool = False,
    parallel_segments: int = 0,
    threads_per_segment: int = 4,
    segment_guard_frames: int = 30,
    **options: Any,
) -> PreinferResult:
    """Run the optimized H.264/HEVC bitcost readiness preprocessing path."""
    config = PreinferConfig(
        video=video,
        out_dir=out_dir,
        num_sampled_frames=num_sampled_frames,
        group_size=group_size,
        target_canvas=target_canvas,
        images_per_group=images_per_group,
        patch=patch,
        max_pixels=max_pixels,
        block_size=block_size,
        min_group_frames=min_group_frames,
        max_group_frames=max_group_frames,
        thread_type=thread_type,
        thread_count=thread_count,
        disable_target_only=disable_target_only,
        bitcost_grid=bitcost_grid,
        canvas_format=canvas_format,
        grouping_mode=grouping_mode,
        frame_sampling_mode=frame_sampling_mode,
        sample_fps=sample_fps,
        pkt_peak_bin_sec=pkt_peak_bin_sec,
        pkt_peak_cap=pkt_peak_cap,
        pkt_peak_per_sec=pkt_peak_per_sec,
        pkt_peak_neighbor=pkt_peak_neighbor,
        pkt_peak_smooth_bins=pkt_peak_smooth_bins,
        readiness_sum_threshold=readiness_sum_threshold,
        readiness_sum_threshold_mode=readiness_sum_threshold_mode,
        readiness_norm_sum_threshold=readiness_norm_sum_threshold,
        iframe_score_clip_mode=iframe_score_clip_mode,
        iframe_score_clip_percentile=iframe_score_clip_percentile,
        avoid_keyframes=avoid_keyframes,
        save_mask_video=save_mask_video,
        verbose=verbose,
        adaptive_anchor=adaptive_anchor,
        adaptive_anchor_w_center=adaptive_anchor_w_center,
        adaptive_anchor_w_low_bc=adaptive_anchor_w_low_bc,
        adaptive_gop=adaptive_gop,
        adaptive_gop_gamma=adaptive_gop_gamma,
        adaptive_gop_percentile=adaptive_gop_percentile,
        event_aggregation=event_aggregation,
        event_aggregation_bins=event_aggregation_bins,
        event_aggregation_min_blocks=event_aggregation_min_blocks,
        temporal_pack_order=temporal_pack_order,
        pwindow_segments=pwindow_segments,
        pwindow_windows=pwindow_windows,
        pwindow_min_groups=pwindow_min_groups,
        pwindow_max_groups=pwindow_max_groups,
        pwindow_dilate_radius=pwindow_dilate_radius,
        pwindow_decay=pwindow_decay,
        pwindow_score_agg=pwindow_score_agg,
        pwindow_norm_low=pwindow_norm_low,
        pwindow_norm_high=pwindow_norm_high,
        pwindow_fill_canvas=pwindow_fill_canvas,
        pwindow_compress_filler_timestamps=pwindow_compress_filler_timestamps,
        pwindow_order=pwindow_order,
        pwindow_anchor_policy=pwindow_anchor_policy,
        pwindow_window_mode=pwindow_window_mode,
        pwindow_energy_floor=pwindow_energy_floor,
        hybrid_anchor_ratio=hybrid_anchor_ratio,
        hybrid_anchors_per_segment=hybrid_anchors_per_segment,
        hybrid_anchor_policy=hybrid_anchor_policy,
        parallel_decode_cv_reader=parallel_decode_cv_reader,
        decode_backend=decode_backend,
        decode_mode=decode_mode,
        decode_index_cache_dir=decode_index_cache_dir,
        decode_sparse_switch_margin=decode_sparse_switch_margin,
        decode_sparse_seek_overhead_packets=decode_sparse_seek_overhead_packets,
        decode_sparse_merge_gap_packets=decode_sparse_merge_gap_packets,
        two_stage_pixels=two_stage_pixels,
        parallel_segments=parallel_segments,
        threads_per_segment=threads_per_segment,
        segment_guard_frames=segment_guard_frames,
    )
    if options:
        from dataclasses import replace
        config = replace(config, **options)
    return run_preinfer_config(config)


def preinfer_config_to_core_config(config: PreinferConfig) -> BitcostReadinessConfig:
    """Translate config v1/public API values without running the pipeline."""

    return BitcostReadinessConfig(
        probe_count_frames=bool(config.probe_count_frames),
        adaptive_pwindow_min_windows=int(config.adaptive_pwindow_min_windows),
        adaptive_pwindow_max_windows=int(config.adaptive_pwindow_max_windows),
        adaptive_pwindow_allocation_power=float(config.adaptive_pwindow_allocation_power),
        video=str(config.video),
        out_dir=str(config.out_dir),
        frame_sampling_mode=str(config.frame_sampling_mode),
        sample_fps=float(config.sample_fps),
        num_sampled_frames=int(config.num_sampled_frames),
        pkt_peak_bin_sec=float(config.pkt_peak_bin_sec),
        pkt_peak_cap=int(config.pkt_peak_cap),
        pkt_peak_per_sec=float(config.pkt_peak_per_sec),
        pkt_peak_neighbor=int(config.pkt_peak_neighbor),
        pkt_peak_smooth_bins=int(config.pkt_peak_smooth_bins),
        grouping_mode=str(config.grouping_mode),
        group_size=int(config.group_size),
        target_canvas=int(config.target_canvas),
        images_per_group=int(config.images_per_group),
        patch=int(config.patch),
        max_pixels=int(config.max_pixels),
        block_size=int(config.block_size),
        min_group_frames=int(config.min_group_frames),
        max_group_frames=int(config.max_group_frames),
        bitcost_grid=str(config.bitcost_grid),
        canvas_format=str(config.canvas_format),
        avoid_keyframes=bool(config.avoid_keyframes),
        readiness_sum_threshold=float(config.readiness_sum_threshold),
        readiness_sum_threshold_mode=str(config.readiness_sum_threshold_mode),
        readiness_norm_sum_threshold=float(config.readiness_norm_sum_threshold),
        iframe_score_clip_mode=str(config.iframe_score_clip_mode),
        iframe_score_clip_percentile=float(config.iframe_score_clip_percentile),
        bpppf_clamp_min=0.015,
        bpppf_clamp_max=0.09,
        readiness_coverage_bins=3,
        readiness_delta_ratio=0.05,
        frame_score_norm_mode="none",
        frame_score_norm_floor_ratio=0.5,
        frame_score_norm_allow_boost=False,
        save_mask_video=bool(config.save_mask_video),
        save_reconstruction_payload=bool(config.save_reconstruction_payload),
        save_lost_info_report=bool(config.save_lost_info_report),
        verbose=bool(config.verbose),
        adaptive_anchor=bool(config.adaptive_anchor),
        adaptive_anchor_w_center=float(config.adaptive_anchor_w_center),
        adaptive_anchor_w_low_bc=float(config.adaptive_anchor_w_low_bc),
        adaptive_gop=bool(config.adaptive_gop),
        adaptive_gop_gamma=float(config.adaptive_gop_gamma),
        adaptive_gop_percentile=float(config.adaptive_gop_percentile),
        event_aggregation=bool(config.event_aggregation),
        event_aggregation_bins=int(config.event_aggregation_bins),
        event_aggregation_min_blocks=int(config.event_aggregation_min_blocks),
        temporal_pack_order=bool(config.temporal_pack_order),
        pwindow_segments=int(config.pwindow_segments),
        pwindow_windows=int(config.pwindow_windows),
        pwindow_min_groups=int(config.pwindow_min_groups),
        pwindow_max_groups=int(config.pwindow_max_groups),
        pwindow_dilate_radius=int(config.pwindow_dilate_radius),
        pwindow_decay=float(config.pwindow_decay),
        pwindow_score_agg=str(config.pwindow_score_agg),
        pwindow_norm_low=float(config.pwindow_norm_low),
        pwindow_norm_high=float(config.pwindow_norm_high),
        pwindow_fill_canvas=bool(config.pwindow_fill_canvas),
        pwindow_compress_filler_timestamps=bool(config.pwindow_compress_filler_timestamps),
        pwindow_order=str(config.pwindow_order),
        pwindow_anchor_policy=str(config.pwindow_anchor_policy),
        pwindow_window_mode=str(config.pwindow_window_mode),
        pwindow_energy_floor=float(config.pwindow_energy_floor),
        hybrid_anchor_ratio=float(config.hybrid_anchor_ratio),
        hybrid_anchors_per_segment=int(config.hybrid_anchors_per_segment),
        hybrid_anchor_policy=str(config.hybrid_anchor_policy),
        parallel_decode_cv_reader=bool(config.parallel_decode_cv_reader),
        decode_backend=str(config.decode_backend),
        decode_mode=str(config.decode_mode),
        decode_index_cache_dir=str(config.decode_index_cache_dir),
        decode_sparse_switch_margin=float(config.decode_sparse_switch_margin),
        decode_sparse_seek_overhead_packets=float(config.decode_sparse_seek_overhead_packets),
        decode_sparse_merge_gap_packets=int(config.decode_sparse_merge_gap_packets),
        two_stage_pixels=bool(config.two_stage_pixels),
        parallel_segments=int(config.parallel_segments),
        threads_per_segment=int(config.threads_per_segment),
        segment_guard_frames=int(config.segment_guard_frames),
        event_full_scan_sampling=bool(config.event_full_scan_sampling),
        event_full_scan_stride=int(config.event_full_scan_stride),
        event_full_scan_max_frames=int(config.event_full_scan_max_frames),
        event_use_sampled_gap_anchor=bool(config.event_use_sampled_gap_anchor),
        event_max_anchor_gap_sampled=int(config.event_max_anchor_gap_sampled),
        event_min_anchor_gap_sampled=int(config.event_min_anchor_gap_sampled),
        event_anchor_target_count=int(config.event_anchor_target_count),
        event_anchor_min_count=int(config.event_anchor_min_count),
        event_anchor_max_count=int(config.event_anchor_max_count),
        event_anchor_budget_mode=str(config.event_anchor_budget_mode),
        event_p_reservoir_enable=bool(config.event_p_reservoir_enable),
        event_p_reservoir_multiplier=float(config.event_p_reservoir_multiplier),
        event_p_reservoir_max_patches=int(config.event_p_reservoir_max_patches),
        event_p_reservoir_min_score_ratio=float(config.event_p_reservoir_min_score_ratio),
        event_sparse_dense_pack=bool(config.event_sparse_dense_pack),
        event_rdo_pack=bool(config.event_rdo_pack),
        event_rdo_global_max_canvas=int(config.event_rdo_global_max_canvas),
        event_rdo_max_canvas_per_group=int(config.event_rdo_max_canvas_per_group),
        event_rdo_anchor_canvas_count=int(config.event_rdo_anchor_canvas_count),
        event_rdo_anchor_canvas_ratio=float(config.event_rdo_anchor_canvas_ratio),
        event_rdo_temporal_order=str(config.event_rdo_temporal_order),
        event_rdo_layout_order=str(config.event_rdo_layout_order),
        event_rdo_lambda_threshold=float(config.event_rdo_lambda_threshold),
        event_rdo_objective=str(config.event_rdo_objective),
        event_adaptive_canvas_budget=bool(config.event_adaptive_canvas_budget),
        event_canvas_base_count=int(config.event_canvas_base_count),
        event_canvas_min_count=int(config.event_canvas_min_count),
        event_canvas_max_count=int(config.event_canvas_max_count),
        dense_min_anchor_canvas_ratio=float(config.dense_min_anchor_canvas_ratio),
        replace_filler_with_residual=bool(config.replace_filler_with_residual),
        filler_policy=str(config.filler_policy),
    )


def run_preinfer_config(config: PreinferConfig) -> PreinferResult:
    _configure_native_threads(config)
    cfg = preinfer_config_to_core_config(config)
    result = run_bitcost_readiness(cfg)
    meta_path = Path(result.meta_path)
    summary = dict(result.summary)
    timings = dict(summary.get("timing_sec") or {})
    summary["timings"] = timings
    if meta_path.exists():
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        meta["timings"] = timings
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
        summary = meta
    return PreinferResult(
        out_dir=str(result.out_dir),
        meta_path=str(result.meta_path),
        canvas_files=list(result.canvas_files),
        summary=summary,
    )
