#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Configuration objects for codec selector pipelines."""

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class VideoMetadata:
    video: str
    total_frames: int
    fps: float
    height: int
    width: int
    codec_name: str
    stream_bit_rate: float = 0.0
    format_bit_rate: float = 0.0
    duration: float = 0.0

    @property
    def bit_rate(self) -> float:
        return float(self.stream_bit_rate or self.format_bit_rate or 0.0)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class GroupSpec:
    group_idx: int
    start: int
    end: int
    frame_count: int
    stop_reason: str
    readiness: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class PipelineResult:
    out_dir: str
    meta_path: str
    canvas_files: List[str]
    summary: Dict[str, Any]


@dataclass
class BitcostReadinessConfig:
    video: str
    out_dir: str

    frame_sampling_mode: str = "fps"
    probe_count_frames: bool = False
    sample_fps: float = 4.0
    num_sampled_frames: int = 0
    pkt_peak_bin_sec: float = 0.5
    pkt_peak_cap: int = 128
    pkt_peak_per_sec: float = 1.0
    pkt_peak_neighbor: int = 0
    pkt_peak_smooth_bins: int = 1

    grouping_mode: str = "fixed"
    group_size: int = 32
    target_canvas: int = 0
    min_group_frames: int = 8
    max_group_frames: int = 64
    min_group_sec: float = 0.0
    max_group_sec: float = 0.0

    images_per_group: int = 4
    patch: int = 14
    block_size: int = 2
    max_dim: int = 616
    max_pixels: int = 150000
    no_resize: bool = False

    bitcost_grid: str = "sub"
    bitcost_pct: float = 99.0
    bitcost_log_scale: bool = True

    frame_score_norm_mode: str = "none"
    frame_score_norm_floor_ratio: float = 0.5
    frame_score_norm_allow_boost: bool = False
    iframe_score_clip_mode: str = "none"
    iframe_score_clip_percentile: float = 95.0

    avoid_keyframes: bool = False
    avoid_keyframe_offset: int = 1

    canvas_format: str = "jpg"
    save_mask_video: bool = False
    video_fps: float = 0.0
    verbose: bool = False

    adaptive_anchor: bool = False
    adaptive_anchor_w_center: float = 0.7
    adaptive_anchor_w_low_bc: float = 0.3
    adaptive_gop: bool = False
    adaptive_gop_gamma: float = 0.0
    adaptive_gop_percentile: float = 75.0
    event_aggregation: bool = False
    event_aggregation_bins: int = 4
    event_aggregation_min_blocks: int = 8
    temporal_pack_order: bool = False

    pwindow_segments: int = 0
    pwindow_windows: int = 3
    pwindow_min_groups: int = 24
    pwindow_max_groups: int = 240
    pwindow_dilate_radius: int = 1
    pwindow_decay: float = 0.85
    pwindow_score_agg: str = "max"
    pwindow_norm_low: float = 1.0
    pwindow_norm_high: float = 99.0
    pwindow_fill_canvas: bool = True
    pwindow_compress_filler_timestamps: bool = False
    pwindow_order: str = "anchor_first"
    pwindow_anchor_policy: str = "mid"
    pwindow_window_mode: str = "uniform"
    pwindow_energy_floor: float = 1e-6
    adaptive_pwindow_min_windows: int = 0
    adaptive_pwindow_max_windows: int = 7
    adaptive_pwindow_allocation_power: float = 1.0
    hybrid_anchor_ratio: float = 0.5
    hybrid_anchors_per_segment: int = 1
    hybrid_anchor_policy: str = "mid"

    event_max_anchor_gap_sec: float = 8.0
    event_min_anchor_gap_sec: float = 1.5
    event_use_sampled_gap_anchor: bool = False
    event_max_anchor_gap_sampled: int = 16
    event_min_anchor_gap_sampled: int = 4
    event_anchor_target_count: int = 32
    event_anchor_min_count: int = 24
    event_anchor_max_count: int = 40
    event_anchor_budget_mode: str = "sampled_gap_budget"
    event_scene_cut_percentile: float = 95.0
    event_global_change_patch_ratio: float = 0.35
    event_p_skip_patch_ratio: float = 0.02
    event_p_keep_min_patches: int = 16
    event_p_keep_max_patches: int = 128
    event_p_dilate_radius: int = 1
    event_p_reservoir_enable: bool = False
    event_p_reservoir_multiplier: float = 1.0
    event_p_reservoir_max_patches: int = 256
    event_p_reservoir_min_score_ratio: float = 0.0
    event_rdo_pack: bool = False
    event_rdo_global_max_canvas: int = 128
    event_rdo_max_canvas_per_group: int = 8
    event_rdo_anchor_canvas_count: int = 0
    event_rdo_anchor_canvas_ratio: float = 0.0
    event_rdo_temporal_order: str = "legacy"
    event_rdo_layout_order: str = "gain"
    event_rdo_lambda_threshold: float = 0.0
    event_rdo_objective: str = "absolute_gain"
    event_anchor_text_risk: bool = False
    event_sparse_canvas_mode: str = "full"
    event_sparse_dense_pack: bool = False
    event_adaptive_canvas_budget: bool = False
    event_canvas_base_count: int = 64
    event_canvas_min_count: int = 32
    event_canvas_max_count: int = 160
    event_canvas_ref_duration_sec: float = 180.0
    event_canvas_duration_power: float = 0.5
    event_canvas_complexity_alpha: float = 1.0
    event_canvas_complexity_metric: str = "bitcost"
    min_core_open_ratio: float = 0.35
    context_dilation_radius: int = 1
    residual_open_ratio: float = 0.5
    replace_filler_with_residual: bool = True
    filler_policy: str = "same_frame_high_score,same_gop_high_score,anchor_same_position,uniform_coverage"
    dense_min_anchor_canvas_ratio: float = 0.0
    event_sparse_dense_debug: bool = False
    event_full_scan_sampling: bool = False
    event_full_scan_stride: int = 1
    event_full_scan_max_frames: int = 0
    event_anchor_ratio: float = 0.125
    event_frame_ratio: float = 0.5
    event_coverage_ratio: float = 0.375
    event_peak_nms_sec: float = 0.5
    event_min_frames_per_anchor_group: int = 2
    save_reconstruction_payload: bool = False
    save_motion_vectors: bool = False
    save_lost_info_report: bool = True

    readiness_sum_threshold: float = 0.0
    readiness_sum_threshold_mode: str = "legacy"
    readiness_norm_sum_threshold: float = 1050000.0
    bpppf_clamp_min: float = 0.015
    bpppf_clamp_max: float = 0.09
    readiness_coverage_bins: int = 3
    readiness_delta_ratio: float = 0.05

    # Native cv_reader can fetch bitcost and selected pixels in one decode pass.
    decode_backend: str = "cv_reader_pixels"
    # Opt-in H.264 strict pixel path. Sequential keeps the established backend.
    decode_mode: str = "sequential"
    decode_index_cache_dir: str = ""
    decode_sparse_switch_margin: float = 0.90
    decode_sparse_seek_overhead_packets: float = 64.0
    decode_sparse_merge_gap_packets: int = 0
    two_stage_pixels: bool = False
    ffmpeg_preprocess_frames: bool = True
    parallel_decode_cv_reader: bool = False

    parallel_segments: int = 0
    threads_per_segment: int = 4
    segment_guard_frames: int = 30

    extra: Dict[str, Any] = field(default_factory=dict)

    def normalized(self) -> "BitcostReadinessConfig":
        self.frame_sampling_mode = str(self.frame_sampling_mode).lower().strip()
        self.probe_count_frames = bool(self.probe_count_frames)
        self.grouping_mode = str(self.grouping_mode).lower().strip()
        if self.grouping_mode == "hybrid":
            self.grouping_mode = "hybrid_pwindow"
        self.bitcost_grid = str(self.bitcost_grid).lower().strip()
        self.frame_score_norm_mode = str(self.frame_score_norm_mode).lower().strip()
        self.iframe_score_clip_mode = str(self.iframe_score_clip_mode).lower().strip()
        self.readiness_sum_threshold_mode = str(self.readiness_sum_threshold_mode).lower().strip()
        self.canvas_format = str(self.canvas_format).lower().strip()
        self.decode_backend = str(self.decode_backend).lower().strip()
        if self.decode_backend not in {"ffmpeg_native", "cv_reader_pixels"}:
            self.decode_backend = "cv_reader_pixels"
        self.decode_mode = str(self.decode_mode).lower().strip()
        if self.decode_mode not in {"sequential", "auto", "sparse"}:
            raise ValueError(f"unsupported decode_mode: {self.decode_mode!r}")
        self.decode_index_cache_dir = str(self.decode_index_cache_dir).strip()
        self.decode_sparse_switch_margin = float(self.decode_sparse_switch_margin)
        if not (0.0 < self.decode_sparse_switch_margin <= 1.0):
            raise ValueError("decode_sparse_switch_margin must be in (0, 1]")
        self.decode_sparse_seek_overhead_packets = max(0.0, float(self.decode_sparse_seek_overhead_packets))
        self.decode_sparse_merge_gap_packets = max(0, int(self.decode_sparse_merge_gap_packets))
        self.two_stage_pixels = bool(self.two_stage_pixels)
        self.ffmpeg_preprocess_frames = bool(self.ffmpeg_preprocess_frames)
        self.parallel_decode_cv_reader = bool(self.parallel_decode_cv_reader)
        self.parallel_segments = max(0, int(self.parallel_segments))
        self.threads_per_segment = max(1, int(self.threads_per_segment))
        self.segment_guard_frames = max(0, int(self.segment_guard_frames))
        self.target_canvas = max(0, int(self.target_canvas))
        self.verbose = bool(self.verbose)
        self.adaptive_anchor = bool(self.adaptive_anchor)
        self.adaptive_anchor_w_center = float(self.adaptive_anchor_w_center)
        self.adaptive_anchor_w_low_bc = float(self.adaptive_anchor_w_low_bc)
        self.adaptive_gop = bool(self.adaptive_gop)
        self.adaptive_gop_gamma = float(self.adaptive_gop_gamma)
        self.adaptive_gop_percentile = float(self.adaptive_gop_percentile)
        self.event_aggregation = bool(self.event_aggregation)
        self.event_aggregation_bins = max(1, int(self.event_aggregation_bins))
        self.event_aggregation_min_blocks = max(0, int(self.event_aggregation_min_blocks))
        self.temporal_pack_order = bool(self.temporal_pack_order)
        self.pwindow_segments = max(0, int(self.pwindow_segments))
        self.pwindow_windows = max(1, int(self.pwindow_windows))
        self.pwindow_min_groups = max(0, int(self.pwindow_min_groups))
        self.pwindow_max_groups = max(1, int(self.pwindow_max_groups))
        self.pwindow_dilate_radius = max(0, int(self.pwindow_dilate_radius))
        self.pwindow_decay = float(self.pwindow_decay)
        self.pwindow_score_agg = str(self.pwindow_score_agg).lower().strip()
        if self.pwindow_score_agg not in {"max", "mean"}:
            self.pwindow_score_agg = "max"
        self.pwindow_norm_low = float(self.pwindow_norm_low)
        self.pwindow_norm_high = float(self.pwindow_norm_high)
        self.pwindow_fill_canvas = bool(self.pwindow_fill_canvas)
        self.pwindow_compress_filler_timestamps = bool(self.pwindow_compress_filler_timestamps)
        self.pwindow_order = str(self.pwindow_order).lower().strip()
        if self.pwindow_order not in {"anchor_first", "time_order"}:
            self.pwindow_order = "anchor_first"
        self.pwindow_anchor_policy = str(self.pwindow_anchor_policy).lower().strip()
        if self.pwindow_anchor_policy not in {"mid", "start"}:
            self.pwindow_anchor_policy = "mid"
        self.pwindow_window_mode = str(self.pwindow_window_mode).lower().strip()
        if self.pwindow_window_mode not in {"uniform", "energy"}:
            self.pwindow_window_mode = "uniform"
        self.pwindow_energy_floor = float(max(0.0, float(self.pwindow_energy_floor)))
        self.adaptive_pwindow_min_windows = max(
            0, int(self.adaptive_pwindow_min_windows)
        )
        self.adaptive_pwindow_max_windows = max(
            self.adaptive_pwindow_min_windows,
            int(self.adaptive_pwindow_max_windows),
        )
        self.adaptive_pwindow_allocation_power = max(
            0.0, float(self.adaptive_pwindow_allocation_power)
        )
        self.hybrid_anchor_ratio = float(min(1.0, max(0.0, float(self.hybrid_anchor_ratio))))
        self.hybrid_anchors_per_segment = max(1, int(self.hybrid_anchors_per_segment))
        self.hybrid_anchor_policy = str(self.hybrid_anchor_policy).lower().strip()
        if self.hybrid_anchor_policy not in {"mid", "mid_plus_quality"}:
            self.hybrid_anchor_policy = "mid"
        self.event_max_anchor_gap_sec = float(max(0.0, float(self.event_max_anchor_gap_sec)))
        self.event_min_anchor_gap_sec = float(max(0.0, float(self.event_min_anchor_gap_sec)))
        self.event_use_sampled_gap_anchor = bool(self.event_use_sampled_gap_anchor)
        self.event_max_anchor_gap_sampled = max(1, int(self.event_max_anchor_gap_sampled))
        self.event_min_anchor_gap_sampled = max(0, int(self.event_min_anchor_gap_sampled))
        self.event_anchor_target_count = max(1, int(self.event_anchor_target_count))
        self.event_anchor_min_count = max(1, int(self.event_anchor_min_count))
        self.event_anchor_max_count = max(self.event_anchor_min_count, int(self.event_anchor_max_count))
        self.event_anchor_target_count = min(
            self.event_anchor_max_count,
            max(self.event_anchor_min_count, self.event_anchor_target_count),
        )
        self.event_anchor_budget_mode = str(self.event_anchor_budget_mode).lower().strip()
        if self.event_anchor_budget_mode not in {"legacy_sec_gap", "sampled_gap", "sampled_gap_budget"}:
            self.event_anchor_budget_mode = "sampled_gap_budget"
        self.event_scene_cut_percentile = float(min(100.0, max(0.0, float(self.event_scene_cut_percentile))))
        self.event_global_change_patch_ratio = float(min(1.0, max(0.0, float(self.event_global_change_patch_ratio))))
        self.event_p_skip_patch_ratio = float(min(1.0, max(0.0, float(self.event_p_skip_patch_ratio))))
        self.event_p_keep_min_patches = max(1, int(self.event_p_keep_min_patches))
        self.event_p_keep_max_patches = max(self.event_p_keep_min_patches, int(self.event_p_keep_max_patches))
        self.event_p_dilate_radius = max(0, int(self.event_p_dilate_radius))
        self.event_p_reservoir_enable = bool(self.event_p_reservoir_enable)
        self.event_p_reservoir_multiplier = max(0.0, float(self.event_p_reservoir_multiplier))
        self.event_p_reservoir_max_patches = max(0, int(self.event_p_reservoir_max_patches))
        self.event_p_reservoir_min_score_ratio = max(0.0, float(self.event_p_reservoir_min_score_ratio))
        self.event_rdo_pack = bool(self.event_rdo_pack)
        self.event_rdo_global_max_canvas = max(1, int(self.event_rdo_global_max_canvas))
        self.event_rdo_max_canvas_per_group = max(1, int(self.event_rdo_max_canvas_per_group))
        self.event_rdo_anchor_canvas_count = max(0, int(self.event_rdo_anchor_canvas_count))
        self.event_rdo_anchor_canvas_ratio = float(min(1.0, max(0.0, float(self.event_rdo_anchor_canvas_ratio))))
        self.event_rdo_temporal_order = str(self.event_rdo_temporal_order).lower().strip()
        if self.event_rdo_temporal_order not in {"legacy", "strict_gop"}:
            self.event_rdo_temporal_order = "legacy"
        self.event_rdo_layout_order = str(self.event_rdo_layout_order).lower().strip()
        if self.event_rdo_layout_order not in {"gain", "source_time"}:
            self.event_rdo_layout_order = "gain"
        self.event_rdo_lambda_threshold = max(0.0, float(self.event_rdo_lambda_threshold))
        self.event_rdo_objective = str(self.event_rdo_objective).lower().strip()
        if self.event_rdo_objective not in {"absolute_gain"}:
            self.event_rdo_objective = "absolute_gain"
        if self.event_rdo_pack:
            self.event_sparse_dense_pack = True
        self.event_anchor_text_risk = bool(self.event_anchor_text_risk)
        self.event_sparse_canvas_mode = str(self.event_sparse_canvas_mode).lower().strip()
        if self.event_sparse_canvas_mode not in {"full", "compact_blocks"}:
            self.event_sparse_canvas_mode = "full"
        self.event_sparse_dense_pack = bool(self.event_sparse_dense_pack)
        self.event_adaptive_canvas_budget = bool(self.event_adaptive_canvas_budget)
        self.event_canvas_base_count = max(1, int(self.event_canvas_base_count))
        self.event_canvas_min_count = max(1, int(self.event_canvas_min_count))
        self.event_canvas_max_count = max(self.event_canvas_min_count, int(self.event_canvas_max_count))
        self.event_canvas_ref_duration_sec = max(1e-6, float(self.event_canvas_ref_duration_sec))
        self.event_canvas_duration_power = max(0.0, float(self.event_canvas_duration_power))
        self.event_canvas_complexity_alpha = max(0.0, float(self.event_canvas_complexity_alpha))
        self.event_canvas_complexity_metric = str(self.event_canvas_complexity_metric).lower().strip()
        if self.event_canvas_complexity_metric not in {"bitcost"}:
            self.event_canvas_complexity_metric = "bitcost"
        self.min_core_open_ratio = float(min(1.0, max(0.0, self.min_core_open_ratio)))
        self.context_dilation_radius = max(0, int(self.context_dilation_radius))
        self.residual_open_ratio = float(min(1.0, max(0.0, self.residual_open_ratio)))
        self.replace_filler_with_residual = bool(self.replace_filler_with_residual)
        self.filler_policy = ",".join(x.strip() for x in str(self.filler_policy).split(",") if x.strip())
        self.dense_min_anchor_canvas_ratio = float(min(1.0, max(0.0, float(self.dense_min_anchor_canvas_ratio))))
        self.event_sparse_dense_debug = bool(self.event_sparse_dense_debug)
        self.event_full_scan_sampling = bool(self.event_full_scan_sampling)
        self.event_full_scan_stride = max(1, int(self.event_full_scan_stride))
        self.event_full_scan_max_frames = max(0, int(self.event_full_scan_max_frames))
        self.event_anchor_ratio = float(min(1.0, max(0.0, float(self.event_anchor_ratio))))
        self.event_frame_ratio = float(min(1.0, max(0.0, float(self.event_frame_ratio))))
        self.event_coverage_ratio = float(min(1.0, max(0.0, float(self.event_coverage_ratio))))
        self.event_peak_nms_sec = float(max(0.0, float(self.event_peak_nms_sec)))
        self.event_min_frames_per_anchor_group = max(0, int(self.event_min_frames_per_anchor_group))
        self.save_reconstruction_payload = bool(self.save_reconstruction_payload)
        self.save_motion_vectors = bool(self.save_motion_vectors)
        self.save_lost_info_report = bool(self.save_lost_info_report)
        self.patch = int(max(1, int(self.patch)))
        self.block_size = int(max(1, int(self.block_size)))
        return self

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
