"""Typed schemas for legacy calls and versioned configuration v1."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Optional, Tuple


@dataclass
class PreinferConfig:
    """Legacy public API config retained as the pipeline adapter boundary."""

    video: str
    out_dir: str
    num_sampled_frames: int = 1024
    group_size: int = 32
    target_canvas: int = 0
    images_per_group: int = 4
    patch: int = 14
    max_pixels: int = 153664
    block_size: int = 2
    min_group_frames: int = 8
    max_group_frames: int = 64
    thread_type: str = "slice"
    thread_count: int = 1
    disable_target_only: bool = False
    bitcost_grid: str = "adaptive"
    canvas_format: str = "jpg"
    avoid_keyframes: bool = True
    readiness_sum_threshold: float = 0.0
    grouping_mode: str = "readiness"
    frame_sampling_mode: str = "uniform_count"
    sample_fps: float = 4.0
    pkt_peak_bin_sec: float = 0.5
    pkt_peak_cap: int = 128
    pkt_peak_per_sec: float = 1.0
    pkt_peak_neighbor: int = 0
    pkt_peak_smooth_bins: int = 1
    readiness_sum_threshold_mode: str = "legacy"
    readiness_norm_sum_threshold: float = 2250000.0
    iframe_score_clip_mode: str = "none"
    iframe_score_clip_percentile: float = 95.0
    save_mask_video: bool = False
    save_reconstruction_payload: bool = False
    save_lost_info_report: bool = True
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
    probe_count_frames: bool = False
    adaptive_pwindow_min_windows: int = 0
    adaptive_pwindow_max_windows: int = 7
    adaptive_pwindow_allocation_power: float = 1.0
    pwindow_energy_floor: float = 1e-6
    hybrid_anchor_ratio: float = 0.5
    hybrid_anchors_per_segment: int = 1
    hybrid_anchor_policy: str = "mid"
    parallel_decode_cv_reader: bool = False
    decode_backend: str = "cv_reader_pixels"
    decode_mode: str = "sequential"
    decode_index_cache_dir: str = ""
    decode_sparse_switch_margin: float = 0.90
    decode_sparse_seek_overhead_packets: float = 64.0
    decode_sparse_merge_gap_packets: int = 0
    two_stage_pixels: bool = False
    parallel_segments: int = 0
    threads_per_segment: int = 4
    segment_guard_frames: int = 30
    event_full_scan_sampling: bool = False
    event_full_scan_stride: int = 1
    event_full_scan_max_frames: int = 0
    event_use_sampled_gap_anchor: bool = False
    event_max_anchor_gap_sampled: int = 16
    event_min_anchor_gap_sampled: int = 4
    event_anchor_target_count: int = 32
    event_anchor_min_count: int = 24
    event_anchor_max_count: int = 40
    event_anchor_budget_mode: str = "sampled_gap_budget"
    event_p_reservoir_enable: bool = False
    event_p_reservoir_multiplier: float = 1.0
    event_p_reservoir_max_patches: int = 256
    event_p_reservoir_min_score_ratio: float = 0.0
    event_sparse_dense_pack: bool = False
    event_rdo_pack: bool = False
    event_rdo_global_max_canvas: int = 128
    event_rdo_max_canvas_per_group: int = 8
    event_rdo_anchor_canvas_count: int = 0
    event_rdo_anchor_canvas_ratio: float = 0.0
    event_rdo_temporal_order: str = "legacy"
    event_rdo_layout_order: str = "gain"
    event_rdo_lambda_threshold: float = 0.0
    event_rdo_objective: str = "absolute_gain"
    event_adaptive_canvas_budget: bool = False
    event_canvas_base_count: int = 64
    event_canvas_min_count: int = 32
    event_canvas_max_count: int = 160
    dense_min_anchor_canvas_ratio: float = 0.0
    replace_filler_with_residual: bool = True
    filler_policy: str = "same_frame_high_score,same_gop_high_score,anchor_same_position,uniform_coverage"


@dataclass(frozen=True)
class PipelineConfig:
    strategy: str = "readiness"
    random_seed: int = 0


@dataclass(frozen=True)
class InputConfig:
    video: Optional[str] = None


@dataclass(frozen=True)
class SamplingConfig:
    mode: str = "uniform_count"
    sample_fps: float = 4.0
    num_frames: int = 1024
    avoid_keyframes: bool = True
    pkt_peak_bin_sec: float = 0.5
    pkt_peak_cap: int = 128
    pkt_peak_per_sec: float = 1.0
    pkt_peak_neighbor: int = 0
    pkt_peak_smooth_bins: int = 1


@dataclass(frozen=True)
class DecodeConfig:
    backend: str = "cv_reader_pixels"
    mode: str = "sequential"
    index_cache_dir: str = ""
    sparse_switch_margin: float = 0.90
    sparse_seek_overhead_packets: float = 64.0
    sparse_merge_gap_packets: int = 0
    thread_type: str = "slice"
    threads: int = 1
    disable_target_only: bool = False
    two_stage_pixels: bool = False
    parallel_decode_cv_reader: bool = False
    parallel_segments: int = 0
    threads_per_segment: int = 4
    segment_guard_frames: int = 30


@dataclass(frozen=True)
class ScoreConfig:
    bitcost_grid: str = "adaptive"
    iframe_clip_mode: str = "none"
    iframe_clip_percentile: float = 95.0


@dataclass(frozen=True)
class GeometryConfig:
    patch: int = 14
    block_size: int = 2
    max_pixels: int = 153664
    images_per_group: int = 4


@dataclass(frozen=True)
class GroupingConfig:
    group_size: int = 32
    min_group_frames: int = 8
    max_group_frames: int = 64
    target_canvas: int = 0


@dataclass(frozen=True)
class OutputConfig:
    root: str = "outputs"
    run_name: Optional[str] = None
    canvas_format: str = "jpg"
    save_mask_video: bool = False
    save_reconstruction_payload: bool = False
    save_lost_info_report: bool = True
    save_resolved_config: bool = True
    save_run_manifest: bool = True


@dataclass(frozen=True)
class ProfilerConfig:
    enabled: bool = False
    stage_timers: bool = True
    resource_sampling_ms: int = 100


@dataclass(frozen=True)
class ErrorPolicyConfig:
    missing_frame: str = "fail"
    ambiguous_frame: str = "fail"
    substitution: str = "forbid"
    corrupt_video: str = "fail"


@dataclass(frozen=True)
class FixedStrategyConfig:
    pass


@dataclass(frozen=True)
class ReadinessStrategyConfig:
    sum_threshold: float = 0.0
    sum_threshold_mode: str = "legacy"
    norm_sum_threshold: float = 2250000.0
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


@dataclass(frozen=True)
class PWindowStrategyConfig:
    segments: int = 0
    windows: int = 3
    min_groups: int = 24
    max_groups: int = 240
    dilate_radius: int = 1
    decay: float = 0.85
    score_agg: str = "max"
    norm_low: float = 1.0
    norm_high: float = 99.0
    fill_canvas: bool = True
    compress_filler_timestamps: bool = False
    order: str = "anchor_first"
    anchor_policy: str = "mid"
    window_mode: str = "uniform"
    energy_floor: float = 1e-6


@dataclass(frozen=True)
class HybridPWindowStrategyConfig(PWindowStrategyConfig):
    anchor_ratio: float = 0.5
    anchors_per_segment: int = 1
    hybrid_anchor_policy: str = "mid"


@dataclass(frozen=True)
class RdoEventStrategyConfig:
    full_scan_sampling: bool = False
    full_scan_stride: int = 1
    full_scan_max_frames: int = 0
    use_sampled_gap_anchor: bool = False
    max_anchor_gap_sampled: int = 16
    min_anchor_gap_sampled: int = 4
    anchor_target_count: int = 32
    anchor_min_count: int = 24
    anchor_max_count: int = 40
    anchor_budget_mode: str = "sampled_gap_budget"
    p_reservoir_enable: bool = False
    p_reservoir_multiplier: float = 1.0
    p_reservoir_max_patches: int = 256
    p_reservoir_min_score_ratio: float = 0.0
    dense_pack: bool = True
    rdo_pack: bool = True
    global_max_canvas: int = 64
    max_canvas_per_group: int = 8
    anchor_canvas_count: int = 16
    anchor_canvas_ratio: float = 0.0
    temporal_order: str = "strict_gop"
    layout_order: str = "source_time"
    lambda_threshold: float = 0.0
    objective: str = "absolute_gain"
    adaptive_canvas_budget: bool = False
    canvas_base_count: int = 64
    canvas_min_count: int = 32
    canvas_max_count: int = 160
    dense_min_anchor_canvas_ratio: float = 0.0
    replace_filler_with_residual: bool = True
    filler_policy: str = "same_frame_high_score,same_gop_high_score,anchor_same_position,uniform_coverage"
    allow_cross_gop_filler: bool = False


@dataclass(frozen=True)
class StrategyConfig:
    name: str
    fixed: Optional[FixedStrategyConfig] = None
    readiness: Optional[ReadinessStrategyConfig] = None
    pwindow: Optional[PWindowStrategyConfig] = None
    hybrid_pwindow: Optional[HybridPWindowStrategyConfig] = None
    rdo_event_sparse_gop: Optional[RdoEventStrategyConfig] = None


@dataclass(frozen=True)
class RunConfig:
    schema_version: int = 1
    preset_name: Optional[str] = None
    override_policy: str = "open"
    pipeline: PipelineConfig = field(default_factory=PipelineConfig)
    input: InputConfig = field(default_factory=InputConfig)
    sampling: SamplingConfig = field(default_factory=SamplingConfig)
    decode: DecodeConfig = field(default_factory=DecodeConfig)
    score: ScoreConfig = field(default_factory=ScoreConfig)
    geometry: GeometryConfig = field(default_factory=GeometryConfig)
    grouping: GroupingConfig = field(default_factory=GroupingConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    profiler: ProfilerConfig = field(default_factory=ProfilerConfig)
    error_policy: ErrorPolicyConfig = field(default_factory=ErrorPolicyConfig)
    strategy: StrategyConfig = field(
        default_factory=lambda: StrategyConfig(name="readiness", readiness=ReadinessStrategyConfig())
    )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ResolvedRunConfig:
    config: RunConfig
    config_hash: str
    source_files: Tuple[str, ...]
    explicit_overrides: Tuple[str, ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "config": self.config.to_dict(),
            "config_hash": self.config_hash,
            "source_files": list(self.source_files),
            "explicit_overrides": list(self.explicit_overrides),
        }
