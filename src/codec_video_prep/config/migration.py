"""Adapters from legacy CLI/config values and config v1 to the current pipeline."""

from __future__ import annotations

from argparse import Namespace
from pathlib import Path
from typing import Any, Mapping, MutableMapping, Union

from .schema import (
    HybridPWindowStrategyConfig,
    PreinferConfig,
    RdoEventStrategyConfig,
    ReadinessStrategyConfig,
    ResolvedRunConfig,
)
from .validation import ConfigError, validate_runtime_paths


def legacy_namespace_to_preinfer_config(values: Union[Namespace, Mapping[str, Any]]) -> PreinferConfig:
    """Translate the established public CLI namespace without inventing new defaults."""

    kwargs: MutableMapping[str, Any] = dict(vars(values) if isinstance(values, Namespace) else values)
    if kwargs.pop("no_avoid_keyframes", False):
        kwargs["avoid_keyframes"] = False
    elif kwargs.get("avoid_keyframes") is None:
        kwargs["avoid_keyframes"] = True
    return PreinferConfig(**kwargs)


def _resolved_output_dir(resolved: ResolvedRunConfig) -> str:
    config = resolved.config
    root = Path(config.output.root)
    if not config.output.run_name:
        return str(root)
    video = Path(config.input.video or "input")
    values = {
        "preset": config.preset_name or config.pipeline.strategy,
        "input_stem": video.stem,
        "config_hash8": resolved.config_hash[:8],
    }
    try:
        run_name = config.output.run_name.format(**values)
    except KeyError as exc:
        raise ConfigError(f"unknown output.run_name placeholder: {exc.args[0]}") from exc
    return str(root / run_name)


def run_config_to_preinfer_config(resolved: ResolvedRunConfig) -> PreinferConfig:
    config = resolved.config
    validate_runtime_paths(config)
    selected = getattr(config.strategy, config.strategy.name)
    kwargs = dict(
        video=str(config.input.video),
        out_dir=_resolved_output_dir(resolved),
        num_sampled_frames=config.sampling.num_frames,
        group_size=config.grouping.group_size,
        target_canvas=config.grouping.target_canvas,
        images_per_group=config.geometry.images_per_group,
        patch=config.geometry.patch,
        max_pixels=config.geometry.max_pixels,
        block_size=config.geometry.block_size,
        min_group_frames=config.grouping.min_group_frames,
        max_group_frames=config.grouping.max_group_frames,
        thread_type=config.decode.thread_type,
        thread_count=config.decode.threads,
        disable_target_only=config.decode.disable_target_only,
        bitcost_grid=config.score.bitcost_grid,
        canvas_format=config.output.canvas_format,
        avoid_keyframes=config.sampling.avoid_keyframes,
        grouping_mode=(
            "event_sparse_gop"
            if config.pipeline.strategy == "rdo_event_sparse_gop"
            else config.pipeline.strategy
        ),
        frame_sampling_mode=config.sampling.mode,
        sample_fps=config.sampling.sample_fps,
        pkt_peak_bin_sec=config.sampling.pkt_peak_bin_sec,
        pkt_peak_cap=config.sampling.pkt_peak_cap,
        pkt_peak_per_sec=config.sampling.pkt_peak_per_sec,
        pkt_peak_neighbor=config.sampling.pkt_peak_neighbor,
        pkt_peak_smooth_bins=config.sampling.pkt_peak_smooth_bins,
        iframe_score_clip_mode=config.score.iframe_clip_mode,
        iframe_score_clip_percentile=config.score.iframe_clip_percentile,
        save_mask_video=config.output.save_mask_video,
        save_reconstruction_payload=config.output.save_reconstruction_payload,
        save_lost_info_report=config.output.save_lost_info_report,
        verbose=config.profiler.enabled,
        parallel_decode_cv_reader=config.decode.parallel_decode_cv_reader,
        decode_backend=config.decode.backend,
        decode_mode=config.decode.mode,
        decode_index_cache_dir=config.decode.index_cache_dir,
        decode_sparse_switch_margin=config.decode.sparse_switch_margin,
        decode_sparse_seek_overhead_packets=config.decode.sparse_seek_overhead_packets,
        decode_sparse_merge_gap_packets=config.decode.sparse_merge_gap_packets,
        two_stage_pixels=config.decode.two_stage_pixels,
        parallel_segments=config.decode.parallel_segments,
        threads_per_segment=config.decode.threads_per_segment,
        segment_guard_frames=config.decode.segment_guard_frames,
    )
    if isinstance(selected, ReadinessStrategyConfig):
        kwargs.update(
            readiness_sum_threshold=selected.sum_threshold,
            readiness_sum_threshold_mode=selected.sum_threshold_mode,
            readiness_norm_sum_threshold=selected.norm_sum_threshold,
            adaptive_anchor=selected.adaptive_anchor,
            adaptive_anchor_w_center=selected.adaptive_anchor_w_center,
            adaptive_anchor_w_low_bc=selected.adaptive_anchor_w_low_bc,
            adaptive_gop=selected.adaptive_gop,
            adaptive_gop_gamma=selected.adaptive_gop_gamma,
            adaptive_gop_percentile=selected.adaptive_gop_percentile,
            event_aggregation=selected.event_aggregation,
            event_aggregation_bins=selected.event_aggregation_bins,
            event_aggregation_min_blocks=selected.event_aggregation_min_blocks,
            temporal_pack_order=selected.temporal_pack_order,
        )
    if config.strategy.name in {"pwindow", "hybrid_pwindow"}:
        kwargs.update(
            pwindow_segments=selected.segments,
            pwindow_windows=selected.windows,
            pwindow_min_groups=selected.min_groups,
            pwindow_max_groups=selected.max_groups,
            pwindow_dilate_radius=selected.dilate_radius,
            pwindow_decay=selected.decay,
            pwindow_score_agg=selected.score_agg,
            pwindow_norm_low=selected.norm_low,
            pwindow_norm_high=selected.norm_high,
            pwindow_fill_canvas=selected.fill_canvas,
            pwindow_compress_filler_timestamps=selected.compress_filler_timestamps,
            pwindow_order=selected.order,
            pwindow_anchor_policy=selected.anchor_policy,
            pwindow_window_mode=selected.window_mode,
            pwindow_energy_floor=selected.energy_floor,
        )
    if isinstance(selected, HybridPWindowStrategyConfig):
        kwargs.update(
            hybrid_anchor_ratio=selected.anchor_ratio,
            hybrid_anchors_per_segment=selected.anchors_per_segment,
            hybrid_anchor_policy=selected.hybrid_anchor_policy,
        )
    if isinstance(selected, RdoEventStrategyConfig):
        kwargs.update(
            event_full_scan_sampling=selected.full_scan_sampling,
            event_full_scan_stride=selected.full_scan_stride,
            event_full_scan_max_frames=selected.full_scan_max_frames,
            event_use_sampled_gap_anchor=selected.use_sampled_gap_anchor,
            event_max_anchor_gap_sampled=selected.max_anchor_gap_sampled,
            event_min_anchor_gap_sampled=selected.min_anchor_gap_sampled,
            event_anchor_target_count=selected.anchor_target_count,
            event_anchor_min_count=selected.anchor_min_count,
            event_anchor_max_count=selected.anchor_max_count,
            event_anchor_budget_mode=selected.anchor_budget_mode,
            event_p_reservoir_enable=selected.p_reservoir_enable,
            event_p_reservoir_multiplier=selected.p_reservoir_multiplier,
            event_p_reservoir_max_patches=selected.p_reservoir_max_patches,
            event_p_reservoir_min_score_ratio=selected.p_reservoir_min_score_ratio,
            event_sparse_dense_pack=selected.dense_pack,
            event_rdo_pack=selected.rdo_pack,
            event_rdo_global_max_canvas=selected.global_max_canvas,
            event_rdo_max_canvas_per_group=selected.max_canvas_per_group,
            event_rdo_anchor_canvas_count=selected.anchor_canvas_count,
            event_rdo_anchor_canvas_ratio=selected.anchor_canvas_ratio,
            event_rdo_temporal_order=selected.temporal_order,
            event_rdo_layout_order=selected.layout_order,
            event_rdo_lambda_threshold=selected.lambda_threshold,
            event_rdo_objective=selected.objective,
            event_adaptive_canvas_budget=selected.adaptive_canvas_budget,
            event_canvas_base_count=selected.canvas_base_count,
            event_canvas_min_count=selected.canvas_min_count,
            event_canvas_max_count=selected.canvas_max_count,
            dense_min_anchor_canvas_ratio=selected.dense_min_anchor_canvas_ratio,
            replace_filler_with_residual=selected.replace_filler_with_residual,
            filler_policy=selected.filler_policy,
        )
    return PreinferConfig(**kwargs)


__all__ = ["legacy_namespace_to_preinfer_config", "run_config_to_preinfer_config"]
