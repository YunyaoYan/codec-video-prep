"""Command line entrypoint for codec-aware video preprocessing."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

from .api import run_preinfer, run_preinfer_config
from .config import ConfigError, load_run_config, run_config_to_preinfer_config, write_resolved_artifacts


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Run optimized codec-aware video preprocessing.")
    # basic params
    ap.add_argument("--video", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--num_sampled_frames", type=int, default=1024)
    ap.add_argument("--group_size", type=int, default=32)
    ap.add_argument("--target_canvas", type=int, default=0,
                    help="Target total canvas count for adaptive GOP ablation; 0=unbounded")
    ap.add_argument("--images_per_group", type=int, default=4)
    ap.add_argument("--patch", type=int, default=14)
    ap.add_argument("--max_pixels", type=int, default=153664)
    ap.add_argument("--block_size", type=int, default=2,
                    help="Block size for patch grouping and scoring")
    ap.add_argument("--min_group_frames", type=int, default=8)
    ap.add_argument("--max_group_frames", type=int, default=64)
    ap.add_argument("--thread_type", default="slice", choices=["auto", "slice", "frame"],
                    help="FFmpeg decoder thread type for cv_reader_fast")
    ap.add_argument("--thread_count", type=int, default=1,
                    help="FFmpeg decoder thread count for cv_reader_fast")
    ap.add_argument("--disable_target_only", action="store_true",
                    help="Disable target-only bitcost pruning for legacy-compatible bitcost maps")
    ap.add_argument("--bitcost_grid", default="adaptive", choices=["sub", "mb", "ctu", "adaptive"])
    ap.add_argument("--canvas_format", default="jpg", choices=["jpg", "png", "npy", "npy_chunk"])
    ap.add_argument("--grouping_mode", default="readiness", choices=["fixed", "readiness", "pwindow", "adaptive_pwindow", "hybrid_pwindow"],
                    help="fixed=uniform group_size; readiness=dynamic by content")
    ap.add_argument("--frame_sampling_mode", default="uniform_count",
                    choices=["uniform_count", "fps", "pkt_size_peak", "fps_plus_pkt_size_peak", "all_frames"],
                    help="Frame sampling strategy")
    ap.add_argument("--sample_fps", type=float, default=4.0,
                    help="Target sample fps when frame_sampling_mode=fps")
    ap.add_argument("--pkt_peak_bin_sec", type=float, default=0.5,
                    help="Bin size in seconds for packet-size peak sampling")
    ap.add_argument("--pkt_peak_cap", type=int, default=128,
                    help="Maximum packet-size peak frames to add")
    ap.add_argument("--pkt_peak_per_sec", type=float, default=1.0,
                    help="Packet-size peak frame budget per second")
    ap.add_argument("--pkt_peak_neighbor", type=int, default=0,
                    help="Neighbor radius around packet-size peaks")
    ap.add_argument("--pkt_peak_smooth_bins", type=int, default=1,
                    help="Smoothing window for packet-size peak bins")

    # readiness threshold
    ap.add_argument("--readiness_sum_threshold", type=float, default=0.0,
                    help="Readiness threshold; 0=auto estimate")
    ap.add_argument("--readiness_sum_threshold_mode", default="legacy",
                    choices=["legacy", "auto", "clamped_sqrt_bpppf", "fixed"],
                    help="How to compute readiness threshold (ignored when grouping_mode=fixed)")
    ap.add_argument("--readiness_norm_sum_threshold", type=float, default=2250000.0,
                    help="Normalization threshold for readiness")
    ap.add_argument("--iframe_score_clip_mode", default="none", choices=["none", "non_i_percentile"],
                    help="Clip I-frame score maps before readiness grouping")
    ap.add_argument("--iframe_score_clip_percentile", type=float, default=95.0,
                    help="Non-I score percentile used as I-frame clip cap")

    # misc
    ap.add_argument("--avoid_keyframes", action="store_true", default=True,
                    help="Avoid keyframes in sampling")
    ap.add_argument("--no_avoid_keyframes", action="store_true",
                    help="Disable keyframe avoidance")
    ap.add_argument("--save_mask_video", action="store_true",
                    help="Save side-by-side mask visualization video")
    ap.add_argument("--verbose", action="store_true",
                    help="Print debug logs")
    ap.add_argument("--adaptive_anchor", action="store_true",
                    help="Select each group's full-frame anchor adaptively")
    ap.add_argument("--adaptive_anchor_w_center", type=float, default=0.7,
                    help="Adaptive anchor temporal-center weight")
    ap.add_argument("--adaptive_anchor_w_low_bc", type=float, default=0.3,
                    help="Adaptive anchor low bit-cost weight")
    ap.add_argument("--adaptive_gop", action="store_true",
                    help="Split groups adaptively using frame bit-cost as predictive-cost proxy")
    ap.add_argument("--adaptive_gop_gamma", type=float, default=0.0,
                    help="Adaptive GOP split threshold; 0 uses percentile")
    ap.add_argument("--adaptive_gop_percentile", type=float, default=75.0,
                    help="Auto threshold percentile for adaptive GOP")
    ap.add_argument("--event_aggregation", action="store_true",
                    help="Reserve transition block budget across temporal event bins")
    ap.add_argument("--event_aggregation_bins", type=int, default=4,
                    help="Temporal bins used for event aggregation")
    ap.add_argument("--event_aggregation_min_blocks", type=int, default=8,
                    help="Minimum transition blocks reserved per non-empty event bin")
    ap.add_argument("--temporal_pack_order", action="store_true",
                    help="Pack anchor and transition blocks by source frame time")
    ap.add_argument("--pwindow_segments", type=int, default=0,
                    help="Number of P-window segments; 0 derives from target_canvas")
    ap.add_argument("--pwindow_windows", type=int, default=3,
                    help="Number of P-windows per segment")
    ap.add_argument("--pwindow_min_groups", type=int, default=24,
                    help="Minimum 2x2 groups selected per P-window")
    ap.add_argument("--pwindow_max_groups", type=int, default=240,
                    help="Maximum 2x2 groups selected per P-window")
    ap.add_argument("--pwindow_dilate_radius", type=int, default=1,
                    help="Spatial dilation radius in 2x2 group units")
    ap.add_argument("--pwindow_decay", type=float, default=0.85,
                    help="Temporal accumulation decay")
    ap.add_argument("--pwindow_score_agg", default="max", choices=["max", "mean"],
                    help="Aggregation from patch scores to 2x2 group scores")
    ap.add_argument("--pwindow_norm_low", type=float, default=1.0,
                    help="Low percentile for P-window normalization")
    ap.add_argument("--pwindow_norm_high", type=float, default=99.0,
                    help="High percentile for P-window normalization")
    ap.add_argument("--pwindow_fill_canvas", default=True, action=argparse.BooleanOptionalAction,
                    help="Fill each P-window collage with additional ranked 2x2 groups")
    ap.add_argument(
        "--pwindow_compress_filler_timestamps",
        default=False,
        action=argparse.BooleanOptionalAction,
        help="Label filler patches with the P-window midpoint instead of their source frame",
    )
    ap.add_argument("--pwindow_order", default="anchor_first", choices=["anchor_first", "time_order"],
                    help="Canvas order inside each P-window segment")
    ap.add_argument("--pwindow_anchor_policy", default="mid", choices=["mid", "start"],
                    help="Anchor selection policy for pwindow segments")
    ap.add_argument("--pwindow_window_mode", default="uniform", choices=["uniform", "energy"],
                    help="How to split frames into P-windows inside each segment")
    ap.add_argument("--pwindow_energy_floor", type=float, default=1e-6,
                    help="Small per-frame energy floor for energy-based P-window splitting")
    ap.add_argument("--hybrid_anchor_ratio", type=float, default=0.5,
                    help="Fraction of target canvases reserved for full-frame anchors in hybrid_pwindow")
    ap.add_argument("--hybrid_anchors_per_segment", type=int, default=1,
                    help="Full-frame anchors per hybrid segment")
    ap.add_argument("--hybrid_anchor_policy", default="mid", choices=["mid", "mid_plus_quality"],
                    help="Anchor selection policy for hybrid_pwindow")
    ap.add_argument("--parallel_decode_cv_reader", action="store_true",
                    help="Parallelize decode and cv_reader")
    ap.add_argument("--decode_backend", default="cv_reader_pixels",
                    choices=["ffmpeg_native", "cv_reader_pixels"],
                    help="Decode backend")
    ap.add_argument("--decode_mode", default="sequential",
                    choices=["sequential", "auto", "sparse"],
                    help="Opt-in strict H.264 selector; cv_reader uses exact-PTS segments with sequential fallback")
    ap.add_argument("--decode_index_cache_dir", default="",
                    help="Explicit Packet/RAP and target-alignment cache root")
    ap.add_argument("--decode_sparse_switch_margin", type=float, default=0.90,
                    help="Choose sparse only below this fraction of estimated sequential cost")
    ap.add_argument("--decode_sparse_seek_overhead_packets", type=float, default=64.0,
                    help="Static per-seek cost in packet-equivalent units")
    ap.add_argument("--decode_sparse_merge_gap_packets", type=int, default=0,
                    help="Merge conservative spans separated by at most this many packets")
    ap.add_argument("--two_stage_pixels", default=False, action=argparse.BooleanOptionalAction,
                    help="Fetch bitcost first, then fetch selected pixels")
    ap.add_argument("--parallel_segments", type=int, default=0,
                    help="Number of parallel decode segments (0=disabled)")
    ap.add_argument("--threads_per_segment", type=int, default=4,
                    help="FFmpeg threads per segment worker")
    ap.add_argument("--segment_guard_frames", type=int, default=30,
                    help="Extra frames before/after each segment for seek accuracy")
    return ap


def build_config_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Run codec-aware preprocessing from strict versioned config v1."
    )
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--preset", help="Preset name under configs/presets")
    source.add_argument("--config", type=Path, help="One config file merged over configs/common.yaml")
    ap.add_argument("--config-root", type=Path, help="Directory containing common.yaml and presets/")
    ap.add_argument("--video", help="Allowed runtime override for input.video")
    ap.add_argument(
        "--out_dir",
        "--output-dir",
        dest="out_dir",
        help="Allowed runtime override for the exact output directory",
    )
    ap.add_argument(
        "--set",
        action="append",
        default=[],
        dest="overrides",
        metavar="KEY=VALUE",
        help="Explicit typed override; production presets enforce an allowlist",
    )
    ap.add_argument(
        "--resolve-only",
        action="store_true",
        help="Resolve, validate, hash, and optionally write artifacts without running decode",
    )
    return ap


def _uses_config_v1(argv: Sequence[str]) -> bool:
    return any(
        item in {"--preset", "--config"}
        or item.startswith("--preset=")
        or item.startswith("--config=")
        for item in argv
    )


def _config_main(argv: Sequence[str]) -> None:
    parser = build_config_parser()
    args = parser.parse_args(list(argv))
    overrides = list(args.overrides)
    if args.video is not None:
        overrides.append(f"input.video={json.dumps(args.video)}")
    if args.out_dir is not None:
        overrides.append(f"output.root={json.dumps(args.out_dir)}")
        overrides.append("output.run_name=null")
    try:
        resolved = load_run_config(
            preset=args.preset,
            config_path=args.config,
            config_root=args.config_root,
            overrides=overrides,
        )
        if args.resolve_only and not resolved.config.input.video:
            print(json.dumps(resolved.to_dict(), indent=2, sort_keys=True))
            return
        config = run_config_to_preinfer_config(resolved)
    except ConfigError as exc:
        parser.error(str(exc))

    out_dir = Path(config.out_dir)
    if args.resolve_only:
        write_resolved_artifacts(resolved, out_dir, status="resolved")
        print(
            json.dumps(
                {
                    "status": "resolved",
                    "out_dir": str(out_dir),
                    "config_hash": resolved.config_hash,
                },
                indent=2,
            )
        )
        return

    write_resolved_artifacts(resolved, out_dir, status="running")
    try:
        result = run_preinfer_config(config)
    except Exception as exc:
        write_resolved_artifacts(
            resolved,
            out_dir,
            status="failed",
            error=f"{type(exc).__name__}: {exc}",
        )
        raise
    manifest_result = {
        "out_dir": result.out_dir,
        "meta_path": result.meta_path,
        "canvas_count": len(result.canvas_files),
    }
    requirements_negotiation = result.summary.get("requirements_negotiation")
    if requirements_negotiation is not None:
        manifest_result["requirements_negotiation"] = requirements_negotiation
    write_resolved_artifacts(
        resolved,
        out_dir,
        status="complete",
        result=manifest_result,
    )
    print(
        json.dumps(
            {
                "out_dir": result.out_dir,
                "meta_path": result.meta_path,
                "timings": result.timings,
                "config_hash": resolved.config_hash,
            },
            indent=2,
        )
    )


def main(argv: Optional[Sequence[str]] = None) -> None:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if _uses_config_v1(raw_argv):
        _config_main(raw_argv)
        return
    args = build_parser().parse_args(raw_argv)
    kwargs = vars(args).copy()

    # handle avoid_keyframes flag pair
    if kwargs.pop("no_avoid_keyframes", False):
        kwargs["avoid_keyframes"] = False
    elif kwargs.get("avoid_keyframes") is None:
        kwargs["avoid_keyframes"] = True

    result = run_preinfer(**kwargs)
    print(json.dumps({"out_dir": result.out_dir, "meta_path": result.meta_path, "timings": result.timings}, indent=2))


if __name__ == "__main__":
    main()
