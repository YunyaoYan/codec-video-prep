#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Composable bitcost readiness pipeline."""

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from codec_selector.core.config import BitcostReadinessConfig, GroupSpec, PipelineResult
from codec_selector.core.decode import decode_frames_bgr_ffmpeg
from codec_selector.core.frame_ops import normalize_score_maps_frame_mean_floor, prepare_frames, resolve_prepared_frame_geometry
from codec_selector.core.probe import probe_video
from codec_selector.core.requirements import (
    PipelineDecodeExecution,
    negotiate_pipeline_requirements,
    pipeline_strategy_requirements,
    resolve_pipeline_decode_execution,
)
from codec_selector.contracts import CodecSignalBatch, FrameRef
from codec_selector.media import (
    cv_reader_fast_build_id,
    decode_h264_pixels,
    h264_cv_reader_capabilities,
    hevc_cv_reader_capabilities,
    load_or_build_packet_rap_index,
    load_or_build_target_alignments,
    plan_h264_decode,
)
from codec_selector.plugins.groupers.fixed import build_fixed_groups
from codec_selector.plugins.groupers.readiness import (
    build_readiness_groups,
    estimate_readiness_threshold,
    precompute_frame_block_scores,
    resolve_group_frame_limits,
)
from codec_selector.plugins.packers.collage import save_canvases, save_mask_video
from codec_selector.plugins.packers.event_sparse_gop import build_event_sparse_gop_outputs
from codec_selector.plugins.samplers.basic import sample_frames
from codec_selector.plugins.scorers.bitcost import bitcost_items_to_score_maps
from codec_selector.plugins.selectors.topk_2x2_bitcost import process_group_topk_2x2
from codec_selector.codec_patch_gop.patch_utils import (
    block_to_patches,
    extract_patch_bgr,
    iter_blocks_in_raster,
    pack_patches_to_canvases,
)
from codec_selector.codec_patch_gop.utils import ensure_dir, sha1_8
from codec_selector.codec_patch_gop.video_probe import ffprobe_keyframe_frame_ids, mp4_keyframe_frame_ids
from codec_selector.codec_patch_gop.frame_utils import frame_is_bad
from codec_selector.codec_patch_gop.video_processor import (
    bitcost_item_to_block_scores,
    cv_reader_fetch_bitcost,
    cv_reader_fetch_bitcost_result,
)
from codec_selector.strategies.pwindow import (
    PWindowStrategy,
    materialize_pwindow_plan,
    select_pwindow_blocks,
    split_pwindow_edges,
)
from codec_selector.planning.selection_plan import SelectionPlan


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_jsonable(v) for v in value]
    if isinstance(value, tuple):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def _select_adaptive_anchor(
    group_scores: List[np.ndarray],
    good_mask: List[bool],
    w_center: float,
    w_low_bc: float,
) -> Tuple[int, Dict[str, Any]]:
    n = int(len(group_scores))
    if n <= 0:
        return 0, {"center_rank": 1, "bitcost_rank": 1}

    center = float(n - 1) / 2.0
    max_dist = max(center, float(n - 1) - center, 1.0)
    center_scores = np.asarray(
        [1.0 - (abs(float(i) - center) / max_dist) for i in range(n)],
        dtype=np.float32,
    )
    bitcost_totals = np.asarray([float(np.asarray(score).sum()) for score in group_scores], dtype=np.float64)
    bc_min = float(bitcost_totals.min()) if bitcost_totals.size else 0.0
    bc_max = float(bitcost_totals.max()) if bitcost_totals.size else 0.0
    if bc_max > bc_min:
        low_bitcost_scores = 1.0 - ((bitcost_totals - bc_min) / (bc_max - bc_min))
    else:
        low_bitcost_scores = np.ones((n,), dtype=np.float64)

    scores = (float(w_center) * center_scores.astype(np.float64)) + (
        float(w_low_bc) * low_bitcost_scores.astype(np.float64)
    )
    for i, is_good in enumerate(good_mask):
        if not bool(is_good):
            scores[int(i)] = -np.inf
    if not np.isfinite(scores).any():
        scores = (float(w_center) * center_scores.astype(np.float64)) + (
            float(w_low_bc) * low_bitcost_scores.astype(np.float64)
        )

    anchor_idx = int(np.argmax(scores))
    center_order = np.argsort(-center_scores)
    bitcost_order = np.argsort(bitcost_totals)
    center_rank = int(np.where(center_order == anchor_idx)[0][0]) + 1
    bitcost_rank = int(np.where(bitcost_order == anchor_idx)[0][0]) + 1
    debug = {
        "center_rank": int(center_rank),
        "bitcost_rank": int(bitcost_rank),
        "score": float(scores[anchor_idx]),
        "center_score": float(center_scores[anchor_idx]),
        "low_bitcost_score": float(low_bitcost_scores[anchor_idx]),
        "bitcost_total": float(bitcost_totals[anchor_idx]),
        "weights": {
            "center": float(w_center),
            "low_bitcost": float(w_low_bc),
        },
    }
    return anchor_idx, debug


def _dedup_sorted_with_priority(items: List[Tuple[int, str, float]]) -> Tuple[List[int], Dict[int, str]]:
    priority = {"anchor": 0, "event": 1, "coverage": 2, "refill": 3}
    best: Dict[int, Tuple[str, float]] = {}
    for fid, kind, score in items:
        fid_i = int(fid)
        cur = best.get(fid_i)
        if cur is None:
            best[fid_i] = (str(kind), float(score))
            continue
        if (priority.get(str(kind), 9), -float(score)) < (priority.get(cur[0], 9), -float(cur[1])):
            best[fid_i] = (str(kind), float(score))
    return sorted(best), {int(fid): kind for fid, (kind, _) in best.items()}


def _sample_event_full_scan_from_bitcost(
    cfg: BitcostReadinessConfig,
    meta: Any,
    hb: int,
    wb: int,
) -> Tuple[List[int], Dict[str, Any], float]:
    """Choose sample frames from a full-video bitcost-only scan.

    This keeps pixels out of the full scan. The returned frame ids are a
    time-sorted mix of anchors, high-event frames, and uniform coverage.
    """
    t_start = time.perf_counter()
    total_frames = int(max(1, int(meta.total_frames)))
    target = int(max(1, int(cfg.num_sampled_frames) if int(cfg.num_sampled_frames) > 0 else min(512, total_frames)))
    stride = max(1, int(cfg.event_full_scan_stride))
    scan_ids = list(range(0, total_frames, stride))
    if scan_ids[-1] != total_frames - 1:
        scan_ids.append(total_frames - 1)
    max_scan = int(cfg.event_full_scan_max_frames)
    if max_scan > 0 and len(scan_ids) > max_scan:
        idx = np.linspace(0, len(scan_ids) - 1, max_scan, dtype=np.int32)
        scan_ids = [int(scan_ids[int(i)]) for i in idx]

    items = cv_reader_fetch_bitcost(
        str(cfg.video),
        [int(x) for x in scan_ids],
        bitcost_grid=str(cfg.bitcost_grid),
        parallel_segments=int(cfg.parallel_segments),
        threads_per_segment=int(cfg.threads_per_segment),
        segment_guard_frames=int(cfg.segment_guard_frames),
    )
    if len(items) != len(scan_ids):
        by_fid = {int(it.get("frame_idx", fid)): it for fid, it in zip(scan_ids, items)}
        scan_ids = [fid for fid in scan_ids if int(fid) in by_fid]
        items = [by_fid[int(fid)] for fid in scan_ids]
    if not items:
        raise RuntimeError("event full-scan sampling produced no bitcost items")

    block_scores = [
        bitcost_item_to_block_scores(
            item,
            hb=int(hb),
            wb=int(wb),
            block_size=int(cfg.block_size),
            grid=str(cfg.bitcost_grid),
            pct=float(cfg.bitcost_pct),
            log_scale=bool(cfg.bitcost_log_scale),
            codec_name=str(meta.codec_name),
            patch=int(cfg.patch),
        )
        for item in items
    ]
    frame_scores = np.asarray([float(np.asarray(x, dtype=np.float32).sum()) for x in block_scores], dtype=np.float64)
    if frame_scores.size <= 1:
        selected = [int(scan_ids[0])] * target
        return selected, {
            "mode": "event_full_scan",
            "scan_frame_count": int(len(scan_ids)),
            "target_count": int(target),
            "anchor_count": int(target),
        }, float(time.perf_counter() - t_start)

    score_min = float(frame_scores.min())
    score_max = float(frame_scores.max())
    norm_scores = (frame_scores - score_min) / max(score_max - score_min, 1e-6)
    diff_scores = np.zeros_like(norm_scores)
    diff_scores[1:] = np.abs(np.diff(norm_scores))
    event_scores = (0.65 * norm_scores) + (0.35 * diff_scores)

    all_block_values = np.concatenate([np.asarray(x, dtype=np.float32).reshape(-1) for x in block_scores])
    high_thr = float(np.percentile(all_block_values, 95.0)) if all_block_values.size else 0.0
    high_ratios = np.asarray([
        float((np.asarray(x, dtype=np.float32) >= high_thr).sum()) / float(max(1, np.asarray(x).size))
        for x in block_scores
    ], dtype=np.float64)

    fps_safe = float(meta.fps) if float(meta.fps) > 0 else 30.0
    min_gap = int(max(1, round(float(cfg.event_min_anchor_gap_sec) * fps_safe)))
    max_gap = int(max(min_gap, round(float(cfg.event_max_anchor_gap_sec) * fps_safe))) if float(cfg.event_max_anchor_gap_sec) > 0 else total_frames
    scene_thr = float(np.percentile(frame_scores, float(cfg.event_scene_cut_percentile)))
    anchor_budget = max(1, int(round(target * float(cfg.event_anchor_ratio))))
    anchors: List[int] = [int(scan_ids[0])]
    anchor_reasons: Dict[int, str] = {int(scan_ids[0]): "first_frame"}
    last_anchor = int(scan_ids[0])
    for fid, score, high_ratio in zip(scan_ids[1:], frame_scores[1:], high_ratios[1:]):
        fid_i = int(fid)
        elapsed = fid_i - int(last_anchor)
        reason = ""
        if elapsed >= max_gap:
            reason = "max_anchor_gap"
        elif elapsed >= min_gap and (float(score) >= scene_thr or float(high_ratio) >= float(cfg.event_global_change_patch_ratio)):
            reason = "scene_cut" if float(score) >= scene_thr else "global_change"
        if reason:
            anchors.append(fid_i)
            anchor_reasons[fid_i] = reason
            last_anchor = fid_i
            if len(anchors) >= anchor_budget:
                break

    event_budget = max(0, int(round(target * float(cfg.event_frame_ratio))))
    event_budget = min(event_budget, max(0, target - len(anchors)))
    nms_frames = int(max(0, round(float(cfg.event_peak_nms_sec) * fps_safe)))
    order = np.argsort(-event_scores)
    chosen_events: List[int] = []
    protected = set(int(x) for x in anchors)
    for idx in order:
        fid_i = int(scan_ids[int(idx)])
        if fid_i in protected:
            continue
        if nms_frames > 0 and any(abs(fid_i - int(old)) < nms_frames for old in chosen_events):
            continue
        chosen_events.append(fid_i)
        if len(chosen_events) >= event_budget:
            break

    coverage_budget = max(0, target - len(anchors) - len(chosen_events))
    chosen_coverage: List[int] = []
    selected_set = set(int(x) for x in anchors) | set(int(x) for x in chosen_events)
    if coverage_budget > 0:
        edges = np.linspace(0, total_frames - 1, coverage_budget + 1, dtype=np.float64)
        scan_arr = np.asarray(scan_ids, dtype=np.int64)
        for i in range(coverage_budget):
            lo, hi = int(round(edges[i])), int(round(edges[i + 1]))
            center = int(round((lo + hi) / 2.0))
            candidates = scan_arr[(scan_arr >= lo) & (scan_arr <= hi)]
            if candidates.size == 0:
                candidates = scan_arr
            best_fid = None
            best_score = -1e30
            for fid_i in candidates.tolist():
                if int(fid_i) in selected_set:
                    continue
                idx = int(np.argmin(np.abs(scan_arr - int(fid_i))))
                center_score = 1.0 - (abs(int(fid_i) - center) / max(1.0, (hi - lo + 1) / 2.0))
                mixed = 0.7 * center_score + 0.3 * float(event_scores[idx])
                if mixed > best_score:
                    best_score = float(mixed)
                    best_fid = int(fid_i)
            if best_fid is not None:
                chosen_coverage.append(int(best_fid))
                selected_set.add(int(best_fid))

    items_with_kind: List[Tuple[int, str, float]] = []
    score_by_fid = {int(fid): float(score) for fid, score in zip(scan_ids, event_scores)}
    items_with_kind.extend((int(fid), "anchor", score_by_fid.get(int(fid), 0.0)) for fid in anchors)
    items_with_kind.extend((int(fid), "event", score_by_fid.get(int(fid), 0.0)) for fid in chosen_events)
    items_with_kind.extend((int(fid), "coverage", score_by_fid.get(int(fid), 0.0)) for fid in chosen_coverage)
    selected, kind_by_fid = _dedup_sorted_with_priority(items_with_kind)

    if len(selected) < target:
        selected_set = set(selected)
        refill = np.linspace(0, total_frames - 1, target, dtype=np.int32).tolist()
        for fid in refill:
            fid_i = int(fid)
            if fid_i in selected_set:
                continue
            selected.append(fid_i)
            kind_by_fid[fid_i] = "refill"
            selected_set.add(fid_i)
            if len(selected) >= target:
                break
    if len(selected) < target:
        selected.extend([selected[-1] if selected else 0] * (target - len(selected)))
    if len(selected) > target:
        keep_priority = {"anchor": 0, "event": 1, "coverage": 2, "refill": 3}
        selected = sorted(
            sorted(selected, key=lambda fid: (keep_priority.get(kind_by_fid.get(int(fid), "refill"), 9), -score_by_fid.get(int(fid), 0.0)))[:target]
        )
    else:
        selected = sorted(int(x) for x in selected)

    debug = {
        "mode": "event_full_scan",
        "scan_stride": int(stride),
        "scan_frame_count": int(len(scan_ids)),
        "target_count": int(target),
        "selected_count": int(len(selected)),
        "anchor_count": int(sum(kind_by_fid.get(int(fid)) == "anchor" for fid in selected)),
        "event_count": int(sum(kind_by_fid.get(int(fid)) == "event" for fid in selected)),
        "coverage_count": int(sum(kind_by_fid.get(int(fid)) == "coverage" for fid in selected)),
        "refill_count": int(sum(kind_by_fid.get(int(fid)) == "refill" for fid in selected)),
        "anchor_budget": int(anchor_budget),
        "event_budget": int(event_budget),
        "coverage_budget": int(coverage_budget),
        "scene_cut_threshold": float(scene_thr),
        "high_block_threshold": float(high_thr),
        "anchor_reasons": {str(k): v for k, v in anchor_reasons.items() if int(k) in set(selected)},
        "anchor_frame_ids": [int(fid) for fid in anchors if int(fid) in set(selected)],
        "event_frame_ids_head": [int(fid) for fid in sorted(chosen_events)[:32] if int(fid) in set(selected)],
        "coverage_frame_ids_head": [int(fid) for fid in sorted(chosen_coverage)[:32] if int(fid) in set(selected)],
        "score_summary": {
            "min": float(frame_scores.min()),
            "max": float(frame_scores.max()),
            "mean": float(frame_scores.mean()),
            "p95": float(np.percentile(frame_scores, 95.0)),
        },
    }
    return selected, debug, float(time.perf_counter() - t_start)


def _build_adaptive_gop_groups(
    frame_ids: List[int],
    score_maps: List[np.ndarray],
    min_group_frames: int,
    max_group_frames: int,
    gamma: float,
    percentile: float,
) -> Tuple[List[GroupSpec], Dict[str, Any]]:
    costs = np.asarray([float(np.asarray(score).sum()) for score in score_maps], dtype=np.float64)
    if costs.size == 0:
        return [], {"threshold": 0.0, "costs": []}
    threshold = float(gamma) if float(gamma) > 0.0 else float(np.percentile(costs, float(percentile)))
    min_len = max(1, int(min_group_frames))
    max_len = max(min_len, int(max_group_frames))
    groups: List[GroupSpec] = []
    start = 0
    split_points: List[int] = []
    for i in range(1, len(frame_ids)):
        cur_len = int(i - start)
        hit_cost = bool(float(costs[i]) > threshold and cur_len >= min_len)
        hit_max = bool(cur_len >= max_len)
        if hit_cost or hit_max:
            reason = "adaptive_gop_cost" if hit_cost else "adaptive_gop_max_group_frames"
            groups.append(
                GroupSpec(
                    group_idx=int(len(groups)),
                    start=int(start),
                    end=int(i),
                    frame_count=int(i - start),
                    stop_reason=reason,
                    readiness={
                        "adaptive_gop_threshold": float(threshold),
                        "split_cost": float(costs[i]),
                        "split_frame_id": int(frame_ids[i]),
                    },
                )
            )
            split_points.append(int(i))
            start = int(i)
    if start < len(frame_ids):
        groups.append(
            GroupSpec(
                group_idx=int(len(groups)),
                start=int(start),
                end=int(len(frame_ids)),
                frame_count=int(len(frame_ids) - start),
                stop_reason="adaptive_gop_tail",
                readiness={"adaptive_gop_threshold": float(threshold)},
            )
        )
    if len(groups) >= 2 and int(groups[-1].frame_count) < 4:
        prev = groups[-2]
        tail = groups[-1]
        merged_readiness = dict(prev.readiness)
        merged_readiness.update({
            "merged_short_tail": True,
            "short_tail_start": int(tail.start),
            "short_tail_end": int(tail.end),
        })
        groups[-2] = GroupSpec(
            group_idx=int(prev.group_idx),
            start=int(prev.start),
            end=int(tail.end),
            frame_count=int(tail.end - prev.start),
            stop_reason="adaptive_gop_short_tail_merge",
            readiness=merged_readiness,
        )
        groups.pop()
    debug = {
        "threshold": float(threshold),
        "gamma": float(gamma),
        "percentile": float(percentile),
        "cost_min": float(costs.min()),
        "cost_mean": float(costs.mean()),
        "cost_max": float(costs.max()),
        "split_points": split_points,
    }
    return groups, debug


def _merge_adaptive_gop_groups_to_target(
    groups: List[GroupSpec],
    target_groups: int,
) -> Tuple[List[GroupSpec], Dict[str, Any]]:
    target = max(1, int(target_groups))
    work = [
        GroupSpec(
            group_idx=int(i),
            start=int(g.start),
            end=int(g.end),
            frame_count=int(g.end - g.start),
            stop_reason=str(g.stop_reason),
            readiness=dict(g.readiness),
        )
        for i, g in enumerate(groups)
    ]
    merge_records: List[Dict[str, Any]] = []
    while len(work) > target:
        best_i = 0
        best_cost = float("inf")
        for i in range(len(work) - 1):
            cost = float(work[i].readiness.get("split_cost", 0.0))
            if cost < best_cost:
                best_i = int(i)
                best_cost = float(cost)
        left = work[best_i]
        right = work[best_i + 1]
        merged_readiness = dict(left.readiness)
        merged_readiness.update({
            "merged_adaptive_gop": True,
            "merged_stop_reasons": [
                str(left.stop_reason),
                str(right.stop_reason),
            ],
            "merged_boundary_cost": float(best_cost),
        })
        merged = GroupSpec(
            group_idx=int(best_i),
            start=int(left.start),
            end=int(right.end),
            frame_count=int(right.end - left.start),
            stop_reason="adaptive_gop_target_canvas_merge",
            readiness=merged_readiness,
        )
        merge_records.append({
            "left_start": int(left.start),
            "left_end": int(left.end),
            "right_start": int(right.start),
            "right_end": int(right.end),
            "boundary_cost": float(best_cost),
        })
        work[best_i:best_i + 2] = [merged]
    out: List[GroupSpec] = []
    for i, g in enumerate(work):
        out.append(
            GroupSpec(
                group_idx=int(i),
                start=int(g.start),
                end=int(g.end),
                frame_count=int(g.end - g.start),
                stop_reason=str(g.stop_reason),
                readiness=dict(g.readiness),
            )
        )
    return out, {
        "target_groups": int(target),
        "merge_count": int(len(merge_records)),
        "merge_records": merge_records,
    }


def _shift_frame_ids_off_keyframes(
    frame_ids: List[int],
    keyframe_ids: List[int],
    total_frames: int,
    offset: int = 1,
) -> List[int]:
    key_set = set(int(x) for x in keyframe_ids)
    total = int(max(1, int(total_frames)))
    step = int(max(1, int(offset)))
    out: List[int] = []
    for fid in frame_ids:
        fid0 = int(max(0, min(total - 1, int(fid))))
        if fid0 not in key_set:
            out.append(fid0)
            continue
        repl = fid0
        found = False
        for d in range(step, step * 4 + 1, step):
            for cand in (fid0 + d, fid0 - d):
                if 0 <= int(cand) < total and int(cand) not in key_set:
                    repl = int(cand)
                    found = True
                    break
            if found:
                break
        out.append(int(repl))
    return out


def _dedup_and_refill_frame_ids(
    frame_ids: List[int],
    total_frames: int,
    keyframe_ids: Optional[List[int]] = None,
) -> List[int]:
    target_len = int(len(frame_ids))
    total = int(max(1, int(total_frames)))
    key_set = set(int(x) for x in (keyframe_ids or []))

    used = set()
    deduped: List[int] = []
    for fid in frame_ids:
        fid0 = int(max(0, min(total - 1, int(fid))))
        if fid0 in used:
            continue
        deduped.append(fid0)
        used.add(fid0)

    if len(deduped) >= target_len:
        return deduped[:target_len]

    seed = sorted(deduped) if deduped else [0]
    candidates = []
    for fid in range(total):
        if fid in used or fid in key_set:
            continue
        nearest = min(abs(int(fid) - int(s)) for s in seed) if seed else int(fid)
        candidates.append((nearest, abs(int(fid) - int(total // 2)), int(fid)))
    candidates.sort(key=lambda x: (x[0], x[1], x[2]))
    for _, _, fid in candidates:
        if len(deduped) >= target_len:
            break
        deduped.append(int(fid))
        used.add(int(fid))

    if len(deduped) < target_len:
        for fid in range(total):
            if fid in used:
                continue
            deduped.append(int(fid))
            used.add(int(fid))
            if len(deduped) >= target_len:
                break

    deduped.sort()
    return deduped[:target_len]


def _dedup_frame_ids_preserve_order(frame_ids: List[int]) -> List[int]:
    deduped: List[int] = []
    seen = set()
    for frame_id in frame_ids:
        fid = int(frame_id)
        if fid in seen:
            continue
        seen.add(fid)
        deduped.append(fid)
    return deduped


def _resolve_readiness_threshold(
    cfg: BitcostReadinessConfig,
    score_maps: List[np.ndarray],
    bits_per_pixel_per_frame: float,
    block_scores_all: Optional[List[np.ndarray]] = None,
) -> tuple[float, float, float]:
    mode = str(cfg.readiness_sum_threshold_mode).lower().strip()
    threshold = float(cfg.readiness_sum_threshold)
    clamp_min = float(max(0.0, float(cfg.bpppf_clamp_min)))
    clamp_max = float(max(0.0, float(cfg.bpppf_clamp_max)))
    clamped_bpppf = float(bits_per_pixel_per_frame)
    if clamp_min > 0.0:
        clamped_bpppf = max(clamped_bpppf, clamp_min)
    if clamp_max > 0.0:
        clamped_bpppf = min(clamped_bpppf, clamp_max)
    norm_factor = float(np.sqrt(clamped_bpppf)) if clamped_bpppf > 1e-12 else 1.0

    if mode == "legacy":
        if threshold <= 0.0:
            threshold = estimate_readiness_threshold(
                score_maps=score_maps,
                group_size=int(cfg.group_size),
                patch=int(cfg.patch),
                images_per_group=int(cfg.images_per_group),
                coverage_bins_target=int(cfg.readiness_coverage_bins),
                block_size=int(cfg.block_size),
                block_scores_all=block_scores_all,
            )
    elif mode == "auto":
        threshold = estimate_readiness_threshold(
            score_maps=score_maps,
            group_size=int(cfg.group_size),
            patch=int(cfg.patch),
            images_per_group=int(cfg.images_per_group),
            coverage_bins_target=int(cfg.readiness_coverage_bins),
            block_size=int(cfg.block_size),
            block_scores_all=block_scores_all,
        )
    elif mode == "clamped_sqrt_bpppf":
        threshold = float(cfg.readiness_norm_sum_threshold) * float(norm_factor)
    elif mode == "fixed":
        threshold = float(threshold)
    else:
        raise ValueError(f"unsupported readiness_sum_threshold_mode: {mode}")
    return float(threshold), float(clamped_bpppf), float(norm_factor)


def _build_pwindow_outputs(
    frame_ids: List[int],
    frames_bgr: List[np.ndarray],
    score_maps: List[np.ndarray],
    cfg: BitcostReadinessConfig,
    hb: int,
    wb: int,
) -> Tuple[List[Dict[str, Any]], List[np.ndarray], List[np.ndarray], List[np.ndarray], List[np.ndarray]]:
    plan = PWindowStrategy().build_plan(
        frame_ids=frame_ids,
        score_maps=score_maps,
        cfg=cfg,
        hb=int(hb),
        wb=int(wb),
    )
    return materialize_pwindow_plan(
        plan=plan,
        frame_ids=frame_ids,
        frames_bgr=frames_bgr,
        patch=int(cfg.patch),
        block_size=int(cfg.block_size),
        hb=int(hb),
        wb=int(wb),
    )


def _build_hybrid_pwindow_outputs(
    frame_ids: List[int],
    frames_bgr: List[np.ndarray],
    score_maps: List[np.ndarray],
    cfg: BitcostReadinessConfig,
    hb: int,
    wb: int,
) -> Tuple[List[Dict[str, Any]], List[np.ndarray], List[np.ndarray], List[np.ndarray], List[np.ndarray]]:
    p = int(cfg.patch)
    b = int(cfg.block_size)
    s_full = int(hb * wb)
    groups_per_canvas = int((hb // b) * (wb // b))
    total_frames = int(len(frame_ids))
    target_canvas = int(cfg.target_canvas) if int(cfg.target_canvas) > 0 else max(1, int(cfg.images_per_group))
    anchor_count = int(round(float(target_canvas) * float(cfg.hybrid_anchor_ratio)))
    anchor_count = int(min(max(1, anchor_count), max(1, target_canvas - 1)))
    pwindow_count = int(max(1, target_canvas - anchor_count))
    anchors_per_segment = int(max(1, int(cfg.hybrid_anchors_per_segment)))
    segment_count = int(max(1, int(np.ceil(float(anchor_count) / float(anchors_per_segment)))))
    segment_count = int(min(segment_count, total_frames))

    edges = np.linspace(0, total_frames, segment_count + 1, dtype=np.int32)
    pwindow_alloc = [0 for _ in range(segment_count)]
    for i in range(pwindow_count):
        pwindow_alloc[int(i % segment_count)] += 1

    group_meta: List[Dict[str, Any]] = []
    keep_masks: List[np.ndarray] = []
    all_canvases: List[np.ndarray] = []
    all_patch_pos: List[np.ndarray] = []
    all_src_pos: List[np.ndarray] = []

    def _full_frame_patches(fr_bgr: np.ndarray, fid: int) -> Tuple[np.ndarray, np.ndarray]:
        patches: List[np.ndarray] = []
        src: List[List[int]] = []
        for bh, bw_idx in iter_blocks_in_raster(hb, wb, block_size=b):
            for ph, pw in block_to_patches(bh, bw_idx, block_size=b):
                patches.append(extract_patch_bgr(fr_bgr, ph, pw, patch=p))
                src.append([int(fid), int(ph), int(pw)])
        return np.stack(patches, axis=0).astype(np.uint8), np.asarray(src, dtype=np.int32)

    def _anchor_indices(start: int, end: int) -> List[int]:
        mid = int((start + end - 1) // 2)
        out = [mid]
        if anchors_per_segment >= 2 and str(cfg.hybrid_anchor_policy) == "mid_plus_quality":
            local_scores = [float(np.asarray(s).sum()) for s in score_maps[start:end]]
            quality_rel = int(np.argmin(np.asarray(local_scores, dtype=np.float64))) if local_scores else 0
            quality_idx = int(start + quality_rel)
            if quality_idx != mid:
                out.append(quality_idx)
        if len(out) < anchors_per_segment:
            extra = np.linspace(start, max(start, end - 1), anchors_per_segment + 2, dtype=np.int32)[1:-1]
            for idx in extra.tolist():
                if int(idx) not in out:
                    out.append(int(idx))
                if len(out) >= anchors_per_segment:
                    break
        return sorted(out[:anchors_per_segment])

    def _pwindow_canvas(win_start: int, win_end: int) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
        local_scores = list(score_maps[win_start:win_end])
        selected, debug = select_pwindow_blocks(
            local_scores,
            patch=p,
            block_size=b,
            min_groups=int(cfg.pwindow_min_groups),
            max_groups=int(cfg.pwindow_max_groups),
            canvas_groups=int(groups_per_canvas),
            fill_canvas=bool(cfg.pwindow_fill_canvas),
            dilate_radius=int(cfg.pwindow_dilate_radius),
            decay=float(cfg.pwindow_decay),
            score_agg=str(cfg.pwindow_score_agg),
            norm_low=float(cfg.pwindow_norm_low),
            norm_high=float(cfg.pwindow_norm_high),
        )
        patches: List[np.ndarray] = []
        src: List[List[int]] = []
        filler_abs_t = int((win_start + win_end - 1) // 2)
        filler_fid = int(frame_ids[filler_abs_t])
        selected_with_src: List[Tuple[int, int, int, int, int]] = []
        for rel_t, bh, bw_idx, is_filler in selected:
            abs_t = int(win_start + rel_t)
            fid = int(frame_ids[abs_t])
            src_fid = (
                int(filler_fid)
                if bool(is_filler) and bool(cfg.pwindow_compress_filler_timestamps)
                else int(fid)
            )
            selected_with_src.append((src_fid, int(abs_t), int(bh), int(bw_idx), int(fid)))
        selected_with_src.sort(key=lambda x: (int(x[0]), int(x[2]), int(x[3]), int(x[1])))
        for src_fid, abs_t, bh, bw_idx, _fid in selected_with_src:
            fr = frames_bgr[abs_t]
            for ph, pw in block_to_patches(int(bh), int(bw_idx), block_size=b):
                patches.append(extract_patch_bgr(fr, ph, pw, patch=p))
                src.append([src_fid, int(ph), int(pw)])
        if not patches:
            patches, src_arr = _full_frame_patches(frames_bgr[filler_abs_t], int(filler_fid))
            return patches, src_arr, debug
        while len(patches) < s_full:
            patches.append(np.zeros_like(patches[-1], dtype=np.uint8))
            src.append([-1, -1, -1])
        return (
            np.stack(patches[:s_full], axis=0).astype(np.uint8),
            np.asarray(src[:s_full], dtype=np.int32),
            debug,
        )

    for seg_idx in range(segment_count):
        start = int(edges[seg_idx])
        end = int(edges[seg_idx + 1])
        if end <= start:
            continue
        anchor_indices = _anchor_indices(start, end)
        items: List[Tuple[str, int, np.ndarray, np.ndarray]] = []
        for ai, abs_t in enumerate(anchor_indices):
            patches, src = _full_frame_patches(frames_bgr[abs_t], int(frame_ids[abs_t]))
            items.append((f"anchor_{ai}", int(abs_t), patches, src))

        windows_debug: List[Dict[str, Any]] = []
        window_split_debug: Dict[str, Any] = {"mode": str(cfg.pwindow_window_mode), "fallback": False}
        win_edges = np.asarray([start, end], dtype=np.int32)
        n_win = int(pwindow_alloc[seg_idx])
        if n_win > 0:
            win_edges, window_split_debug = split_pwindow_edges(
                score_maps=score_maps,
                start=int(start),
                end=int(end),
                windows=int(n_win),
                mode=str(cfg.pwindow_window_mode),
                energy_floor=float(cfg.pwindow_energy_floor),
            )
            for wi in range(n_win):
                ws = int(win_edges[wi])
                we = int(win_edges[wi + 1])
                if we <= ws:
                    we = min(end, ws + 1)
                patches, src, dbg = _pwindow_canvas(ws, we)
                dbg.update({
                    "window_idx": int(wi),
                    "window_start_idx": int(ws),
                    "window_end_idx": int(we),
                })
                items.append((f"pwindow_{wi}", int((ws + we - 1) // 2), patches, src))
                windows_debug.append(dbg)

        if str(cfg.pwindow_order) == "time_order":
            items.sort(key=lambda item: (int(item[1]), str(item[0])))
        else:
            items.sort(key=lambda item: (0 if str(item[0]).startswith("anchor") else 1, int(item[1]), str(item[0])))

        patches_arr = np.concatenate([item[2] for item in items], axis=0).astype(np.uint8)
        src_arr = np.concatenate([item[3] for item in items], axis=0).astype(np.int32)
        images_rgb, patch_pos, _img_ptr = pack_patches_to_canvases(
            patches_arr,
            hb=int(hb),
            wb=int(wb),
            patch=p,
            block_size=b,
        )

        keep = np.zeros((end - start, hb, wb), dtype=np.uint8)
        for row in src_arr:
            fid, ph, pw = [int(x) for x in row.tolist()]
            if fid < 0:
                continue
            try:
                local_idx = frame_ids[start:end].index(fid)
            except ValueError:
                continue
            keep[local_idx, int(ph), int(pw)] = 1

        all_canvases.extend([img for img in images_rgb])
        all_patch_pos.append(patch_pos.astype(np.int32))
        all_src_pos.append(src_arr)
        keep_masks.append(keep)
        group_meta.append({
            "group_idx": int(seg_idx),
            "frame_ids": [int(x) for x in frame_ids[start:end]],
            "anchor_frame_ids": [int(frame_ids[i]) for i in anchor_indices],
            "anchor_indices": [int(i - start) for i in anchor_indices],
            "group_start_idx": int(start),
            "group_end_idx": int(end),
            "group_frame_count": int(end - start),
            "group_stop_reason": "hybrid_pwindow_segment",
            "num_canvases": int(images_rgb.shape[0]),
            "images_per_group": int(images_rgb.shape[0]),
            "hybrid": {
                "anchor_ratio": float(cfg.hybrid_anchor_ratio),
                "anchors_per_segment": int(anchors_per_segment),
                "anchor_policy": str(cfg.hybrid_anchor_policy),
                "target_canvas": int(target_canvas),
                "anchor_canvas_budget": int(anchor_count),
                "pwindow_canvas_budget": int(pwindow_count),
                "segment_count": int(segment_count),
            },
            "pwindow_order": str(cfg.pwindow_order),
            "pwindow_compress_filler_timestamps": bool(cfg.pwindow_compress_filler_timestamps),
            "canvas_order": [str(item[0]) for item in items],
            "pwindow": {
                "windows": int(n_win),
                "window_mode": str(cfg.pwindow_window_mode),
                "window_edges": [int(x) for x in win_edges.tolist()],
                "window_split_debug": window_split_debug,
                "windows_debug": windows_debug,
            },
        })

    if len(all_canvases) > int(target_canvas):
        keep_canvas = int(target_canvas)
        all_canvases = all_canvases[:keep_canvas]
        remaining = keep_canvas
        new_meta: List[Dict[str, Any]] = []
        new_patch_pos: List[np.ndarray] = []
        new_src_pos: List[np.ndarray] = []
        new_masks: List[np.ndarray] = []
        for meta, patch_pos, src_pos, mask in zip(group_meta, all_patch_pos, all_src_pos, keep_masks):
            n = int(meta.get("num_canvases", 0))
            if remaining <= 0:
                break
            take = int(min(n, remaining))
            meta = dict(meta)
            meta["num_canvases"] = int(take)
            meta["images_per_group"] = int(take)
            meta["canvas_order"] = list(meta.get("canvas_order", []))[:take]
            new_meta.append(meta)
            new_patch_pos.append(patch_pos[: take * s_full].astype(np.int32))
            new_src_pos.append(src_pos[: take * s_full].astype(np.int32))
            new_masks.append(mask)
            remaining -= take
        group_meta, all_patch_pos, all_src_pos, keep_masks = new_meta, new_patch_pos, new_src_pos, new_masks

    return group_meta, keep_masks, all_canvases, all_patch_pos, all_src_pos


def _clip_iframe_score_maps(
    score_maps: List[np.ndarray],
    bitcost_items: List[Dict[str, Any]],
    mode: str,
    percentile: float,
) -> tuple[List[np.ndarray], Optional[Dict[str, Any]]]:
    mode = str(mode).lower().strip()
    if mode in {"", "none"}:
        return score_maps, None
    if mode != "non_i_percentile":
        raise ValueError(f"unsupported iframe_score_clip_mode: {mode}")

    iframe_indices = [
        idx for idx, item in enumerate(bitcost_items)
        if str(item.get("pict_type", "")).upper() == "I"
    ]
    iframe_index_set = set(iframe_indices)
    non_iframe_scores = [
        np.asarray(score_maps[idx], dtype=np.float32).reshape(-1)
        for idx in range(len(score_maps))
        if idx not in iframe_index_set
    ]
    if not iframe_indices or not non_iframe_scores:
        return score_maps, {
            "mode": mode,
            "percentile": float(percentile),
            "iframe_count": int(len(iframe_indices)),
            "applied": False,
        }

    pct = float(np.clip(float(percentile), 0.0, 100.0))
    cap = float(np.percentile(np.concatenate(non_iframe_scores), pct))
    clipped: List[np.ndarray] = []
    changed_pixels = 0
    for idx, score in enumerate(score_maps):
        arr = np.asarray(score, dtype=np.float32)
        if idx in iframe_index_set:
            changed_pixels += int(np.count_nonzero(arr > cap))
            arr = np.minimum(arr, cap).astype(np.float32)
        clipped.append(arr)
    return clipped, {
        "mode": mode,
        "percentile": pct,
        "cap": cap,
        "iframe_count": int(len(iframe_indices)),
        "changed_pixels": int(changed_pixels),
        "applied": True,
    }


def _build_score_maps_from_signal_batch(
    bitcost_items: List[Dict[str, Any]],
    *,
    out_h: int,
    out_w: int,
    cfg: BitcostReadinessConfig,
    codec_name: str,
) -> Tuple[List[np.ndarray], Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """Build planning score maps without requiring any decoded RGB pixels."""

    score_maps = bitcost_items_to_score_maps(
        bitcost_items=bitcost_items,
        out_h=int(out_h),
        out_w=int(out_w),
        bitcost_grid=str(cfg.bitcost_grid),
        bitcost_pct=float(cfg.bitcost_pct),
        bitcost_log_scale=bool(cfg.bitcost_log_scale),
        codec_name=str(codec_name),
    )
    iframe_score_clip_debug: Optional[Dict[str, Any]] = None
    if str(cfg.iframe_score_clip_mode).lower().strip() != "none":
        score_maps, iframe_score_clip_debug = _clip_iframe_score_maps(
            score_maps=score_maps,
            bitcost_items=bitcost_items,
            mode=str(cfg.iframe_score_clip_mode),
            percentile=float(cfg.iframe_score_clip_percentile),
        )
    frame_score_norm_debug: Optional[Dict[str, Any]] = None
    if str(cfg.frame_score_norm_mode) == "frame_mean_floor":
        score_maps, frame_score_norm_debug = normalize_score_maps_frame_mean_floor(
            score_maps=score_maps,
            patch=int(cfg.patch),
            block_size=int(cfg.block_size),
            floor_ratio=float(cfg.frame_score_norm_floor_ratio),
            allow_boost=bool(cfg.frame_score_norm_allow_boost),
        )
    return score_maps, iframe_score_clip_debug, frame_score_norm_debug


def run_bitcost_readiness(config: BitcostReadinessConfig) -> PipelineResult:
    t_pipeline_start = time.perf_counter()
    timing: Dict[str, float] = {}
    decode_diagnostics: Dict[str, Any] = {}
    requirements_negotiation: Optional[Dict[str, Any]] = None
    decode_execution: Optional[PipelineDecodeExecution] = None
    native_build_id: Optional[str] = None
    signal_batch: Optional[CodecSignalBatch] = None
    pwindow_plan: Optional[SelectionPlan] = None
    pwindow_pixels_by_sample_index: Dict[int, np.ndarray] = {}
    required_pixel_refs: Tuple[FrameRef, ...] = ()

    def elapsed_since(start: float) -> float:
        return float(time.perf_counter() - start)

    def execution() -> PipelineDecodeExecution:
        if decode_execution is None:
            raise RuntimeError("decode execution was not resolved before dispatch")
        return decode_execution

    def timed_decode_frames() -> tuple[List[np.ndarray], float]:
        nonlocal decode_diagnostics
        t_inner = time.perf_counter()
        decode_mode = execution().frame_decode_mode
        if decode_mode != "sequential":
            if str(meta.codec_name) != "h264":
                if decode_mode == "sparse":
                    raise ValueError(
                        f"decode_mode=sparse only supports H.264, got {meta.codec_name or 'unknown'}"
                    )
                frames = decode_frames_bgr_ffmpeg(
                    str(cfg.video),
                    frame_ids,
                    meta=meta,
                    out_h=decode_out_h,
                    out_w=decode_out_w,
                )
                decode_diagnostics = {
                    "requested_mode": decode_mode,
                    "selected_mode": "sequential",
                    "reason": f"unsupported_codec:{meta.codec_name or 'unknown'}",
                    "substitution_contract": "established_sequential_backend",
                }
                return frames, elapsed_since(t_inner)
            cache_dir = (
                Path(cfg.decode_index_cache_dir)
                if str(cfg.decode_index_cache_dir)
                else out_dir / ".decode_index_cache"
            )
            index, index_diagnostics = load_or_build_packet_rap_index(
                Path(cfg.video),
                cache_dir / "packet_rap",
            )
            alignments, alignment_diagnostics = load_or_build_target_alignments(
                Path(cfg.video),
                index,
                frame_ids,
                cache_dir / "target_alignment",
            )
            plan = plan_h264_decode(
                index,
                alignments,
                mode=decode_mode,
                switch_margin=float(cfg.decode_sparse_switch_margin),
                seek_overhead_packets=float(cfg.decode_sparse_seek_overhead_packets),
                merge_gap_packets=int(cfg.decode_sparse_merge_gap_packets),
                source_width=int(meta.width),
                source_height=int(meta.height),
                source_duration_sec=float(meta.duration),
            )
            batch = decode_h264_pixels(
                Path(cfg.video),
                index,
                alignments,
                plan,
                out_h=int(decode_out_h or meta.height),
                out_w=int(decode_out_w or meta.width),
                source_h=int(meta.height),
                source_w=int(meta.width),
            )
            decode_diagnostics = dict(batch.diagnostics)
            decode_diagnostics["packet_rap_cache"] = index_diagnostics
            decode_diagnostics["target_alignment_cache"] = alignment_diagnostics
            decode_diagnostics["index_cache_dir"] = str(cache_dir)
            return list(batch.frames_bgr), elapsed_since(t_inner)
        frames = decode_frames_bgr_ffmpeg(
            str(cfg.video),
            frame_ids,
            meta=meta,
            out_h=decode_out_h,
            out_w=decode_out_w,
        )
        decode_diagnostics = {
            "requested_mode": "sequential",
            "selected_mode": "sequential",
            "reason": "established_sequential_backend",
            "substitution_contract": "legacy_nearest_or_last_compatibility",
        }
        return frames, elapsed_since(t_inner)

    def timed_fetch_bitcost(
        requested_frame_ids: Optional[List[int]] = None,
    ) -> tuple[Any, float]:
        t_inner = time.perf_counter()
        result = cv_reader_fetch_bitcost_result(
            str(cfg.video),
            [
                int(x)
                for x in (
                    frame_ids
                    if requested_frame_ids is None
                    else requested_frame_ids
                )
            ],
            bitcost_grid=str(cfg.bitcost_grid),
            parallel_segments=int(cfg.parallel_segments),
            threads_per_segment=int(cfg.threads_per_segment),
            segment_guard_frames=int(cfg.segment_guard_frames),
            decode_mode=(
                execution().cv_reader_decode_mode
                if str(cfg.decode_backend) == "cv_reader_pixels"
                else "sequential"
            ),
            decode_index_cache_dir=(
                str(cfg.decode_index_cache_dir)
                if str(cfg.decode_index_cache_dir)
                else str(out_dir / ".decode_index_cache")
            ),
            decode_sparse_switch_margin=float(cfg.decode_sparse_switch_margin),
            decode_sparse_seek_overhead_packets=float(
                cfg.decode_sparse_seek_overhead_packets
            ),
            decode_sparse_merge_gap_packets=int(cfg.decode_sparse_merge_gap_packets),
            source_width=int(meta.width),
            source_height=int(meta.height),
            source_duration_sec=float(meta.duration),
        )
        return result, elapsed_since(t_inner)

    def timed_fetch_bitcost_and_pixels(
        requested_frame_ids: Optional[List[int]] = None,
    ) -> tuple[Any, List[np.ndarray], float]:
        t_inner = time.perf_counter()
        requested = [
            int(x)
            for x in (
                frame_ids
                if requested_frame_ids is None
                else requested_frame_ids
            )
        ]
        result = cv_reader_fetch_bitcost_result(
            str(cfg.video), requested,
            bitcost_grid=str(cfg.bitcost_grid),
            export_pixels=1,
            export_mv=int(bool(cfg.save_motion_vectors)),
            out_w=int(prepared_w),
            out_h=int(prepared_h),
            parallel_segments=int(cfg.parallel_segments),
            threads_per_segment=int(cfg.threads_per_segment),
            segment_guard_frames=int(cfg.segment_guard_frames),
            decode_mode=execution().cv_reader_decode_mode,
            decode_index_cache_dir=(
                str(cfg.decode_index_cache_dir)
                if str(cfg.decode_index_cache_dir)
                else str(out_dir / ".decode_index_cache")
            ),
            decode_sparse_switch_margin=float(cfg.decode_sparse_switch_margin),
            decode_sparse_seek_overhead_packets=float(
                cfg.decode_sparse_seek_overhead_packets
            ),
            decode_sparse_merge_gap_packets=int(cfg.decode_sparse_merge_gap_packets),
            source_width=int(meta.width),
            source_height=int(meta.height),
            source_duration_sec=float(meta.duration),
        )
        items = list(result.items)
        frames = [it["pixels"] for it in items]
        return result, frames, elapsed_since(t_inner)

    cfg = config.normalized()
    ensure_dir(cfg.out_dir)
    out_dir = Path(cfg.out_dir)
    t0 = time.perf_counter()
    meta = (probe_video(cfg.video, count_frames=True)
            if cfg.probe_count_frames else probe_video(cfg.video))
    timing["probe_video"] = elapsed_since(t0)
    if int(meta.total_frames) <= 0 or int(meta.height) <= 0 or int(meta.width) <= 0:
        raise RuntimeError("cannot read video metadata with ffprobe")

    t0 = time.perf_counter()
    frame_ids, sampling_debug = sample_frames(meta, cfg)
    timing["sample_frames"] = elapsed_since(t0)
    keyframe_ids: List[int] = []
    if cfg.frame_sampling_mode == "all_frames" and bool(cfg.avoid_keyframes):
        sampling_debug["avoid_keyframes_note"] = "ignored for all_frames sampling"
    elif bool(cfg.avoid_keyframes):
        t0 = time.perf_counter()
        keyframe_ids = mp4_keyframe_frame_ids(str(cfg.video))
        if keyframe_ids is None:
            keyframe_ids = ffprobe_keyframe_frame_ids(str(cfg.video), fps=float(meta.fps), total_frames=int(meta.total_frames))
        frame_ids = _shift_frame_ids_off_keyframes(
            frame_ids=frame_ids,
            keyframe_ids=keyframe_ids,
            total_frames=int(meta.total_frames),
            offset=int(cfg.avoid_keyframe_offset),
        )
        frame_ids = _dedup_and_refill_frame_ids(
            frame_ids=frame_ids,
            total_frames=int(meta.total_frames),
            keyframe_ids=keyframe_ids,
        )
        sampling_debug["keyframes_found"] = int(len(keyframe_ids))
        sampling_debug["sampled_frames_after_keyframe_shift"] = int(len(frame_ids))
        timing["avoid_keyframes"] = elapsed_since(t0)

    t0 = time.perf_counter()
    resize_h_target, resize_w_target, pad_bottom_target, pad_right_target, prepared_h, prepared_w = resolve_prepared_frame_geometry(
        height=int(meta.height),
        width=int(meta.width),
        patch=int(cfg.patch),
        max_dim=int(cfg.max_dim),
        block_size=int(cfg.block_size),
        max_pixels=int(cfg.max_pixels),
        no_resize=bool(cfg.no_resize),
    )
    decode_out_h = int(prepared_h) if bool(cfg.ffmpeg_preprocess_frames) and not bool(cfg.no_resize) else None
    decode_out_w = int(prepared_w) if bool(cfg.ffmpeg_preprocess_frames) and not bool(cfg.no_resize) else None
    timing["resolve_frame_geometry"] = elapsed_since(t0)

    if bool(cfg.event_full_scan_sampling) and str(cfg.grouping_mode) == "event_sparse_gop":
        hb_full_scan = int(prepared_h) // int(cfg.patch)
        wb_full_scan = int(prepared_w) // int(cfg.patch)
        frame_ids, full_scan_debug, timing["event_full_scan_sampling"] = _sample_event_full_scan_from_bitcost(
            cfg=cfg,
            meta=meta,
            hb=int(hb_full_scan),
            wb=int(wb_full_scan),
        )
        sampling_debug["event_full_scan_sampling"] = full_scan_debug
        sampling_debug["sampled_frames"] = int(len(frame_ids))

    if str(cfg.grouping_mode) in {"pwindow", "adaptive_pwindow", "readiness"}:
        sampled_count_before_dedup = int(len(frame_ids))
        frame_ids = _dedup_frame_ids_preserve_order(frame_ids)
        sampling_debug["duplicate_frame_dedup_enabled"] = True
        sampling_debug["sampled_frames_before_dedup"] = sampled_count_before_dedup
        sampling_debug["duplicate_sample_frames_removed"] = int(sampled_count_before_dedup - len(frame_ids))
        sampling_debug["sampled_frames"] = int(len(frame_ids))

    t0 = time.perf_counter()
    declared_requirements = pipeline_strategy_requirements(cfg)
    capabilities = None
    if declared_requirements is not None and str(cfg.decode_backend) == "cv_reader_pixels":
        native_build_id = cv_reader_fast_build_id()
        if str(meta.codec_name).lower().strip() == "h264":
            capabilities = h264_cv_reader_capabilities(native_build_id)
        elif str(meta.codec_name).lower().strip() in {"hevc", "h265"}:
            capabilities = hevc_cv_reader_capabilities(native_build_id)
    requirements_negotiation = negotiate_pipeline_requirements(
        cfg,
        codec_name=str(meta.codec_name),
        frame_ids=frame_ids,
        total_frames=int(meta.total_frames),
        capabilities=capabilities,
    )
    decode_execution = resolve_pipeline_decode_execution(
        cfg,
        codec_name=str(meta.codec_name),
        negotiation=requirements_negotiation,
    )
    if requirements_negotiation is not None:
        requirements_negotiation = dict(requirements_negotiation)
        requirements_negotiation["execution"] = decode_execution.to_dict()
    timing["requirements_negotiation"] = elapsed_since(t0)

    use_cv_pixels = str(cfg.decode_backend) == "cv_reader_pixels"
    plan_first_pixels = bool(
        use_cv_pixels
        and bool(cfg.two_stage_pixels)
        and str(cfg.grouping_mode) in {"pwindow", "adaptive_pwindow"}
        and not bool(cfg.save_mask_video)
    )
    score_maps: Optional[List[np.ndarray]] = None
    iframe_score_clip_debug: Optional[Dict[str, Any]] = None
    frame_score_norm_debug: Optional[Dict[str, Any]] = None

    def as_signal_batch(result: Any) -> CodecSignalBatch:
        nonlocal native_build_id
        if native_build_id is None:
            native_build_id = cv_reader_fast_build_id()
        requested_refs = tuple(result.requested_refs)
        actual_refs = tuple(result.actual_refs)
        if not requested_refs or not actual_refs:
            requested_refs = tuple(
                FrameRef(frame_id_compat=int(frame_id), sample_index=int(index))
                for index, frame_id in enumerate(frame_ids)
            )
            actual_refs = tuple(requested_refs)
        return CodecSignalBatch.exact(
            backend="cv_reader_pixels",
            codec=str(meta.codec_name).lower().strip() or "unknown",
            build_id=str(native_build_id),
            requested_refs=requested_refs,
            actual_refs=actual_refs,
            items=result.items,
            diagnostics=dict(result.diagnostics),
        )

    t0 = time.perf_counter()
    if use_cv_pixels:
        if plan_first_pixels:
            signal_result, timing["bitcost_fetch_only"] = timed_fetch_bitcost()
            signal_batch = as_signal_batch(signal_result)
            bitcost_items = list(signal_batch.items)
            score_maps, iframe_score_clip_debug, frame_score_norm_debug = (
                _build_score_maps_from_signal_batch(
                    bitcost_items,
                    out_h=int(prepared_h),
                    out_w=int(prepared_w),
                    cfg=cfg,
                    codec_name=str(meta.codec_name),
                )
            )
            pwindow_plan = PWindowStrategy().build_plan(
                frame_ids=frame_ids,
                score_maps=score_maps,
                cfg=cfg,
                hb=int(prepared_h // int(cfg.patch)),
                wb=int(prepared_w // int(cfg.patch)),
            )
            required_pixel_refs = pwindow_plan.required_pixel_frames()
            required_frame_ids = [
                int(ref.frame_id_compat) for ref in required_pixel_refs
            ]
            pixel_result, frames_bgr, timing["pixel_fetch_selected"] = (
                timed_fetch_bitcost_and_pixels(required_frame_ids)
            )
            pixel_batch = as_signal_batch(pixel_result)
            if len(pixel_batch.items) != len(required_pixel_refs):
                raise RuntimeError(
                    "plan-first pixel fetch did not preserve required FrameRefs"
                )
            pwindow_pixels_by_sample_index = {
                int(ref.sample_index): frame
                for ref, frame in zip(required_pixel_refs, frames_bgr)
                if ref.sample_index is not None
            }
            timing["cv_reader_fetch_bitcost"] = timing["bitcost_fetch_only"] + timing["pixel_fetch_selected"]
            decode_diagnostics = dict(pixel_batch.diagnostics)
            decode_diagnostics["signal_batch"] = signal_batch.evidence_dict()
            decode_diagnostics["pixel_batch"] = pixel_batch.evidence_dict()
            decode_diagnostics["phase2_execution_order"] = [
                "signal",
                "plan",
                "deduplicate_required_pixel_refs",
                "decode",
                "materialize",
            ]
            decode_diagnostics["sampled_signal_frames"] = len(frame_ids)
            decode_diagnostics["required_pixel_frames"] = len(required_pixel_refs)
        elif bool(cfg.two_stage_pixels):
            signal_result, timing["bitcost_fetch_only"] = timed_fetch_bitcost()
            signal_batch = as_signal_batch(signal_result)
            bitcost_items = list(signal_batch.items)
            pixel_result, frames_bgr, timing["pixel_fetch_selected"] = (
                timed_fetch_bitcost_and_pixels()
            )
            pixel_batch = as_signal_batch(pixel_result)
            if len(pixel_batch.items) != len(bitcost_items):
                raise RuntimeError("two-stage pixel fetch did not preserve sampled frame alignment")
            timing["cv_reader_fetch_bitcost"] = timing["bitcost_fetch_only"] + timing["pixel_fetch_selected"]
            decode_diagnostics = dict(pixel_batch.diagnostics)
            decode_diagnostics["two_stage_bitcost_decode"] = dict(
                signal_batch.diagnostics
            )
        else:
            pixel_result, frames_bgr, timing["cv_reader_fetch_bitcost"] = (
                timed_fetch_bitcost_and_pixels()
            )
            signal_batch = as_signal_batch(pixel_result)
            bitcost_items = list(signal_batch.items)
            decode_diagnostics = dict(signal_batch.diagnostics)
            timing["bitcost_fetch_only"] = 0.0
            timing["pixel_fetch_selected"] = timing["cv_reader_fetch_bitcost"]
        timing["decode_frames"] = 0.0
        timing["decode_and_cv_reader_serial_wall"] = elapsed_since(t0)
    elif bool(cfg.parallel_decode_cv_reader):
        with ThreadPoolExecutor(max_workers=2) as executor:
            decode_future = executor.submit(timed_decode_frames)
            bitcost_future = executor.submit(timed_fetch_bitcost)
            frames_bgr, timing["decode_frames"] = decode_future.result()
            signal_result, timing["cv_reader_fetch_bitcost"] = bitcost_future.result()
            signal_batch = as_signal_batch(signal_result)
            bitcost_items = list(signal_batch.items)
        timing["decode_and_cv_reader_parallel_wall"] = elapsed_since(t0)
    else:
        frames_bgr, timing["decode_frames"] = timed_decode_frames()
        signal_result, timing["cv_reader_fetch_bitcost"] = timed_fetch_bitcost()
        signal_batch = as_signal_batch(signal_result)
        bitcost_items = list(signal_batch.items)
        timing["decode_and_cv_reader_serial_wall"] = elapsed_since(t0)
    if not plan_first_pixels and len(frames_bgr) != len(frame_ids):
        raise RuntimeError(f"decoded {len(frames_bgr)} frames, expected {len(frame_ids)}")

    t0 = time.perf_counter()
    frames_bgr, resize_h, resize_w, pad_bottom, pad_right = prepare_frames(
        frames_bgr,
        patch=int(cfg.patch),
        max_dim=int(cfg.max_dim),
        block_size=int(cfg.block_size),
        max_pixels=int(cfg.max_pixels),
        no_resize=bool(cfg.no_resize),
        target_resize_hw=(
            (int(resize_h_target), int(resize_w_target))
            if plan_first_pixels
            else None
        ),
    )
    if plan_first_pixels:
        pwindow_pixels_by_sample_index = {
            int(ref.sample_index): frame
            for ref, frame in zip(required_pixel_refs, frames_bgr)
            if ref.sample_index is not None
        }
    timing["prepare_frames"] = elapsed_since(t0)
    h1, w1 = frames_bgr[0].shape[:2]

    # Precompute good_mask for all frames to avoid repeated frame_is_bad checks in group loop
    t0 = time.perf_counter()
    if plan_first_pixels:
        all_good_masks: List[bool] = []
    else:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=8) as ex:
            all_good_masks = list(ex.map(lambda f: not frame_is_bad(f), frames_bgr))
    timing["precompute_good_masks"] = elapsed_since(t0)

    if len(bitcost_items) != len(frame_ids):
        raise RuntimeError(f"bitcost fetch mismatch: {len(bitcost_items)} vs {len(frame_ids)}")

    if score_maps is None:
        t0 = time.perf_counter()
        score_maps, iframe_score_clip_debug, frame_score_norm_debug = (
            _build_score_maps_from_signal_batch(
                bitcost_items,
                out_h=int(h1),
                out_w=int(w1),
                cfg=cfg,
                codec_name=str(meta.codec_name),
            )
        )
        timing["bitcost_to_score_maps"] = elapsed_since(t0)
    else:
        timing["bitcost_to_score_maps"] = 0.0
    timing["score_map"] = timing["bitcost_to_score_maps"]

    fps_safe = float(meta.fps) if float(meta.fps) > 0 else 1.0
    pixel_count = float(max(1, int(meta.width) * int(meta.height)))
    bits_per_frame = float(meta.bit_rate) / float(max(fps_safe, 1e-6)) if float(meta.bit_rate) > 0 else 0.0
    bits_per_pixel_per_frame = bits_per_frame / pixel_count if bits_per_frame > 0 else 0.0
    min_group_frames, max_group_frames, group_limit_debug = resolve_group_frame_limits(cfg)

    t0 = time.perf_counter()
    if str(cfg.frame_score_norm_mode) == "none" and str(cfg.iframe_score_clip_mode) == "none":
        block_scores_all = [
            bitcost_item_to_block_scores(
                item, hb=int(h1 // int(cfg.patch)), wb=int(w1 // int(cfg.patch)),
                block_size=int(cfg.block_size), grid=str(cfg.bitcost_grid),
                pct=float(cfg.bitcost_pct), log_scale=bool(cfg.bitcost_log_scale),
                codec_name=str(meta.codec_name), patch=int(cfg.patch),
            )
            for item in bitcost_items
        ]
    else:
        block_scores_all = precompute_frame_block_scores(
            score_maps, patch=int(cfg.patch), block_size=int(cfg.block_size),
        )
    timing["precompute_block_scores"] = elapsed_since(t0)

    readiness_threshold = float(cfg.readiness_sum_threshold)
    clamped_bpppf = float(bits_per_pixel_per_frame)
    readiness_norm_factor = 1.0
    adaptive_gop_debug: Optional[Dict[str, Any]] = None
    t0 = time.perf_counter()
    if str(cfg.grouping_mode) in {"pwindow", "adaptive_pwindow", "hybrid_pwindow", "event_sparse_gop"}:
        group_specs = []
    elif bool(cfg.adaptive_gop):
        group_specs, adaptive_gop_debug = _build_adaptive_gop_groups(
            frame_ids=frame_ids,
            score_maps=score_maps,
            min_group_frames=int(min_group_frames),
            max_group_frames=int(max_group_frames),
            gamma=float(cfg.adaptive_gop_gamma),
            percentile=float(cfg.adaptive_gop_percentile),
        )
        if int(cfg.target_canvas) > 0:
            target_groups = max(1, int(cfg.target_canvas) // max(1, int(cfg.images_per_group)))
            before_groups = int(len(group_specs))
            group_specs, merge_debug = _merge_adaptive_gop_groups_to_target(
                group_specs,
                target_groups=int(target_groups),
            )
            adaptive_gop_debug["target_canvas"] = int(cfg.target_canvas)
            adaptive_gop_debug["target_groups"] = int(target_groups)
            adaptive_gop_debug["groups_before_target_merge"] = int(before_groups)
            adaptive_gop_debug["groups_after_target_merge"] = int(len(group_specs))
            adaptive_gop_debug["target_merge"] = merge_debug
        if bool(cfg.verbose):
            print(
                f"adaptive_gop: groups={len(group_specs)} "
                f"threshold={float(adaptive_gop_debug.get('threshold', 0.0)):.4f} "
                f"splits={adaptive_gop_debug.get('split_points', [])}"
            )
    elif cfg.grouping_mode == "readiness":
        readiness_threshold, clamped_bpppf, readiness_norm_factor = _resolve_readiness_threshold(
            cfg=cfg,
            score_maps=score_maps,
            bits_per_pixel_per_frame=float(bits_per_pixel_per_frame),
            block_scores_all=block_scores_all,
        )
        group_specs = build_readiness_groups(
            frame_ids=frame_ids,
            score_maps=score_maps,
            cfg=cfg,
            readiness_sum_threshold=float(readiness_threshold),
            min_group_frames=int(min_group_frames),
            max_group_frames=int(max_group_frames),
            block_scores_all=block_scores_all,
        )
    else:
        group_specs = build_fixed_groups(frame_ids=frame_ids, group_size=int(cfg.group_size))
    timing["build_groups"] = elapsed_since(t0)

    all_group_meta: List[Dict[str, Any]] = []
    all_keep_patch_masks: List[np.ndarray] = []
    all_canvases: List[np.ndarray] = []
    all_patch_pos: List[np.ndarray] = []
    all_src_pos: List[np.ndarray] = []
    global_img_offset = 0
    event_sparse_lost_report: Optional[Dict[str, Any]] = None
    event_sparse_reconstruction_payload: Optional[Dict[str, Any]] = None

    t0 = time.perf_counter()
    group_processing_timings: List[Dict[str, Any]] = []
    if str(cfg.grouping_mode) in {"pwindow", "adaptive_pwindow"}:
        if pwindow_plan is not None:
            (
                all_group_meta,
                all_keep_patch_masks,
                all_canvases,
                all_patch_pos,
                all_src_pos,
            ) = materialize_pwindow_plan(
                plan=pwindow_plan,
                frame_ids=[int(x) for x in frame_ids],
                frames_bgr=pwindow_pixels_by_sample_index,
                patch=int(cfg.patch),
                block_size=int(cfg.block_size),
                hb=int(h1 // int(cfg.patch)),
                wb=int(w1 // int(cfg.patch)),
            )
        else:
            (
                all_group_meta,
                all_keep_patch_masks,
                all_canvases,
                all_patch_pos,
                all_src_pos,
            ) = _build_pwindow_outputs(
                frame_ids=[int(x) for x in frame_ids],
                frames_bgr=frames_bgr,
                score_maps=score_maps,
                cfg=cfg,
                hb=int(h1 // int(cfg.patch)),
                wb=int(w1 // int(cfg.patch)),
            )
        global_img_offset = 0
        for group_meta, patch_pos in zip(all_group_meta, all_patch_pos):
            patch_pos[:, 0] += int(global_img_offset)
            group_meta["global_img_offset"] = int(global_img_offset)
            global_img_offset += int(group_meta.get("num_canvases", 0))
    elif str(cfg.grouping_mode) == "hybrid_pwindow":
        (
            all_group_meta,
            all_keep_patch_masks,
            all_canvases,
            all_patch_pos,
            all_src_pos,
        ) = _build_hybrid_pwindow_outputs(
            frame_ids=[int(x) for x in frame_ids],
            frames_bgr=frames_bgr,
            score_maps=score_maps,
            cfg=cfg,
            hb=int(h1 // int(cfg.patch)),
            wb=int(w1 // int(cfg.patch)),
        )
        global_img_offset = 0
        for group_meta, patch_pos in zip(all_group_meta, all_patch_pos):
            patch_pos[:, 0] += int(global_img_offset)
            group_meta["global_img_offset"] = int(global_img_offset)
            global_img_offset += int(group_meta.get("num_canvases", 0))
    elif str(cfg.grouping_mode) == "event_sparse_gop":
        (
            all_group_meta,
            all_keep_patch_masks,
            all_canvases,
            all_patch_pos,
            all_src_pos,
            event_sparse_lost_report,
            event_sparse_reconstruction_payload,
        ) = build_event_sparse_gop_outputs(
            frame_ids=[int(x) for x in frame_ids],
            frames_bgr=frames_bgr,
            score_maps=score_maps,
            cfg=cfg,
            out_dir=out_dir,
            fps=float(meta.fps),
            total_frames=int(meta.total_frames),
            motion_vectors=[it.get("motion_vectors") for it in bitcost_items] if bool(cfg.save_motion_vectors) else None,
            source_hw=(int(meta.height), int(meta.width)),
        )
        global_img_offset = int(len(all_canvases))
        event_timing = dict((event_sparse_reconstruction_payload or {}).get("timing_sec") or {})
        timing["topk_select"] = float(event_timing.get("event_candidate_select", 0.0)) + float(event_timing.get("dense_pack_select", 0.0))
        timing["canvas_fill"] = float(event_timing.get("canvas_fill", 0.0))
        for group_meta in all_group_meta:
            group_meta["global_img_offset"] = int(group_meta.get("updates", [{}])[0].get("canvas_index", 0))
    else:
        for group_idx, spec in enumerate(group_specs):
            t_group_start = time.perf_counter()
            start = int(spec.start)
            end = int(spec.end)
            group_frame_ids = [int(x) for x in frame_ids[start:end]]
            if len(group_frame_ids) < 4:
                continue

            group_frames = list(frames_bgr[start:end])
            group_scores = list(score_maps[start:end])
            group_block_scores = list(block_scores_all[start:end])
            group_good_mask = all_good_masks[start:end]
            anchor_idx = 0
            anchor_strategy = "fixed_anchor"
            anchor_debug: Optional[Dict[str, Any]] = None
            if bool(cfg.adaptive_anchor):
                anchor_idx, anchor_debug = _select_adaptive_anchor(
                    group_scores=group_scores,
                    good_mask=[bool(x) for x in group_good_mask],
                    w_center=float(cfg.adaptive_anchor_w_center),
                    w_low_bc=float(cfg.adaptive_anchor_w_low_bc),
                )
                anchor_strategy = "adaptive_anchor"
                if bool(cfg.verbose):
                    print(
                        f"Group {group_idx}: frames={group_frame_ids} "
                        f"selected_anchor={int(group_frame_ids[int(anchor_idx)])} "
                        f"reason: center_rank={int(anchor_debug.get('center_rank', 0))} "
                        f"bitcost_rank={int(anchor_debug.get('bitcost_rank', 0))}"
                    )
            group_meta, keep_patch_mask, images_rgb, patch_pos, src_pos, _img_ptr = process_group_topk_2x2(
                group_idx=int(group_idx),
                group_frame_ids=group_frame_ids,
                group_frames_bgr=group_frames,
                group_scores=group_scores,
                images_per_group=int(cfg.images_per_group),
                patch=int(cfg.patch),
                block_size=int(cfg.block_size),
                group_block_scores=group_block_scores,
                good_mask=group_good_mask,
                anchor_idx=int(anchor_idx),
                anchor_strategy=str(anchor_strategy),
                event_aggregation=bool(cfg.event_aggregation),
                event_aggregation_bins=int(cfg.event_aggregation_bins),
                event_aggregation_min_blocks=int(cfg.event_aggregation_min_blocks),
                temporal_pack_order=bool(cfg.temporal_pack_order),
                build_keep_patch_mask=bool(cfg.save_mask_video or cfg.verbose),
            )
            if anchor_debug is not None:
                group_meta["anchor_debug"] = anchor_debug

            patch_pos_global = patch_pos.copy()
            patch_pos_global[:, 0] += int(global_img_offset)
            all_patch_pos.append(patch_pos_global)
            all_src_pos.append(src_pos)
            all_canvases.extend([img for img in images_rgb])
            all_keep_patch_masks.append(keep_patch_mask)

            group_meta["global_img_offset"] = int(global_img_offset)
            group_meta["num_canvases"] = int(images_rgb.shape[0])
            group_meta["group_start_idx"] = int(spec.start)
            group_meta["group_end_idx"] = int(spec.end)
            group_meta["group_frame_count"] = int(spec.frame_count)
            group_meta["group_stop_reason"] = str(spec.stop_reason)
            group_meta["group_readiness"] = spec.readiness
            all_group_meta.append(group_meta)
            global_img_offset += int(images_rgb.shape[0])
            group_processing_timings.append({
                "group_idx": int(group_idx), "sec": elapsed_since(t_group_start),
                "topk_select": float(group_meta.get("timing_sec", {}).get("topk_select", 0.0)),
                "canvas_fill": float(group_meta.get("timing_sec", {}).get("canvas_fill", 0.0)),
            })
    timing["process_groups_make_canvases"] = elapsed_since(t0)
    if str(cfg.grouping_mode) != "event_sparse_gop":
        timing["topk_select"] = float(sum(x.get("topk_select", 0.0) for x in group_processing_timings))
        timing["canvas_fill"] = float(sum(x.get("canvas_fill", 0.0) for x in group_processing_timings))

    if not all_canvases:
        raise RuntimeError("no canvases produced")

    t0 = time.perf_counter()
    images_rgb_all: Optional[np.ndarray] = None
    if str(cfg.grouping_mode) != "event_sparse_gop" or bool(cfg.event_sparse_dense_pack) or str(cfg.event_sparse_canvas_mode) != "compact_blocks":
        images_rgb_all = np.stack(all_canvases, axis=0).astype(np.uint8)
    timing["stack_canvases"] = elapsed_since(t0)

    t0 = time.perf_counter()
    if images_rgb_all is not None:
        canvas_files = save_canvases(images_rgb_all, str(out_dir), fmt=str(cfg.canvas_format), quality=95)
    else:
        canvas_files = []
        for canvas_i, canvas in enumerate(all_canvases):
            canvas_files.extend(
                save_canvases(np.expand_dims(canvas.astype(np.uint8), axis=0), str(out_dir), start_idx=int(canvas_i), fmt=str(cfg.canvas_format), quality=95)
            )
    timing["save_canvases"] = elapsed_since(t0)

    t0 = time.perf_counter()
    patch_position = np.concatenate(all_patch_pos, axis=0).astype(np.int32)
    src_patch_position_raw = np.concatenate(all_src_pos, axis=0).astype(np.int32)
    hb = int(h1 // int(cfg.patch))
    wb = int(w1 // int(cfg.patch))
    s_full = int(hb * wb)
    if str(cfg.grouping_mode) == "event_sparse_gop" and not bool(cfg.event_sparse_dense_pack) and str(cfg.event_sparse_canvas_mode) == "compact_blocks":
        src_patch_position = src_patch_position_raw.astype(np.int32)
    else:
        raster_idx = (
            patch_position[:, 0].astype(np.int64) * int(s_full)
            + patch_position[:, 1].astype(np.int64) * int(wb)
            + patch_position[:, 2].astype(np.int64)
        )
        fill_value = -1 if str(cfg.grouping_mode) == "event_sparse_gop" and not bool(cfg.event_sparse_dense_pack) else 0
        src_patch_position = np.full((int(max(1, len(all_canvases))) * int(s_full), 3), int(fill_value), dtype=np.int32)
        src_patch_position[raster_idx] = src_patch_position_raw
    np.save(str(out_dir / "src_patch_position.npy"), src_patch_position, allow_pickle=False)
    np.save(str(out_dir / "frame_ids.npy"), np.asarray(frame_ids, dtype=np.int32), allow_pickle=False)
    timing["save_numpy_outputs"] = elapsed_since(t0)
    timing["save_outputs"] = timing["save_canvases"] + timing["save_numpy_outputs"]
    if not use_cv_pixels:
        timing["bitcost_fetch_only"] = timing.get("cv_reader_fetch_bitcost", 0.0)
        timing["pixel_fetch_selected"] = timing.get("decode_frames", 0.0)

    sbs_video_path = None
    masked_video_path = None
    if bool(cfg.save_mask_video) and all_keep_patch_masks and str(cfg.grouping_mode) != "event_sparse_gop":
        t0 = time.perf_counter()
        keep_patch_mask_full = np.concatenate(all_keep_patch_masks, axis=0).astype(np.uint8)
        out_fps = float(cfg.video_fps) if float(cfg.video_fps) > 0 else float(cfg.sample_fps)
        sbs_frames: List[np.ndarray] = []
        masked_frames: List[np.ndarray] = []
        p = int(cfg.patch)
        for fr, keep_grid in zip(frames_bgr, keep_patch_mask_full):
            masked = np.zeros_like(fr)
            ys, xs = np.where(keep_grid > 0)
            for ph, pw in zip(ys.tolist(), xs.tolist()):
                y0 = int(ph) * p
                x0 = int(pw) * p
                masked[y0:y0 + p, x0:x0 + p, :] = fr[y0:y0 + p, x0:x0 + p, :]
            sbs_frames.append(np.concatenate([fr, masked], axis=1))
            masked_frames.append(masked)
        sbs_video_path = save_mask_video(out_dir / "sampled_masked_sbs.mp4", out_fps, sbs_frames)
        masked_video_path = save_mask_video(out_dir / "sampled_masked_only.mp4", out_fps, masked_frames)
        timing["save_mask_video"] = elapsed_since(t0)

    timing["total_before_meta_write"] = elapsed_since(t_pipeline_start)

    summary = {
        "video": str(cfg.video),
        "video_hash": sha1_8(str(cfg.video)),
        "codec_selector_version": 1,
        "config": cfg.to_dict(),
        "metadata": meta.to_dict(),
        "total_frames": int(meta.total_frames),
        "orig_hw": [int(meta.height), int(meta.width)],
        "processed_hw": [int(h1), int(w1)],
        "resize_hw": [int(resize_h), int(resize_w)],
        "padded_hw": [int(h1), int(w1)],
        "pad_bottom_right": [int(pad_bottom), int(pad_right)],
        "fps": float(meta.fps),
        "stream_hw": [int(meta.height), int(meta.width)],
        "video_bit_rate": float(meta.bit_rate),
        "bits_per_frame": float(bits_per_frame),
        "bits_per_pixel_per_frame": float(bits_per_pixel_per_frame),
        "bits_per_pixel_per_frame_clamped": float(clamped_bpppf),
        "sampled_frames": int(len(frame_ids)),
        "sampling_debug": sampling_debug,
        "avoid_keyframes": bool(cfg.avoid_keyframes),
        "avoid_keyframe_offset": int(cfg.avoid_keyframe_offset),
        "keyframes_found": int(len(keyframe_ids)),
        "grouping_mode": str(cfg.grouping_mode),
        "group_size": int(cfg.group_size),
        "target_canvas": int(cfg.target_canvas),
        "images_per_group": int(cfg.images_per_group),
        "readiness_sum_threshold_mode": str(cfg.readiness_sum_threshold_mode),
        "readiness_sum_threshold": float(readiness_threshold),
        "readiness_norm_sum_threshold": float(cfg.readiness_norm_sum_threshold),
        "readiness_threshold_norm_factor": float(readiness_norm_factor),
        "bpppf_clamp_min": float(cfg.bpppf_clamp_min),
        "bpppf_clamp_max": float(cfg.bpppf_clamp_max),
        "min_group_frames": int(min_group_frames),
        "max_group_frames": int(max_group_frames),
        "group_limit_debug": group_limit_debug,
        "readiness_coverage_bins": int(cfg.readiness_coverage_bins),
        "readiness_delta_ratio": float(cfg.readiness_delta_ratio),
        "save_mask_video": bool(cfg.save_mask_video),
        "verbose": bool(cfg.verbose),
        "adaptive_anchor": bool(cfg.adaptive_anchor),
        "adaptive_anchor_w_center": float(cfg.adaptive_anchor_w_center),
        "adaptive_anchor_w_low_bc": float(cfg.adaptive_anchor_w_low_bc),
        "adaptive_gop": bool(cfg.adaptive_gop),
        "adaptive_gop_gamma": float(cfg.adaptive_gop_gamma),
        "adaptive_gop_percentile": float(cfg.adaptive_gop_percentile),
        "adaptive_gop_debug": adaptive_gop_debug,
        "event_aggregation": bool(cfg.event_aggregation),
        "event_aggregation_bins": int(cfg.event_aggregation_bins),
        "event_aggregation_min_blocks": int(cfg.event_aggregation_min_blocks),
        "temporal_pack_order": bool(cfg.temporal_pack_order),
        "event_sparse_gop": event_sparse_lost_report,
        "save_reconstruction_payload": bool(cfg.save_reconstruction_payload),
        "reconstruction_payload": "reconstruction_payload.json" if event_sparse_reconstruction_payload is not None else None,
        "save_lost_info_report": bool(cfg.save_lost_info_report),
        "lost_info_report": "lost_info_report.json" if event_sparse_lost_report is not None and bool(cfg.save_lost_info_report) else None,
        "mask_video_sbs": str(Path(sbs_video_path).name) if sbs_video_path is not None else None,
        "mask_video_only": str(Path(masked_video_path).name) if masked_video_path is not None else None,
        "patch": int(cfg.patch),
        "block_size": int(cfg.block_size),
        "bitcost_grid": str(cfg.bitcost_grid),
        "codec_name": str(meta.codec_name),
        "bitcost_pct": float(cfg.bitcost_pct),
        "bitcost_log_scale": bool(cfg.bitcost_log_scale),
        "frame_score_norm_mode": str(cfg.frame_score_norm_mode),
        "frame_score_norm_debug": frame_score_norm_debug,
        "iframe_score_clip_mode": str(cfg.iframe_score_clip_mode),
        "iframe_score_clip_percentile": float(cfg.iframe_score_clip_percentile),
        "iframe_score_clip_debug": iframe_score_clip_debug,
        "score_source": "bitcost",
        "decode_backend": str(cfg.decode_backend),
        "decode_mode": str(cfg.decode_mode),
        "requirements_negotiation": requirements_negotiation,
        "codec_signal_batch": (
            None if signal_batch is None else signal_batch.evidence_dict()
        ),
        "decode_diagnostics": decode_diagnostics,
        "two_stage_pixels": bool(cfg.two_stage_pixels),
        "plan_first_pixels": bool(plan_first_pixels),
        "required_pixel_frame_count": int(len(required_pixel_refs)),
        "hb_wb": [int(hb), int(wb)],
        "S_full": int(s_full),
        "seq_len": int(len(frame_ids)),
        "num_groups": int(len(all_group_meta)),
        "tail_frames": int(len(frame_ids) % int(cfg.group_size)) if cfg.grouping_mode == "fixed" else 0,
        "group_specs": [spec.to_dict() if isinstance(spec, GroupSpec) else dict(spec) for spec in group_specs],
        "total_images": int(images_rgb_all.shape[0]) if images_rgb_all is not None else int(len(all_canvases)),
        "total_patches": int(patch_position.shape[0]),
        "canvas_files": canvas_files,
        "jpg_files": canvas_files,
        "out_dir": str(out_dir),
        "src_patch_position_sorted_by_t": True,
        "canvas_pixels_sorted_by_t": True,
        "groups": all_group_meta,
        "timing_sec": timing,
        "group_processing_timing_sec": group_processing_timings,
    }
    summary = _jsonable(summary)
    meta_path = out_dir / "meta.json"
    t0 = time.perf_counter()
    timing["total"] = elapsed_since(t_pipeline_start)
    timing["write_meta_json"] = 0.0
    summary["timing_sec"] = _jsonable(timing)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    timing["write_meta_json"] = elapsed_since(t0)
    summary["timing_sec"] = _jsonable(timing)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(
        "[timing] "
        f"total={timing.get('total', 0.0):.3f}s "
        f"cv_reader={timing.get('cv_reader_fetch_bitcost', 0.0):.3f}s "
        f"decode={timing.get('decode_frames', 0.0):.3f}s "
        f"canvas_build={timing.get('process_groups_make_canvases', 0.0):.3f}s "
        f"canvas_save={timing.get('save_canvases', 0.0):.3f}s"
    )

    return PipelineResult(
        out_dir=str(out_dir),
        meta_path=str(meta_path),
        canvas_files=canvas_files,
        summary=summary,
    )
