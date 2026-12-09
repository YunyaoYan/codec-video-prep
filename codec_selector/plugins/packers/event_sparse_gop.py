#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Event sparse GOP grouping and packing."""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from dataclasses import replace

import json
import time
import numpy as np

from codec_selector.core.config import BitcostReadinessConfig
from codec_selector.codec_patch_gop.patch_utils import block_to_patches, extract_patch_bgr
from codec_selector.codec_patch_gop.scoring import score_map_to_patch_scores
from codec_selector.plugins.packers.dense_event_canvas_packer import pack_event_sparse_candidates
from codec_selector.plugins.packers.rdo_event_canvas_packer import pack_rdo_event_candidates

try:
    import orjson  # type: ignore
except Exception:  # pragma: no cover - optional speed dependency
    orjson = None


def _dump_json_file(path: Path, obj: Any, *, indent: bool = False) -> None:
    if orjson is not None:
        option = orjson.OPT_INDENT_2 if bool(indent) else 0
        path.write_bytes(orjson.dumps(obj, option=option))
        return
    with open(path, "w", encoding="utf-8") as f:
        if indent:
            json.dump(obj, f, ensure_ascii=False, indent=2)
        else:
            json.dump(obj, f, ensure_ascii=False, separators=(",", ":"))


def _bbox(ph: int, pw: int, p: int) -> List[int]:
    y0 = int(ph) * int(p)
    x0 = int(pw) * int(p)
    return [int(x0), int(y0), int(x0 + p), int(y0 + p)]


def _dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    r = int(max(0, radius))
    if r <= 0 or not bool(mask.any()):
        return mask
    out = mask.copy()
    ys, xs = np.where(mask)
    hb, wb = mask.shape[:2]
    for y, x in zip(ys.tolist(), xs.tolist()):
        y0 = max(0, int(y) - r)
        y1 = min(hb, int(y) + r + 1)
        x0 = max(0, int(x) - r)
        x1 = min(wb, int(x) + r + 1)
        out[y0:y1, x0:x1] = True
    return out


def _top_patch_mask(scores: np.ndarray, keep_n: int, dilate_radius: int) -> np.ndarray:
    flat = np.asarray(scores, dtype=np.float32).reshape(-1)
    n = int(min(max(0, keep_n), flat.size))
    mask = np.zeros(flat.shape, dtype=bool)
    if n > 0:
        if n < flat.size:
            idx = np.argpartition(-flat, kth=n - 1)[:n]
        else:
            idx = np.arange(flat.size)
        mask[idx] = True
    return _dilate(mask.reshape(scores.shape), int(dilate_radius))


def _block_scores_from_patch_scores(scores: np.ndarray, block_size: int) -> np.ndarray:
    b = int(max(1, int(block_size)))
    hb, wb = scores.shape[:2]
    if hb % b != 0 or wb % b != 0:
        raise RuntimeError(f"event_sparse_gop grid not divisible by block_size={b}: hb={hb} wb={wb}")
    return scores.reshape(hb // b, b, wb // b, b).mean(axis=(1, 3)).astype(np.float32)


def _select_block_order(scores: np.ndarray, keep_n: int, block_size: int, dilate_radius: int) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
    b = int(max(1, int(block_size)))
    hb, wb = scores.shape[:2]
    seed_mask = _top_patch_mask(scores, keep_n=keep_n, dilate_radius=int(dilate_radius))
    block_scores = _block_scores_from_patch_scores(scores, block_size=b)
    bh_n, bw_n = block_scores.shape[:2]
    block_mask = seed_mask.reshape(bh_n, b, bw_n, b).any(axis=(1, 3))
    if not bool(block_mask.any()) and keep_n > 0:
        flat_idx = int(np.argmax(block_scores.reshape(-1)))
        block_mask[flat_idx // bw_n, flat_idx % bw_n] = True
    ys, xs = np.where(block_mask)
    order = np.argsort(-block_scores[ys, xs]) if ys.size else np.zeros((0,), dtype=np.int64)
    blocks = [(int(ys[j]), int(xs[j])) for j in order.tolist()]
    patch_mask = np.repeat(np.repeat(block_mask, b, axis=0), b, axis=1)
    return patch_mask, blocks


def _compact_block_canvas_shape(num_blocks: int, full_block_h: int, full_block_w: int) -> Tuple[int, int]:
    n = int(max(1, int(num_blocks)))
    aspect = float(max(1, int(full_block_w))) / float(max(1, int(full_block_h)))
    cols = int(max(1, round((float(n) * aspect) ** 0.5)))
    cols = int(min(max(1, int(full_block_w)), max(1, cols)))
    rows = int((n + cols - 1) // cols)
    while rows > int(full_block_h) and cols < int(full_block_w):
        cols += 1
        rows = int((n + cols - 1) // cols)
    rows = int(max(1, min(int(full_block_h), rows)))
    cols = int(max(1, min(int(full_block_w), cols)))
    return rows, cols


def _select_budgeted_anchors(
    frame_ids: List[int],
    frame_scores: np.ndarray,
    high_ratios: np.ndarray,
    cfg: BitcostReadinessConfig,
    fps: float,
    scene_cut_threshold: float,
) -> Tuple[Dict[int, Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Select anchors before any P-update packing.

    The boolean flag is the compatibility gate: with it disabled (the default),
    all budget modes preserve the old seconds-based behavior.  Explicit legacy
    mode also always preserves that behavior.
    """
    n = len(frame_ids)
    if n <= 0:
        return {}, [], {"num_anchors_before_budget": 0, "num_anchors_after_budget": 0}
    mode = str(cfg.event_anchor_budget_mode)
    use_sampled = bool(cfg.event_use_sampled_gap_anchor) and mode != "legacy_sec_gap"
    use_budget = use_sampled and mode == "sampled_gap_budget"
    fps_safe = float(fps) if float(fps) > 0 else 1.0
    min_sampled = int(cfg.event_min_anchor_gap_sampled)
    anchors: Dict[int, Dict[str, Any]] = {
        0: {"sample_index": 0, "frame_idx": int(frame_ids[0]), "reason": "first_frame", "score": float(frame_scores[0])}
    }
    last = 0
    for i in range(1, n):
        sampled_gap = int(i - last)
        elapsed = float(frame_ids[i] - frame_ids[last]) / fps_safe
        normal_gap_ok = sampled_gap >= min_sampled if use_sampled else elapsed >= float(cfg.event_min_anchor_gap_sec)
        is_scene = bool(float(frame_scores[i]) >= float(scene_cut_threshold) and normal_gap_ok)
        is_global = bool(float(high_ratios[i]) >= float(cfg.event_global_change_patch_ratio) and normal_gap_ok)
        forced = (
            sampled_gap >= int(cfg.event_max_anchor_gap_sampled)
            if use_sampled
            else elapsed >= float(cfg.event_max_anchor_gap_sec)
        )
        if use_sampled:
            # Preserve semantic reasons when a scene/global event happens on
            # the same sampled frame as the mechanical gap boundary.
            reason = "scene_cut" if is_scene else "global_change" if is_global else "sampled_gap" if forced else ""
        else:
            # Exact legacy ordering: seconds gap won before semantic triggers.
            reason = "max_anchor_gap" if forced else "scene_cut" if is_scene else "global_change" if is_global else ""
        if reason:
            anchors[i] = {
                "sample_index": int(i), "frame_idx": int(frame_ids[i]),
                "reason": reason, "score": float(frame_scores[i]),
            }
            last = i

    before = [dict(x) for x in anchors.values()]
    pruned: List[Dict[str, Any]] = []
    if use_budget and len(anchors) < int(cfg.event_anchor_min_count):
        target = min(n, int(cfg.event_anchor_target_count))
        # Empty temporal bins get their highest-bitcost frame first.  Repeated
        # passes fill toward target while retaining sampled-index separation.
        edges = np.linspace(0, n, target + 1, dtype=np.int32)
        candidates: List[Tuple[float, int]] = []
        for bin_i in range(target):
            lo, hi = int(edges[bin_i]), int(edges[bin_i + 1])
            if hi <= lo or any(lo <= idx < hi for idx in anchors):
                continue
            bin_candidates = [idx for idx in range(lo, hi) if idx not in anchors]
            if bin_candidates:
                best = max(bin_candidates, key=lambda idx: (float(frame_scores[idx]), -abs(idx - (lo + hi - 1) / 2.0)))
                distance = min(abs(best - old) for old in anchors) if anchors else n
                candidates.append((float(distance) * (1.0 + max(0.0, float(frame_scores[best]))), int(best)))
        for _, idx in sorted(candidates, reverse=True):
            if len(anchors) >= target:
                break
            anchors[idx] = {
                "sample_index": int(idx), "frame_idx": int(frame_ids[idx]),
                "reason": "budget_fill", "score": float(frame_scores[idx]),
            }

    if use_budget and len(anchors) > int(cfg.event_anchor_max_count):
        max_count = int(cfg.event_anchor_max_count)
        reason_priority = {"first_frame": 4, "scene_cut": 3, "global_change": 3, "budget_fill": 2, "sampled_gap": 1, "max_anchor_gap": 1}
        selected: Dict[int, Dict[str, Any]] = {0: anchors[0]}
        # Keep the strongest semantic anchor of each class before pruning the
        # mostly mechanical gap anchors.
        for protected_reason in ("scene_cut", "global_change"):
            candidates = [idx for idx, item in anchors.items() if item["reason"] == protected_reason]
            if candidates and len(selected) < max_count:
                idx = max(candidates, key=lambda x: float(anchors[x]["score"]))
                selected[idx] = anchors[idx]
        # Greedy temporal NMS: priority and score choose candidates; distance
        # breaks ties so coverage remains broad instead of clustering at peaks.
        remaining = [idx for idx in anchors if idx != 0]
        while remaining and len(selected) < max_count:
            def rank(idx: int) -> Tuple[float, float, float, int]:
                item = anchors[idx]
                distance = min(abs(idx - kept) for kept in selected)
                return (float(reason_priority.get(str(item["reason"]), 0)), float(distance), float(item["score"]), -idx)
            chosen = max(remaining, key=rank)
            selected[chosen] = anchors[chosen]
            remaining.remove(chosen)
        for idx in remaining:
            item = dict(anchors[idx])
            item["status"] = "pruned"
            pruned.append(item)
        anchors = selected

    anchors = dict(sorted(anchors.items()))
    for item in anchors.values():
        item["status"] = "kept"
    return anchors, pruned, {
        "strategy": mode if use_sampled else "legacy_sec_gap",
        "sampled_gap_enabled": bool(use_sampled),
        "budget_correction_enabled": bool(use_budget),
        "num_anchors_before_budget": int(len(before)),
        "num_anchors_after_budget": int(len(anchors)),
        "anchors_before_budget": before,
    }


def _apply_rdo_anchor_canvas_quota(
    anchors: Dict[int, Dict[str, Any]],
    requested_count: int,
) -> Tuple[Dict[int, Dict[str, Any]], List[Dict[str, Any]]]:
    """Keep an ordered, event-prioritized anchor schedule for strict GOP RDO.

    The initial event-anchor pass deliberately creates a broader candidate pool.
    This second pass converts it to the exact I-frame budget that will be
    materialized, always preserving frame zero and spreading equal-priority
    events across time.
    """
    requested_count = max(0, int(requested_count))
    if requested_count <= 0 or len(anchors) <= requested_count:
        return dict(anchors), []
    first_index = min(anchors)
    kept: Dict[int, Dict[str, Any]] = {int(first_index): anchors[int(first_index)]}
    priority = {
        "first_frame": 4,
        "scene_cut": 3,
        "global_change": 2,
        "budget_fill": 1,
        "sampled_gap": 0,
        "max_anchor_gap": 0,
    }
    remaining = [int(idx) for idx in anchors if int(idx) != int(first_index)]
    while remaining and len(kept) < requested_count:
        def rank(index: int) -> Tuple[int, int, float, int]:
            item = anchors[index]
            distance = min(abs(int(index) - int(old)) for old in kept)
            return (
                int(priority.get(str(item.get("reason", "")), 0)),
                int(distance),
                float(item.get("score", 0.0)),
                -int(index),
            )
        selected = max(remaining, key=rank)
        kept[selected] = anchors[selected]
        remaining.remove(selected)
    pruned = []
    for index in remaining:
        item = dict(anchors[index])
        item["status"] = "pruned_rdo_anchor_quota"
        pruned.append(item)
    return dict(sorted(kept.items())), pruned


def _adaptive_canvas_budget(
    frame_sums: np.ndarray,
    high_ratios: np.ndarray,
    duration_sec: float,
    scene_cut_threshold: float,
    patches_per_canvas: int,
    cfg: BitcostReadinessConfig,
) -> Dict[str, Any]:
    """Estimate an RDO-like canvas budget from cheap, already-computed signals."""
    n = max(1, int(frame_sums.size))
    positive = frame_sums[frame_sums > 0]
    robust_high = float(np.percentile(positive, 95.0)) if positive.size else 0.0
    mean_frame_bitcost = float(frame_sums.sum()) / float(n)
    normalized_total_bitcost = mean_frame_bitcost / float(max(robust_high, 1e-6))
    normalized_total_bitcost = float(min(2.0, max(0.0, normalized_total_bitcost)))
    scene_cut_density = float(np.count_nonzero(frame_sums >= scene_cut_threshold)) / float(n) if frame_sums.size else 0.0
    global_change_density = float(np.count_nonzero(high_ratios >= float(cfg.event_global_change_patch_ratio))) / float(n)
    high_patch_density = float(np.mean(high_ratios)) if high_ratios.size else 0.0

    # Bitcost is the primary signal. Event densities act as bounded multipliers,
    # making two videos with similar total cost distinguishable by burstiness.
    complexity_score = normalized_total_bitcost * (
        1.0 + scene_cut_density + global_change_density + high_patch_density
    )
    complexity_score = float(min(2.0, max(0.0, complexity_score)))
    duration_factor = float(
        (max(0.0, float(duration_sec)) / float(cfg.event_canvas_ref_duration_sec))
        ** float(cfg.event_canvas_duration_power)
    )
    raw_target = int(round(
        float(cfg.event_canvas_base_count)
        * duration_factor
        * (1.0 + float(cfg.event_canvas_complexity_alpha) * complexity_score)
    ))
    configured_target = int(min(cfg.event_canvas_max_count, max(cfg.event_canvas_min_count, raw_target)))
    unique_candidate_patches = int(frame_sums.size) * max(0, int(patches_per_canvas))
    unique_candidate_canvas_cap = int(np.ceil(
        float(unique_candidate_patches) / float(max(1, int(patches_per_canvas)))
    ))
    target = int(min(configured_target, unique_candidate_canvas_cap))

    user_anchor_cap = int(cfg.event_anchor_max_count)
    anchor_min = min(user_anchor_cap, int(round(target * 0.25)))
    anchor_target = min(user_anchor_cap, int(round(target * 0.40)))
    anchor_max = min(user_anchor_cap, int(round(target * 0.60)))
    anchor_min = max(1, anchor_min)
    anchor_target = max(anchor_min, anchor_target)
    anchor_max = max(anchor_target, anchor_max)
    return {
        "adaptive_target_canvas": target,
        "adaptive_target_canvas_before_unique_cap": configured_target,
        "unique_candidate_patches": unique_candidate_patches,
        "patches_per_canvas": int(patches_per_canvas),
        "unique_candidate_canvas_cap": unique_candidate_canvas_cap,
        "duration_factor": duration_factor,
        "complexity_score": complexity_score,
        "normalized_total_bitcost": normalized_total_bitcost,
        "scene_cut_density": scene_cut_density,
        "global_change_density": global_change_density,
        "high_patch_density": high_patch_density,
        "adaptive_anchor_min": anchor_min,
        "adaptive_anchor_target": anchor_target,
        "adaptive_anchor_max": anchor_max,
    }


def _dense_candidate_frame_indices(
    frame_ids: List[int],
    allow_duplicates: bool,
) -> List[int]:
    if allow_duplicates:
        return list(range(len(frame_ids)))
    indices: List[int] = []
    seen = set()
    for index, frame_id in enumerate(frame_ids):
        fid = int(frame_id)
        if fid in seen:
            continue
        seen.add(fid)
        indices.append(int(index))
    return indices


def build_event_sparse_gop_outputs(
    frame_ids: List[int],
    frames_bgr: List[np.ndarray],
    score_maps: List[np.ndarray],
    cfg: BitcostReadinessConfig,
    fps: float,
    out_dir: Path,
    total_frames: int = 0,
    motion_vectors: Optional[List[Optional[np.ndarray]]] = None,
    source_hw: Optional[Tuple[int, int]] = None,
) -> Tuple[List[Dict[str, Any]], List[np.ndarray], List[np.ndarray], List[np.ndarray], List[np.ndarray], Dict[str, Any], Dict[str, Any]]:
    p = int(cfg.patch)
    b = int(max(1, int(cfg.block_size)))
    h1, w1 = frames_bgr[0].shape[:2]
    hb, wb = int(h1 // p), int(w1 // p)
    if hb % b != 0 or wb % b != 0:
        raise RuntimeError(f"event_sparse_gop grid not divisible by block_size={b}: hb={hb} wb={wb}")
    s_full = int(hb * wb)
    full_block_h = int(hb // b)
    full_block_w = int(wb // b)
    canvas_mode = str(cfg.event_sparse_canvas_mode)
    fps_safe = float(fps) if float(fps) > 0 else 1.0
    dense_fast_path = (
        bool(cfg.event_sparse_dense_pack)
        and not bool(cfg.save_reconstruction_payload)
        and not bool(cfg.save_mask_video)
    )

    patch_scores = [score_map_to_patch_scores(s, patch=p).astype(np.float32) for s in score_maps]
    frame_sums = np.asarray([float(x.sum()) for x in patch_scores], dtype=np.float64)
    total_bitcost_sum = float(frame_sums.sum())
    scene_cut_threshold = float(np.percentile(frame_sums, float(cfg.event_scene_cut_percentile))) if frame_sums.size else 0.0
    all_patch_scores = np.concatenate([x.reshape(-1) for x in patch_scores]) if patch_scores else np.zeros((0,), dtype=np.float32)
    high_patch_threshold = float(np.percentile(all_patch_scores, 95.0)) if all_patch_scores.size else 0.0
    high_ratios = np.asarray([
        float((scores >= high_patch_threshold).sum()) / float(max(1, s_full))
        for scores in patch_scores
    ], dtype=np.float64)
    duration_sec = (
        float(total_frames) / fps_safe if int(total_frames) > 0
        else float(frame_ids[-1] - frame_ids[0]) / fps_safe if len(frame_ids) > 1 else 0.0
    )
    adaptive_debug: Optional[Dict[str, Any]] = None
    effective_cfg = cfg
    effective_target_canvas = int(cfg.target_canvas)
    if bool(cfg.event_adaptive_canvas_budget):
        adaptive_debug = _adaptive_canvas_budget(
            frame_sums, high_ratios, duration_sec, scene_cut_threshold, s_full, cfg,
        )
        effective_target_canvas = int(adaptive_debug["adaptive_target_canvas"])
        effective_cfg = replace(
            cfg,
            event_anchor_min_count=int(adaptive_debug["adaptive_anchor_min"]),
            event_anchor_target_count=int(adaptive_debug["adaptive_anchor_target"]),
            event_anchor_max_count=int(adaptive_debug["adaptive_anchor_max"]),
        )
    if bool(cfg.event_rdo_pack):
        effective_target_canvas = int(cfg.event_rdo_global_max_canvas)
    requested_rdo_anchor_canvas_count = int(cfg.event_rdo_anchor_canvas_count)
    if requested_rdo_anchor_canvas_count <= 0 and float(cfg.event_rdo_anchor_canvas_ratio) > 0.0:
        requested_rdo_anchor_canvas_count = int(np.ceil(
            float(cfg.event_rdo_global_max_canvas) * float(cfg.event_rdo_anchor_canvas_ratio)
        ))
    requested_rdo_anchor_canvas_count = min(
        int(cfg.event_rdo_global_max_canvas), max(0, requested_rdo_anchor_canvas_count)
    )
    selected_anchors, pruned_anchors, anchor_stats = _select_budgeted_anchors(
        frame_ids=frame_ids,
        frame_scores=frame_sums,
        high_ratios=high_ratios,
        cfg=effective_cfg,
        fps=fps_safe,
        scene_cut_threshold=scene_cut_threshold,
    )
    rdo_anchor_quota_pruned: List[Dict[str, Any]] = []
    strict_rdo_gop_order = bool(
        cfg.event_rdo_pack
        and str(cfg.event_rdo_temporal_order) == "strict_gop"
        and requested_rdo_anchor_canvas_count > 0
    )
    if strict_rdo_gop_order:
        selected_anchors, rdo_anchor_quota_pruned = _apply_rdo_anchor_canvas_quota(
            selected_anchors, requested_rdo_anchor_canvas_count,
        )
        pruned_anchors.extend(rdo_anchor_quota_pruned)

    all_canvases: List[np.ndarray] = []
    all_patch_pos: List[np.ndarray] = []
    all_src_pos: List[np.ndarray] = []
    all_keep_masks: List[np.ndarray] = []
    groups: List[Dict[str, Any]] = []
    patch_records: List[Dict[str, Any]] = []
    frame_report: Dict[str, Dict[str, Any]] = {}
    recon_groups: List[Dict[str, Any]] = []
    recon_anchor_arrays: List[np.ndarray] = []
    recon_patch_arrays: List[np.ndarray] = []
    recon_patch_meta: List[Dict[str, Any]] = []

    group_id = -1
    anchor_id = -1
    last_anchor_i = -1
    cur_group: Dict[str, Any] = {}
    cur_recon_group: Dict[str, Any] = {}
    num_sparse = 0
    num_skipped = 0
    selected_bitcost_sum = 0.0
    selected_patch_count_total = 0
    reservoir_patch_count_total = 0
    reservoir_bitcost_sum = 0.0
    virtual_canvas_count = 0
    t_select_start = time.perf_counter()

    def start_anchor(i: int, reason: str) -> None:
        nonlocal group_id, anchor_id, last_anchor_i, cur_group, cur_recon_group
        nonlocal selected_bitcost_sum, selected_patch_count_total, virtual_canvas_count
        if cur_group:
            groups.append(cur_group)
            recon_groups.append(cur_recon_group)
        group_id += 1
        anchor_id += 1
        last_anchor_i = int(i)
        canvas_idx = int(virtual_canvas_count)
        virtual_canvas_count += 1
        fid = int(frame_ids[i])
        rgb = None
        if not dense_fast_path:
            rgb = frames_bgr[i][:, :, ::-1].copy()
            all_canvases.append(rgb)
            pos = np.zeros((s_full, 3), dtype=np.int32)
            src = np.zeros((s_full, 3), dtype=np.int32)
            k = 0
            for ph in range(hb):
                for pw in range(wb):
                    pos[k] = [canvas_idx, ph, pw]
                    src[k] = [fid, ph, pw]
                    k += 1
            all_patch_pos.append(pos)
            all_src_pos.append(src)
            keep = np.zeros((1, hb, wb), dtype=np.uint8)
            keep[0, :, :] = 1
            all_keep_masks.append(keep)
        anchor_score = float(patch_scores[i].sum())
        selected_bitcost_sum += anchor_score
        selected_patch_count_total += s_full
        rec = {
            "frame_idx": fid,
            "canvas_bbox": [0, 0, int(w1), int(h1)],
            "type": "anchor",
            "anchor_id": int(anchor_id),
            "group_id": int(group_id),
            "canvas_index": int(canvas_idx),
            "score": anchor_score,
            "reason": str(reason),
        }
        patch_records.append(rec)
        cur_group = {
            "group_idx": int(group_id),
            "group_id": int(group_id),
            "anchor_id": int(anchor_id),
            "anchor_frame_id": fid,
            "anchor_sample_index": int(i),
            "frame_ids": [fid],
            "updates": [rec],
            "num_canvases": 1,
            "num_sparse_p_updates": 0,
            "num_skipped_frames": 0,
            "selected_bitcost_sum": anchor_score,
            "total_bitcost_sum": anchor_score,
            "stop_reason": str(reason),
        }
        cur_recon_group = {"group_id": int(group_id), "anchor_id": int(anchor_id), "frames": [{"frame_idx": fid, "type": "anchor"}]}
        if rgb is not None:
            recon_anchor_arrays.append(rgb)
        frame_report[str(fid)] = {
            "total_bitcost": float(anchor_score),
            "selected_bitcost": float(anchor_score),
            "selected_patch_count": int(s_full),
            "selected_patch_ratio": 1.0,
            "retained_bitcost_ratio": 1.0,
            "type": "anchor",
        }

    for i, fid in enumerate([int(x) for x in frame_ids]):
        anchor = selected_anchors.get(i)
        if anchor is not None:
            start_anchor(i, str(anchor["reason"]))
            continue
        high_ratio = float(high_ratios[i])
        cur_group["frame_ids"].append(fid)
        cur_group["total_bitcost_sum"] += float(frame_sums[i])
        if high_ratio < float(cfg.event_p_skip_patch_ratio):
            num_skipped += 1
            cur_group["num_skipped_frames"] += 1
            if not dense_fast_path:
                all_keep_masks.append(np.zeros((1, hb, wb), dtype=np.uint8))
            frame_report[str(fid)] = {
                "total_bitcost": float(frame_sums[i]),
                "selected_bitcost": 0.0,
                "selected_patch_count": 0,
                "selected_patch_ratio": 0.0,
                "retained_bitcost_ratio": 0.0,
                "type": "skip",
            }
            cur_recon_group["frames"].append({"frame_idx": fid, "type": "skip"})
            continue

        span = max(1e-6, float(cfg.event_global_change_patch_ratio) - float(cfg.event_p_skip_patch_ratio))
        alpha = min(1.0, max(0.0, (high_ratio - float(cfg.event_p_skip_patch_ratio)) / span))
        keep_n = int(round(float(cfg.event_p_keep_min_patches) + alpha * float(cfg.event_p_keep_max_patches - cfg.event_p_keep_min_patches)))
        mask, selected_blocks = _select_block_order(
            patch_scores[i],
            keep_n=keep_n,
            block_size=b,
            dilate_radius=int(cfg.event_p_dilate_radius),
        )
        reservoir_records: List[Dict[str, Any]] = []
        if bool(cfg.event_p_reservoir_enable):
            reservoir_n = min(
                int(cfg.event_p_reservoir_max_patches),
                int(round(float(keep_n) * float(cfg.event_p_reservoir_multiplier))),
            )
            reservoir_block_n = max(0, int(reservoir_n) // int(b * b))
            if reservoir_block_n > 0:
                block_scores = _block_scores_from_patch_scores(patch_scores[i], block_size=b)
                core_block_set = {(int(y), int(x)) for y, x in selected_blocks}
                core_threshold = min(
                    (float(block_scores[y, x]) for y, x in core_block_set),
                    default=float(block_scores.max()) if block_scores.size else 0.0,
                )
                min_reservoir_score = core_threshold * float(cfg.event_p_reservoir_min_score_ratio)
                remaining_blocks = [
                    (float(block_scores[bh, bw]), int(bh), int(bw))
                    for bh in range(block_scores.shape[0])
                    for bw in range(block_scores.shape[1])
                    if (int(bh), int(bw)) not in core_block_set
                    and float(block_scores[bh, bw]) >= min_reservoir_score
                ]
                remaining_blocks.sort(reverse=True)
                for reservoir_block_index, (_, src_bh, src_bw) in enumerate(remaining_blocks[:reservoir_block_n]):
                    for src_ph, src_pw in block_to_patches(src_bh, src_bw, block_size=b):
                        reservoir_records.append({
                            "frame_idx": fid,
                            "group_id": int(group_id),
                            "anchor_id": int(anchor_id),
                            "source_bbox": _bbox(int(src_ph), int(src_pw), p),
                            "score": float(patch_scores[i][int(src_ph), int(src_pw)]),
                            "type": "p_reservoir",
                            "reservoir_block_index": int(reservoir_block_index),
                            "source_block": [int(src_bh), int(src_bw)],
                            "block_size": int(b),
                        })
        canvas_idx = int(virtual_canvas_count)
        if canvas_mode == "compact_blocks":
            compact_block_h, compact_block_w = _compact_block_canvas_shape(len(selected_blocks), full_block_h, full_block_w)
        else:
            compact_block_h, compact_block_w = full_block_h, full_block_w
        canvas_hb = int(compact_block_h * b)
        canvas_wb = int(compact_block_w * b)
        canvas_h = int(canvas_hb * p)
        canvas_w = int(canvas_wb * p)
        canvas = None if dense_fast_path else np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)
        pos_rows: List[List[int]] = []
        src_rows: List[List[int]] = []
        update_records: List[Dict[str, Any]] = []
        patch_rgb_rows: List[np.ndarray] = []
        patch_index = 0
        blocks_per_row = int(compact_block_w)
        max_blocks = int(compact_block_h * compact_block_w)
        for block_index, (src_bh, src_bw) in enumerate(selected_blocks[:max_blocks]):
            dst_bh = int(block_index // blocks_per_row)
            dst_bw = int(block_index % blocks_per_row)
            for local_index, (src_ph, src_pw) in enumerate(block_to_patches(src_bh, src_bw, block_size=b)):
                dst_ph = int(dst_bh * b + (local_index // b))
                dst_pw = int(dst_bw * b + (local_index % b))
                patch_rgb = None
                if canvas is not None:
                    patch_rgb = extract_patch_bgr(frames_bgr[i], int(src_ph), int(src_pw), patch=p)
                    y0, x0 = dst_ph * p, dst_pw * p
                    canvas[y0:y0 + p, x0:x0 + p, :] = patch_rgb
                    pos_rows.append([canvas_idx, dst_ph, dst_pw])
                    src_rows.append([fid, int(src_ph), int(src_pw)])
                rec = {
                    "frame_idx": fid,
                    "source_bbox": _bbox(int(src_ph), int(src_pw), p),
                    "canvas_bbox": _bbox(int(dst_ph), int(dst_pw), p),
                    "score": float(patch_scores[i][int(src_ph), int(src_pw)]),
                    "anchor_id": int(anchor_id),
                    "group_id": int(group_id),
                    "patch_index": int(patch_index),
                    "block_index": int(block_index),
                    "source_block": [int(src_bh), int(src_bw)],
                    "canvas_block": [int(dst_bh), int(dst_bw)],
                    "block_size": int(b),
                    "type": "p_patch",
                    "canvas_index": int(canvas_idx),
                }
                update_records.append(rec)
                if patch_rgb is not None:
                    patch_rgb_rows.append(patch_rgb)
                patch_index += 1
        if not update_records:
            num_skipped += 1
            cur_group["num_skipped_frames"] += 1
            frame_report[str(fid)] = {
                "total_bitcost": float(frame_sums[i]),
                "selected_bitcost": 0.0,
                "selected_patch_count": 0,
                "selected_patch_ratio": 0.0,
                "retained_bitcost_ratio": 0.0,
                "type": "skip",
            }
            cur_recon_group["frames"].append({"frame_idx": fid, "type": "skip"})
            continue
        virtual_canvas_count += 1
        if canvas is not None:
            all_canvases.append(canvas)
            all_patch_pos.append(np.asarray(pos_rows, dtype=np.int32))
            all_src_pos.append(np.asarray(src_rows, dtype=np.int32))
            keep = np.zeros((1, hb, wb), dtype=np.uint8)
            keep[0, :, :] = mask.astype(np.uint8)
            all_keep_masks.append(keep)
        patch_records.extend(update_records)
        patch_records.extend(reservoir_records)
        reservoir_patch_count_total += len(reservoir_records)
        reservoir_bitcost_sum += float(sum(float(x["score"]) for x in reservoir_records))
        if patch_rgb_rows:
            recon_patch_arrays.extend(patch_rgb_rows)
        recon_patch_meta.extend(update_records)
        num_sparse += 1
        selected = float(patch_scores[i][mask].sum())
        selected_bitcost_sum += selected
        selected_patch_count_total += len(update_records)
        retained = selected / float(max(float(frame_sums[i]), 1e-6))
        update_summary = {
            "frame_idx": fid,
            "type": "p_update",
            "total_bitcost": float(frame_sums[i]),
            "selected_bitcost": float(selected),
            "anchor_id": int(anchor_id),
            "group_id": int(group_id),
            "canvas_index": int(canvas_idx),
            "selected_patch_count": int(len(update_records)),
            "selected_block_count": int(len(selected_blocks)),
            "canvas_patch_grid": [int(canvas_hb), int(canvas_wb)],
            "canvas_hw": [int(canvas_h), int(canvas_w)],
            "canvas_mode": str(canvas_mode),
            "selected_patch_ratio": float(len(update_records)) / float(max(1, s_full)),
            "retained_bitcost_ratio": float(retained),
            "global_change_patch_ratio": float(high_ratio),
        }
        cur_group["updates"].append(update_summary)
        cur_group["num_canvases"] += 1
        cur_group["num_sparse_p_updates"] += 1
        cur_group["selected_bitcost_sum"] += selected
        frame_report[str(fid)] = {k: v for k, v in update_summary.items() if k not in {"anchor_id", "group_id", "canvas_index"}}
        cur_recon_group["frames"].append(update_summary)

    if cur_group:
        groups.append(cur_group)
        recon_groups.append(cur_recon_group)
    select_sec = float(time.perf_counter() - t_select_start)

    for g in groups:
        g["retained_bitcost_ratio"] = float(g["selected_bitcost_sum"]) / float(max(float(g["total_bitcost_sum"]), 1e-6))

    dense_stats: Optional[Dict[str, Any]] = None
    dense_debug: List[Dict[str, Any]] = []
    dense_manifest: List[Dict[str, Any]] = []
    rdo_selection_plan_file: Optional[str] = None
    dense_candidate_build_sec = 0.0
    rdo_plan_build_sec = 0.0
    rdo_plan_materialize_sec = 0.0
    if bool(cfg.event_sparse_dense_pack):
        t_dense_pack_start = time.perf_counter()
        frame_to_group: Dict[int, int] = {}
        anchor_frames = set()
        for g in groups:
            anchor_frames.add(int(g["anchor_frame_id"]))
            for group_fid in g["frame_ids"]:
                frame_to_group[int(group_fid)] = int(g["group_id"])
        core_keys = {
            (int(rec["frame_idx"]), int(rec["source_bbox"][1] // p), int(rec["source_bbox"][0] // p))
            for rec in patch_records if rec.get("type") == "p_patch"
        }
        reservoir_keys = {
            (int(rec["frame_idx"]), int(rec["source_bbox"][1] // p), int(rec["source_bbox"][0] // p))
            for rec in patch_records if rec.get("type") == "p_reservoir"
        }
        sample_budget = effective_target_canvas if effective_target_canvas > 0 else int(len(all_canvases))
        dense_canvas_budget = (
            int(cfg.event_rdo_global_max_canvas)
            if bool(cfg.event_rdo_pack)
            else int(sample_budget)
        )
        # uniform_count can contain the same source frame multiple times when
        # num_sampled_frames exceeds the video length.  Do not let those
        # duplicate sample occurrences compete in patch selection unless the
        # requested number of dense canvases itself exceeds the video length.
        # The packers can still reuse real patches as filler when coverage is
        # exhausted, so this only removes redundant candidates from selection.
        video_frame_count = int(total_frames) if int(total_frames) > 0 else len(set(map(int, frame_ids)))
        allow_duplicate_sample_frames = dense_canvas_budget > video_frame_count
        dense_frame_indices = _dense_candidate_frame_indices(
            frame_ids,
            allow_duplicates=allow_duplicate_sample_frames,
        )

        t_dense_candidates_start = time.perf_counter()
        dense_candidates: List[Dict[str, Any]] = []
        frame_index_by_id: Dict[int, int] = {}
        dense_append = dense_candidates.append
        raster_coordinates = tuple(
            (int(ph), int(pw))
            for ph in range(hb)
            for pw in range(wb)
        )
        for frame_i in dense_frame_indices:
            fid = int(frame_ids[frame_i])
            frame_index_by_id.setdefault(fid, int(frame_i))
            is_anchor = fid in anchor_frames
            group_id = int(frame_to_group.get(fid, -1))
            event_score = float(frame_sums[frame_i] / max(1, s_full))
            frame_patch_scores = patch_scores[frame_i]
            for ph, pw in raster_coordinates:
                key = (fid, ph, pw)
                is_core = bool(is_anchor or key in core_keys)
                unit_type = (
                    "anchor" if is_anchor
                    else "p_core" if is_core
                    else "p_reservoir" if key in reservoir_keys
                    else "filler"
                )
                dense_append({
                    "frame_id": fid, "y": ph, "x": pw,
                    "grid_h": int(hb), "grid_w": int(wb),
                    "group_id": group_id,
                    "score": float(frame_patch_scores[ph, pw]),
                    "event_score": event_score,
                    "is_anchor": bool(is_anchor),
                    "is_core": is_core,
                    "unit_type": unit_type,
                    "frame_index": int(frame_i),
                })
        dense_candidate_build_sec = float(time.perf_counter() - t_dense_candidates_start)
        if bool(cfg.event_rdo_pack):
            from codec_selector.strategies.rdo_event_sparse_gop import (
                RdoEventSparseGopStrategy,
                materialize_rdo_event_plan,
            )

            strategy = RdoEventSparseGopStrategy(packer=pack_rdo_event_candidates)
            t_rdo_plan_build_start = time.perf_counter()
            selection_plan = strategy.build_plan(
                dense_candidates, canvas_shape=(hb, wb), block_size=int(b),
                global_max_canvas=int(cfg.event_rdo_global_max_canvas),
                max_canvas_per_group=int(cfg.event_rdo_max_canvas_per_group),
                anchor_canvas_count=int(requested_rdo_anchor_canvas_count),
                strict_group_order=bool(strict_rdo_gop_order),
                layout_order=str(cfg.event_rdo_layout_order),
                lambda_threshold=float(cfg.event_rdo_lambda_threshold),
                objective=str(cfg.event_rdo_objective),
                # This builder created dense_candidates above from scalar
                # codec metadata; avoid rescanning every candidate here.
                # Direct strategy callers keep the defensive validation.
                validate_metadata_only=False,
                candidates_dense_raster=True,
            )
            rdo_plan_build_sec = float(time.perf_counter() - t_rdo_plan_build_start)
            t_rdo_plan_materialize_start = time.perf_counter()
            packed, dense_stats = materialize_rdo_event_plan(selection_plan)
            rdo_plan_materialize_sec = float(time.perf_counter() - t_rdo_plan_materialize_start)
            if bool(cfg.event_sparse_dense_debug):
                rdo_selection_plan_file = "rdo_event_selection_plan.json"
                _dump_json_file(out_dir / rdo_selection_plan_file, selection_plan.to_dict())
            rdo_selected_units = dense_stats.pop("selected_units")
            _dump_json_file(out_dir / "rdo_selected_units.json", {"units": rdo_selected_units})
            dense_stats["rdo_selected_bitcost_ratio"] = float(dense_stats["rdo_selected_bitcost"]) / float(max(total_bitcost_sum, 1e-6))
        else:
            packed, dense_stats = pack_event_sparse_candidates(
                dense_candidates, sample_budget=sample_budget, canvas_shape=(hb, wb),
                min_core_open_ratio=float(cfg.min_core_open_ratio),
                context_dilation_radius=int(cfg.context_dilation_radius),
                residual_open_ratio=float(cfg.residual_open_ratio),
                replace_filler_with_residual=bool(cfg.replace_filler_with_residual),
                filler_policy=tuple(str(cfg.filler_policy).split(",")),
                block_size=int(b),
                min_anchor_canvas_ratio=float(getattr(cfg, "dense_min_anchor_canvas_ratio", 0.0)),
            )
        dense_stats["duplicate_sample_frames_allowed"] = bool(allow_duplicate_sample_frames)
        dense_stats["dense_candidate_sample_count"] = int(len(dense_frame_indices))
        dense_stats["dense_candidate_duplicate_samples_skipped"] = int(len(frame_ids) - len(dense_frame_indices))
        packed_keys = {
            (int(item["frame_id"]), int(item["y"]), int(item["x"]))
            for canvas in packed for item, _ in canvas["slots"]
        }
        if bool(cfg.event_rdo_pack):
            retained_dense_bitcost = float(dense_stats["rdo_selected_bitcost"])
        else:
            retained_dense_bitcost = sum(
                float(patch_scores[frame_index_by_id[fid]][ph, pw])
                for fid, ph, pw in packed_keys
            )
        dense_stats["retained_bitcost_ratio"] = float(retained_dense_bitcost) / float(max(total_bitcost_sum, 1e-6))
        dense_select_sec = float(time.perf_counter() - t_dense_pack_start)
        t_canvas_fill_start = time.perf_counter()
        all_canvases, all_patch_pos, all_src_pos = [], [], []
        for canvas_idx, packed_canvas in enumerate(packed):
            slots = packed_canvas["slots"]
            canvas = np.empty((h1, w1, 3), dtype=np.uint8)
            positions_arr = np.empty((len(slots), 3), dtype=np.int32)
            sources_arr = np.empty((len(slots), 3), dtype=np.int32)
            source_fids = []
            role_counts = {"core": 0, "context": 0, "rdo_core": 0, "filler": 0}
            anchor_fast_copy = (
                packed_canvas["canvas_type"] == "anchor"
                and len(slots) == s_full
                and all(int(item["frame_id"]) == int(slots[0][0]["frame_id"]) for item, _ in slots)
            )
            if anchor_fast_copy:
                anchor_fid = int(slots[0][0]["frame_id"])
                source_i = int(slots[0][0].get("frame_index", frame_index_by_id[anchor_fid]))
                canvas[:, :, :] = frames_bgr[source_i][:, :, ::-1]
            for slot_idx, (item, role) in enumerate(slots):
                dst_y, dst_x = divmod(slot_idx, wb)
                if not anchor_fast_copy:
                    patch_rgb = item.get("rgb")
                    if patch_rgb is None:
                        source_i = int(item.get("frame_index", frame_index_by_id[int(item["frame_id"])]))
                        patch_rgb = extract_patch_bgr(frames_bgr[source_i], int(item["y"]), int(item["x"]), patch=p)
                    canvas[dst_y*p:(dst_y+1)*p, dst_x*p:(dst_x+1)*p] = patch_rgb
                positions_arr[slot_idx] = [int(canvas_idx), int(dst_y), int(dst_x)]
                sources_arr[slot_idx] = [int(item["frame_id"]), int(item["y"]), int(item["x"])]
                source_fids.append(int(item["frame_id"]))
                role_counts[role] += 1
                dense_manifest.append({
                    "canvas_id": int(canvas_idx), "canvas_type": packed_canvas["canvas_type"],
                    "slot_index": int(slot_idx), "slot_idx": int(slot_idx), "role": str(role),
                    "dst_y": int(dst_y), "dst_x": int(dst_x),
                    "frame_id": int(item["frame_id"]),
                    "source_y": int(item["y"]), "source_x": int(item["x"]),
                    "is_anchor": bool(item.get("is_anchor", False)),
                    "is_core": bool(item.get("is_core", False)),
                    "unit_type": str(item.get("unit_type", "filler" if role == "filler" else "p_core")),
                    "group_id": int(item.get("group_id", -1)),
                    "score": float(item.get("score", 0.0)),
                })
            all_canvases.append(canvas)
            all_patch_pos.append(positions_arr)
            all_src_pos.append(sources_arr)
            dense_debug.append({
                "canvas_id": int(canvas_idx), "canvas_type": packed_canvas["canvas_type"],
                "core_ratio": (role_counts["core"] + role_counts["rdo_core"]) / s_full,
                "context_ratio": role_counts["context"] / s_full,
                "filler_ratio": role_counts["filler"] / s_full,
                "score": float(packed_canvas["score"]),
                "source_frame_range": [min(source_fids), max(source_fids)],
            })
        if bool(cfg.event_sparse_dense_debug):
            _dump_json_file(out_dir / "dense_event_canvas_debug.json", dense_debug, indent=True)
        _dump_json_file(
            out_dir / "dense_event_slot_manifest.json",
            {"patch": int(p), "grid_hw": [int(hb), int(wb)], "slots": dense_manifest},
        )
        if bool(cfg.event_rdo_pack):
            _dump_json_file(
                out_dir / "rdo_event_slot_manifest.json",
                {"patch": int(p), "grid_hw": [int(hb), int(wb)], "slots": dense_manifest},
            )
        canvas_fill_sec = float(time.perf_counter() - t_canvas_fill_start)
    else:
        dense_select_sec = 0.0
        canvas_fill_sec = 0.0

    reason_names = ("first_frame", "scene_cut", "global_change", "sampled_gap", "max_anchor_gap", "budget_fill")
    anchor_reason_counts: Dict[str, int] = {reason: 0 for reason in reason_names}
    for item in selected_anchors.values():
        reason = str(item["reason"])
        anchor_reason_counts[reason] = anchor_reason_counts.get(reason, 0) + 1
    pruned_anchor_reason_counts: Dict[str, int] = {reason: 0 for reason in reason_names}
    for item in pruned_anchors:
        reason = str(item["reason"])
        pruned_anchor_reason_counts[reason] = pruned_anchor_reason_counts.get(reason, 0) + 1
    num_anchors = int(len(selected_anchors))
    num_sampled = int(len(frame_ids))
    target_canvas = int(effective_target_canvas)
    p_patch_counts = [int(x.get("selected_patch_count", 0)) for x in frame_report.values() if x.get("type") == "p_update"]
    if adaptive_debug is not None:
        adaptive_debug.update({
            "actual_canvas_count": int(len(all_canvases)),
            "core_retention_ratio": float((dense_stats or {}).get("core_retention_ratio", 1.0)),
            "retained_bitcost_ratio": float((dense_stats or {}).get(
                "retained_bitcost_ratio",
                selected_bitcost_sum / float(max(total_bitcost_sum, 1e-6)),
            )),
        })
    anchor_summary = {
        "video_id": str(Path(str(cfg.video)).stem),
        "duration_sec": float(duration_sec),
        "num_sampled_frames": num_sampled,
        "target_canvas": target_canvas,
        "num_anchors_before_budget": int(anchor_stats["num_anchors_before_budget"]),
        "num_anchors_after_budget": num_anchors,
        "num_p_updates": int(num_sparse),
        "anchor_sample_ratio": float(num_anchors) / float(max(1, num_sampled)),
        "anchor_canvas_ratio": float(num_anchors) / float(max(1, target_canvas)),
        "p_update_canvas_ratio": float(num_sparse) / float(max(1, target_canvas)),
        "avg_sampled_frames_per_anchor": float(num_sampled) / float(max(1, num_anchors)),
        "anchor_reason_counts": anchor_reason_counts,
        "pruned_anchor_counts_by_reason": pruned_anchor_reason_counts,
        "avg_p_patches_per_update": float(np.mean(p_patch_counts)) if p_patch_counts else 0.0,
        "skipped_p_frame_count": int(num_skipped),
        "final_canvas_count": int(len(all_canvases)),
        "anchor_strategy": str(anchor_stats["strategy"]),
        "adaptive_canvas_budget": adaptive_debug,
    }
    lost = {
        "total_frames": int(total_frames) if int(total_frames) > 0 else int(len(frame_ids)),
        "sampled_frames": int(len(frame_ids)),
        "num_anchors": num_anchors,
        "num_sparse_p_updates": int(num_sparse),
        "num_skipped_frames": int(num_skipped),
        "selected_patch_area_ratio": float(selected_patch_count_total) / float(max(1, len(frame_ids) * s_full)),
        "retained_bitcost_ratio": float(selected_bitcost_sum) / float(max(total_bitcost_sum, 1e-6)),
        "lost_bitcost_ratio": float(1.0 - (selected_bitcost_sum / float(max(total_bitcost_sum, 1e-6)))),
        "per_group": [
            {"group_id": int(g["group_id"]), "retained_bitcost_ratio": float(g["retained_bitcost_ratio"])}
            for g in groups
        ],
        "per_frame": frame_report,
        "anchor_summary": anchor_summary,
        "anchor_reason_counts": anchor_reason_counts,
        "pruned_anchor_counts_by_reason": pruned_anchor_reason_counts,
        "pruned_anchors": pruned_anchors,
    }
    if dense_stats is not None:
        lost.update(dense_stats)
    if bool(cfg.save_lost_info_report):
        _dump_json_file(out_dir / "lost_info_report.json", lost)

    recon = {
        "anchors": [{"anchor_id": i, "frame_idx": int(groups[i]["anchor_frame_id"])} for i in range(len(groups))],
        "patches": recon_patch_meta,
        "groups": recon_groups,
    }
    if bool(cfg.save_reconstruction_payload):
        mv_arrays: List[np.ndarray] = []
        mv_offsets = [0]
        for mv in motion_vectors or []:
            arr = np.asarray(mv, dtype=np.int32).reshape(-1, 8) if mv is not None else np.zeros((0, 8), dtype=np.int32)
            mv_arrays.append(arr)
            mv_offsets.append(mv_offsets[-1] + len(arr))
        recon["motion_vectors"] = {
            "available": bool(motion_vectors is not None),
            "source_hw": list(source_hw) if source_hw is not None else [int(h1), int(w1)],
            "fields": ["src_x", "src_y", "dst_x", "dst_y", "motion_x", "motion_y", "width", "height"],
        }
        np.savez_compressed(
            str(out_dir / "reconstruction_payload.npz"),
            anchors_rgb=np.stack(recon_anchor_arrays, axis=0).astype(np.uint8) if recon_anchor_arrays else np.zeros((0, h1, w1, 3), dtype=np.uint8),
            p_patches_rgb=np.stack(recon_patch_arrays, axis=0).astype(np.uint8) if recon_patch_arrays else np.zeros((0, p, p, 3), dtype=np.uint8),
            motion_vectors=np.concatenate(mv_arrays, axis=0) if mv_arrays else np.zeros((0, 8), dtype=np.int32),
            motion_vector_offsets=np.asarray(mv_offsets, dtype=np.int64),
        )
        _dump_json_file(out_dir / "reconstruction_payload.json", recon, indent=True)

    event_meta = {
        "mode": "event_sparse_gop",
        "canvas_mode": str(canvas_mode),
        "dense_pack": bool(cfg.event_sparse_dense_pack),
        "rdo_pack": bool(cfg.event_rdo_pack),
        "rdo_anchor_canvas_request": int(requested_rdo_anchor_canvas_count),
        "rdo_temporal_order": str(cfg.event_rdo_temporal_order),
        "rdo_layout_order": str(cfg.event_rdo_layout_order),
        "dense_pack_stats": dense_stats,
        "dense_canvas_debug": dense_debug,
        "adaptive_canvas_budget": adaptive_debug,
        "dense_slot_manifest": "dense_event_slot_manifest.json" if bool(cfg.event_sparse_dense_pack) else None,
        "rdo_slot_manifest": "rdo_event_slot_manifest.json" if bool(cfg.event_rdo_pack) else None,
        "rdo_selected_units": "rdo_selected_units.json" if bool(cfg.event_rdo_pack) else None,
        "rdo_selection_plan": rdo_selection_plan_file,
        "timing_sec": {
            "event_candidate_select": float(select_sec),
            "dense_candidate_build": float(dense_candidate_build_sec),
            "rdo_plan_build": float(rdo_plan_build_sec),
            "rdo_plan_materialize": float(rdo_plan_materialize_sec),
            "dense_pack_select": float(dense_select_sec),
            "canvas_fill": float(canvas_fill_sec),
        },
        "scene_cut_threshold": float(scene_cut_threshold),
        "high_patch_threshold": float(high_patch_threshold),
        "anchor_selection": {
            **anchor_stats,
            "kept_anchors": list(selected_anchors.values()),
            "pruned_anchors": pruned_anchors,
            "summary": anchor_summary,
        },
        "patch": int(p),
        "grid_hw": [int(hb), int(wb)],
        "num_patch_records": int(len(patch_records)),
        "reservoir": {
            "enabled": bool(cfg.event_p_reservoir_enable),
            "multiplier": float(cfg.event_p_reservoir_multiplier),
            "max_patches_per_frame": int(cfg.event_p_reservoir_max_patches),
            "min_score_ratio": float(cfg.event_p_reservoir_min_score_ratio),
            "num_patches": int(reservoir_patch_count_total),
            "bitcost_sum": float(reservoir_bitcost_sum),
        },
        "groups": groups,
        "patch_records": patch_records,
        "lost_info_report": "lost_info_report.json" if bool(cfg.save_lost_info_report) else None,
        "reconstruction_payload_json": "reconstruction_payload.json" if bool(cfg.save_reconstruction_payload) else None,
        "reconstruction_payload_npz": "reconstruction_payload.npz" if bool(cfg.save_reconstruction_payload) else None,
    }
    _dump_json_file(out_dir / "event_sparse_metadata.json", event_meta)

    return groups, all_keep_masks, all_canvases, all_patch_pos, all_src_pos, lost, {
        "scene_cut_threshold": scene_cut_threshold,
        "high_patch_threshold": high_patch_threshold,
        "patch_records": patch_records,
        "metadata": "event_sparse_metadata.json",
        "reconstruction_payload": recon if bool(cfg.save_reconstruction_payload) else None,
        "timing_sec": event_meta["timing_sec"],
    }
