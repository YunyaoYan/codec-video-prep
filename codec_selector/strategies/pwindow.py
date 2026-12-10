"""PWindow metadata planning and pixel materialization."""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np

from codec_selector.codec_patch_gop.patch_utils import (
    block_to_patches,
    extract_patch_bgr,
    iter_blocks_in_raster,
    pack_patches_to_canvases,
)
from codec_selector.codec_patch_gop.scoring import score_map_to_patch_scores
from codec_selector.planning.selection_plan import (
    CanvasPlan,
    FrameRef,
    PatchRef,
    SelectionGroupPlan,
    SelectionPlan,
)
from codec_selector.strategies.base import StrategyRequirements


def _block_scores_from_score(
    score: np.ndarray,
    patch: int,
    block_size: int,
    agg: str,
) -> np.ndarray:
    p = int(patch)
    b = int(block_size)
    patch_scores = score_map_to_patch_scores(np.asarray(score, dtype=np.float32), patch=p)
    hb, wb = patch_scores.shape[:2]
    if hb % b != 0 or wb % b != 0:
        raise RuntimeError(f"pwindow grid not divisible by block_size={b}: hb={hb} wb={wb}")
    blocks = patch_scores.reshape(hb // b, b, wb // b, b)
    if str(agg) == "mean":
        reduced = blocks.mean(axis=(1, 3))
    else:
        reduced = blocks.max(axis=(1, 3))
    return reduced.astype(np.float32)


def _normalize_scores(scores: Sequence[np.ndarray], low: float, high: float) -> List[np.ndarray]:
    if not scores:
        return []
    values = np.concatenate([np.asarray(score, dtype=np.float32).reshape(-1) for score in scores])
    values = values[np.isfinite(values)]
    if values.size == 0:
        return [np.zeros_like(np.asarray(score, dtype=np.float32)) for score in scores]
    lo = float(np.percentile(values, float(low)))
    hi = float(np.percentile(values, float(high)))
    denom = max(hi - lo, 1e-6)
    return [
        np.clip((np.asarray(score, dtype=np.float32) - lo) / denom, 0.0, 1.0).astype(np.float32)
        for score in scores
    ]


def select_pwindow_blocks(
    group_scores: Sequence[np.ndarray],
    patch: int,
    block_size: int,
    min_groups: int,
    max_groups: int,
    canvas_groups: int,
    fill_canvas: bool,
    dilate_radius: int,
    decay: float,
    score_agg: str,
    norm_low: float,
    norm_high: float,
) -> Tuple[List[Tuple[int, int, int, bool]], Dict[str, Any]]:
    """Select block groups using the established PWindow scoring semantics."""

    b = int(block_size)
    block_scores = [
        _block_scores_from_score(score, patch=int(patch), block_size=b, agg=str(score_agg))
        for score in group_scores
    ]
    block_scores = _normalize_scores(block_scores, low=float(norm_low), high=float(norm_high))
    if not block_scores:
        return [], {"candidate_frames": 0, "selected_groups": 0}

    block_h, block_w = block_scores[0].shape[:2]
    accumulated = np.zeros((block_h, block_w), dtype=np.float32)
    best_score = np.full((block_h, block_w), -np.inf, dtype=np.float32)
    best_t = np.zeros((block_h, block_w), dtype=np.int32)
    decay_f = float(decay)
    for time_index, scores in enumerate(block_scores):
        scores = np.asarray(scores, dtype=np.float32)
        accumulated = decay_f * accumulated + scores
        update = scores > best_score
        best_score[update] = scores[update]
        best_t[update] = int(time_index)

    flat = accumulated.reshape(-1)
    total = int(flat.size)
    canvas_limit = int(max(1, int(canvas_groups)))
    max_selected = int(min(max(1, int(max_groups)), total, canvas_limit))
    fill_target = int(min(total, canvas_limit)) if bool(fill_canvas) else max_selected
    min_selected = int(min(max(0, int(min_groups)), max_selected))
    seed_count = int(min(max_selected, max(min_selected, max_selected // 9)))

    selected: set[int] = set()
    core_selected: set[int] = set()
    if seed_count > 0:
        if seed_count < total:
            seed_indices = np.argpartition(-flat, kth=seed_count - 1)[:seed_count]
        else:
            seed_indices = np.arange(total, dtype=np.int32)
        selected.update(int(index) for index in seed_indices.tolist())
        core_selected.update(int(index) for index in seed_indices.tolist())

    def fill_to_minimum() -> None:
        if len(selected) >= min_selected:
            return
        for index in np.argsort(-flat).tolist():
            selected.add(int(index))
            core_selected.add(int(index))
            if len(selected) >= min_selected:
                break

    fill_to_minimum()

    if int(dilate_radius) > 0 and selected:
        expanded = set(selected)
        radius = int(dilate_radius)
        for index in list(selected):
            y = int(index // block_w)
            x = int(index % block_w)
            for dy in range(-radius, radius + 1):
                for dx in range(-radius, radius + 1):
                    new_y, new_x = y + dy, x + dx
                    if 0 <= new_y < block_h and 0 <= new_x < block_w:
                        expanded.add(int(new_y * block_w + new_x))
        if len(expanded) > max_selected:
            expanded_indices = np.asarray(sorted(expanded), dtype=np.int32)
            keep = expanded_indices[np.argsort(-flat[expanded_indices])[:max_selected]]
            selected = set(int(index) for index in keep.tolist())
        else:
            selected = expanded
        core_selected.intersection_update(selected)

    fill_to_minimum()

    if bool(fill_canvas) and len(selected) < fill_target:
        for index in np.argsort(-flat).tolist():
            selected.add(int(index))
            core_selected.add(int(index))
            if len(selected) >= fill_target:
                break

    selected_indices = sorted(selected, key=lambda index: (-float(flat[int(index)]), int(index)))[:fill_target]
    output: List[Tuple[int, int, int, bool]] = []
    for index in selected_indices:
        block_y = int(index // block_w)
        block_x = int(index % block_w)
        output.append((
            int(best_t[block_y, block_x]),
            block_y,
            block_x,
            int(index) not in core_selected,
        ))
    return output, {
        "candidate_frames": int(len(group_scores)),
        "block_grid_hw": [int(block_h), int(block_w)],
        "seed_top_k": int(seed_count),
        "min_groups": int(min_selected),
        "max_groups": int(max_selected),
        "canvas_groups": int(canvas_limit),
        "fill_target_groups": int(fill_target),
        "fill_canvas": bool(fill_canvas),
        "selected_groups": int(len(output)),
        "filler_groups": int(sum(1 for index in selected_indices if int(index) not in core_selected)),
        "decay": float(decay_f),
        "score_agg": str(score_agg),
        "norm_percentiles": [float(norm_low), float(norm_high)],
    }


def split_pwindow_edges(
    score_maps: Sequence[np.ndarray],
    start: int,
    end: int,
    windows: int,
    mode: str,
    energy_floor: float,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Split one segment into uniform or energy-balanced P-windows."""

    window_count = int(max(1, int(windows)))
    uniform_edges = np.linspace(int(start), int(end), window_count + 1, dtype=np.int32)
    if str(mode).lower().strip() != "energy" or int(end) - int(start) <= 1:
        return uniform_edges, {"mode": "uniform", "fallback": False}

    energies = np.asarray(
        [
            max(float(energy_floor), float(np.asarray(score_maps[index], dtype=np.float32).sum()))
            for index in range(int(start), int(end))
        ],
        dtype=np.float64,
    )
    total = float(energies.sum())
    if not np.isfinite(total) or total <= 0.0:
        return uniform_edges, {"mode": "energy", "fallback": True, "reason": "zero_energy"}

    cumulative = np.cumsum(energies)
    edges = [int(start)]
    for window_index in range(1, window_count):
        target = total * (float(window_index) / float(window_count))
        relative = int(np.searchsorted(cumulative, target, side="left")) + 1
        edge = int(start + relative)
        lower = int(edges[-1] + 1)
        upper = int(end - (window_count - window_index))
        edges.append(int(min(max(edge, lower), upper)))
    edges.append(int(end))
    result = np.asarray(edges, dtype=np.int32)
    if np.any(result[1:] <= result[:-1]):
        return uniform_edges, {"mode": "energy", "fallback": True, "reason": "degenerate_edges"}
    return result, {
        "mode": "energy",
        "fallback": False,
        "frame_energy_sum": float(total),
        "frame_energy_minmax": [float(energies.min()), float(energies.max())],
    }


def allocate_adaptive_pwindow_windows(
    segment_energies: Sequence[float],
    total_windows: int,
    min_windows: int,
    max_windows: int,
    allocation_power: float,
    energy_floor: float,
) -> Tuple[List[int], Dict[str, Any]]:
    """Allocate an exact P-window budget across segments deterministically.

    The bounded weighted-fair allocation gives energetic segments more
    P-window canvases while preserving one anchor per segment and the exact
    global canvas budget.
    """

    count = int(len(segment_energies))
    if count <= 0:
        raise ValueError("adaptive PWindow requires at least one segment")
    lower = max(0, int(min_windows))
    upper = max(lower, int(max_windows))
    budget = int(total_windows)
    if budget < count * lower or budget > count * upper:
        raise ValueError(
            "adaptive PWindow budget is infeasible: "
            f"windows={budget} segments={count} bounds=[{lower},{upper}]"
        )

    raw = np.asarray(segment_energies, dtype=np.float64)
    raw = np.where(np.isfinite(raw), np.maximum(raw, float(energy_floor)), float(energy_floor))
    power = max(0.0, float(allocation_power))
    weights = np.power(raw, power)
    if not np.isfinite(weights).all() or float(weights.sum()) <= 0.0:
        weights = np.ones((count,), dtype=np.float64)

    allocation = [lower for _ in range(count)]
    remaining = int(budget - (count * lower))
    for _ in range(remaining):
        candidates = [index for index, value in enumerate(allocation) if value < upper]
        if not candidates:
            raise RuntimeError("adaptive PWindow allocator exhausted capacity")
        chosen = max(
            candidates,
            key=lambda index: (
                float(weights[index]) / float(allocation[index] - lower + 1),
                -int(index),
            ),
        )
        allocation[int(chosen)] += 1

    return allocation, {
        "total_windows": int(budget),
        "min_windows": int(lower),
        "max_windows": int(upper),
        "allocation_power": float(power),
        "segment_energies": [float(value) for value in raw.tolist()],
        "weights": [float(value) for value in weights.tolist()],
        "allocation": [int(value) for value in allocation],
    }


class PWindowStrategy:
    """Build PWindow plans from codec signals without reading RGB pixels."""

    requirements = StrategyRequirements(
        bitcost=True,
        motion_vectors=False,
        residuals=False,
        preview_pixels=False,
        full_pixels_before_plan=False,
        planning_scope="sampled_frames",
    )

    def build_plan(
        self,
        frame_ids: Sequence[int],
        score_maps: Sequence[np.ndarray],
        cfg: Any,
        hb: int,
        wb: int,
    ) -> SelectionPlan:
        p = int(cfg.patch)
        b = int(cfg.block_size)
        patches_per_canvas = int(hb * wb)
        groups_per_canvas = int((hb // b) * (wb // b))
        total_frames = int(len(frame_ids))
        if total_frames <= 0:
            raise ValueError("PWindow requires at least one sampled frame")
        if len(score_maps) != total_frames:
            raise ValueError("PWindow frame_ids and score_maps must have the same length")

        target_segments = int(cfg.pwindow_segments)
        if target_segments <= 0:
            if int(cfg.target_canvas) > 0:
                target_segments = max(1, int(cfg.target_canvas) // max(1, int(cfg.pwindow_windows + 1)))
            else:
                target_segments = max(1, int(np.ceil(total_frames / max(1, int(cfg.group_size)))))
        target_segments = int(max(1, min(target_segments, total_frames)))
        edges = np.linspace(0, total_frames, target_segments + 1, dtype=np.int32)
        adaptive = str(cfg.grouping_mode) == "adaptive_pwindow"
        window_allocation = [int(cfg.pwindow_windows) for _ in range(target_segments)]
        allocation_debug: Dict[str, Any] = {
            "mode": "fixed",
            "allocation": [int(value) for value in window_allocation],
        }
        if adaptive:
            target_canvas = int(cfg.target_canvas)
            if target_canvas <= 0:
                target_canvas = int(target_segments * (int(cfg.pwindow_windows) + 1))
            segment_energies = [
                float(
                    sum(
                        float(np.asarray(score_maps[index], dtype=np.float32).sum())
                        for index in range(int(edges[segment]), int(edges[segment + 1]))
                    )
                )
                for segment in range(target_segments)
            ]
            window_allocation, allocation_debug = allocate_adaptive_pwindow_windows(
                segment_energies=segment_energies,
                total_windows=int(target_canvas - target_segments),
                min_windows=int(cfg.adaptive_pwindow_min_windows),
                max_windows=int(cfg.adaptive_pwindow_max_windows),
                allocation_power=float(cfg.adaptive_pwindow_allocation_power),
                energy_floor=float(cfg.pwindow_energy_floor),
            )
            allocation_debug["target_canvas"] = int(target_canvas)

        def full_frame_canvas(name: str, sample_index: int) -> CanvasPlan:
            frame = FrameRef(
                frame_id_compat=int(frame_ids[sample_index]),
                sample_index=int(sample_index),
            )
            patches: List[PatchRef] = []
            for bh, bw_idx in iter_blocks_in_raster(hb, wb, block_size=b):
                for ph, pw in block_to_patches(bh, bw_idx, block_size=b):
                    patches.append(PatchRef(
                        frame=frame,
                        source_frame_id_compat=int(frame.frame_id_compat),
                        patch_y=int(ph),
                        patch_x=int(pw),
                        role="anchor",
                    ))
            return CanvasPlan(name=name, patches=tuple(patches))

        def pwindow_canvas(name: str, win_start: int, win_end: int) -> Tuple[CanvasPlan, Dict[str, Any]]:
            selected, debug = select_pwindow_blocks(
                list(score_maps[win_start:win_end]),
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
            filler_abs_t = int((win_start + win_end - 1) // 2)
            filler_fid = int(frame_ids[filler_abs_t])
            selected_with_src: List[Tuple[int, int, int, int, int, bool]] = []
            for rel_t, bh, bw_idx, is_filler in selected:
                abs_t = int(win_start + rel_t)
                fid = int(frame_ids[abs_t])
                src_fid = (
                    int(filler_fid)
                    if bool(is_filler) and bool(cfg.pwindow_compress_filler_timestamps)
                    else int(fid)
                )
                selected_with_src.append(
                    (src_fid, abs_t, int(bh), int(bw_idx), fid, bool(is_filler))
                )
            selected_with_src.sort(key=lambda x: (int(x[0]), int(x[2]), int(x[3]), int(x[1])))

            patches: List[PatchRef] = []
            for src_fid, abs_t, bh, bw_idx, fid, is_filler in selected_with_src:
                frame = FrameRef(frame_id_compat=int(fid), sample_index=int(abs_t))
                for ph, pw in block_to_patches(int(bh), int(bw_idx), block_size=b):
                    patches.append(PatchRef(
                        frame=frame,
                        source_frame_id_compat=int(src_fid),
                        patch_y=int(ph),
                        patch_x=int(pw),
                        role="pwindow_filler" if is_filler else "pwindow",
                        is_filler=bool(is_filler),
                    ))
            while len(patches) < patches_per_canvas:
                patches.append(PatchRef(
                    frame=None,
                    source_frame_id_compat=-1,
                    patch_y=-1,
                    patch_x=-1,
                    role="padding",
                ))
            return CanvasPlan(name=name, patches=tuple(patches[:patches_per_canvas])), debug

        groups: List[SelectionGroupPlan] = []
        for seg_idx in range(target_segments):
            start = int(edges[seg_idx])
            end = int(edges[seg_idx + 1])
            if end <= start:
                continue
            anchor_t = int(start) if str(cfg.pwindow_anchor_policy) == "start" else int((start + end - 1) // 2)
            anchor = full_frame_canvas("anchor", anchor_t)
            segment_windows = int(window_allocation[seg_idx])
            if segment_windows > 0:
                win_edges, window_split_debug = split_pwindow_edges(
                    score_maps=list(score_maps),
                    start=int(start),
                    end=int(end),
                    windows=int(segment_windows),
                    mode=str(cfg.pwindow_window_mode),
                    energy_floor=float(cfg.pwindow_energy_floor),
                )
            else:
                win_edges = np.asarray([start, end], dtype=np.int32)
                window_split_debug = {
                    "mode": str(cfg.pwindow_window_mode),
                    "fallback": False,
                    "reason": "zero_window_allocation",
                }
            windows: List[CanvasPlan] = []
            windows_debug: List[Dict[str, Any]] = []
            anchor_inserted = False
            for wi in range(int(segment_windows)):
                ws = int(win_edges[wi])
                we = int(win_edges[wi + 1])
                if we <= ws:
                    we = min(end, ws + 1)
                if str(cfg.pwindow_order) == "time_order" and not anchor_inserted and ws <= anchor_t < we:
                    windows.append(anchor)
                    anchor_inserted = True
                canvas, debug = pwindow_canvas(f"pwindow_{wi}", ws, we)
                debug = dict(debug)
                debug.update({
                    "window_idx": int(wi),
                    "window_start_idx": int(ws),
                    "window_end_idx": int(we),
                })
                windows.append(canvas)
                windows_debug.append(debug)

            if str(cfg.pwindow_order) == "time_order":
                if not anchor_inserted:
                    windows.insert(0, anchor)
                canvases = windows
            else:
                canvases = [anchor, *windows]

            metadata = {
                "group_idx": int(seg_idx),
                "frame_ids": [int(x) for x in frame_ids[start:end]],
                "anchor_frame_id": int(frame_ids[anchor_t]),
                "anchor_idx": int(anchor_t - start),
                "pwindow_anchor_policy": str(cfg.pwindow_anchor_policy),
                "group_start_idx": int(start),
                "group_end_idx": int(end),
                "group_frame_count": int(end - start),
                "group_stop_reason": (
                    "adaptive_pwindow_segment" if adaptive else "pwindow_segment"
                ),
                "num_canvases": int(len(canvases)),
                "images_per_group": int(len(canvases)),
                "pwindow_order": str(cfg.pwindow_order),
                "pwindow_compress_filler_timestamps": bool(cfg.pwindow_compress_filler_timestamps),
                "canvas_order": [str(canvas.name) for canvas in canvases],
                "pwindow": {
                    "windows": int(segment_windows),
                    "window_mode": str(cfg.pwindow_window_mode),
                    "window_edges": [int(x) for x in win_edges.tolist()],
                    "window_split_debug": window_split_debug,
                    "windows_debug": windows_debug,
                },
            }
            groups.append(SelectionGroupPlan(
                group_index=int(seg_idx),
                frame_ids=tuple(int(x) for x in frame_ids[start:end]),
                canvases=tuple(canvases),
                metadata=metadata,
            ))

        plan = SelectionPlan(
            strategy="adaptive_pwindow" if adaptive else "pwindow",
            requirements=self.requirements.to_dict(),
            groups=tuple(groups),
            diagnostics={
                "segment_edges": [int(x) for x in edges.tolist()],
                "group_canvas_lengths": [
                    int(len(group.canvases)) for group in groups
                ],
                "window_allocation": allocation_debug,
            },
        )
        plan.validate(patches_per_canvas=patches_per_canvas)
        return plan


def materialize_pwindow_plan(
    plan: SelectionPlan,
    frame_ids: Sequence[int],
    frames_bgr: Sequence[np.ndarray] | Mapping[int, np.ndarray],
    patch: int,
    block_size: int,
    hb: int,
    wb: int,
) -> Tuple[List[Dict[str, Any]], List[np.ndarray], List[np.ndarray], List[np.ndarray], List[np.ndarray]]:
    """Materialize a PWindow plan with output parity to the legacy builder."""

    if plan.strategy not in {"pwindow", "adaptive_pwindow"}:
        raise ValueError(f"cannot materialize {plan.strategy!r} with the PWindow adapter")
    sparse_pixels = isinstance(frames_bgr, Mapping)
    if not sparse_pixels and len(frame_ids) != len(frames_bgr):
        raise ValueError("PWindow frame_ids and frames_bgr must have the same length")
    p = int(patch)
    zero_patch = np.zeros((p, p, 3), dtype=np.uint8)
    group_meta: List[Dict[str, Any]] = []
    keep_masks: List[np.ndarray] = []
    all_canvases: List[np.ndarray] = []
    all_patch_pos: List[np.ndarray] = []
    all_src_pos: List[np.ndarray] = []

    for group in plan.groups:
        patches: List[np.ndarray] = []
        src: List[List[int]] = []
        for canvas in group.canvases:
            for patch_ref in canvas.patches:
                if patch_ref.frame is None:
                    patches.append(zero_patch)
                else:
                    sample_index = patch_ref.frame.sample_index
                    if sample_index is None:
                        raise ValueError("PWindow FrameRef is missing sample_index")
                    if sparse_pixels:
                        if int(sample_index) not in frames_bgr:
                            raise ValueError(
                                f"PWindow required pixel FrameRef is missing: "
                                f"sample_index={int(sample_index)}"
                            )
                        frame = frames_bgr[int(sample_index)]
                    else:
                        frame = frames_bgr[int(sample_index)]
                    patches.append(extract_patch_bgr(
                        frame,
                        int(patch_ref.patch_y),
                        int(patch_ref.patch_x),
                        patch=p,
                    ))
                src.append([
                    int(patch_ref.source_frame_id_compat),
                    int(patch_ref.patch_y),
                    int(patch_ref.patch_x),
                ])

        patches_arr = np.stack(patches, axis=0).astype(np.uint8)
        src_arr = np.asarray(src, dtype=np.int32)
        images_rgb, patch_pos, _img_ptr = pack_patches_to_canvases(
            patches_arr,
            hb=int(hb),
            wb=int(wb),
            patch=p,
            block_size=int(block_size),
        )
        metadata = deepcopy(group.metadata)
        start = int(metadata["group_start_idx"])
        end = int(metadata["group_end_idx"])
        keep = np.zeros((end - start, int(hb), int(wb)), dtype=np.uint8)
        local_frame_ids = list(frame_ids[start:end])
        for row in src_arr:
            fid, ph, pw = [int(x) for x in row.tolist()]
            if fid < 0:
                continue
            try:
                local_idx = local_frame_ids.index(fid)
            except ValueError:
                continue
            keep[local_idx, ph, pw] = 1

        group_meta.append(metadata)
        keep_masks.append(keep)
        all_canvases.extend([image for image in images_rgb])
        all_patch_pos.append(patch_pos.astype(np.int32))
        all_src_pos.append(src_arr)

    return group_meta, keep_masks, all_canvases, all_patch_pos, all_src_pos
