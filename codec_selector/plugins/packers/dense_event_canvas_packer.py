#!/usr/bin/env python3
"""Dense, fixed-shape packing for event-sparse patch candidates."""

from collections import defaultdict
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np


DEFAULT_FILLER_POLICY = (
    "same_frame_high_score",
    "same_gop_high_score",
    "anchor_same_position",
    "uniform_coverage",
)


def _key(p: Dict[str, Any]) -> Tuple[int, int, int]:
    return int(p["frame_id"]), int(p["y"]), int(p["x"])


def _rank(items: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return sorted(items, key=lambda p: (-float(p.get("score", 0.0)), _key(p)))


def pack_event_sparse_candidates(
    candidates: Sequence[Dict[str, Any]],
    sample_budget: int,
    canvas_shape: Tuple[int, int],
    min_core_open_ratio: float = 0.35,
    context_dilation_radius: int = 1,
    residual_open_ratio: float = 0.5,
    replace_filler_with_residual: bool = True,
    filler_policy: Sequence[str] = DEFAULT_FILLER_POLICY,
    block_size: int = 1,
    min_anchor_canvas_ratio: float = 0.0,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Pack real patches into exactly ``sample_budget`` full canvases.

    Every candidate must describe a real source patch and contain ``rgb``,
    ``frame_id``, ``y``, ``x``, ``grid_h`` and ``grid_w``. ``is_core`` marks
    event-selected patches; the remaining records form the legal filler pool.
    """
    rows, cols = map(int, canvas_shape)
    if int(block_size) > 1:
        return _pack_event_sparse_candidates_block_aligned(
            candidates=candidates,
            sample_budget=sample_budget,
            canvas_shape=canvas_shape,
            min_core_open_ratio=min_core_open_ratio,
            context_dilation_radius=context_dilation_radius,
            residual_open_ratio=residual_open_ratio,
            replace_filler_with_residual=replace_filler_with_residual,
            filler_policy=filler_policy,
            block_size=int(block_size),
            min_anchor_canvas_ratio=float(min_anchor_canvas_ratio),
        )
    capacity = rows * cols
    budget = max(0, int(sample_budget))
    if capacity <= 0 or budget <= 0:
        return [], {"dropped_core_patch_count": sum(bool(p.get("is_core")) for p in candidates)}

    universe = {_key(p): dict(p) for p in candidates}
    if not universe:
        raise ValueError("dense event packing requires at least one real patch")
    universe_values = list(universe.values())
    ranked_all = _rank(universe_values)
    anchor_ranked: List[Dict[str, Any]] = []
    for p in universe_values:
        if bool(p.get("is_anchor")):
            anchor_ranked.append(p)
    anchor_ranked = _rank(anchor_ranked)

    by_group: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    anchor_core: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    cores = []
    for p in universe.values():
        if bool(p.get("is_core", False)):
            cores.append(p)
            if bool(p.get("is_anchor", False)):
                anchor_core[int(p["frame_id"])].append(p)
            else:
                by_group[int(p.get("group_id", -1))].append(p)

    used = set()
    canvases: List[Dict[str, Any]] = []
    residual: List[Dict[str, Any]] = []
    core_threshold = max(1, int(np.ceil(float(min_core_open_ratio) * capacity)))
    residual_threshold = max(1, int(np.ceil(float(residual_open_ratio) * capacity)))

    def context_for(core: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
        found: Dict[Tuple[int, int, int], Dict[str, Any]] = {}
        core_keys = {_key(q) for q in core}
        radius = max(0, int(context_dilation_radius))
        for c in core:
            gh, gw = int(c["grid_h"]), int(c["grid_w"])
            for dy in range(-radius, radius + 1):
                for dx in range(-radius, radius + 1):
                    y, x = int(c["y"]) + dy, int(c["x"]) + dx
                    k = (int(c["frame_id"]), y, x)
                    if 0 <= y < gh and 0 <= x < gw and k in universe and k not in used and k not in core_keys:
                        q = dict(universe[k])
                        q["distance"] = abs(dx) + abs(dy)
                        old = found.get(k)
                        if old is None or int(q["distance"]) < int(old["distance"]):
                            found[k] = q
        return sorted(found.values(), key=lambda p: (int(p["distance"]), -float(p.get("score", 0.0)), _key(p)))

    def filler(core: Sequence[Dict[str, Any]], count: int) -> List[Dict[str, Any]]:
        if count <= 0:
            return []
        selected: List[Dict[str, Any]] = []
        local = set(used) | {_key(p) for p in core}
        frames = {int(p["frame_id"]) for p in core}
        groups = {int(p.get("group_id", -1)) for p in core}
        positions = {(int(p["y"]), int(p["x"])) for p in core}
        for policy in filler_policy:
            if policy == "same_frame_high_score":
                pool_iter = (p for p in ranked_all if int(p["frame_id"]) in frames)
            elif policy == "same_gop_high_score":
                pool_iter = (p for p in ranked_all if int(p.get("group_id", -2)) in groups)
            elif policy == "anchor_same_position":
                pool_iter = (
                    p for p in anchor_ranked
                    if any(abs(int(p["y"]) - y) <= 1 and abs(int(p["x"]) - x) <= 1 for y, x in positions)
                )
            elif policy == "uniform_coverage":
                selected_frame_counts: Dict[int, int] = defaultdict(int)
                for q in selected:
                    selected_frame_counts[int(q["frame_id"])] += 1
                pool_iter = sorted(
                    (p for p in universe_values if _key(p) not in local),
                    key=lambda p: (
                        int(selected_frame_counts[int(p["frame_id"])]),
                        int(p["frame_id"]),
                        -float(p.get("score", 0.0)),
                    ),
                )
            else:
                continue
            for p in pool_iter:
                if _key(p) in local:
                    continue
                selected.append(p); local.add(_key(p))
                if len(selected) >= count:
                    return selected
        return selected

    def open_canvas(core: Sequence[Dict[str, Any]], canvas_type: str) -> None:
        if canvas_type == "anchor":
            # Anchor canvases are full images, so preserve the source raster order.
            core_items = sorted(core, key=lambda p: (int(p["y"]), int(p["x"])))[:capacity]
        else:
            core_items = [p for p in _rank(core) if _key(p) not in used][:capacity]
        remaining_slots = max(0, capacity - len(core_items))
        ctx = context_for(core_items)[:remaining_slots] if remaining_slots > 0 else []
        remaining_slots -= len(ctx)
        fill = filler(list(core_items) + ctx, remaining_slots) if remaining_slots > 0 else []
        slots = [(p, "core") for p in core_items] + [(p, "context") for p in ctx] + [(p, "filler") for p in fill]
        if len(slots) < capacity:
            # Reuse is legal and preferable to a dummy/black slot when K exceeds unique coverage.
            fallback = ranked_all
            i = 0
            while len(slots) < capacity:
                slots.append((fallback[i % len(fallback)], "filler")); i += 1
        for p, _ in slots:
            used.add(_key(p))
        core_scores = [float(p.get("score", 0.0)) for p, role in slots if role == "core"]
        event_score = max([float(p.get("event_score", p.get("score", 0.0))) for p, role in slots if role == "core"] or [0.0])
        ratio = len(core_items) / capacity
        score = 0.5 * (float(np.mean(core_scores)) if core_scores else 0.0) + 0.2 * ratio + 0.2 * event_score + 0.1 * (len({int(p["frame_id"]) for p, _ in slots}) / capacity)
        canvases.append({"canvas_type": canvas_type, "slots": slots, "score": float(score)})

    for _, frame_core in sorted(anchor_core.items()):
        open_canvas(frame_core, "anchor")
    for group_id, group_core in sorted(by_group.items()):
        ranked = _rank(group_core)
        if len(ranked) >= core_threshold:
            while len(ranked) >= core_threshold:
                chunk, ranked = ranked[:capacity], ranked[capacity:]
                open_canvas(chunk, "anchor" if all(bool(p.get("is_anchor")) for p in chunk) else "event")
        residual.extend(ranked)
    residual = _rank(residual)
    while len(residual) >= residual_threshold:
        open_canvas(residual[:capacity], "residual")
        residual = residual[capacity:]

    while len(canvases) < budget:
        open_canvas([], "coverage")

    if replace_filler_with_residual and residual:
        for canvas in sorted(canvases, key=lambda c: c["score"], reverse=True):
            filler_idx = [i for i, (_, role) in enumerate(canvas["slots"]) if role == "filler"]
            for i in reversed(filler_idx):
                if not residual:
                    break
                canvas["slots"][i] = (residual.pop(0), "core")
            if not residual:
                break

    min_anchor_canvas = int(np.ceil(float(min_anchor_canvas_ratio) * budget)) if budget > 0 else 0
    canvases = _select_canvases_with_anchor_floor(canvases, budget=budget, min_anchor_canvas=min_anchor_canvas)
    for canvas in canvases:
        if canvas["canvas_type"] != "anchor":
            canvas["slots"] = sorted(
                canvas["slots"],
                key=lambda item: (
                    int(item[0]["frame_id"]),
                    int(item[0]["x"]),
                    int(item[0]["y"]),
                ),
            )
    canvases.sort(
        key=lambda c: (
            min(int(p["frame_id"]) for p, _ in c["slots"]),
            0 if c["canvas_type"] == "anchor" else 1,
            str(c["canvas_type"]),
        )
    )
    selected_core = {_key(p) for c in canvases for p, role in c["slots"] if role == "core"}
    dropped = len({_key(p) for p in cores} - selected_core)
    ratios = {role: [sum(r == role for _, r in c["slots"]) / capacity for c in canvases] for role in ("core", "context", "filler")}
    stats = {
        "num_anchor_canvas": sum(c["canvas_type"] == "anchor" for c in canvases),
        "num_event_canvas": sum(c["canvas_type"] == "event" for c in canvases),
        "num_residual_canvas": sum(c["canvas_type"] == "residual" for c in canvases),
        "num_coverage_canvas": sum(c["canvas_type"] == "coverage" for c in canvases),
        "avg_core_patch_ratio": float(np.mean(ratios["core"])) if canvases else 0.0,
        "avg_context_patch_ratio": float(np.mean(ratios["context"])) if canvases else 0.0,
        "avg_filler_patch_ratio": float(np.mean(ratios["filler"])) if canvases else 0.0,
        "dropped_core_patch_count": int(dropped),
        "core_patch_count_before_pack": int(len({_key(p) for p in cores})),
        "core_patch_count_after_pack": int(len(selected_core)),
        "core_retention_ratio": float(len(selected_core)) / float(max(1, len({_key(p) for p in cores}))),
        "residual_patch_count": int(len(residual)),
        "canvas_open_threshold": int(core_threshold),
        "min_anchor_canvas": int(min_anchor_canvas),
        "sample_budget_used": int(len(canvases)),
    }
    return canvases, stats


def _select_canvases_with_anchor_floor(
    canvases: Sequence[Dict[str, Any]],
    budget: int,
    min_anchor_canvas: int,
) -> List[Dict[str, Any]]:
    """RDO-style top-K: retain core bitcost, subject to an anchor floor."""
    budget = max(0, int(budget))
    if budget <= 0:
        return []
    min_anchor_canvas = max(0, min(int(min_anchor_canvas), budget))
    def utility(canvas: Dict[str, Any]) -> Tuple[float, int, float]:
        core = [p for p, role in canvas.get("slots", []) if role == "core"]
        return (
            float(sum(float(p.get("score", 0.0)) for p in core)),
            int(len(core)),
            float(canvas.get("score", 0.0)),
        )

    ranked = sorted(canvases, key=utility, reverse=True)
    if min_anchor_canvas <= 0:
        return ranked[:budget]
    anchors = [c for c in ranked if c.get("canvas_type") == "anchor"][:min_anchor_canvas]
    selected_ids = {id(c) for c in anchors}
    rest = [c for c in ranked if id(c) not in selected_ids]
    return (anchors + rest)[:budget]


def _block_key(block: Dict[str, Any]) -> Tuple[int, int, int]:
    return int(block["frame_id"]), int(block["by"]), int(block["bx"])


def _rank_blocks(items: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return sorted(items, key=lambda q: (-float(q.get("score", 0.0)), _block_key(q)))


def _pack_event_sparse_candidates_block_aligned(
    candidates: Sequence[Dict[str, Any]],
    sample_budget: int,
    canvas_shape: Tuple[int, int],
    min_core_open_ratio: float,
    context_dilation_radius: int,
    residual_open_ratio: float,
    replace_filler_with_residual: bool,
    filler_policy: Sequence[str],
    block_size: int,
    min_anchor_canvas_ratio: float,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Pack dense canvases using source blocks as indivisible units.

    The returned ``slots`` are still patch slots for compatibility, but every
    destination ``block_size`` x ``block_size`` region is expanded from one
    coherent source block. This matches VLM merge reads such as 3x3 patches.
    """
    rows, cols = map(int, canvas_shape)
    b = max(1, int(block_size))
    budget = max(0, int(sample_budget))
    patch_capacity = rows * cols
    if rows % b != 0 or cols % b != 0:
        raise ValueError(f"block-aligned dense packing requires canvas_shape divisible by block_size={b}: {canvas_shape}")
    block_rows, block_cols = rows // b, cols // b
    block_capacity = block_rows * block_cols
    if patch_capacity <= 0 or block_capacity <= 0 or budget <= 0:
        return [], {"dropped_core_patch_count": sum(bool(p.get("is_core")) for p in candidates)}

    universe = {_key(p): dict(p) for p in candidates}
    if not universe:
        raise ValueError("dense event packing requires at least one real patch")

    blocks_by_key: Dict[Tuple[int, int, int], Dict[str, Any]] = {}
    patch_groups: Dict[Tuple[int, int, int], Dict[Tuple[int, int], Dict[str, Any]]] = defaultdict(dict)
    for patch in universe.values():
        by, bx = int(patch["y"]) // b, int(patch["x"]) // b
        patch_groups[(int(patch["frame_id"]), by, bx)][(int(patch["y"]) % b, int(patch["x"]) % b)] = patch

    for key, local_map in patch_groups.items():
        if len(local_map) != b * b:
            continue
        patches = [local_map[(dy, dx)] for dy in range(b) for dx in range(b)]
        first = patches[0]
        blocks_by_key[key] = {
            "frame_id": int(first["frame_id"]),
            "by": int(key[1]),
            "bx": int(key[2]),
            "grid_bh": int(first["grid_h"]) // b,
            "grid_bw": int(first["grid_w"]) // b,
            "group_id": int(first.get("group_id", -1)),
            "score": float(max(float(p.get("score", 0.0)) for p in patches)),
            "event_score": float(max(float(p.get("event_score", p.get("score", 0.0))) for p in patches)),
            "is_anchor": bool(any(bool(p.get("is_anchor", False)) for p in patches)),
            "is_core": bool(any(bool(p.get("is_core", False)) for p in patches)),
            "patches": patches,
        }
    if not blocks_by_key:
        raise ValueError("block-aligned dense packing could not form any complete source block")

    blocks = list(blocks_by_key.values())
    ranked_blocks = _rank_blocks(blocks)
    anchor_ranked = _rank_blocks(q for q in blocks if bool(q.get("is_anchor")))

    by_group: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    anchor_core: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    core_blocks = []
    core_patch_keys = {_key(p) for p in universe.values() if bool(p.get("is_core", False))}
    for block in blocks:
        if bool(block.get("is_core", False)):
            core_blocks.append(block)
            if bool(block.get("is_anchor", False)):
                anchor_core[int(block["frame_id"])].append(block)
            else:
                by_group[int(block.get("group_id", -1))].append(block)

    used_blocks = set()
    canvases: List[Dict[str, Any]] = []
    residual: List[Dict[str, Any]] = []
    core_threshold = max(1, int(np.ceil(float(min_core_open_ratio) * block_capacity)))
    residual_threshold = max(1, int(np.ceil(float(residual_open_ratio) * block_capacity)))

    def context_for(core: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
        found: Dict[Tuple[int, int, int], Dict[str, Any]] = {}
        core_keys = {_block_key(q) for q in core}
        radius = max(0, int(context_dilation_radius))
        for c in core:
            gbh, gbw = int(c["grid_bh"]), int(c["grid_bw"])
            for dy in range(-radius, radius + 1):
                for dx in range(-radius, radius + 1):
                    by, bx = int(c["by"]) + dy, int(c["bx"]) + dx
                    k = (int(c["frame_id"]), by, bx)
                    if 0 <= by < gbh and 0 <= bx < gbw and k in blocks_by_key and k not in used_blocks and k not in core_keys:
                        q = dict(blocks_by_key[k])
                        q["distance"] = abs(dx) + abs(dy)
                        old = found.get(k)
                        if old is None or int(q["distance"]) < int(old["distance"]):
                            found[k] = q
        return sorted(found.values(), key=lambda q: (int(q["distance"]), -float(q.get("score", 0.0)), _block_key(q)))

    def filler(core: Sequence[Dict[str, Any]], count: int) -> List[Dict[str, Any]]:
        if count <= 0:
            return []
        selected: List[Dict[str, Any]] = []
        local = set(used_blocks) | {_block_key(q) for q in core}
        frames = {int(q["frame_id"]) for q in core}
        groups = {int(q.get("group_id", -1)) for q in core}
        positions = {(int(q["by"]), int(q["bx"])) for q in core}
        for policy in filler_policy:
            if policy == "same_frame_high_score":
                pool_iter = (q for q in ranked_blocks if int(q["frame_id"]) in frames)
            elif policy == "same_gop_high_score":
                pool_iter = (q for q in ranked_blocks if int(q.get("group_id", -2)) in groups)
            elif policy == "anchor_same_position":
                pool_iter = (
                    q for q in anchor_ranked
                    if any(abs(int(q["by"]) - by) <= 1 and abs(int(q["bx"]) - bx) <= 1 for by, bx in positions)
                )
            elif policy == "uniform_coverage":
                selected_frame_counts: Dict[int, int] = defaultdict(int)
                for q in selected:
                    selected_frame_counts[int(q["frame_id"])] += 1
                pool_iter = sorted(
                    (q for q in blocks if _block_key(q) not in local),
                    key=lambda q: (
                        int(selected_frame_counts[int(q["frame_id"])]),
                        int(q["frame_id"]),
                        int(q["bx"]),
                        int(q["by"]),
                        -float(q.get("score", 0.0)),
                    ),
                )
            else:
                continue
            for q in pool_iter:
                if _block_key(q) in local:
                    continue
                selected.append(q)
                local.add(_block_key(q))
                if len(selected) >= count:
                    return selected
        return selected

    def expand_units(units: Sequence[Tuple[Dict[str, Any], str]]) -> List[Tuple[Dict[str, Any], str]]:
        slots: List[Tuple[Dict[str, Any], str]] = [(blocks[0]["patches"][0], "filler")] * patch_capacity
        for unit_idx, (block, role) in enumerate(units[:block_capacity]):
            dst_by, dst_bx = divmod(unit_idx, block_cols)
            for dy in range(b):
                for dx in range(b):
                    src_patch = block["patches"][dy * b + dx]
                    slot_idx = (dst_by * b + dy) * cols + (dst_bx * b + dx)
                    slots[slot_idx] = (src_patch, role)
        return slots

    def score_units(units: Sequence[Tuple[Dict[str, Any], str]]) -> float:
        core_scores = [float(q.get("score", 0.0)) for q, role in units if role == "core"]
        event_score = max([float(q.get("event_score", q.get("score", 0.0))) for q, role in units if role == "core"] or [0.0])
        ratio = sum(role == "core" for _, role in units) / max(1, block_capacity)
        coverage = len({int(q["frame_id"]) for q, _ in units}) / max(1, block_capacity)
        return float(0.5 * (float(np.mean(core_scores)) if core_scores else 0.0) + 0.2 * ratio + 0.2 * event_score + 0.1 * coverage)

    def open_canvas(core: Sequence[Dict[str, Any]], canvas_type: str) -> None:
        if canvas_type == "anchor":
            core_items = sorted(core, key=lambda q: (int(q["by"]), int(q["bx"])))[:block_capacity]
        else:
            core_items = [q for q in _rank_blocks(core) if _block_key(q) not in used_blocks][:block_capacity]
        remaining = max(0, block_capacity - len(core_items))
        ctx = context_for(core_items)[:remaining] if remaining > 0 else []
        remaining -= len(ctx)
        fill = filler(list(core_items) + ctx, remaining) if remaining > 0 else []
        units = [(q, "core") for q in core_items] + [(q, "context") for q in ctx] + [(q, "filler") for q in fill]
        if len(units) < block_capacity:
            i = 0
            while len(units) < block_capacity:
                units.append((ranked_blocks[i % len(ranked_blocks)], "filler"))
                i += 1
        if canvas_type != "anchor":
            units = sorted(
                units,
                key=lambda item: (
                    int(item[0]["frame_id"]),
                    int(item[0]["bx"]),
                    int(item[0]["by"]),
                    0 if item[1] == "core" else 1 if item[1] == "context" else 2,
                ),
            )
        for q, _ in units:
            used_blocks.add(_block_key(q))
        canvases.append({
            "canvas_type": canvas_type,
            "units": units,
            "slots": expand_units(units),
            "score": score_units(units),
            "block_aligned": True,
            "block_size": int(b),
        })

    for _, frame_core in sorted(anchor_core.items()):
        open_canvas(frame_core, "anchor")
    for group_id, group_core in sorted(by_group.items()):
        ranked = _rank_blocks(group_core)
        if len(ranked) >= core_threshold:
            while len(ranked) >= core_threshold:
                chunk, ranked = ranked[:block_capacity], ranked[block_capacity:]
                open_canvas(chunk, "anchor" if all(bool(q.get("is_anchor")) for q in chunk) else "event")
        residual.extend(ranked)
    residual = _rank_blocks(residual)
    while len(residual) >= residual_threshold:
        open_canvas(residual[:block_capacity], "residual")
        residual = residual[block_capacity:]

    while len(canvases) < budget:
        open_canvas([], "coverage")

    if replace_filler_with_residual and residual:
        for canvas in sorted(canvases, key=lambda c: c["score"], reverse=True):
            units = list(canvas.get("units", []))
            filler_idx = [i for i, (_, role) in enumerate(units) if role == "filler"]
            for i in reversed(filler_idx):
                if not residual:
                    break
                units[i] = (residual.pop(0), "core")
            canvas["units"] = units
            canvas["slots"] = expand_units(units)
            canvas["score"] = score_units(units)
            if not residual:
                break

    min_anchor_canvas = int(np.ceil(float(min_anchor_canvas_ratio) * budget)) if budget > 0 else 0
    canvases = _select_canvases_with_anchor_floor(canvases, budget=budget, min_anchor_canvas=min_anchor_canvas)
    canvases.sort(
        key=lambda c: (
            min(int(p["frame_id"]) for p, _ in c["slots"]),
            0 if c["canvas_type"] == "anchor" else 1,
            str(c["canvas_type"]),
        )
    )
    selected_core_patch_keys = {_key(p) for c in canvases for p, role in c["slots"] if role == "core"}
    dropped = len(core_patch_keys - selected_core_patch_keys)
    ratios = {role: [sum(r == role for _, r in c["slots"]) / patch_capacity for c in canvases] for role in ("core", "context", "filler")}
    stats = {
        "num_anchor_canvas": sum(c["canvas_type"] == "anchor" for c in canvases),
        "num_event_canvas": sum(c["canvas_type"] == "event" for c in canvases),
        "num_residual_canvas": sum(c["canvas_type"] == "residual" for c in canvases),
        "num_coverage_canvas": sum(c["canvas_type"] == "coverage" for c in canvases),
        "avg_core_patch_ratio": float(np.mean(ratios["core"])) if canvases else 0.0,
        "avg_context_patch_ratio": float(np.mean(ratios["context"])) if canvases else 0.0,
        "avg_filler_patch_ratio": float(np.mean(ratios["filler"])) if canvases else 0.0,
        "dropped_core_patch_count": int(dropped),
        "core_patch_count_before_pack": int(len(core_patch_keys)),
        "core_patch_count_after_pack": int(len(selected_core_patch_keys)),
        "core_retention_ratio": float(len(selected_core_patch_keys)) / float(max(1, len(core_patch_keys))),
        "residual_patch_count": int(len(residual) * b * b),
        "canvas_open_threshold": int(core_threshold * b * b),
        "min_anchor_canvas": int(min_anchor_canvas),
        "sample_budget_used": int(len(canvases)),
        "block_aligned": True,
        "block_size": int(b),
        "block_canvas_open_threshold": int(core_threshold),
    }
    return canvases, stats
