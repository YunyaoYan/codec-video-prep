#!/usr/bin/env python3
"""Materialize group-level RDO selections without a second core top-K pass."""

from collections import defaultdict
from typing import Any, Dict, List, Sequence, Tuple


def _patch_key(p: Dict[str, Any]) -> Tuple[int, int, int]:
    return int(p["frame_id"]), int(p["y"]), int(p["x"])


_UNIT_TYPE_PRIORITY = {"anchor": 4, "p_core": 3, "p_reservoir": 2, "p_tail": 1}


def _block_from_patches(
    frame_id: int,
    block_y: int,
    block_x: int,
    patches: List[Dict[str, Any]],
) -> Dict[str, Any]:
    unit_type = "filler"
    unit_priority = 0
    score = 0.0
    for patch in patches:
        patch_type = str(patch.get("unit_type", "filler"))
        patch_priority = int(_UNIT_TYPE_PRIORITY.get(patch_type, 0))
        if patch_priority > unit_priority:
            unit_type = patch_type
            unit_priority = patch_priority
        score += float(patch.get("score", 0.0))
    return {
        "frame_id": int(frame_id),
        "by": int(block_y),
        "bx": int(block_x),
        "group_id": int(patches[0].get("group_id", -1)),
        "unit_type": unit_type,
        "score": float(score),
        "patches": patches,
    }


def _build_dense_raster_blocks(
    candidates: Sequence[Dict[str, Any]],
    block_size: int,
) -> List[Dict[str, Any]] | None:
    """Build blocks without grouping dicts when input proves dense raster order."""

    if not candidates:
        return []
    b = int(block_size)
    blocks: List[Dict[str, Any]] = []
    offset = 0
    candidate_count = len(candidates)
    while offset < candidate_count:
        first = candidates[offset]
        try:
            frame_id = int(first["frame_id"])
            grid_h = int(first["grid_h"])
            grid_w = int(first["grid_w"])
        except (KeyError, TypeError, ValueError):
            return None
        frame_patch_count = int(grid_h * grid_w)
        if (
            grid_h <= 0
            or grid_w <= 0
            or grid_h % b
            or grid_w % b
            or offset + frame_patch_count > candidate_count
        ):
            return None
        for block_y in range(grid_h // b):
            source_y = int(block_y * b)
            for block_x in range(grid_w // b):
                source_x = int(block_x * b)
                patches: List[Dict[str, Any]] = []
                for dy in range(b):
                    row_offset = offset + ((source_y + dy) * grid_w) + source_x
                    for dx in range(b):
                        patch = candidates[row_offset + dx]
                        try:
                            matches_raster = (
                                int(patch.get("frame_id", -1)) == frame_id
                                and int(patch.get("y", -1)) == source_y + dy
                                and int(patch.get("x", -1)) == source_x + dx
                                and int(patch.get("grid_h", -1)) == grid_h
                                and int(patch.get("grid_w", -1)) == grid_w
                            )
                        except (AttributeError, TypeError, ValueError):
                            return None
                        if not matches_raster:
                            return None
                        patches.append(patch)
                blocks.append(_block_from_patches(frame_id, block_y, block_x, patches))
        offset += frame_patch_count
    return blocks


def _build_trusted_dense_raster_blocks(
    candidates: Sequence[Dict[str, Any]],
    block_size: int,
) -> List[Dict[str, Any]]:
    """Fast path for the internal frame/y/x raster candidate builder."""

    if not candidates:
        return []
    b = int(block_size)
    blocks: List[Dict[str, Any]] = []
    offset = 0
    candidate_count = len(candidates)
    while offset < candidate_count:
        first = candidates[offset]
        frame_id = int(first["frame_id"])
        grid_h = int(first["grid_h"])
        grid_w = int(first["grid_w"])
        frame_patch_count = int(grid_h * grid_w)
        if (
            grid_h <= 0
            or grid_w <= 0
            or grid_h % b
            or grid_w % b
            or offset + frame_patch_count > candidate_count
            or int(first["y"]) != 0
            or int(first["x"]) != 0
        ):
            raise ValueError("trusted dense raster candidate contract is invalid")
        for block_y in range(grid_h // b):
            source_y = int(block_y * b)
            for block_x in range(grid_w // b):
                source_x = int(block_x * b)
                patches = [
                    candidates[offset + ((source_y + dy) * grid_w) + source_x + dx]
                    for dy in range(b)
                    for dx in range(b)
                ]
                unit_type = max(
                    (str(patch.get("unit_type", "filler")) for patch in patches),
                    key=lambda value: _UNIT_TYPE_PRIORITY.get(value, 0),
                )
                blocks.append({
                    "frame_id": frame_id,
                    "by": int(block_y),
                    "bx": int(block_x),
                    "group_id": int(patches[0].get("group_id", -1)),
                    "unit_type": unit_type,
                    "score": float(sum(float(patch.get("score", 0.0)) for patch in patches)),
                    "patches": patches,
                })
        offset += frame_patch_count
    if offset != candidate_count:
        raise ValueError("trusted dense raster candidates contain a partial frame")
    return blocks


def _build_blocks_generic(candidates: Sequence[Dict[str, Any]], block_size: int) -> List[Dict[str, Any]]:
    b = max(1, int(block_size))
    grouped: Dict[Tuple[int, int, int], Dict[Tuple[int, int], Dict[str, Any]]] = defaultdict(dict)
    for patch in candidates:
        grouped[(int(patch["frame_id"]), int(patch["y"]) // b, int(patch["x"]) // b)][
            (int(patch["y"]) % b, int(patch["x"]) % b)
        ] = patch
    blocks = []
    for (fid, by, bx), local in grouped.items():
        if len(local) != b * b:
            continue
        patches = [local[(dy, dx)] for dy in range(b) for dx in range(b)]
        blocks.append(_block_from_patches(fid, by, bx, patches))
    return blocks


def _build_blocks(
    candidates: Sequence[Dict[str, Any]],
    block_size: int,
    candidates_dense_raster: bool = False,
) -> List[Dict[str, Any]]:
    b = max(1, int(block_size))
    if bool(candidates_dense_raster):
        return _build_trusted_dense_raster_blocks(candidates, b)
    return _build_blocks_generic(candidates, b)


def pack_rdo_event_candidates(
    candidates: Sequence[Dict[str, Any]],
    canvas_shape: Tuple[int, int],
    block_size: int,
    global_max_canvas: int,
    max_canvas_per_group: int,
    anchor_canvas_count: int = 0,
    strict_group_order: bool = False,
    layout_order: str = "gain",
    lambda_threshold: float = 0.0,
    objective: str = "absolute_gain",
    candidates_dense_raster: bool = False,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    rows, cols = map(int, canvas_shape)
    b = max(1, int(block_size))
    if rows % b or cols % b:
        raise ValueError(f"RDO canvas {canvas_shape} must be divisible by block_size={b}")
    block_capacity = (rows // b) * (cols // b)
    blocks = _build_blocks(candidates, b, candidates_dense_raster=bool(candidates_dense_raster))
    filler_blocks = sorted(blocks, key=lambda x: (-float(x["score"]), x["frame_id"], x["by"], x["bx"]))

    anchors: Dict[Tuple[int, int], List[Dict[str, Any]]] = defaultdict(list)
    p_units: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    candidate_stat_units: List[Dict[str, Any]] = list(blocks)
    for unit in blocks:
        typ, gid = str(unit["unit_type"]), int(unit["group_id"])
        if typ == "anchor":
            anchors[(gid, int(unit["frame_id"]))].append(unit)
        elif typ in {"p_core", "p_reservoir"}:
            p_units[gid].append(unit)
        elif strict_group_order and int(anchor_canvas_count) > 0 and typ == "filler":
            # Strict mode promises to consume the configured canvas budget
            # whenever the GOP contains visual content.  Non-core blocks are
            # therefore eligible as a lower-priority P tail instead of
            # becoming a duplicate-only filler canvas.
            tail = dict(unit)
            tail["unit_type"] = "p_tail"
            tail["patches"] = [dict(p, unit_type="p_tail") for p in unit["patches"]]
            p_units[gid].append(tail)
            candidate_stat_units.append(tail)

    options: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    anchor_options: Dict[int, Dict[str, Any]] = {}
    p_options: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for (gid, fid), units in anchors.items():
        units = sorted(units, key=lambda x: (x["by"], x["bx"]))
        if len(units) == block_capacity:
            option = {"canvas_type": "anchor", "units": units, "gain": sum(x["score"] for x in units), "frame_id": fid}
            options[gid].append(option)
            # A GOP has one anchor.  Keep this separate so strict mode can
            # reserve it before globally allocating P-canvas marginal gains.
            anchor_options[gid] = option
    for gid, units in p_units.items():
        ranked = sorted(units, key=lambda x: (-float(x["score"]), x["frame_id"], x["by"], x["bx"]))
        for start in range(0, len(ranked), block_capacity):
            chunk = ranked[start:start + block_capacity]
            option = {"canvas_type": "rdo_event", "units": chunk, "gain": sum(x["score"] for x in chunk)}
            options[gid].append(option)
            p_options[gid].append(option)
    for gid in options:
        options[gid].sort(key=lambda x: float(x["gain"]), reverse=True)
        options[gid] = options[gid][:max(0, int(max_canvas_per_group))]
    for gid in p_options:
        p_options[gid].sort(key=lambda x: float(x["gain"]), reverse=True)
        # In strict GOP mode the anchor already occupies one group canvas.
        p_options[gid] = p_options[gid][:max(0, int(max_canvas_per_group) - 1)]

    allocation = {gid: 0 for gid in options}
    selected_options: List[Dict[str, Any]] = []
    selected_rank = 0
    stopped_by = "no_candidates"
    if strict_group_order and int(anchor_canvas_count) > 0:
        if objective != "absolute_gain":
            raise ValueError(f"unsupported event RDO objective: {objective}")
        ordered_groups = sorted(anchor_options)
        requested = min(max(0, int(anchor_canvas_count)), max(0, int(global_max_canvas)))
        # The caller has already selected the desired anchor schedule.  If a
        # malformed candidate set lacks an anchor, report a deterministic
        # shortfall instead of silently replacing it with a future GOP frame.
        reserved_groups = ordered_groups[:requested]
        for gid in reserved_groups:
            option = dict(anchor_options[gid])
            option["group_id"] = int(gid)
            selected_options.append(option)
        p_budget = max(0, int(global_max_canvas) - len(selected_options))
        p_allocation = {gid: 0 for gid in reserved_groups}
        selected_p: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
        while sum(p_allocation.values()) < p_budget:
            choices = []
            for gid in reserved_groups:
                idx = p_allocation[gid]
                group_options = p_options.get(gid, [])
                if idx < len(group_options):
                    choices.append((float(group_options[idx]["gain"]), -gid, gid, group_options[idx]))
            if not choices:
                stopped_by = "no_candidates"
                break
            gain, _, gid, option = max(choices)
            if gain < float(lambda_threshold):
                stopped_by = "lambda_threshold"
                break
            selected_p[gid].append(dict(option))
            p_allocation[gid] += 1
        else:
            stopped_by = "global_max_canvas"
        # Output order is causal even though P budgets were assigned globally.
        selected_options = []
        for gid in reserved_groups:
            anchor = dict(anchor_options[gid])
            anchor["group_id"] = int(gid)
            selected_options.append(anchor)
            for option in selected_p[gid]:
                option["group_id"] = int(gid)
                selected_options.append(option)
        allocation = {gid: int(1 + p_allocation.get(gid, 0)) for gid in reserved_groups}
        if len(reserved_groups) < requested:
            stopped_by = "anchor_candidate_shortfall"
    else:
        while len(selected_options) < max(0, int(global_max_canvas)):
            choices = []
            for gid, group_options in options.items():
                idx = allocation[gid]
                if idx < len(group_options):
                    choices.append((float(group_options[idx]["gain"]), -gid, gid, group_options[idx]))
            if not choices:
                stopped_by = "no_candidates"
                break
            gain, _, gid, option = max(choices)
            if objective != "absolute_gain":
                raise ValueError(f"unsupported event RDO objective: {objective}")
            if gain < float(lambda_threshold):
                stopped_by = "lambda_threshold"
                break
            option = dict(option)
            option["group_id"] = int(gid)
            selected_options.append(option)
            allocation[gid] += 1
    if len(selected_options) >= int(global_max_canvas):
        stopped_by = "global_max_canvas"

    if strict_group_order and str(layout_order) == "source_time":
        # The training task encoder applies the same 3x3 raster-to-block
        # permutation as the image processor.  Pack complete 3x3 source
        # blocks in source-time order here so that its post-permutation token
        # sequence is frame-id ordered, rather than gain ordered.
        ordered_options: List[Dict[str, Any]] = []
        for gid in sorted({int(x["group_id"]) for x in selected_options}):
            group_options = [x for x in selected_options if int(x["group_id"]) == gid]
            anchors_for_group = [x for x in group_options if x["canvas_type"] == "anchor"]
            p_for_group = [x for x in group_options if x["canvas_type"] != "anchor"]
            ordered_options.extend(anchors_for_group)
            if not p_for_group:
                continue
            selected_blocks = [u for option in p_for_group for u in option["units"]]
            needed = len(p_for_group) * block_capacity
            local_fillers = [x for x in filler_blocks if int(x["group_id"]) == gid]
            if not local_fillers:
                # Strict GOP layout may not borrow from another GOP.  If a
                # group consists entirely of selected core blocks, reuse one
                # of those local blocks as visual filler instead.
                local_fillers = selected_blocks
            layout_blocks = list(selected_blocks)
            filler_index = 0
            while len(layout_blocks) < needed:
                filler = dict(local_fillers[filler_index % len(local_fillers)])
                filler_index += 1
                filler["unit_type"] = "filler"
                filler["patches"] = [dict(p, unit_type="filler") for p in filler["patches"]]
                layout_blocks.append(filler)
            layout_blocks.sort(key=lambda x: (int(x["frame_id"]), int(x["by"]), int(x["bx"])))
            for index, option in enumerate(p_for_group):
                block_slice = layout_blocks[index * block_capacity:(index + 1) * block_capacity]
                rebuilt = dict(option)
                rebuilt["units"] = [x for x in block_slice if str(x["unit_type"]) != "filler"]
                rebuilt["layout_units"] = block_slice
                ordered_options.append(rebuilt)
        selected_options = ordered_options

    for canvas_index, option in enumerate(selected_options):
        option["selected_canvas_budget_index"] = int(canvas_index)
        for unit in option["units"]:
            unit["selected_rank"] = int(selected_rank)
            unit["selected_canvas_budget_index"] = int(canvas_index)
            selected_rank += 1

    selected_keys = {
        (u["frame_id"], u["by"], u["bx"])
        for option in selected_options for u in option["units"]
    }
    filler_blocks_by_group: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for block in filler_blocks:
        filler_blocks_by_group[int(block["group_id"])].append(block)
    filler_cursor = 0
    canvases = []
    for option in selected_options:
        units = list(option.get("layout_units", option["units"]))
        group_filler_cursor = 0
        group_fillers = filler_blocks_by_group.get(int(option["group_id"]), [])
        while len(units) < block_capacity:
            # A strict GOP canvas may only borrow visual filler from its own
            # GOP.  This prevents a canvas before the next I-frame from
            # leaking source patches from a future group.
            if strict_group_order:
                # Do not fall back to the global pool: that can pull a future
                # GOP into a canvas before its anchor.  Repeating an already
                # selected local block is preferable to cross-GOP leakage.
                pool = group_fillers or units
                cursor = group_filler_cursor
            else:
                pool = filler_blocks
                cursor = filler_cursor
            candidate = pool[cursor % len(pool)]
            if strict_group_order:
                group_filler_cursor += 1
            else:
                filler_cursor += 1
            filler = dict(candidate)
            filler["unit_type"] = "filler"
            filler["patches"] = [dict(p, unit_type="filler") for p in candidate["patches"]]
            units.append(filler)
        # Place each 3x3 source block into a block-aligned 3x3 region of the
        # canvas, matching dense_event_canvas_packer.expand_units().
        patch_capacity = rows * cols
        block_cols = cols // b
        slots: List[Tuple[Dict[str, Any], str]] = [(units[0]["patches"][0], "filler")] * patch_capacity
        for unit_idx, unit in enumerate(units):
            role = "filler" if unit["unit_type"] == "filler" else "rdo_core"
            dst_by, dst_bx = divmod(unit_idx, block_cols)
            for dy in range(b):
                for dx in range(b):
                    src_patch = unit["patches"][dy * b + dx]
                    slot_idx = (dst_by * b + dy) * cols + (dst_bx * b + dx)
                    slots[slot_idx] = (src_patch, role)
        canvases.append({
            "canvas_type": option["canvas_type"], "slots": slots,
            "units": units, "score": float(option["gain"]),
            "group_id": int(option["group_id"]),
        })

    selected_units = [u for option in selected_options for u in option["units"]]
    type_gain = defaultdict(float)
    type_candidate_gain = defaultdict(float)
    type_candidate_count = defaultdict(int)
    for unit in candidate_stat_units:
        if str(unit["unit_type"]) in {"anchor", "p_core", "p_reservoir", "p_tail"}:
            type_candidate_gain[str(unit["unit_type"])] += float(unit["score"])
            type_candidate_count[str(unit["unit_type"])] += 1
    for unit in selected_units:
        type_gain[str(unit["unit_type"])] += float(unit["score"])
    total_candidate_units = sum(str(x["unit_type"]) in {"anchor", "p_core", "p_reservoir", "p_tail"} for x in candidate_stat_units)
    temporal_purity = []
    for canvas in canvases:
        counts = defaultdict(int)
        for unit in canvas["units"]:
            if unit["unit_type"] != "filler":
                counts[int(unit["frame_id"])] += 1
        temporal_purity.append(max(counts.values()) / max(1, sum(counts.values())) if counts else 0.0)
    top_groups = sorted(allocation, key=lambda gid: (allocation[gid], sum(x["gain"] for x in options[gid][:allocation[gid]])), reverse=True)
    selected_anchor_canvas_count = sum(c["canvas_type"] == "anchor" for c in canvases)
    selected_p_canvas_count = len(canvases) - selected_anchor_canvas_count
    # Define the P budget after the anchors that actually materialized.  This
    # keeps P shortfall separate from a missing requested anchor or any total
    # budget shortfall caused by lambda/no-candidate stopping.
    p_canvas_budget = max(0, int(global_max_canvas) - selected_anchor_canvas_count)
    return canvases, {
        "rdo_selected_unit_count": len(selected_units),
        "rdo_candidate_unit_count": int(total_candidate_units),
        "rdo_selected_unit_retention_ratio": len(selected_units) / max(1, total_candidate_units),
        "rdo_selected_bitcost": float(sum(type_gain.values())),
        "rdo_selected_anchor_bitcost": float(type_gain["anchor"]),
        "rdo_selected_p_core_bitcost": float(type_gain["p_core"]),
        "rdo_selected_p_reservoir_bitcost": float(type_gain["p_reservoir"]),
        "rdo_selected_p_tail_bitcost": float(type_gain["p_tail"]),
        "p_core_retention_ratio": float(type_gain["p_core"]) / max(1e-12, float(type_candidate_gain["p_core"])) if type_candidate_gain["p_core"] else 0.0,
        "p_reservoir_retention_ratio": float(type_gain["p_reservoir"]) / max(1e-12, float(type_candidate_gain["p_reservoir"])) if type_candidate_gain["p_reservoir"] else 0.0,
        "anchor_retention_ratio": float(type_gain["anchor"]) / max(1e-12, float(type_candidate_gain["anchor"])) if type_candidate_gain["anchor"] else 0.0,
        "rdo_canvas_count": len(canvases),
        "total_canvas_shortfall": max(0, int(global_max_canvas) - len(canvases)),
        "p_canvas_budget": int(p_canvas_budget),
        "selected_p_canvas_count": int(selected_p_canvas_count),
        "p_canvas_shortfall": max(0, int(p_canvas_budget) - int(selected_p_canvas_count)),
        "rdo_strict_group_order": bool(strict_group_order and int(anchor_canvas_count) > 0),
        "rdo_layout_order": str(layout_order),
        "requested_anchor_canvas_count": int(anchor_canvas_count),
        "selected_anchor_canvas_count": int(selected_anchor_canvas_count),
        "anchor_canvas_shortfall": max(0, int(anchor_canvas_count) - int(selected_anchor_canvas_count)),
        "rdo_canvas_type_counts": dict((kind, sum(c["canvas_type"] == kind for c in canvases)) for kind in {c["canvas_type"] for c in canvases}),
        "rdo_group_allocation": {str(k): int(v) for k, v in allocation.items()},
        "rdo_top_groups_by_canvas": [int(x) for x in top_groups[:10]],
        "rdo_top_groups_by_gain": [int(x) for x in sorted(options, key=lambda gid: sum(o["gain"] for o in options[gid]), reverse=True)[:10]],
        "rdo_stopped_by": stopped_by,
        "temporal_purity_mean": sum(temporal_purity) / len(temporal_purity) if temporal_purity else 0.0,
        "anchor_canvas_count": sum(c["canvas_type"] == "anchor" for c in canvases),
        "p_reservoir_canvas_count": sum(any(u["unit_type"] == "p_reservoir" for u in c["units"]) for c in canvases),
        "selected_units": [{
            "group_id": int(u["group_id"]), "frame_id": int(u["frame_id"]),
            "source_y": int(u["by"] * b), "source_x": int(u["bx"] * b),
            "unit_type": str(u["unit_type"]), "score": float(u["score"]),
            "selected_rank": int(u["selected_rank"]),
            "selected_canvas_budget_index": int(u["selected_canvas_budget_index"]),
        } for u in selected_units],
    }
