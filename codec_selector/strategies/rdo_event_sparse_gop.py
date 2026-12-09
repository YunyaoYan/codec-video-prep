"""Metadata-only adapter for the existing RDO Event Sparse GOP packer."""

from typing import Any, Callable, Dict, List, Sequence, Tuple

import numpy as np

from codec_selector.planning.selection_plan import (
    CanvasPlan,
    FrameRef,
    PatchRef,
    SelectionGroupPlan,
    SelectionPlan,
)
from codec_selector.strategies.base import StrategyRequirements


RdoPacker = Callable[..., Tuple[List[Dict[str, Any]], Dict[str, Any]]]


def _has_pixel_array(value: Any) -> bool:
    if isinstance(value, np.ndarray):
        return value.ndim >= 2
    if isinstance(value, dict):
        pixels = value.get("rgb")
        return isinstance(pixels, np.ndarray) and pixels.ndim >= 2
    if isinstance(value, (list, tuple)):
        return any(
            (isinstance(item, np.ndarray) and item.ndim >= 2)
            or (
                isinstance(item, dict)
                and isinstance(item.get("rgb"), np.ndarray)
                and item["rgb"].ndim >= 2
            )
            for item in value
        )
    return False


def _post_merge_source_frames(plan: SelectionPlan, block_size: int) -> List[int]:
    """Return the frame sequence seen after downstream block-raster merge."""

    b = int(block_size)
    frames: List[int] = []
    for group in plan.groups:
        for canvas in group.canvases:
            rows, cols = [int(x) for x in canvas.metadata["canvas_shape"]]
            for block_y in range(rows // b):
                for block_x in range(cols // b):
                    slot_index = (block_y * b) * cols + (block_x * b)
                    patch = canvas.patches[slot_index]
                    frames.append(int(patch.source_frame_id_compat))
    return frames


def validate_rdo_event_plan(plan: SelectionPlan) -> Dict[str, Any]:
    """Validate RDO-specific invariants without changing allocator output."""

    diagnostics = plan.diagnostics
    stats = diagnostics["packer_stats"]
    strict = bool(diagnostics["strict_group_order"])
    layout_order = str(diagnostics["layout_order"])
    block_size = int(diagnostics["block_size"])

    materialized_units: List[Dict[str, Any]] = []
    no_cross_gop_filler = True
    for group in plan.groups:
        for canvas in group.canvases:
            canvas_group_id = int(canvas.metadata["group_id"])
            for patch in canvas.patches:
                item = patch.metadata["item"]
                if strict and patch.role == "filler" and int(item.get("group_id", -1)) != canvas_group_id:
                    no_cross_gop_filler = False
            materialized_units.extend(
                unit for unit in canvas.metadata["unit_headers"]
                if str(unit.get("unit_type")) != "filler"
            )

    def unit_key(unit: Dict[str, Any]) -> Tuple[int, int, int, int, str]:
        source_y = int(unit.get("source_y", int(unit.get("by", 0)) * block_size))
        source_x = int(unit.get("source_x", int(unit.get("bx", 0)) * block_size))
        return (
            int(unit["group_id"]),
            int(unit["frame_id"]),
            source_y,
            source_x,
            str(unit["unit_type"]),
        )

    selected_units = list(stats["selected_units"])
    selected_keys = [unit_key(unit) for unit in selected_units]
    materialized_keys = [unit_key(unit) for unit in materialized_units]
    reservoir_selected = [key for key in selected_keys if key[-1] == "p_reservoir"]
    reservoir_materialized = [key for key in materialized_keys if key[-1] == "p_reservoir"]
    p_tail_selected = [key for key in selected_keys if key[-1] == "p_tail"]
    p_tail_materialized = [key for key in materialized_keys if key[-1] == "p_tail"]

    total_shortfall_ok = int(stats["total_canvas_shortfall"]) == max(
        0,
        int(diagnostics["global_max_canvas"]) - int(stats["rdo_canvas_count"]),
    )
    p_shortfall_ok = int(stats["p_canvas_shortfall"]) == max(
        0,
        int(stats["p_canvas_budget"]) - int(stats["selected_p_canvas_count"]),
    )
    anchor_shortfall_ok = int(stats["anchor_canvas_shortfall"]) == max(
        0,
        int(stats["requested_anchor_canvas_count"]) - int(stats["selected_anchor_canvas_count"]),
    )
    post_merge_frames = _post_merge_source_frames(plan, block_size=block_size)
    post_merge_monotonic = post_merge_frames == sorted(post_merge_frames)
    report = {
        "objective_is_absolute_gain": str(diagnostics["objective"]) == "absolute_gain",
        "selected_unit_materialization_closure": sorted(selected_keys) == sorted(materialized_keys),
        "strict_gop_no_cross_group_filler": (not strict) or no_cross_gop_filler,
        "reservoir_selection_materialization_closure": sorted(reservoir_selected) == sorted(reservoir_materialized),
        "p_tail_is_independent_unit_type": sorted(p_tail_selected) == sorted(p_tail_materialized),
        "total_canvas_shortfall_consistent": total_shortfall_ok,
        "p_canvas_shortfall_consistent": p_shortfall_ok,
        "anchor_canvas_shortfall_consistent": anchor_shortfall_ok,
        "post_merge_source_time_monotonic": (
            True if not (strict and layout_order == "source_time") else post_merge_monotonic
        ),
        "post_merge_source_frames": post_merge_frames,
    }
    failed = [name for name, passed in report.items() if name != "post_merge_source_frames" and not passed]
    if failed:
        raise ValueError(f"RDO Event SelectionPlan invariant failure: {', '.join(failed)}")
    return report


class RdoEventSparseGopStrategy:
    """Wrap the current RDO allocator as a metadata-only planning stage."""

    requirements = StrategyRequirements(
        bitcost=True,
        motion_vectors=False,
        residuals=False,
        preview_pixels=False,
        full_pixels_before_plan=False,
        planning_scope="sampled_frames",
    )

    def __init__(self, packer: RdoPacker) -> None:
        self._packer = packer

    def build_plan(
        self,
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
        validate_metadata_only: bool = True,
        candidates_dense_raster: bool = False,
    ) -> SelectionPlan:
        if str(objective) != "absolute_gain":
            raise ValueError(f"unsupported event RDO objective: {objective}")
        if bool(validate_metadata_only) and _has_pixel_array(candidates):
            raise ValueError("RDO Event SelectionPlan candidates must not contain decoded pixel arrays")
        packer_kwargs = dict(
            canvas_shape=canvas_shape,
            block_size=int(block_size),
            global_max_canvas=int(global_max_canvas),
            max_canvas_per_group=int(max_canvas_per_group),
            anchor_canvas_count=int(anchor_canvas_count),
            strict_group_order=bool(strict_group_order),
            layout_order=str(layout_order),
            lambda_threshold=float(lambda_threshold),
            objective=str(objective),
        )
        if bool(candidates_dense_raster):
            packer_kwargs["candidates_dense_raster"] = True
        packed, stats = self._packer(candidates, **packer_kwargs)

        groups: List[SelectionGroupPlan] = []
        current_group_id = None
        current_canvases: List[CanvasPlan] = []
        current_frame_ids: List[int] = []

        def flush_group() -> None:
            if not current_canvases:
                return
            groups.append(SelectionGroupPlan(
                group_index=len(groups),
                frame_ids=tuple(dict.fromkeys(current_frame_ids)),
                canvases=tuple(current_canvases),
                metadata={"source_group_id": int(current_group_id)},
            ))

        for canvas_index, packed_canvas in enumerate(packed):
            group_id = int(packed_canvas["group_id"])
            if current_group_id is not None and group_id != current_group_id:
                flush_group()
                current_canvases = []
                current_frame_ids = []
            current_group_id = group_id
            patches: List[PatchRef] = []
            for item, role in packed_canvas["slots"]:
                item_copy = dict(item)
                frame_id = int(item_copy["frame_id"])
                sample_index = int(item_copy.get("frame_index", frame_id))
                current_frame_ids.append(frame_id)
                patches.append(PatchRef(
                    frame=FrameRef(frame_id_compat=frame_id, sample_index=sample_index),
                    source_frame_id_compat=frame_id,
                    patch_y=int(item_copy["y"]),
                    patch_x=int(item_copy["x"]),
                    role=str(role),
                    is_filler=str(role) == "filler",
                    metadata={"item": item_copy},
                ))
            canvas_metadata = {
                key: value
                for key, value in packed_canvas.items()
                if key not in {"slots", "units"}
            }
            canvas_metadata["unit_headers"] = [
                {key: value for key, value in unit.items() if key != "patches"}
                for unit in packed_canvas["units"]
            ]
            canvas_metadata["canvas_shape"] = [int(canvas_shape[0]), int(canvas_shape[1])]
            current_canvases.append(CanvasPlan(
                name=f"{packed_canvas['canvas_type']}_{canvas_index}",
                patches=tuple(patches),
                metadata=canvas_metadata,
            ))
        flush_group()

        plan = SelectionPlan(
            strategy="rdo_event_sparse_gop",
            requirements=self.requirements.to_dict(),
            groups=tuple(groups),
            diagnostics={
                "objective": str(objective),
                "strict_group_order": bool(strict_group_order and int(anchor_canvas_count) > 0),
                "layout_order": str(layout_order),
                "block_size": int(block_size),
                "canvas_shape": [int(canvas_shape[0]), int(canvas_shape[1])],
                "global_max_canvas": int(global_max_canvas),
                "max_canvas_per_group": int(max_canvas_per_group),
                "anchor_canvas_count": int(anchor_canvas_count),
                "packer_stats": dict(stats),
            },
        )
        plan.validate(patches_per_canvas=int(canvas_shape[0]) * int(canvas_shape[1]))
        plan.diagnostics["invariant_report"] = validate_rdo_event_plan(plan)
        return plan


def materialize_rdo_event_plan(plan: SelectionPlan) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Recreate the packer's metadata canvases from a SelectionPlan."""

    if plan.strategy != "rdo_event_sparse_gop":
        raise ValueError(f"cannot materialize {plan.strategy!r} with the RDO Event adapter")
    packed: List[Dict[str, Any]] = []
    block_size = int(plan.diagnostics["block_size"])
    for group in plan.groups:
        for canvas in group.canvases:
            packed_canvas = {
                key: value
                for key, value in canvas.metadata.items()
                if key not in {"canvas_shape", "unit_headers"}
            }
            packed_canvas["slots"] = [
                (dict(patch.metadata["item"]), str(patch.role))
                for patch in canvas.patches
            ]
            rows, cols = [int(x) for x in canvas.metadata["canvas_shape"]]
            block_cols = int(cols // block_size)
            units: List[Dict[str, Any]] = []
            for unit_index, header in enumerate(canvas.metadata["unit_headers"]):
                dst_by, dst_bx = divmod(unit_index, block_cols)
                unit_patches: List[Dict[str, Any]] = []
                for dy in range(block_size):
                    for dx in range(block_size):
                        slot_index = (dst_by * block_size + dy) * cols + (dst_bx * block_size + dx)
                        unit_patches.append(dict(canvas.patches[slot_index].metadata["item"]))
                units.append({**header, "patches": unit_patches})
            packed_canvas["units"] = units
            packed.append(packed_canvas)
    return packed, dict(plan.diagnostics["packer_stats"])
