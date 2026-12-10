from codec_selector.plugins.packers.rdo_event_canvas_packer import (
    _build_blocks,
    _build_blocks_generic,
    _build_dense_raster_blocks,
    _build_trusted_dense_raster_blocks,
    pack_rdo_event_candidates,
)


def test_dense_raster_block_fast_path_matches_generic_fallback():
    candidates = []
    for frame_id, unit_type in [(0, "anchor"), (1, "p_core")]:
        for y in range(6):
            for x in range(6):
                candidates.append({
                    "frame_id": frame_id,
                    "y": y,
                    "x": x,
                    "grid_h": 6,
                    "grid_w": 6,
                    "group_id": 0,
                    "unit_type": unit_type,
                    "score": float(frame_id * 100 + y * 10 + x),
                })

    fast = _build_dense_raster_blocks(candidates, 3)
    assert fast is not None
    generic = _build_blocks_generic(candidates, 3)

    def normalized(blocks):
        return {
            (block["frame_id"], block["by"], block["bx"]): (
                block["group_id"],
                block["unit_type"],
                block["score"],
                [(patch["frame_id"], patch["y"], patch["x"]) for patch in block["patches"]],
            )
            for block in blocks
        }

    assert normalized(fast) == normalized(generic)
    assert normalized(_build_trusted_dense_raster_blocks(candidates, 3)) == normalized(generic)
    shuffled = list(reversed(candidates))
    assert _build_dense_raster_blocks(shuffled, 3) is None
    assert normalized(_build_blocks(shuffled, 3)) == normalized(_build_blocks_generic(shuffled, 3))


def test_rdo_packer_materializes_every_selected_unit_without_second_topk():
    candidates = []
    for frame_id, unit_type, group_id in [(0, "anchor", 0), (1, "p_core", 0), (2, "p_reservoir", 0)]:
        for y in range(6):
            for x in range(6):
                candidates.append({
                    "frame_id": frame_id, "y": y, "x": x,
                    "group_id": group_id, "unit_type": unit_type,
                    "score": float(100 - frame_id * 10 + y + x),
                })
    canvases, stats = pack_rdo_event_candidates(
        candidates, canvas_shape=(6, 6), block_size=3,
        global_max_canvas=3, max_canvas_per_group=3,
    )
    assert len(canvases) == stats["rdo_canvas_count"] == 3
    assert stats["rdo_selected_unit_count"] == 12
    materialized = sum(
        1 for canvas in canvases for unit in canvas["units"]
        if unit["unit_type"] != "filler"
    )
    assert materialized == stats["rdo_selected_unit_count"]
    assert stats["rdo_selected_p_reservoir_bitcost"] > 0
    assert stats["p_reservoir_retention_ratio"] == 1.0
    assert all(len(canvas["slots"]) == 36 for canvas in canvases)


def test_strict_gop_order_reserves_anchors_and_never_uses_future_group_fillers():
    candidates = []
    for frame_id, unit_type, group_id, score in [
        (0, "anchor", 0, 100.0), (1, "p_core", 0, 80.0),
        (10, "anchor", 1, 90.0), (11, "p_core", 1, 70.0),
    ]:
        for y in range(6):
            for x in range(6):
                candidates.append({
                    "frame_id": frame_id, "y": y, "x": x,
                    "group_id": group_id, "unit_type": unit_type,
                    "score": score + y + x,
                })
    canvases, stats = pack_rdo_event_candidates(
        candidates, canvas_shape=(6, 6), block_size=3,
        global_max_canvas=4, max_canvas_per_group=2,
        anchor_canvas_count=2, strict_group_order=True,
    )
    assert [canvas["canvas_type"] for canvas in canvases] == ["anchor", "rdo_event", "anchor", "rdo_event"]
    assert [canvas["group_id"] for canvas in canvases] == [0, 0, 1, 1]
    assert stats["selected_anchor_canvas_count"] == 2
    assert stats["anchor_canvas_shortfall"] == 0
    assert stats["rdo_strict_group_order"] is True
    assert all(len(canvas["slots"]) == 36 for canvas in canvases)
    assert all(
        int(item[0]["group_id"]) == int(canvas["group_id"])
        for canvas in canvases for item in canvas["slots"]
    )


def test_source_time_layout_makes_strict_gop_blocks_monotonic_by_source_frame():
    candidates = []
    for frame_id, unit_type, group_id, score in [
        (0, "anchor", 0, 100.0), (2, "p_core", 0, 80.0), (1, "filler", 0, 70.0),
        (10, "anchor", 1, 90.0), (12, "p_core", 1, 75.0), (11, "filler", 1, 65.0),
    ]:
        for y in range(6):
            for x in range(6):
                candidates.append({
                    "frame_id": frame_id, "y": y, "x": x,
                    "group_id": group_id, "unit_type": unit_type,
                    "score": score + y + x,
                })
    canvases, stats = pack_rdo_event_candidates(
        candidates, canvas_shape=(6, 6), block_size=3,
        global_max_canvas=6, max_canvas_per_group=3,
        anchor_canvas_count=2, strict_group_order=True,
        layout_order="source_time",
    )
    # Slots are already in destination block-raster order.  One item per 3x3
    # block therefore matches the post-merge timestamp sequence.
    block_starts = [0, 3, 18, 21]
    block_frames = [
        int(canvas["slots"][slot_index][0]["frame_id"])
        for canvas in canvases for slot_index in block_starts
    ]
    assert block_frames == sorted(block_frames)
    assert stats["rdo_layout_order"] == "source_time"


def test_strict_gop_reuses_local_core_when_no_local_filler_exists():
    candidates = []
    # Group 0 has an anchor and only one selected P block.  Group 1 supplies
    # a filler candidate that old strict layout incorrectly borrowed.
    for y in range(6):
        for x in range(6):
            candidates.append({
                "frame_id": 0, "y": y, "x": x, "group_id": 0,
                "unit_type": "anchor", "score": 100.0,
            })
            candidates.append({
                "frame_id": 10, "y": y, "x": x, "group_id": 1,
                "unit_type": "anchor", "score": 90.0,
            })
    for y in range(3):
        for x in range(3):
            candidates.append({
                "frame_id": 1, "y": y, "x": x, "group_id": 0,
                "unit_type": "p_core", "score": 80.0,
            })
            candidates.append({
                "frame_id": 11, "y": y, "x": x, "group_id": 1,
                "unit_type": "filler", "score": 70.0,
            })
    canvases, _ = pack_rdo_event_candidates(
        candidates, canvas_shape=(6, 6), block_size=3,
        global_max_canvas=3, max_canvas_per_group=2,
        anchor_canvas_count=2, strict_group_order=True,
        layout_order="source_time",
    )
    p_canvas = canvases[1]
    assert p_canvas["group_id"] == 0
    assert {int(item[0]["group_id"]) for item in p_canvas["slots"]} == {0}


def test_shortfall_metrics_separate_p_and_total_budget():
    candidates = [
        {"frame_id": 0, "y": y, "x": x, "group_id": 0,
         "unit_type": "anchor", "score": 100.0}
        for y in range(6) for x in range(6)
    ]
    canvases, stats = pack_rdo_event_candidates(
        candidates, canvas_shape=(6, 6), block_size=3,
        global_max_canvas=3, max_canvas_per_group=3,
        anchor_canvas_count=1, strict_group_order=True,
    )
    assert len(canvases) == 1
    assert stats["total_canvas_shortfall"] == 2
    assert stats["p_canvas_budget"] == 2
    assert stats["selected_p_canvas_count"] == 0
    assert stats["p_canvas_shortfall"] == 2
    assert stats["anchor_canvas_shortfall"] == 0
