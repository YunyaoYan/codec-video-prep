import numpy as np

from codec_selector.plugins.packers.dense_event_canvas_packer import pack_event_sparse_candidates


def _candidates(frames=4, grid=4):
    out = []
    for frame_id in range(frames):
        for y in range(grid):
            for x in range(grid):
                out.append({
                    "frame_id": frame_id, "y": y, "x": x,
                    "grid_h": grid, "grid_w": grid,
                    "group_id": frame_id // 2,
                    "score": float(frame_id + y + x),
                    "event_score": float(frame_id),
                    "is_anchor": frame_id in (0, 2),
                    "is_core": frame_id == 1 and y == 1 and x < 3,
                    "rgb": np.full((2, 2, 3), frame_id + 1, dtype=np.uint8),
                })
    return out


def test_dense_packer_uses_exact_budget_and_only_valid_real_slots():
    canvases, stats = pack_event_sparse_candidates(
        _candidates(), sample_budget=3, canvas_shape=(4, 4),
        min_core_open_ratio=0.35, residual_open_ratio=0.5,
    )
    assert len(canvases) == stats["sample_budget_used"] == 3
    for canvas in canvases:
        assert len(canvas["slots"]) == 16
        for patch, role in canvas["slots"]:
            assert role in {"core", "context", "filler"}
            assert patch["frame_id"] >= 0
            assert 0 <= patch["y"] < patch["grid_h"]
            assert 0 <= patch["x"] < patch["grid_w"]
            assert np.any(patch["rgb"])
    assert np.isclose(
        stats["avg_core_patch_ratio"] + stats["avg_context_patch_ratio"] + stats["avg_filler_patch_ratio"],
        1.0,
    )


def test_small_group_goes_to_residual_instead_of_opening_event_canvas():
    candidates = _candidates(frames=3, grid=4)
    canvases, stats = pack_event_sparse_candidates(
        candidates, sample_budget=1, canvas_shape=(4, 4),
        min_core_open_ratio=0.5, residual_open_ratio=0.9,
        replace_filler_with_residual=True,
    )
    assert stats["num_event_canvas"] == 0
    assert len(canvases) == 1
    assert any(role == "core" for _, role in canvases[0]["slots"])


def test_anchor_canvas_preserves_full_frame_raster_order():
    candidates = _candidates(frames=2, grid=4)
    for patch in candidates:
        patch["is_core"] = bool(patch["is_anchor"] or patch["is_core"])
    canvases, _ = pack_event_sparse_candidates(
        candidates, sample_budget=1, canvas_shape=(4, 4),
    )
    anchor = next(c for c in canvases if c["canvas_type"] == "anchor")
    positions = [(p["y"], p["x"]) for p, role in anchor["slots"]]
    assert positions == [(y, x) for y in range(4) for x in range(4)]
    assert all(role == "core" for _, role in anchor["slots"])


def test_non_anchor_slots_and_canvas_order_are_source_ordered():
    candidates = _candidates(frames=4, grid=4)
    for patch in candidates:
        patch["is_core"] = bool(patch["is_anchor"] or patch["is_core"])
    canvases, _ = pack_event_sparse_candidates(
        candidates, sample_budget=4, canvas_shape=(4, 4),
        min_core_open_ratio=0.1, residual_open_ratio=0.1,
    )
    canvas_first_frames = [min(p["frame_id"] for p, _ in c["slots"]) for c in canvases]
    assert canvas_first_frames == sorted(canvas_first_frames)
    for canvas in canvases:
        if canvas["canvas_type"] == "anchor":
            continue
        keys = [(p["frame_id"], p["x"], p["y"]) for p, _ in canvas["slots"]]
        assert keys == sorted(keys)


def test_block_aligned_packer_keeps_each_destination_merge_block_coherent():
    candidates = _candidates(frames=4, grid=6)
    for patch in candidates:
        patch["is_anchor"] = False
        patch["is_core"] = patch["frame_id"] == 1 and patch["y"] < 4
    canvases, stats = pack_event_sparse_candidates(
        candidates,
        sample_budget=2,
        canvas_shape=(6, 6),
        min_core_open_ratio=0.1,
        residual_open_ratio=0.1,
        block_size=3,
    )
    assert stats["block_aligned"] is True
    assert len(canvases) == 2
    b = 3
    cols = 6
    for canvas in canvases:
        assert len(canvas["slots"]) == 36
        for dst_by in range(0, 6, b):
            for dst_bx in range(0, 6, b):
                source_blocks = set()
                for dy in range(b):
                    for dx in range(b):
                        slot_idx = (dst_by + dy) * cols + dst_bx + dx
                        patch, _ = canvas["slots"][slot_idx]
                        source_blocks.add((patch["frame_id"], patch["y"] // b, patch["x"] // b))
                assert len(source_blocks) == 1


def test_dense_packer_can_reserve_anchor_canvases_during_topk_selection():
    candidates = _candidates(frames=5, grid=4)
    for patch in candidates:
        patch["is_anchor"] = patch["frame_id"] in (0, 1, 2)
        patch["is_core"] = bool(patch["is_anchor"] or patch["frame_id"] in (3, 4))
        patch["score"] = 1.0 if patch["is_anchor"] else 100.0
    canvases, stats = pack_event_sparse_candidates(
        candidates,
        sample_budget=3,
        canvas_shape=(4, 4),
        min_core_open_ratio=0.1,
        residual_open_ratio=0.1,
        min_anchor_canvas_ratio=2 / 3,
    )
    assert stats["min_anchor_canvas"] == 2
    assert sum(c["canvas_type"] == "anchor" for c in canvases) >= 2
