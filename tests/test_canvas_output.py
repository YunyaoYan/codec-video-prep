from pathlib import Path

import numpy as np

from codec_selector.plugins.packers.collage import save_canvases
from codec_selector.codec_patch_gop.scoring import score_map_to_patch_scores
from codec_selector.codec_patch_gop.video_processor import bitcost_item_to_patch_scores, bitcost_item_to_score_map


def test_npy_chunk_is_mmap_loadable(tmp_path: Path):
    canvases = np.arange(2 * 12 * 18 * 3, dtype=np.uint8).reshape(2, 12, 18, 3)
    files = save_canvases(canvases, str(tmp_path), fmt="npy_chunk")
    assert files == ["canvases.npy"]
    loaded = np.load(tmp_path / files[0], mmap_mode="r")
    assert isinstance(loaded, np.memmap)
    assert np.array_equal(loaded, canvases)


def test_patch_grid_score_matches_legacy_pixel_map():
    rng = np.random.default_rng(9)
    item = {"sub_mb_bit_cost": rng.integers(0, 1000, (34, 60), dtype=np.int32)}
    legacy = score_map_to_patch_scores(
        bitcost_item_to_score_map(item, 240, 432, grid="sub", pct=99.0, log_scale=True),
        patch=16,
    )
    direct = bitcost_item_to_patch_scores(
        item, hb=15, wb=27, grid="sub", pct=99.0, log_scale=True, patch=16,
    )
    assert np.allclose(direct, legacy, rtol=1e-6, atol=1e-4)
