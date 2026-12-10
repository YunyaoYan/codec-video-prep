"""Consumer contract tests: configuration, lifecycle and persisted layout."""
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from codec_video_prep import build_inference_config, prepare_video, load_inference_result
from codec_video_prep.inference import STRATEGIES


def test_profiles_keep_algorithms_distinct():
    p = build_inference_config("in.mp4", "out", strategy="adaptive_pwindow")
    assert p.grouping_mode == "adaptive_pwindow" and p.pwindow_segments == 16
    r = build_inference_config("in.mp4", "out", strategy="adaptive_rdo")
    assert r.grouping_mode == "event_sparse_gop" and r.event_adaptive_canvas_budget
    assert r.event_rdo_global_max_canvas == 64 and r.event_rdo_anchor_canvas_count == 16
    assert r.event_rdo_layout_order == "source_time" and r.event_sparse_dense_pack
    q = build_inference_config("in.mp4", "out", strategy="readiness")
    assert q.readiness_sum_threshold_mode == "auto" and q.temporal_pack_order
    assert (q.min_group_frames, q.max_group_frames) == (32, 64)


@pytest.mark.parametrize("options", [{"strategy": "adpative_rdo"}, {"num_sampled_frames": 0},
                                     {"grouping_mode": "fixed"}, {"max_pixel": 100},
                                     {"pwindow_energy_floor": float("nan")}])
def test_invalid_input_fails_before_output(options, tmp_path):
    with pytest.raises((TypeError, ValueError)):
        prepare_video("missing.mp4", str(tmp_path / "out"), **options)
    assert not (tmp_path / "out").exists()


def write_fake_output(cfg):
    root = Path(cfg.out_dir)
    Image.new("RGB", (32, 32), (12, 34, 56)).save(root / "canvas_000.png")
    np.save(root / "src_patch_position.npy", np.array([[0, 0, 0], [1, 0, 1],
                                                     [2, 1, 0], [-1, -1, -1]], np.int32))
    np.save(root / "frame_ids.npy", np.array([0, 1, 2], np.int32))
    (root / "meta.json").write_text(json.dumps(dict(canvas_files=["canvas_000.png"],
        S_full=4, hb_wb=[2, 2], patch=16, fps=2.0)))


def test_result_is_relocatable_and_does_not_reuse_outputs(monkeypatch, tmp_path):
    import codec_selector.core.pipeline as pipeline
    monkeypatch.setattr(pipeline, "run_bitcost_readiness", write_fake_output)
    video = tmp_path / "video.mp4"; video.touch()
    result = prepare_video(str(video), str(tmp_path / "out"))
    assert result.images[0].getpixel((0, 0)) == (12, 34, 56)
    np.testing.assert_array_equal(result.patch_times_seconds, [0, .5, 1, -1])
    with pytest.raises(FileExistsError):
        prepare_video(str(video), result.out_dir)
    moved = tmp_path / "moved"; Path(result.out_dir).rename(moved)
    assert load_inference_result(str(moved)).images[0].size == (32, 32)


def test_failed_producer_cannot_be_loaded(monkeypatch, tmp_path):
    import codec_selector.core.pipeline as pipeline
    def fail(cfg):
        (Path(cfg.out_dir) / "partial").write_text("evidence")
        raise RuntimeError("decoder failed")
    monkeypatch.setattr(pipeline, "run_bitcost_readiness", fail)
    video = tmp_path / "video.mp4"; video.touch()
    out = tmp_path / "out"
    with pytest.raises(RuntimeError, match="decoder failed"):
        prepare_video(str(video), str(out))
    assert (out / "partial").is_file()
    assert json.loads((out / "inference_manifest.json").read_text())["status"] == "FAILED"
    with pytest.raises(RuntimeError, match="incomplete"):
        load_inference_result(str(out))


def test_loader_rejects_position_or_pixel_geometry_mismatch(monkeypatch, tmp_path):
    import codec_selector.core.pipeline as pipeline
    monkeypatch.setattr(pipeline, "run_bitcost_readiness", write_fake_output)
    video = tmp_path / "video.mp4"; video.touch()
    out = tmp_path / "out"
    prepare_video(str(video), str(out))
    np.save(out / "src_patch_position.npy", np.zeros((3, 3), np.int32))
    with pytest.raises(RuntimeError, match="mismatch"):
        load_inference_result(str(out))
