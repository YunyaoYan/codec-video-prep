"""Run installed-wheel consumers on encoded H264/HEVC/VP9/AV1 fixtures.

Usage: python verify_inference_wheel.py FIXTURE_DIR OUTPUT_DIR
Run outside the source tree and without PYTHONPATH pointing to a checkout.
"""
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys

import numpy as np
import codec_video_prep
from codec_video_prep import prepare_video, load_inference_result
from codec_video_prep.inference import STRATEGIES

fixtures, output = map(lambda s: Path(s).resolve(), sys.argv[1:3])
output.mkdir(parents=True, exist_ok=True)
rows = []
for name in ("h264.mp4", "hevc.mp4", "vp9.webm", "av1.mp4"):
    for strategy in STRATEGIES:
        video = fixtures / name
        out = output / f"{video.stem}-{strategy}"
        result = prepare_video(str(video), str(out), strategy=strategy,
                               target_canvas=8, num_sampled_frames=64,
                               patch=16, block_size=3, max_pixels=36864)
        images = result.images
        reloaded = load_inference_result(str(out))
        assert images and result.src_positions.shape == (len(images) * result.meta["S_full"], 3)
        assert result.src_positions.dtype == np.int32
        assert all(image.mode == "RGB" for image in images)
        valid = result.src_positions[:, 0] >= 0
        assert valid.any()
        assert np.isin(result.src_positions[valid, 0], result.frame_ids).all()
        np.testing.assert_array_equal(result.src_positions, reloaded.src_positions)
        np.testing.assert_array_equal(np.asarray(images[0]), np.asarray(reloaded.images[0]))
        if strategy == "adaptive_pwindow":
            assert len(images) == 8
        elif strategy == "adaptive_rdo":
            assert len(images) <= 8
        row = {"codec": result.meta["codec_name"], "strategy": strategy,
               "canvas_count": len(images), "positions": list(result.src_positions.shape),
               "geometry": [images[0].height, images[0].width],
               "source_sha256": hashlib.sha256(video.read_bytes()).hexdigest(),
               "position_sha256": hashlib.sha256(result.src_positions.tobytes()).hexdigest(),
               "pixel_sha256": hashlib.sha256(b"".join(np.asarray(x).tobytes() for x in images)).hexdigest(),
               "status": "PASS"}
        rows.append(row)
        (output / "consumer_results.json").write_text(json.dumps({"status": "RUNNING", "rows": rows}, indent=2))
report = {"status": "PASS", "python": sys.version, "package_version": importlib.metadata.version("codec-video-prep"),
          "package_path": codec_video_prep.__file__, "cases": len(rows), "rows": rows}
(output / "consumer_results.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report, indent=2))
