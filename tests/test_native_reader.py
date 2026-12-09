"""Contract tests for the native cv_reader_fast extension.

A short H.264 clip with B-frames is generated with the system ffmpeg; the tests
are skipped when ffmpeg (with libx264) is not available.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

cv = pytest.importorskip("codec_video_prep.cv_reader_fast")

FPS = 30
SECONDS = 4


@pytest.fixture(scope="session")
def h264_clip(tmp_path_factory):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        pytest.skip("ffmpeg not installed")
    out = tmp_path_factory.mktemp("clip") / "clip.mp4"
    cmd = [
        ffmpeg, "-loglevel", "error", "-y",
        "-f", "lavfi", "-i", f"testsrc2=size=320x240:rate={FPS}",
        "-t", str(SECONDS), "-c:v", "libx264", "-bf", "2", "-g", "30",
        "-pix_fmt", "yuv420p", str(out),
    ]
    if subprocess.run(cmd).returncode != 0:
        pytest.skip("ffmpeg without libx264")
    return str(out)


def test_api_complete():
    for name in (
        "read_video_fast",
        "read_video_fast_selected",
        "read_video_fast_selected_segment",
        "read_video_fast_selected_segment_pts",
        "read_video_stream",
    ):
        assert callable(getattr(cv, name)), name


def test_selected_options(h264_clip):
    items = cv.read_video_fast_selected(
        h264_clip, [0, 30, 60, 61], export_bitcost=1, export_mv=1,
        bitcost_grid="mb", export_pixels=1, out_w=160, out_h=96,
    )
    assert [i["frame_idx"] for i in items] == [0, 30, 60, 61]
    for item in items:
        assert "mb_bit_cost" in item["bitcost"]
        assert "sub_mb_bit_cost" not in item["bitcost"]
        assert item["pixels"].shape == (96, 160, 3)
        assert item["actual_pts"] is not None
        mv = item["motion_vectors"]["motion_vectors"]
        assert mv.ndim == 2 and mv.shape[1] == 8 and mv.dtype == np.int32
    assert items[0]["pict_type"] == "I"
    assert items[0]["motion_vectors"]["motion_vectors"].shape[0] == 0
    assert any(i["motion_vectors"]["motion_vectors"].shape[0] > 0 for i in items[1:])


def test_bitcost_grid_rejects_unknown(h264_clip):
    with pytest.raises(ValueError):
        cv.read_video_fast_selected(h264_clip, [0], export_bitcost=1, bitcost_grid="bogus")


_BITCOST_SUMS = r"""
import json, sys, numpy as np
from codec_video_prep import cv_reader_fast as r
items = r.read_video_fast_selected(sys.argv[1], list(range(0, 120, 7)), export_bitcost=1, thread_type="slice")
print(json.dumps({i["frame_idx"]: None if i["bitcost"] is None else
      float(np.asarray(i["bitcost"]["sub_mb_bit_cost"]).sum()) for i in items}))
"""


def _bitcost_sums(clip, disable_target_only):
    env = dict(os.environ)
    env.pop("CVR_DISABLE_TARGET_ONLY", None)
    if disable_target_only:
        env["CVR_DISABLE_TARGET_ONLY"] = "1"
    out = subprocess.run([sys.executable, "-c", _BITCOST_SUMS, clip],
                         env=env, capture_output=True, text=True, check=True)
    import json
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_target_only_keeps_every_requested_bitcost(h264_clip):
    # Regression: with B-frames, P frames used to lose their bitcost because
    # the decoder's output counter lags the display index.
    pruned = _bitcost_sums(h264_clip, disable_target_only=False)
    full = _bitcost_sums(h264_clip, disable_target_only=True)
    assert [k for k, v in pruned.items() if v is None] == []
    assert pruned == full


def test_segment_matches_selected(h264_clip):
    seg = cv.read_video_fast_selected_segment(h264_clip, [60, 61], 50, 70, export_bitcost=1, bitcost_grid="sub")
    ref = cv.read_video_fast_selected(h264_clip, [60, 61], export_bitcost=1)
    assert [s["frame_idx"] for s in seg] == [60, 61]
    for a, b in zip(seg, ref):
        assert np.array_equal(a["bitcost"]["sub_mb_bit_cost"], b["bitcost"]["sub_mb_bit_cost"])


def test_segment_pts_exact_join(h264_clip):
    ids = [31, 32, 95]
    ref = cv.read_video_fast_selected(h264_clip, ids, export_bitcost=1)
    pts = [r["actual_pts"] for r in ref]
    out = cv.read_video_fast_selected_segment_pts(h264_clip, ids, pts, None, export_bitcost=1, export_pixels=1)
    assert sorted((o["frame_idx"], o["actual_pts"]) for o in out) == sorted(zip(ids, pts))
    by_id = {o["frame_idx"]: o for o in out}
    for r in ref:
        assert np.array_equal(by_id[r["frame_idx"]]["bitcost"]["sub_mb_bit_cost"], r["bitcost"]["sub_mb_bit_cost"])
    with pytest.raises(ValueError):
        cv.read_video_fast_selected_segment_pts(h264_clip, [1, 2], [pts[0], pts[0]], None)


def test_segment_pts_seek(h264_clip):
    ids = [65, 70]
    ref = cv.read_video_fast_selected(h264_clip, ids + [60], export_bitcost=0)
    pts = {r["frame_idx"]: r["actual_pts"] for r in ref}
    # Frame 60 is the second GOP's IDR; seeking there must still find both targets.
    out = cv.read_video_fast_selected_segment_pts(h264_clip, ids, [pts[i] for i in ids], pts[60], export_bitcost=1)
    assert sorted(o["frame_idx"] for o in out) == ids


def test_read_video_stream_contract(h264_clip):
    records = []

    def callback(record):
        records.append((record["frame_idx"], record["source_time_s"], record["pixels"].shape,
                        record["bitcost"] is not None))
        return record["source_time_s"] < 2.0

    stats = cv.read_video_stream(h264_clip, callback, sample_fps=240.0, out_w=192, out_h=144)
    ids = [r[0] for r in records]
    assert ids == list(range(len(ids)))
    assert all(abs(fid / FPS - t) < 1e-3 for fid, t, _, _ in records)
    assert all(shape == (144, 192, 3) and has_bc for _, _, shape, has_bc in records)
    assert stats["stopped_early"] is True
    assert abs(stats["last_decoded_time_s"] - records[-1][1]) < 1e-9
    # Field names of the official 0.3.0 binary.
    for key in ("decoded_frames", "candidate_frames", "packets_submitted", "first_pts_s",
                "paced_sleep_s", "active_thread_type", "actual_threads"):
        assert key in stats, key
    assert stats["candidate_frames"] == len(records)


def test_read_video_stream_sampling_and_max_seconds(h264_clip):
    seen = []
    stats = cv.read_video_stream(h264_clip, lambda r: seen.append(r["source_time_s"]) or True,
                                 sample_fps=5.0, max_seconds=2.0)
    assert stats["stopped_early"] is True
    assert seen and max(seen) <= 2.0 + 1e-9
    assert 9 <= len(seen) <= 11  # 5 fps over 2 s, inclusive start


def test_read_video_stream_rejects_non_h264(tmp_path):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        pytest.skip("ffmpeg not installed")
    clip = tmp_path / "vp9.webm"
    if subprocess.run([ffmpeg, "-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=160x120:rate=10",
                       "-t", "1", "-c:v", "libvpx-vp9", str(clip)]).returncode != 0:
        pytest.skip("ffmpeg without libvpx")
    with pytest.raises(ValueError):
        cv.read_video_stream(str(clip), lambda r: True)
