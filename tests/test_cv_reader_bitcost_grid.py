import numpy as np

from codec_selector.codec_patch_gop import video_processor as vp


def test_cv_reader_fetch_passes_bitcost_grid_to_native():
    calls = []
    old_reader = vp._read_video_fast_selected
    old_codec = vp.ffprobe_video_codec_name
    old_legacy = vp._env_flag
    try:
        vp.ffprobe_video_codec_name = lambda _path: "h264"
        vp._env_flag = lambda _name: False

        def fake_reader(path, frame_ids, **kwargs):
            calls.append(kwargs)
            return [
                {
                    "frame_idx": int(frame_ids[0]),
                    "bitcost": {
                        "mb_bit_cost": np.ones((2, 2), dtype=np.int32),
                        "sub_mb_bit_cost": np.ones((8, 8), dtype=np.float32),
                    },
                }
            ]

        vp._read_video_fast_selected = fake_reader
        out = vp.cv_reader_fetch_bitcost("dummy.mp4", [7], bitcost_grid="mb")
    finally:
        vp._read_video_fast_selected = old_reader
        vp.ffprobe_video_codec_name = old_codec
        vp._env_flag = old_legacy

    assert calls and calls[0]["bitcost_grid"] == "mb"
    assert "mb_bit_cost" in out[0]
    assert "sub_mb_bit_cost" not in out[0]


def test_cv_reader_fetch_falls_back_when_native_lacks_bitcost_grid():
    calls = []
    old_reader = vp._read_video_fast_selected
    old_codec = vp.ffprobe_video_codec_name
    old_legacy = vp._env_flag
    try:
        vp.ffprobe_video_codec_name = lambda _path: "h264"
        vp._env_flag = lambda _name: False

        def fake_reader(path, frame_ids, **kwargs):
            calls.append(dict(kwargs))
            if "bitcost_grid" in kwargs:
                raise TypeError("got an unexpected keyword argument 'bitcost_grid'")
            return [
                {
                    "frame_idx": int(frame_ids[0]),
                    "bitcost": {"mb_bit_cost": np.ones((2, 2), dtype=np.int32)},
                }
            ]

        vp._read_video_fast_selected = fake_reader
        out = vp.cv_reader_fetch_bitcost("dummy.mp4", [3], bitcost_grid="mb")
    finally:
        vp._read_video_fast_selected = old_reader
        vp.ffprobe_video_codec_name = old_codec
        vp._env_flag = old_legacy

    assert len(calls) == 2
    assert "bitcost_grid" in calls[0]
    assert "bitcost_grid" not in calls[1]
    assert "mb_bit_cost" in out[0]
