import numpy as np

from codec_selector.codec_patch_gop import video_processor as vp


def test_av1_adaptive_requests_4x4_sub_grid(monkeypatch):
    calls = []
    monkeypatch.setattr(vp, "ffprobe_video_codec_name", lambda _path: "av1")
    monkeypatch.setattr(vp, "_env_flag", lambda _name: False)
    monkeypatch.setenv("CV_READER_AV1_THREAD_COUNT", "2")

    def fake_reader(path, frame_ids, **kwargs):
        calls.append(dict(kwargs))
        return [
            {
                "frame_idx": int(frame_ids[0]),
                "bitcost": {
                    "sub_mb_bit_cost": np.full((4, 6), 2.0, dtype=np.float32),
                    "ctu_bit_cost": np.full((1, 1), 48, dtype=np.int32),
                },
            }
        ]

    monkeypatch.setattr(vp, "_read_video_fast_selected", fake_reader)
    out = vp.cv_reader_fetch_bitcost("sample-av1.mp4", [0], bitcost_grid="adaptive")

    assert calls[0]["bitcost_grid"] == "sub"
    assert calls[0]["thread_count"] == 2
    assert out[0]["sub_mb_bit_cost"].shape == (4, 6)
    assert "ctu_bit_cost" not in out[0]


def test_av1_adaptive_scoring_prefers_sub_grid():
    item = {
        "sub_mb_bit_cost": np.array([[0.0, 1.0], [2.0, 4.0]], dtype=np.float32),
        "ctu_bit_cost": np.array([[100.0]], dtype=np.float32),
    }
    adaptive = vp.bitcost_item_to_score_map(
        item,
        out_h=2,
        out_w=2,
        grid="adaptive",
        pct=100.0,
        log_scale=False,
        codec_name="av1",
    )
    explicit_sub = vp.bitcost_item_to_score_map(
        item,
        out_h=2,
        out_w=2,
        grid="sub",
        pct=100.0,
        log_scale=False,
        codec_name="av1",
    )

    np.testing.assert_array_equal(adaptive, explicit_sub)
