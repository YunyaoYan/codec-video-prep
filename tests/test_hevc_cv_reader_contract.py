import numpy as np
import pytest

from codec_selector.codec_patch_gop import video_processor as vp


def _native_item(frame_id):
    return {
        "frame_idx": int(frame_id),
        "actual_pts": int(frame_id) * 1001,
        "pict_type": "I" if int(frame_id) == 0 else "P",
        "bitcost": {
            "ctu_bit_cost": np.full((2, 3), frame_id + 1, dtype=np.int32),
        },
        "pixels": np.full((4, 6, 3), frame_id, dtype=np.uint8),
        "motion_vectors": {
            "motion_vectors": np.full((1, 10), frame_id, dtype=np.int32),
        },
    }


def test_hevc_auto_keeps_sequential_dispatch_with_strict_identity(monkeypatch):
    calls = []
    monkeypatch.delenv("CV_READER_FAST_THREAD_TYPE", raising=False)
    monkeypatch.setattr(vp, "ffprobe_video_codec_name", lambda _path: "hevc")
    monkeypatch.setattr(vp, "_env_flag", lambda _name: False)

    def fake_reader(path, frame_ids, **kwargs):
        calls.append((path, list(frame_ids), dict(kwargs)))
        return [_native_item(frame_id) for frame_id in frame_ids]

    monkeypatch.setattr(vp, "_read_video_fast_selected", fake_reader)
    result = vp.cv_reader_fetch_bitcost_result(
        "fixture.mp4",
        [0, 3, 7],
        bitcost_grid="adaptive",
        export_pixels=1,
        export_mv=1,
        out_w=6,
        out_h=4,
        decode_mode="auto",
    )

    assert calls[0][2]["bitcost_grid"] == "ctu"
    assert calls[0][2]["thread_type"] == "slice"
    assert [item["frame_idx"] for item in result.items] == [0, 3, 7]
    assert all("ctu_bit_cost" in item for item in result.items)
    assert all("pixels" in item for item in result.items)
    assert all("motion_vectors" in item for item in result.items)
    assert result.diagnostics["selected_mode"] == "sequential"
    assert result.diagnostics["fallback_used"] is True
    assert result.diagnostics["fallback_reason"] == "unsupported_codec:hevc"
    assert (
        result.diagnostics["identity_contract"]
        == "frame_id_compat+strict_multiplicity"
    )
    assert result.diagnostics["substitution_contract"] == "forbid"
    assert result.diagnostics["substitution_count"] == 0


@pytest.mark.parametrize(
    "native_items",
    [
        [_native_item(0)],
        [_native_item(0), _native_item(8)],
    ],
)
def test_hevc_sequential_rejects_missing_or_misaligned_targets(
    native_items,
    monkeypatch,
):
    monkeypatch.setattr(vp, "ffprobe_video_codec_name", lambda _path: "hevc")
    monkeypatch.setattr(vp, "_env_flag", lambda _name: False)
    monkeypatch.setattr(
        vp,
        "_read_video_fast_selected",
        lambda *_args, **_kwargs: native_items,
    )

    with pytest.raises(RuntimeError, match="strict cv_reader output"):
        vp.cv_reader_fetch_bitcost_result(
            "fixture.mp4",
            [0, 7],
            bitcost_grid="ctu",
            decode_mode="sequential",
        )


def test_unsupported_codec_auto_fallback_forbids_substitution(monkeypatch):
    monkeypatch.setattr(vp, "ffprobe_video_codec_name", lambda _path: "vp9")
    monkeypatch.setattr(vp, "_env_flag", lambda _name: False)
    monkeypatch.setattr(
        vp,
        "_read_video_fast_selected",
        lambda *_args, **_kwargs: [_native_item(0)],
    )

    with pytest.raises(RuntimeError, match="strict cv_reader output"):
        vp.cv_reader_fetch_bitcost_result(
            "fixture.webm",
            [0, 7],
            bitcost_grid="ctu",
            decode_mode="auto",
        )
