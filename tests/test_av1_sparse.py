from types import SimpleNamespace

import pytest

from codec_selector.media import av1_sparse as av1


def test_merges_nearby_gops_and_keeps_distant_spans():
    assert av1.plan_spans([310, 10, 110, 110, 999], list(range(1000)),
                          [0, 100, 300, 900]) == [
        [0, 10, [10]], [100, 110, [110]], [300, 310, [310]], [900, 999, [999]]]
    assert av1.plan_spans([90, 110], list(range(200)), [0, 100]) == [[0, 110, [90, 110]]]


@pytest.mark.parametrize("ids", [[-1], [1000], []])
def test_invalid_ids(ids):
    with pytest.raises(ValueError):
        av1.plan_spans(ids, list(range(1000)), [0])


def test_pts_match_preserves_duplicate_requests(monkeypatch):
    monkeypatch.setattr(av1, "packet_index", lambda _: (list(range(1000)), [0, 900]))
    calls = []
    def read(path, ids, pts, seek, **kwargs):
        calls.append((ids, pts, seek))
        return [dict(frame_idx=fid, actual_pts=ts, bitcost={"sub_mb_bit_cost": 1})
                for fid, ts in zip(ids, pts)]
    reader = SimpleNamespace(read_video_fast_selected_segment_pts=read)
    items, diag = av1.read_av1_selected("x", [901, 2, 901], reader=reader, export_bitcost=1)
    assert [x["frame_idx"] for x in items] == [2, 901, 901]
    assert diag["selected_mode"] == "sparse"
    assert calls == [([2], [2], 0), ([901], [901], 900)]


@pytest.mark.parametrize("failure", ["wrong_pts", "missing_map", "wrong_grid", "missing_target", "old_native"])
def test_bad_sparse_result_retries_entire_request(monkeypatch, failure):
    monkeypatch.setattr(av1, "packet_index", lambda _: (list(range(1000)), [0, 900]))
    def read(*args, **kwargs):
        if failure == "old_native":
            raise TypeError("unexpected keyword allow_av1")
        if failure == "missing_target":
            return []
        return [dict(frame_idx=901, actual_pts=900 if failure == "wrong_pts" else 901,
                     bitcost=({} if failure == "missing_map" else
                              {"ctu_bit_cost": 1} if failure == "wrong_grid" else
                              {"sub_mb_bit_cost": 1}))]
    calls = []
    def sequential(path, ids, **kwargs):
        calls.append(ids)
        return ["reference"]
    reader = SimpleNamespace(read_video_fast_selected_segment_pts=read,
                             read_video_fast_selected=sequential)
    items, diag = av1.read_av1_selected("x", [901], reader=reader, export_bitcost=1)
    assert items == ["reference"] and calls == [[901]]
    assert diag["fallback_used"] and diag["selected_mode"] == "sequential"


def test_dense_requests_stay_sequential(monkeypatch):
    monkeypatch.setattr(av1, "packet_index", lambda _: (list(range(1000)), [0]))
    reader = SimpleNamespace(read_video_fast_selected=lambda *a, **k: ["reference"])
    items, diag = av1.read_av1_selected("x", [999], reader=reader)
    assert items == ["reference"]
    assert diag["fallback_reason"] == "insufficient_skipped_decode_work"


@pytest.mark.parametrize("packets", ["pts=0|dts=1|flags=K_", "pts=0|dts=0|flags=__",
                                    "pts=0|dts=0|flags=KD", "pts=0|dts=0|flags=K_\npts=0|dts=0|flags=__"])
def test_rejects_ambiguous_packet_index(monkeypatch, packets):
    monkeypatch.setattr(av1.subprocess, "check_output", lambda *a, **k:
                       '{"streams":[{"codec_name":"av1","nb_frames":"2"}],'
                       '"format":{"format_name":"mov,mp4"}}')
    monkeypatch.setattr(av1, "_packet_lines", lambda _: packets.splitlines())
    with pytest.raises(ValueError):
        av1.packet_index("x")
