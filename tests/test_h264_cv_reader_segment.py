from dataclasses import replace
from pathlib import Path

import pytest

from codec_selector.media import (
    ConservativeSegmentUnavailable,
    decode_h264_cv_reader_segments,
    load_or_build_packet_rap_index,
    load_or_build_target_alignments,
)
from codec_selector.media.target_alignment import build_target_alignments


FIXTURE_ROOT = Path(__file__).parent / "fixtures" / "codec"


def _native_echo(calls):
    def reader(path, frame_ids, target_pts, seek_ts, **kwargs):
        calls.append({
            "path": path,
            "frame_ids": tuple(frame_ids),
            "target_pts": tuple(target_pts),
            "seek_ts": seek_ts,
            "kwargs": kwargs,
        })
        return [
            {
                "frame_idx": int(frame_id),
                "actual_pts": int(pts),
                "pict_type": "P",
            }
            for frame_id, pts in zip(frame_ids, target_pts)
        ]

    return reader


def test_confirmed_idr_segment_uses_packet_timestamp_and_exact_pts(tmp_path: Path):
    video = FIXTURE_ROOT / "h264_b_frames.mp4"
    packet_index, _ = load_or_build_packet_rap_index(video, tmp_path / "packet")
    alignments, _ = load_or_build_target_alignments(
        video,
        packet_index,
        [6, 11],
        tmp_path / "alignment",
    )
    calls = []

    batch = decode_h264_cv_reader_segments(
        video,
        packet_index,
        alignments,
        export_pixels=1,
        bitcost_grid="mb",
        native_reader=_native_echo(calls),
    )

    assert len(calls) == 1
    alignment = alignments.alignments[0]
    start = alignment.conservative_start_packet
    expected_seek = min(
        value
        for value in (packet_index.packet_dts[start], packet_index.packet_pts[start])
        if value is not None
    )
    assert calls[0]["seek_ts"] == expected_seek
    assert calls[0]["target_pts"] == tuple(ref.pts for ref in alignments.requested_refs())
    assert [item["frame_idx"] for item in batch.items] == [6, 11]
    assert [item["actual_pts"] for item in batch.items] == [
        ref.pts for ref in alignments.requested_refs()
    ]
    assert batch.actual_refs == batch.requested_refs
    assert batch.diagnostics["substitution_count"] == 0
    assert batch.diagnostics["segment_execution"] == "serial"


def test_stream_start_fallback_remains_strict_and_does_not_seek(tmp_path: Path):
    video = FIXTURE_ROOT / "h264_b_frames.mp4"
    packet_index, _ = load_or_build_packet_rap_index(video, tmp_path / "packet")
    unconfirmed = replace(
        packet_index,
        random_access_type=tuple(
            "candidate" if access_type == "idr" else access_type
            for access_type in packet_index.random_access_type
        ),
    )
    unconfirmed.validate()
    alignments = build_target_alignments(video, unconfirmed, [6, 11])
    calls = []

    batch = decode_h264_cv_reader_segments(
        video,
        unconfirmed,
        alignments,
        native_reader=_native_echo(calls),
    )

    assert calls[0]["seek_ts"] is None
    assert batch.diagnostics["segments"][0]["seek_policy"] == "stream_start"
    assert batch.diagnostics["segments"][0]["fallback_reason"] == (
        "no_confirmed_idr_before_candidate"
    )
    assert batch.diagnostics["substitution_count"] == 0


def test_duplicate_requests_preserve_order_without_duplicate_native_export(tmp_path: Path):
    video = FIXTURE_ROOT / "h264_no_b.mp4"
    packet_index, _ = load_or_build_packet_rap_index(video, tmp_path / "packet")
    alignments, _ = load_or_build_target_alignments(
        video,
        packet_index,
        [6, 1, 6],
        tmp_path / "alignment",
    )
    calls = []

    batch = decode_h264_cv_reader_segments(
        video,
        packet_index,
        alignments,
        native_reader=_native_echo(calls),
    )

    assert sum(len(call["frame_ids"]) for call in calls) == 2
    assert [item["frame_idx"] for item in batch.items] == [6, 1, 6]
    assert batch.diagnostics["target_exported_unique"] == 2
    assert batch.diagnostics["target_exported_requested"] == 3


def test_missing_native_identity_raises_instead_of_substituting(tmp_path: Path):
    video = FIXTURE_ROOT / "h264_no_b.mp4"
    packet_index, _ = load_or_build_packet_rap_index(video, tmp_path / "packet")
    alignments, _ = load_or_build_target_alignments(
        video,
        packet_index,
        [1, 6],
        tmp_path / "alignment",
    )

    def missing_reader(_path, _frame_ids, _target_pts, _seek_ts, **_kwargs):
        return []

    with pytest.raises(RuntimeError, match="identity mismatch"):
        decode_h264_cv_reader_segments(
            video,
            packet_index,
            alignments,
            native_reader=missing_reader,
        )


def test_missing_or_ambiguous_pts_requires_sequential_fallback(tmp_path: Path):
    video = FIXTURE_ROOT / "h264_no_b.mp4"
    packet_index, _ = load_or_build_packet_rap_index(video, tmp_path / "packet")
    alignments, _ = load_or_build_target_alignments(
        video,
        packet_index,
        [1],
        tmp_path / "alignment",
    )
    alignment = alignments.alignments[0]
    bad_ref = replace(alignment.frame_refs[1], pts_state="duplicate")
    bad_alignment = replace(
        alignment,
        frame_refs=tuple(
            bad_ref if ref.global_presentation_ordinal == 1 else ref
            for ref in alignment.frame_refs
        ),
    )
    bad_alignments = replace(alignments, alignments=(bad_alignment,))
    bad_alignments.validate()

    with pytest.raises(
        ConservativeSegmentUnavailable,
        match="target_pts_missing_or_ambiguous",
    ):
        decode_h264_cv_reader_segments(
            video,
            packet_index,
            bad_alignments,
            native_reader=_native_echo([]),
        )


def test_non_h264_packet_index_is_rejected_before_native_call(tmp_path: Path):
    video = FIXTURE_ROOT / "h264_no_b.mp4"
    packet_index, _ = load_or_build_packet_rap_index(video, tmp_path / "packet")
    alignments, _ = load_or_build_target_alignments(
        video,
        packet_index,
        [1],
        tmp_path / "alignment",
    )
    non_h264 = replace(packet_index, codec_name="hevc")

    with pytest.raises(ConservativeSegmentUnavailable, match="unsupported_codec:hevc"):
        decode_h264_cv_reader_segments(
            video,
            non_h264,
            alignments,
            native_reader=_native_echo([]),
        )


def test_video_source_mismatch_requires_sequential_fallback(tmp_path: Path):
    indexed_video = FIXTURE_ROOT / "h264_no_b.mp4"
    wrong_video = FIXTURE_ROOT / "h264_b_frames.mp4"
    packet_index, _ = load_or_build_packet_rap_index(
        indexed_video,
        tmp_path / "packet",
    )
    alignments, _ = load_or_build_target_alignments(
        indexed_video,
        packet_index,
        [1],
        tmp_path / "alignment",
    )

    with pytest.raises(
        ConservativeSegmentUnavailable,
        match="video_packet_source_mismatch",
    ):
        decode_h264_cv_reader_segments(
            wrong_video,
            packet_index,
            alignments,
            native_reader=_native_echo([]),
        )
