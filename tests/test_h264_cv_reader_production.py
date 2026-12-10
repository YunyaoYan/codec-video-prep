from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from codec_selector.media import (
    decode_h264_cv_reader_production,
    load_or_build_packet_rap_index,
    load_or_build_target_alignments,
)
from codec_selector.media import cv_reader_production as production_module
from codec_selector.media.sparse_decode import plan_h264_decode as base_plan_h264_decode


FIXTURE_ROOT = Path(__file__).parent / "fixtures" / "codec"


def _native_item(frame_id: int, pts: int) -> dict:
    return {
        "frame_idx": int(frame_id),
        "actual_pts": int(pts),
        "best_effort_timestamp": int(pts),
        "frame_pts": int(pts),
        "pkt_dts": int(pts),
        "pict_type": "P",
        "bitcost": {"mb_bit_cost": np.ones((2, 2), dtype=np.int32)},
        "pixels": np.full((2, 2, 3), int(frame_id), dtype=np.uint8),
    }


def _replace_target_pts(alignments, replacements):
    updated_alignments = []
    for alignment in alignments.alignments:
        refs = []
        observed_pts = list(alignment.observed_pts)
        for local_index, ref in enumerate(alignment.frame_refs):
            frame_id = int(ref.global_presentation_ordinal)
            if frame_id not in replacements:
                refs.append(ref)
                continue
            value, state = replacements[frame_id]
            observed_pts[local_index] = value
            refs.append(
                replace(
                    ref,
                    pts=value,
                    pts_state=state,
                    pts_occurrence=None if value is None else local_index,
                )
            )
        updated_alignments.append(
            replace(
                alignment,
                frame_refs=tuple(refs),
                observed_pts=tuple(observed_pts),
            )
        )
    result = replace(alignments, alignments=tuple(updated_alignments))
    result.validate()
    return result


def test_explicit_sparse_uses_exact_pts_segment_and_preserves_request_order(
    tmp_path: Path,
):
    video = FIXTURE_ROOT / "h264_no_b.mp4"
    index, _ = load_or_build_packet_rap_index(video, tmp_path / "expected-packet")
    alignments, _ = load_or_build_target_alignments(
        video,
        index,
        [6, 1, 6],
        tmp_path / "expected-alignment",
    )
    pts_by_frame = {
        int(ref.frame_id_compat): int(ref.pts)
        for ref in alignments.requested_refs()
        if ref.pts is not None
    }

    def segment_reader(_path, frame_ids, target_pts, _seek_ts, **_kwargs):
        return [
            _native_item(frame_id, pts)
            for frame_id, pts in zip(frame_ids, target_pts)
        ]

    batch = decode_h264_cv_reader_production(
        video,
        [6, 1, 6],
        tmp_path / "production-cache",
        mode="sparse",
        segment_reader=segment_reader,
        sequential_reader=lambda *_args, **_kwargs: pytest.fail(
            "strict segment path should not fall back"
        ),
    )

    assert [item["frame_idx"] for item in batch.items] == [6, 1, 6]
    assert [item["actual_pts"] for item in batch.items] == [
        pts_by_frame[6],
        pts_by_frame[1],
        pts_by_frame[6],
    ]
    assert batch.diagnostics["selector_selected_mode"] == "sparse"
    assert batch.diagnostics["selected_mode"] == "conservative_segment"
    assert batch.diagnostics["fallback_used"] is False
    assert batch.diagnostics["substitution_count"] == 0


def test_cv_reader_selector_uses_backend_specific_startup_calibration(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    video = FIXTURE_ROOT / "h264_no_b.mp4"
    captured = {}

    def capture_plan(*args, **kwargs):
        captured.update(kwargs)
        return base_plan_h264_decode(*args, **kwargs)

    monkeypatch.setattr(production_module, "plan_h264_decode", capture_plan)

    decode_h264_cv_reader_production(
        video,
        [1, 6],
        tmp_path / "production-cache",
        mode="sparse",
        segment_reader=lambda _path, frame_ids, target_pts, _seek_ts, **_kwargs: [
            _native_item(frame_id, pts)
            for frame_id, pts in zip(frame_ids, target_pts)
        ],
    )

    assert captured["startup_overhead_cost"] == (
        production_module.CV_READER_STARTUP_OVERHEAD_COST
    )
    assert captured["short_video_max_duration_sec"] == 60.0


def test_cv_reader_auto_keeps_short_video_on_strict_sequential(
    tmp_path: Path,
):
    video = FIXTURE_ROOT / "h264_no_b.mp4"
    index, _ = load_or_build_packet_rap_index(video, tmp_path / "expected-packet")
    alignments, _ = load_or_build_target_alignments(
        video,
        index,
        [1, 6],
        tmp_path / "expected-alignment",
    )
    pts_by_frame = {
        int(ref.frame_id_compat): int(ref.pts)
        for ref in alignments.requested_refs()
        if ref.pts is not None
    }

    batch = decode_h264_cv_reader_production(
        video,
        [1, 6],
        tmp_path / "production-cache",
        mode="auto",
        source_width=1280,
        source_height=720,
        source_duration_sec=30.0,
        segment_reader=lambda *_args, **_kwargs: pytest.fail(
            "short-video policy must not call the sparse segment reader"
        ),
        sequential_reader=lambda _path, frame_ids, **_kwargs: [
            _native_item(frame_id, pts_by_frame[int(frame_id)])
            for frame_id in frame_ids
        ],
    )

    assert batch.diagnostics["selector_selected_mode"] == "sequential"
    assert batch.diagnostics["selected_mode"] == "sequential"
    assert batch.diagnostics["fallback_used"] is False
    assert batch.diagnostics["fallback_stage"] is None
    assert batch.diagnostics["substitution_count"] == 0


def test_segment_native_failure_falls_back_to_exact_sequential(tmp_path: Path):
    video = FIXTURE_ROOT / "h264_b_frames.mp4"
    index, _ = load_or_build_packet_rap_index(video, tmp_path / "expected-packet")
    alignments, _ = load_or_build_target_alignments(
        video,
        index,
        [6, 11],
        tmp_path / "expected-alignment",
    )
    expected = {
        int(ref.frame_id_compat): int(ref.pts)
        for ref in alignments.requested_refs()
        if ref.pts is not None
    }

    def broken_segment(*_args, **_kwargs):
        raise RuntimeError("native boom")

    def sequential(_path, frame_ids, **_kwargs):
        return [_native_item(frame_id, expected[int(frame_id)]) for frame_id in frame_ids]

    batch = decode_h264_cv_reader_production(
        video,
        [6, 11],
        tmp_path / "production-cache",
        mode="sparse",
        segment_reader=broken_segment,
        sequential_reader=sequential,
    )

    assert batch.diagnostics["selected_mode"] == "sequential"
    assert batch.diagnostics["fallback_used"] is True
    assert batch.diagnostics["fallback_stage"] == "segment_decode"
    assert batch.diagnostics["fallback_reason"].startswith(
        "segment_error:RuntimeError:native boom"
    )
    assert batch.diagnostics["identity_contract"] == "frame_id_compat+exact_pts"
    assert batch.diagnostics["substitution_count"] == 0


def test_planning_failure_is_count_strict_and_reasoned(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    video = FIXTURE_ROOT / "h264_no_b.mp4"

    def fail_planning(*_args, **_kwargs):
        raise ValueError("stale index")

    monkeypatch.setattr(
        production_module,
        "load_or_build_packet_rap_index",
        fail_planning,
    )

    batch = decode_h264_cv_reader_production(
        video,
        [1, 6],
        tmp_path / "production-cache",
        mode="auto",
        sequential_reader=lambda _path, frame_ids, **_kwargs: [
            {"frame_idx": int(frame_id)}
            for frame_id in frame_ids
        ],
    )

    assert batch.diagnostics["selected_mode"] == "sequential"
    assert batch.diagnostics["fallback_stage"] == "planning"
    assert batch.diagnostics["fallback_reason"].startswith(
        "planning_error:ValueError:stale index"
    )
    assert batch.diagnostics["identity_contract"] == (
        "frame_id_compat+strict_multiplicity"
    )
    assert batch.diagnostics["substitution_count"] == 0


def test_sequential_fallback_rejects_missing_output(tmp_path: Path):
    video = FIXTURE_ROOT / "h264_no_b.mp4"

    with pytest.raises(RuntimeError, match="multiplicity mismatch"):
        decode_h264_cv_reader_production(
            video,
            [1, 6],
            tmp_path / "production-cache",
            mode="sparse",
            segment_reader=lambda *_args, **_kwargs: [],
            sequential_reader=lambda *_args, **_kwargs: [{"frame_idx": 1}],
        )


def test_missing_pts_uses_reasoned_strict_sequential_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    video = FIXTURE_ROOT / "h264_b_frames.mp4"
    requested = [1, 6]
    index, _ = load_or_build_packet_rap_index(video, tmp_path / "packet")
    alignments, _ = load_or_build_target_alignments(
        video,
        index,
        requested,
        tmp_path / "alignment",
    )
    expected = {
        int(ref.frame_id_compat): int(ref.pts)
        for ref in alignments.requested_refs()
        if ref.pts is not None
    }
    mutated = _replace_target_pts(
        alignments,
        {requested[0]: (None, "missing")},
    )
    monkeypatch.setattr(
        production_module,
        "load_or_build_target_alignments",
        lambda *_args, **_kwargs: (mutated, {"status": "injected_missing_pts"}),
    )

    batch = decode_h264_cv_reader_production(
        video,
        requested,
        tmp_path / "production",
        mode="sparse",
        sequential_reader=lambda _path, frame_ids, **_kwargs: [
            _native_item(frame_id, expected[int(frame_id)])
            for frame_id in frame_ids
        ],
        segment_reader=lambda *_args, **_kwargs: pytest.fail(
            "missing PTS must not reach the segment reader"
        ),
    )

    assert batch.diagnostics["selected_mode"] == "sequential"
    assert batch.diagnostics["fallback_stage"] == "selector"
    assert "target_pts_missing_or_ambiguous" in batch.diagnostics["fallback_reason"]
    assert batch.diagnostics["identity_contract"] == (
        "frame_id_compat+strict_multiplicity"
    )
    assert batch.diagnostics["substitution_count"] == 0


def test_duplicate_pts_uses_reasoned_strict_sequential_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    video = FIXTURE_ROOT / "h264_b_frames.mp4"
    requested = [1, 6]
    index, _ = load_or_build_packet_rap_index(video, tmp_path / "packet")
    alignments, _ = load_or_build_target_alignments(
        video,
        index,
        requested,
        tmp_path / "alignment",
    )
    refs = alignments.requested_refs()
    first_pts = int(refs[0].pts)
    expected = {
        int(ref.frame_id_compat): int(ref.pts)
        for ref in refs
        if ref.pts is not None
    }
    mutated = _replace_target_pts(
        alignments,
        {
            requested[0]: (first_pts, "duplicate"),
            requested[1]: (first_pts, "duplicate"),
        },
    )
    monkeypatch.setattr(
        production_module,
        "load_or_build_target_alignments",
        lambda *_args, **_kwargs: (mutated, {"status": "injected_duplicate_pts"}),
    )

    batch = decode_h264_cv_reader_production(
        video,
        requested,
        tmp_path / "production",
        mode="sparse",
        sequential_reader=lambda _path, frame_ids, **_kwargs: [
            _native_item(frame_id, expected[int(frame_id)])
            for frame_id in frame_ids
        ],
        segment_reader=lambda *_args, **_kwargs: pytest.fail(
            "duplicate PTS must not reach the segment reader"
        ),
    )

    assert batch.diagnostics["selected_mode"] == "sequential"
    assert batch.diagnostics["fallback_stage"] == "selector"
    assert "target_pts_missing_or_ambiguous" in batch.diagnostics["fallback_reason"]
    assert "target_pts_not_unique" in batch.diagnostics["fallback_reason"]
    assert batch.diagnostics["identity_contract"] == (
        "frame_id_compat+strict_multiplicity"
    )
    assert batch.diagnostics["substitution_count"] == 0
