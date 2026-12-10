from __future__ import annotations

import pytest

from codec_selector.contracts import (
    CodecSignalBatch,
    FrameDeliveryRecord,
    FrameRef,
)


def test_one_frameref_supports_plan_and_alignment_evidence():
    ref = FrameRef(
        frame_id_compat=7,
        sample_index=2,
        source_fingerprint="sha256:video",
        stream_index=0,
        alignment_span_id="gop-1",
        presentation_ordinal_in_span=3,
        global_presentation_ordinal=7,
        pts=9009,
        pts_state="valid",
        pts_occurrence=0,
        time_base=(1, 30000),
    )

    assert ref.join_token == ("sha256:video", 0, "gop-1", 3)
    assert ref.to_plan_dict() == {
        "frame_id_compat": 7,
        "sample_index": 2,
        "requested_pts": 9009,
        "time_base": [1, 30000],
    }
    assert ref.to_alignment_dict()["global_presentation_ordinal"] == 7


def test_codec_signal_batch_requires_exact_requested_actual_records():
    requested = FrameRef(frame_id_compat=7, sample_index=0, pts=9009)
    actual = FrameRef(frame_id_compat=7, sample_index=0, pts=9009)
    batch = CodecSignalBatch.exact(
        backend="cv_reader_pixels",
        codec="h264",
        build_id="sha256:native",
        requested_refs=[requested],
        actual_refs=[actual],
        items=[{"frame_idx": 7, "mb_bit_cost": [[1]]}],
        diagnostics={"substitution_count": 0},
    )

    assert batch.records == (
        FrameDeliveryRecord(requested=requested, actual=actual, status="exact"),
    )
    assert batch.evidence_dict()["substitution_count"] == 0

    with pytest.raises(ValueError, match="changed frame_id_compat"):
        CodecSignalBatch.exact(
            backend="cv_reader_pixels",
            codec="h264",
            build_id="sha256:native",
            requested_refs=[requested],
            actual_refs=[FrameRef(frame_id_compat=8, sample_index=0, pts=9009)],
            items=[{"frame_idx": 8}],
            diagnostics={},
        )
