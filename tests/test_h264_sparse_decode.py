import gzip
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from codec_selector.media import (
    decode_h264_pixels,
    load_or_build_packet_rap_index,
    load_or_build_target_alignments,
    plan_h264_decode,
)
from codec_selector.media import packet_rap_index as packet_rap_module
from codec_selector.media import sparse_decode as sparse_decode_module
from codec_selector.media.target_alignment import build_target_alignments


FIXTURE_ROOT = Path(__file__).parent / "fixtures" / "codec"
REGRESSION_ROOT = Path(__file__).parent / "regression" / "tier0"


def test_decode_preserves_nonzero_stream_start_pts(monkeypatch):
    commands = []

    def fake_run(command, **_kwargs):
        commands.append(command)
        return SimpleNamespace(
            returncode=0,
            stdout=b"\x00\x00\x00",
            stderr=b"[Parsed_showinfo_0] n: 0 pts: 396 pts_time:0.033",
        )

    monkeypatch.setattr(sparse_decode_module.subprocess, "run", fake_run)
    frames, pts, _ = sparse_decode_module._run_decode(
        Path("offset-vfr.mp4"),
        stream_index=0,
        select_key="n",
        select_values=[0],
        width=1,
        height=1,
        source_width=1,
        source_height=1,
        ffmpeg_bin="ffmpeg",
    )

    assert len(frames) == 1
    assert pts == (396,)
    assert "-copyts" in commands[0]
    assert "-ss" not in commands[0]


@pytest.mark.parametrize("fixture", ["h264_no_b.mp4", "h264_b_frames.mp4", "h264_vfr.mp4"])
def test_packet_rap_sidecar_cold_build_and_warm_reuse(tmp_path: Path, fixture: str):
    video = FIXTURE_ROOT / fixture
    cache = tmp_path / "cache"

    cold, cold_diagnostics = load_or_build_packet_rap_index(video, cache)
    warm, warm_diagnostics = load_or_build_packet_rap_index(video, cache)

    assert cold == warm
    assert cold.codec_name == "h264"
    assert cold.packet_count > 0
    assert cold_diagnostics["cache_status"] == "miss"
    assert cold_diagnostics["miss_reason"] == "not_found"
    assert cold_diagnostics["cold_build_sec"] > 0.0
    assert warm_diagnostics["cache_status"] == "hit"
    assert warm_diagnostics["cold_build_sec"] == 0.0
    sidecar = Path(warm_diagnostics["sidecar_path"])
    assert sidecar.parent == cache
    with gzip.open(sidecar, "rt", encoding="utf-8") as handle:
        assert json.load(handle)["schema_version"] == 1


def test_packet_rap_index_confirms_fixture_idrs_and_consistent_spans(tmp_path: Path):
    video = FIXTURE_ROOT / "h264_b_frames.mp4"
    index, _ = load_or_build_packet_rap_index(video, tmp_path)

    spans = index.candidate_spans()
    assert [(span.start_packet, span.end_packet) for span in spans] == [(0, 5), (6, 11)]
    assert [span.random_access_type for span in spans] == ["idr", "idr"]
    assert all(index.key_flag[span.start_packet] for span in spans)
    for ordinal in index.packet_ordinal:
        start = index.candidate_span_start_packet[ordinal]
        end = index.candidate_span_end_packet[ordinal]
        assert start <= ordinal <= end


@pytest.mark.parametrize("case", ["h264_no_b", "h264_b_frames", "h264_vfr"])
def test_target_alignment_matches_tier0_presentation_oracle(tmp_path: Path, case: str):
    video = FIXTURE_ROOT / f"{case}.mp4"
    snapshot = json.loads(
        (REGRESSION_ROOT / case / "behavior_snapshot" / "snapshot.json").read_text()
    )
    frame_ids = [int(record["requested_frame_id_compat"]) for record in snapshot["records"]]
    expected_pts = [record["actual_pts"] for record in snapshot["records"]]
    index, _ = load_or_build_packet_rap_index(video, tmp_path / "packet")

    cold, cold_diagnostics = load_or_build_target_alignments(
        video,
        index,
        frame_ids,
        tmp_path / "alignment",
    )
    warm, warm_diagnostics = load_or_build_target_alignments(
        video,
        index,
        frame_ids,
        tmp_path / "alignment",
    )

    refs = cold.requested_refs()
    assert cold == warm
    assert [ref.global_presentation_ordinal for ref in refs] == frame_ids
    assert [ref.frame_id_compat for ref in refs] == frame_ids
    assert [ref.pts for ref in refs] == expected_pts
    assert all(ref.pts_state == "valid" for ref in refs)
    assert len({ref.join_token for ref in refs}) == len(refs)
    assert all(ref.packet_ordinal_hint is not None for ref in refs)
    assert cold_diagnostics["cache_status"] == "miss"
    assert warm_diagnostics["cache_status"] == "hit"


def test_unconfirmed_rap_falls_back_to_stream_start_without_substitution(tmp_path: Path):
    video = FIXTURE_ROOT / "h264_b_frames.mp4"
    index, _ = load_or_build_packet_rap_index(video, tmp_path)
    unconfirmed = replace(
        index,
        random_access_type=tuple(
            "candidate" if access_type == "idr" else access_type
            for access_type in index.random_access_type
        ),
    )
    unconfirmed.validate()

    aligned = build_target_alignments(video, unconfirmed, [6, 11])
    assert len(aligned.alignments) == 1
    span = aligned.alignments[0]
    assert span.candidate_span_start_packet == 6
    assert span.conservative_start_packet == 0
    assert span.seek_policy == "stream_start"
    assert span.fallback_reason == "no_confirmed_idr_before_candidate"
    assert [ref.global_presentation_ordinal for ref in aligned.requested_refs()] == [6, 11]

    with pytest.raises(ValueError, match="missing requested frame"):
        build_target_alignments(video, index, [12])


def test_corrupt_packet_sidecar_is_rebuilt_in_place(tmp_path: Path):
    video = FIXTURE_ROOT / "h264_no_b.mp4"
    first, diagnostics = load_or_build_packet_rap_index(video, tmp_path)
    sidecar = Path(diagnostics["sidecar_path"])
    sidecar.write_bytes(b"not-a-gzip-sidecar")

    rebuilt, rebuilt_diagnostics = load_or_build_packet_rap_index(video, tmp_path)

    assert rebuilt == first
    assert rebuilt_diagnostics["cache_status"] == "miss"
    assert rebuilt_diagnostics["miss_reason"].startswith("invalid_sidecar:")


def test_packet_rap_v1_rejects_non_h264_stream(monkeypatch):
    video = FIXTURE_ROOT / "h264_no_b.mp4"

    monkeypatch.setattr(packet_rap_module, "_run_json", lambda _command: {
        "streams": [{
            "index": 0,
            "codec_name": "hevc",
            "time_base": "1/12000",
            "nal_length_size": "4",
        }],
    })

    with pytest.raises(ValueError, match="only supports H.264"):
        packet_rap_module.build_packet_rap_index(video)


@pytest.mark.parametrize("case", ["h264_no_b", "h264_b_frames", "h264_vfr"])
def test_sparse_pixel_decode_matches_current_build_serial_oracle(tmp_path: Path, case: str):
    video = FIXTURE_ROOT / f"{case}.mp4"
    snapshot = json.loads(
        (REGRESSION_ROOT / case / "behavior_snapshot" / "snapshot.json").read_text()
    )
    frame_ids = [int(record["requested_frame_id_compat"]) for record in snapshot["records"]]
    expected_pts = [int(record["actual_pts"]) for record in snapshot["records"]]
    packet_index, _ = load_or_build_packet_rap_index(video, tmp_path / "packet")
    alignments, _ = load_or_build_target_alignments(
        video,
        packet_index,
        frame_ids,
        tmp_path / "alignment",
    )
    batches = {}
    for mode in ("sequential", "sparse"):
        plan = plan_h264_decode(
            packet_index,
            alignments,
            mode=mode,
            seek_overhead_packets=0.0,
        )
        batches[mode] = decode_h264_pixels(
            video,
            packet_index,
            alignments,
            plan,
            out_w=96,
            out_h=64,
            source_w=96,
            source_h=64,
        )

    serial = batches["sequential"]
    sparse = batches["sparse"]
    assert [ref.pts for ref in serial.actual_refs] == expected_pts
    assert [ref.pts for ref in sparse.actual_refs] == expected_pts
    assert all(
        np.array_equal(serial_frame, sparse_frame)
        for serial_frame, sparse_frame in zip(serial.frames_bgr, sparse.frames_bgr)
    )
    assert sparse.requested_refs == sparse.actual_refs
    assert sparse.substituted == tuple(False for _ in frame_ids)
    assert sparse.substitution_reason == tuple(None for _ in frame_ids)
    assert sparse.diagnostics["substitution_count"] == 0


def test_auto_selector_merges_adjacent_spans_and_exposes_crossover(tmp_path: Path):
    video = FIXTURE_ROOT / "h264_b_frames.mp4"
    packet_index, _ = load_or_build_packet_rap_index(video, tmp_path / "packet")

    adjacent, _ = load_or_build_target_alignments(
        video,
        packet_index,
        [1, 6],
        tmp_path / "alignment-adjacent",
    )
    adjacent_plan = plan_h264_decode(
        packet_index,
        adjacent,
        mode="auto",
        seek_overhead_packets=0.0,
        startup_overhead_cost=0.0,
    )
    assert len(adjacent_plan.spans) == 1
    assert (adjacent_plan.spans[0].start_packet, adjacent_plan.spans[0].end_packet) == (0, 11)
    assert adjacent_plan.selected_mode == "sequential"
    assert adjacent_plan.reason == "estimated_sequential_not_slower"

    late_only, _ = load_or_build_target_alignments(
        video,
        packet_index,
        [6, 11],
        tmp_path / "alignment-late",
    )
    late_plan = plan_h264_decode(
        packet_index,
        late_only,
        mode="auto",
        seek_overhead_packets=0.0,
        startup_overhead_cost=0.0,
    )
    assert len(late_plan.spans) == 1
    assert (late_plan.spans[0].start_packet, late_plan.spans[0].end_packet) == (6, 11)
    assert late_plan.target_gop_ratio == pytest.approx(0.5)
    assert late_plan.decode_span_ratio == pytest.approx(0.5)
    assert late_plan.selected_mode == "sparse"
    assert late_plan.reason == "estimated_sparse_below_margin"


@pytest.mark.parametrize("width,height", [(1280, 720), (1920, 1080)])
def test_auto_selector_protects_locked_short_profiles(tmp_path: Path, width: int, height: int):
    video = FIXTURE_ROOT / "h264_b_frames.mp4"
    packet_index, _ = load_or_build_packet_rap_index(video, tmp_path / "packet")
    alignments, _ = load_or_build_target_alignments(
        video,
        packet_index,
        [6, 11],
        tmp_path / "alignment",
    )

    plan = plan_h264_decode(
        packet_index,
        alignments,
        mode="auto",
        source_width=width,
        source_height=height,
        source_duration_sec=30.0,
        seek_overhead_packets=0.0,
        startup_overhead_cost=0.0,
    )

    assert plan.selected_mode == "sequential"
    assert plan.reason == "short_video_fixed_overhead_guard"
    assert plan.short_video_guard_applied
    assert plan.source_duration_sec == pytest.approx(30.0)
    assert plan.resolution_factor == pytest.approx((width * height) / (1280 * 720))

    explicit_sparse = plan_h264_decode(
        packet_index,
        alignments,
        mode="sparse",
        source_width=width,
        source_height=height,
        source_duration_sec=30.0,
    )
    assert explicit_sparse.selected_mode == "sparse"
    assert explicit_sparse.reason == "explicit_sparse_safe"
    assert not explicit_sparse.short_video_guard_applied


def test_auto_cost_model_keeps_long_low_span_sparse_benefit():
    profiles = {
        "short_720_cfr": (900, 149, 6, 1280, 720),
        "medium_720_cfr": (3600, 594, 6, 1280, 720),
        "long_720_cfr": (9000, 1485, 6, 1280, 720),
        "short_1080_cfr": (900, 149, 6, 1920, 1080),
        "medium_720_vfr": (3086, 509, 6, 1280, 720),
    }
    costs = {
        name: sparse_decode_module._estimate_h264_decode_costs(
            sequential_packets=sequential_packets,
            sparse_packets=sparse_packets,
            seek_count=seek_count,
            seek_overhead_packets=64.0,
            source_width=width,
            source_height=height,
            startup_overhead_cost=96.0,
        )
        for name, (sequential_packets, sparse_packets, seek_count, width, height)
        in profiles.items()
    }

    assert costs["short_720_cfr"][1] > costs["short_720_cfr"][0]
    assert costs["medium_720_cfr"][1] < costs["medium_720_cfr"][0] * 0.90
    assert costs["long_720_cfr"][1] < costs["long_720_cfr"][0] * 0.90
    assert costs["medium_720_vfr"][1] < costs["medium_720_vfr"][0] * 0.90
    assert costs["short_1080_cfr"][2] == pytest.approx(2.25)


def test_ambiguous_pts_forces_sequential_and_never_substitutes(tmp_path: Path, monkeypatch):
    video = FIXTURE_ROOT / "h264_no_b.mp4"
    packet_index, _ = load_or_build_packet_rap_index(video, tmp_path / "packet")
    alignments, _ = load_or_build_target_alignments(
        video,
        packet_index,
        [1],
        tmp_path / "alignment",
    )
    alignment = alignments.alignments[0]
    ambiguous_ref = replace(alignment.frame_refs[1], pts_state="duplicate")
    ambiguous_alignment = replace(
        alignment,
        frame_refs=tuple(
            ambiguous_ref if ref.global_presentation_ordinal == 1 else ref
            for ref in alignment.frame_refs
        ),
    )
    ambiguous_set = replace(alignments, alignments=(ambiguous_alignment,))
    ambiguous_set.validate()

    plan = plan_h264_decode(packet_index, ambiguous_set, mode="auto")
    assert plan.selected_mode == "sequential"
    assert "target_pts_missing_or_ambiguous" in plan.safety_reasons

    def wrong_pts(*_args, **_kwargs):
        return (np.zeros((64, 96, 3), dtype=np.uint8),), (999999,), 0.001

    monkeypatch.setattr(sparse_decode_module, "_run_decode", wrong_pts)
    with pytest.raises(RuntimeError, match="PTS mismatch"):
        decode_h264_pixels(
            video,
            packet_index,
            ambiguous_set,
            plan,
            out_w=96,
            out_h=64,
            source_w=96,
            source_h=64,
        )


def test_duplicate_requests_preserve_order_without_extra_exports(tmp_path: Path):
    video = FIXTURE_ROOT / "h264_no_b.mp4"
    packet_index, _ = load_or_build_packet_rap_index(video, tmp_path / "packet")
    alignments, _ = load_or_build_target_alignments(
        video,
        packet_index,
        [6, 1, 6],
        tmp_path / "alignment",
    )
    plan = plan_h264_decode(packet_index, alignments, mode="sequential")
    batch = decode_h264_pixels(
        video,
        packet_index,
        alignments,
        plan,
        out_w=96,
        out_h=64,
        source_w=96,
        source_h=64,
    )

    assert [ref.global_presentation_ordinal for ref in batch.actual_refs] == [6, 1, 6]
    assert len(plan.unique_refs) == 2
    assert len(batch.frames_bgr) == 3
    assert np.array_equal(batch.frames_bgr[0], batch.frames_bgr[2])
    assert batch.diagnostics["target_exported_unique"] == 2
