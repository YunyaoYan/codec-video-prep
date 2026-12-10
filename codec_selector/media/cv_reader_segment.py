"""Strict H.264 cv_reader segment primitive joined by presentation PTS."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from codec_selector.contracts import FrameRef

from .packet_rap_index import PacketRAPIndex, source_fingerprint
from .target_alignment import TargetAlignmentIndex, TargetAlignmentSet


NativeSegmentReader = Callable[..., Sequence[Dict[str, Any]]]


class ConservativeSegmentUnavailable(RuntimeError):
    """The strict primitive cannot run and the caller must use sequential decode."""


@dataclass(frozen=True)
class CvReaderSegmentBatch:
    """Strictly joined native items in the original request order."""

    requested_refs: Tuple[FrameRef, ...]
    actual_refs: Tuple[FrameRef, ...]
    items: Tuple[Dict[str, Any], ...]
    diagnostics: Dict[str, Any]


def _load_native_reader() -> NativeSegmentReader:
    try:
        from cv_reader_fast import read_video_fast_selected_segment_pts
    except ImportError:
        try:
            from codec_video_prep.cv_reader_fast import read_video_fast_selected_segment_pts
        except ImportError as exc:
            raise ConservativeSegmentUnavailable(
                "native_segment_pts_api_unavailable"
            ) from exc
    return read_video_fast_selected_segment_pts


def _safe_start_timestamp(
    packet_index: PacketRAPIndex,
    alignment: TargetAlignmentIndex,
) -> Optional[int]:
    start = int(alignment.conservative_start_packet)
    if start < 0 or start >= packet_index.packet_count:
        raise ConservativeSegmentUnavailable(f"invalid_conservative_start:{start}")
    if start == 0:
        return None
    if packet_index.random_access_type[start] != "idr":
        raise ConservativeSegmentUnavailable(f"unconfirmed_conservative_start:{start}")
    timestamps = [
        int(value)
        for value in (packet_index.packet_dts[start], packet_index.packet_pts[start])
        if value is not None
    ]
    if not timestamps:
        raise ConservativeSegmentUnavailable(f"safe_start_timestamp_missing:{start}")
    return min(timestamps)


def _strict_target_refs(alignment: TargetAlignmentIndex) -> Tuple[FrameRef, ...]:
    refs = alignment.target_refs()
    if not refs:
        raise ConservativeSegmentUnavailable(
            f"alignment_has_no_targets:{alignment.alignment_span_id}"
        )
    invalid = [
        int(ref.global_presentation_ordinal)
        for ref in refs
        if ref.pts is None or ref.pts_state != "valid"
    ]
    if invalid:
        raise ConservativeSegmentUnavailable(
            f"target_pts_missing_or_ambiguous:{invalid}"
        )
    pts_values = [int(ref.pts) for ref in refs if ref.pts is not None]
    if len(pts_values) != len(set(pts_values)):
        raise ConservativeSegmentUnavailable(
            f"target_pts_not_unique:{alignment.alignment_span_id}"
        )
    return refs


def _validate_native_items(
    refs: Sequence[FrameRef],
    items: Sequence[Dict[str, Any]],
    alignment_span_id: str,
) -> Dict[Tuple[int, int], Dict[str, Any]]:
    expected = {
        (int(ref.frame_id_compat), int(ref.pts))
        for ref in refs
        if ref.pts is not None
    }
    actual: Dict[Tuple[int, int], Dict[str, Any]] = {}
    duplicates: List[Tuple[int, int]] = []
    for item in items:
        if "frame_idx" not in item or "actual_pts" not in item:
            raise RuntimeError(
                f"strict native item missing frame identity: {alignment_span_id}"
            )
        token = (int(item["frame_idx"]), int(item["actual_pts"]))
        if token in actual:
            duplicates.append(token)
        actual[token] = item
    if duplicates:
        raise RuntimeError(
            f"strict native segment produced duplicate identities: {duplicates}"
        )
    missing = sorted(expected - set(actual))
    extra = sorted(set(actual) - expected)
    if missing or extra:
        raise RuntimeError(
            "strict native segment identity mismatch: "
            f"span={alignment_span_id} missing={missing} extra={extra}"
        )
    return actual


def decode_h264_cv_reader_segments(
    video_path: Path,
    packet_index: PacketRAPIndex,
    alignments: TargetAlignmentSet,
    *,
    export_pixels: int = 0,
    export_mv: int = 0,
    out_w: int = 0,
    out_h: int = 0,
    bitcost_grid: str = "all",
    thread_count: int = 1,
    thread_type: str = "slice",
    native_reader: Optional[NativeSegmentReader] = None,
) -> CvReaderSegmentBatch:
    """Decode conservative H.264 segments and join every output by exact PTS.

    This primitive never performs nearest/last substitution.  Callers must
    catch :class:`ConservativeSegmentUnavailable` and select their established
    sequential path when the strict contract cannot be constructed.
    """

    if packet_index.codec_name != "h264":
        raise ConservativeSegmentUnavailable(
            f"unsupported_codec:{packet_index.codec_name}"
        )
    packet_index.validate()
    alignments.validate()
    fingerprint, source_size, source_mtime_ns = source_fingerprint(Path(video_path))
    if fingerprint != packet_index.source_fingerprint:
        raise ConservativeSegmentUnavailable("video_packet_source_mismatch")
    if (
        int(source_size),
        int(source_mtime_ns),
    ) != (
        int(packet_index.source_size),
        int(packet_index.source_mtime_ns),
    ):
        raise ConservativeSegmentUnavailable("video_packet_stat_mismatch")
    if packet_index.source_fingerprint != alignments.source_fingerprint:
        raise ConservativeSegmentUnavailable("packet_alignment_source_mismatch")
    if int(packet_index.stream_index) != int(alignments.stream_index):
        raise ConservativeSegmentUnavailable("packet_alignment_stream_mismatch")
    if int(packet_index.video_stream_ordinal) != int(alignments.video_stream_ordinal):
        raise ConservativeSegmentUnavailable("packet_alignment_ordinal_mismatch")
    if int(thread_count) < 1:
        raise ValueError("thread_count must be at least 1")
    if str(thread_type) not in {"auto", "frame", "slice"}:
        raise ValueError(f"unsupported thread_type: {thread_type!r}")

    reader = native_reader or _load_native_reader()
    by_join_token: Dict[Tuple[str, int, str, int], Dict[str, Any]] = {}
    segment_diagnostics: List[Dict[str, Any]] = []
    for alignment in alignments.alignments:
        refs = _strict_target_refs(alignment)
        seek_ts = _safe_start_timestamp(packet_index, alignment)
        native_items = list(reader(
            str(video_path),
            [int(ref.frame_id_compat) for ref in refs],
            [int(ref.pts) for ref in refs],
            seek_ts,
            thread_count=int(thread_count),
            export_bitcost=1,
            export_mv=int(export_mv),
            thread_type=str(thread_type),
            export_pixels=int(export_pixels),
            out_w=int(out_w),
            out_h=int(out_h),
            bitcost_grid=str(bitcost_grid),
        ))
        by_identity = _validate_native_items(
            refs,
            native_items,
            alignment.alignment_span_id,
        )
        for ref in refs:
            identity = (int(ref.frame_id_compat), int(ref.pts))
            if ref.join_token in by_join_token:
                raise RuntimeError(f"duplicate strict FrameRef token: {ref.join_token}")
            by_join_token[ref.join_token] = by_identity[identity]
        segment_diagnostics.append({
            "alignment_span_id": alignment.alignment_span_id,
            "candidate_gop_id": int(alignment.candidate_gop_id),
            "conservative_start_packet": int(alignment.conservative_start_packet),
            "safe_start_timestamp": seek_ts,
            "seek_policy": str(alignment.seek_policy),
            "fallback_reason": alignment.fallback_reason,
            "target_count": len(refs),
        })

    requested_refs = alignments.requested_refs()
    missing_tokens = [
        ref.join_token for ref in requested_refs if ref.join_token not in by_join_token
    ]
    if missing_tokens:
        raise RuntimeError(f"strict cv_reader join missing FrameRefs: {missing_tokens}")
    ordered_items = tuple(dict(by_join_token[ref.join_token]) for ref in requested_refs)
    diagnostics = {
        "backend": "cv_reader_pixels",
        "requested_mode": "conservative_segment",
        "selected_mode": "conservative_segment",
        "identity_contract": "frame_id_compat+exact_pts",
        "segment_execution": "serial",
        "segment_count": len(segment_diagnostics),
        "segments": segment_diagnostics,
        "target_exported_unique": len(by_join_token),
        "target_exported_requested": len(requested_refs),
        "substitution_count": 0,
    }
    return CvReaderSegmentBatch(
        requested_refs=tuple(requested_refs),
        actual_refs=tuple(requested_refs),
        items=ordered_items,
        diagnostics=diagnostics,
    )
