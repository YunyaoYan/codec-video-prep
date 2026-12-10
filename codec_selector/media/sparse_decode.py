"""Conservative H.264 sparse pixel decode with strict FrameRef joins."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
import re
import subprocess
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .packet_rap_index import PacketRAPIndex
from codec_selector.contracts import FrameRef

from .target_alignment import TargetAlignmentSet


_SHOWINFO_PTS = re.compile(r"Parsed_showinfo[^\n]*?\bn:\s*\d+[^\n]*?\bpts:\s*(-?\d+)")
_REFERENCE_PIXELS = 1280 * 720
_DEFAULT_STARTUP_OVERHEAD_COST = 96.0
_DEFAULT_SHORT_VIDEO_MAX_DURATION_SEC = 60.0
_SHORT_VIDEO_MIN_PIXELS = 640 * 360


@dataclass(frozen=True)
class DecodeSpan:
    """One merged conservative packet range and the targets it exports."""

    start_packet: int
    end_packet: int
    alignment_span_ids: Tuple[str, ...]
    target_refs: Tuple[FrameRef, ...]
    seek_policies: Tuple[str, ...]
    fallback_reasons: Tuple[Optional[str], ...]

    @property
    def packet_count(self) -> int:
        return int(self.end_packet) - int(self.start_packet) + 1


@dataclass(frozen=True)
class DecodePlan:
    """Metadata-only sequential/sparse decision for one H.264 request."""

    requested_mode: str
    selected_mode: str
    reason: str
    requested_refs: Tuple[FrameRef, ...]
    unique_refs: Tuple[FrameRef, ...]
    spans: Tuple[DecodeSpan, ...]
    safe_for_sparse: bool
    safety_reasons: Tuple[str, ...]
    total_candidate_gops: int
    target_candidate_gops: int
    target_gop_ratio: float
    sequential_packet_count: int
    sparse_packet_count: int
    decode_span_ratio: float
    seek_count: int
    seek_overhead_packets: float
    source_width: int
    source_height: int
    source_duration_sec: Optional[float]
    resolution_factor: float
    startup_overhead_cost: float
    short_video_max_duration_sec: float
    short_video_guard_applied: bool
    estimated_sequential_cost: float
    estimated_sparse_cost: float
    switch_margin: float
    merge_gap_packets: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "requested_mode": self.requested_mode,
            "selected_mode": self.selected_mode,
            "reason": self.reason,
            "safe_for_sparse": bool(self.safe_for_sparse),
            "safety_reasons": list(self.safety_reasons),
            "total_candidate_gops": int(self.total_candidate_gops),
            "target_candidate_gops": int(self.target_candidate_gops),
            "target_gop_ratio": float(self.target_gop_ratio),
            "sequential_packet_count": int(self.sequential_packet_count),
            "sparse_packet_count": int(self.sparse_packet_count),
            "decode_span_ratio": float(self.decode_span_ratio),
            "seek_count": int(self.seek_count),
            "seek_overhead_packets": float(self.seek_overhead_packets),
            "source_width": int(self.source_width),
            "source_height": int(self.source_height),
            "source_duration_sec": (
                None if self.source_duration_sec is None else float(self.source_duration_sec)
            ),
            "resolution_factor": float(self.resolution_factor),
            "startup_overhead_cost": float(self.startup_overhead_cost),
            "short_video_max_duration_sec": float(self.short_video_max_duration_sec),
            "short_video_guard_applied": bool(self.short_video_guard_applied),
            "estimated_sequential_cost": float(self.estimated_sequential_cost),
            "estimated_sparse_cost": float(self.estimated_sparse_cost),
            "switch_margin": float(self.switch_margin),
            "merge_gap_packets": int(self.merge_gap_packets),
            "requested_refs": [_ref_evidence(ref) for ref in self.requested_refs],
            "unique_ref_count": int(len(self.unique_refs)),
            "spans": [
                {
                    "start_packet": int(span.start_packet),
                    "end_packet": int(span.end_packet),
                    "packet_count": int(span.packet_count),
                    "alignment_span_ids": list(span.alignment_span_ids),
                    "target_refs": [_ref_evidence(ref) for ref in span.target_refs],
                    "seek_policies": list(span.seek_policies),
                    "fallback_reasons": list(span.fallback_reasons),
                }
                for span in self.spans
            ],
        }


@dataclass(frozen=True)
class PixelBatch:
    """Strictly aligned decoded pixels; substitutions are never permitted."""

    requested_refs: Tuple[FrameRef, ...]
    actual_refs: Tuple[FrameRef, ...]
    frames_bgr: Tuple[np.ndarray, ...]
    substituted: Tuple[bool, ...]
    substitution_reason: Tuple[Optional[str], ...]
    diagnostics: Dict[str, Any]


def _ref_evidence(ref: FrameRef) -> Dict[str, Any]:
    return {
        "join_token": list(ref.join_token),
        "global_presentation_ordinal": int(ref.global_presentation_ordinal),
        "pts": None if ref.pts is None else int(ref.pts),
        "pts_state": str(ref.pts_state),
        "packet_ordinal_hint": (
            None if ref.packet_ordinal_hint is None else int(ref.packet_ordinal_hint)
        ),
    }


def _unique_refs(refs: Sequence[FrameRef]) -> Tuple[FrameRef, ...]:
    by_token: Dict[Tuple[str, int, str, int], FrameRef] = {}
    for ref in refs:
        previous = by_token.setdefault(ref.join_token, ref)
        if previous != ref:
            raise ValueError(f"ambiguous FrameRef join token: {ref.join_token}")
    return tuple(sorted(
        by_token.values(),
        key=lambda ref: (int(ref.global_presentation_ordinal), ref.join_token),
    ))


def _merge_spans(spans: Sequence[DecodeSpan], merge_gap_packets: int) -> Tuple[DecodeSpan, ...]:
    merged: List[DecodeSpan] = []
    for span in sorted(spans, key=lambda value: (value.start_packet, value.end_packet)):
        if not merged or int(span.start_packet) > int(merged[-1].end_packet) + int(merge_gap_packets) + 1:
            merged.append(span)
            continue
        previous = merged[-1]
        merged[-1] = DecodeSpan(
            start_packet=min(int(previous.start_packet), int(span.start_packet)),
            end_packet=max(int(previous.end_packet), int(span.end_packet)),
            alignment_span_ids=tuple(dict.fromkeys(previous.alignment_span_ids + span.alignment_span_ids)),
            target_refs=_unique_refs(previous.target_refs + span.target_refs),
            seek_policies=tuple(dict.fromkeys(previous.seek_policies + span.seek_policies)),
            fallback_reasons=tuple(dict.fromkeys(previous.fallback_reasons + span.fallback_reasons)),
        )
    return tuple(merged)


def _packet_index_duration_sec(packet_index: PacketRAPIndex) -> Optional[float]:
    """Estimate stream duration from packet timestamps without frame-rate reconstruction."""

    starts = [
        int(value)
        for value in (*packet_index.packet_dts, *packet_index.packet_pts)
        if value is not None
    ]
    if not starts:
        return None
    ends = []
    for pts, dts, duration in zip(
        packet_index.packet_pts,
        packet_index.packet_dts,
        packet_index.packet_duration,
    ):
        timestamp = dts if dts is not None else pts
        if timestamp is None:
            continue
        ends.append(int(timestamp) + max(0, int(duration or 0)))
    if not ends:
        return None
    duration_ticks = max(ends) - min(starts)
    if duration_ticks <= 0:
        return None
    return float(Fraction(duration_ticks) * packet_index.time_base)


def _estimate_h264_decode_costs(
    *,
    sequential_packets: int,
    sparse_packets: int,
    seek_count: int,
    seek_overhead_packets: float,
    source_width: int,
    source_height: int,
    startup_overhead_cost: float,
) -> Tuple[float, float, float]:
    """Return sequential/sparse costs in normalized 720p packet-work units."""

    pixels = max(0, int(source_width)) * max(0, int(source_height))
    resolution_factor = (
        float(pixels) / float(_REFERENCE_PIXELS)
        if pixels > 0
        else 1.0
    )
    startup = max(0.0, float(startup_overhead_cost))
    packet_seek = max(0.0, float(seek_overhead_packets)) * resolution_factor
    sequential_cost = (max(0, int(sequential_packets)) * resolution_factor) + startup
    sparse_cost = (
        max(0, int(sparse_packets)) * resolution_factor
        + max(0, int(seek_count)) * (packet_seek + startup)
    )
    return float(sequential_cost), float(sparse_cost), float(resolution_factor)


def plan_h264_decode(
    packet_index: PacketRAPIndex,
    alignments: TargetAlignmentSet,
    mode: str = "auto",
    switch_margin: float = 0.90,
    seek_overhead_packets: float = 64.0,
    merge_gap_packets: int = 0,
    source_width: int = 0,
    source_height: int = 0,
    source_duration_sec: Optional[float] = None,
    startup_overhead_cost: float = _DEFAULT_STARTUP_OVERHEAD_COST,
    short_video_max_duration_sec: float = _DEFAULT_SHORT_VIDEO_MAX_DURATION_SEC,
) -> DecodePlan:
    """Choose a conservative H.264 decode mode without touching pixel data."""

    packet_index.validate()
    alignments.validate()
    requested_mode = str(mode).lower().strip()
    if requested_mode not in {"sequential", "auto", "sparse"}:
        raise ValueError(f"unsupported decode mode: {mode!r}")
    if packet_index.codec_name != "h264":
        raise ValueError(f"sparse decode v1 only supports H.264, got {packet_index.codec_name!r}")
    if packet_index.source_fingerprint != alignments.source_fingerprint:
        raise ValueError("packet/alignment source fingerprint mismatch")
    if packet_index.stream_index != alignments.stream_index:
        raise ValueError("packet/alignment stream mismatch")
    if packet_index.video_stream_ordinal != alignments.video_stream_ordinal:
        raise ValueError("packet/alignment video stream ordinal mismatch")

    requested_refs = alignments.requested_refs()
    unique_refs = _unique_refs(requested_refs)
    requested_tokens = {ref.join_token for ref in unique_refs}
    raw_spans: List[DecodeSpan] = []
    target_gops = set()
    for alignment in alignments.alignments:
        targets = tuple(ref for ref in alignment.target_refs() if ref.join_token in requested_tokens)
        if not targets:
            continue
        target_gops.add(int(alignment.candidate_gop_id))
        raw_spans.append(DecodeSpan(
            start_packet=int(alignment.conservative_start_packet),
            end_packet=int(alignment.end_packet),
            alignment_span_ids=(str(alignment.alignment_span_id),),
            target_refs=_unique_refs(targets),
            seek_policies=(str(alignment.seek_policy),),
            fallback_reasons=(alignment.fallback_reason,),
        ))
    if not raw_spans:
        raise ValueError("target alignment set produced no decode spans")

    gap = max(0, int(merge_gap_packets))
    spans = _merge_spans(raw_spans, gap)
    safety_reasons: List[str] = []
    pts_values = [ref.pts for ref in unique_refs]
    if any(ref.pts_state != "valid" or ref.pts is None for ref in unique_refs):
        safety_reasons.append("target_pts_missing_or_ambiguous")
    valid_pts = [int(value) for value in pts_values if value is not None]
    if len(valid_pts) != len(set(valid_pts)):
        safety_reasons.append("target_pts_not_unique")
    for span in spans:
        start = int(span.start_packet)
        if start < 0 or start >= packet_index.packet_count:
            safety_reasons.append(f"invalid_conservative_start:{start}")
        elif start != 0 and packet_index.random_access_type[start] != "idr":
            safety_reasons.append(f"unconfirmed_conservative_start:{start}")

    total_gops = len(packet_index.candidate_spans())
    sequential_packets = max(int(span.end_packet) for span in spans) + 1
    sparse_packets = sum(span.packet_count for span in spans)
    seek_count = len(spans)
    overhead = max(0.0, float(seek_overhead_packets))
    width = max(0, int(source_width))
    height = max(0, int(source_height))
    duration = (
        float(source_duration_sec)
        if source_duration_sec is not None and float(source_duration_sec) > 0.0
        else _packet_index_duration_sec(packet_index)
    )
    startup = max(0.0, float(startup_overhead_cost))
    short_limit = max(0.0, float(short_video_max_duration_sec))
    sequential_cost, sparse_cost, resolution_factor = _estimate_h264_decode_costs(
        sequential_packets=sequential_packets,
        sparse_packets=sparse_packets,
        seek_count=seek_count,
        seek_overhead_packets=overhead,
        source_width=width,
        source_height=height,
        startup_overhead_cost=startup,
    )
    source_pixels = width * height
    short_video_guard_eligible = bool(
        duration is not None
        and duration <= short_limit
        and source_pixels >= _SHORT_VIDEO_MIN_PIXELS
    )
    margin = float(switch_margin)
    if not (0.0 < margin <= 1.0):
        raise ValueError("switch_margin must be in (0, 1]")
    safe = not safety_reasons

    if requested_mode == "sequential":
        selected_mode = "sequential"
        reason = "explicit_sequential"
    elif not safe:
        selected_mode = "sequential"
        reason = "sparse_unsafe:" + ",".join(safety_reasons)
    elif requested_mode == "sparse":
        selected_mode = "sparse"
        reason = "explicit_sparse_safe"
    elif short_video_guard_eligible:
        selected_mode = "sequential"
        reason = "short_video_fixed_overhead_guard"
    elif sparse_cost < sequential_cost * margin:
        selected_mode = "sparse"
        reason = "estimated_sparse_below_margin"
    else:
        selected_mode = "sequential"
        reason = "estimated_sequential_not_slower"

    return DecodePlan(
        requested_mode=requested_mode,
        selected_mode=selected_mode,
        reason=reason,
        requested_refs=requested_refs,
        unique_refs=unique_refs,
        spans=spans,
        safe_for_sparse=safe,
        safety_reasons=tuple(safety_reasons),
        total_candidate_gops=int(total_gops),
        target_candidate_gops=int(len(target_gops)),
        target_gop_ratio=float(len(target_gops)) / float(max(1, total_gops)),
        sequential_packet_count=int(sequential_packets),
        sparse_packet_count=int(sparse_packets),
        decode_span_ratio=float(sparse_packets) / float(max(1, sequential_packets)),
        seek_count=int(seek_count),
        seek_overhead_packets=overhead,
        source_width=width,
        source_height=height,
        source_duration_sec=duration,
        resolution_factor=resolution_factor,
        startup_overhead_cost=startup,
        short_video_max_duration_sec=short_limit,
        short_video_guard_applied=(reason == "short_video_fixed_overhead_guard"),
        estimated_sequential_cost=sequential_cost,
        estimated_sparse_cost=sparse_cost,
        switch_margin=margin,
        merge_gap_packets=gap,
    )


def _select_expression(kind: str, values: Sequence[int]) -> str:
    if kind not in {"n", "pts"}:
        raise ValueError(f"unsupported select key: {kind}")
    return "+".join(f"eq({kind}\\,{int(value)})" for value in values)


def _parse_decoded_frames(
    raw: bytes,
    stderr: str,
    width: int,
    height: int,
    expected_count: int,
) -> Tuple[Tuple[np.ndarray, ...], Tuple[int, ...]]:
    frame_size = int(width) * int(height) * 3
    if frame_size <= 0:
        raise ValueError(f"invalid decode geometry: {width}x{height}")
    if len(raw) % frame_size:
        raise RuntimeError(
            f"ffmpeg emitted a partial raw frame: bytes={len(raw)} frame_size={frame_size}"
        )
    decoded_count = len(raw) // frame_size
    pts = tuple(int(value) for value in _SHOWINFO_PTS.findall(stderr))
    if decoded_count != int(expected_count) or len(pts) != int(expected_count):
        raise RuntimeError(
            "strict decode count mismatch: "
            f"expected={expected_count} raw_frames={decoded_count} showinfo_pts={len(pts)}"
        )
    frames = tuple(
        np.frombuffer(raw[offset * frame_size:(offset + 1) * frame_size], dtype=np.uint8)
        .copy()
        .reshape(int(height), int(width), 3)
        for offset in range(decoded_count)
    )
    return frames, pts


def _run_decode(
    video_path: Path,
    stream_index: int,
    select_key: str,
    select_values: Sequence[int],
    width: int,
    height: int,
    source_width: int,
    source_height: int,
    ffmpeg_bin: str,
    seek_sec: Optional[float] = None,
) -> Tuple[Tuple[np.ndarray, ...], Tuple[int, ...], float]:
    values = tuple(int(value) for value in select_values)
    if not values:
        return (), (), 0.0
    filters = [f"select={_select_expression(select_key, values)}"]
    if (int(width), int(height)) != (int(source_width), int(source_height)):
        filters.append(f"scale={int(width)}:{int(height)}:flags=area")
    filters.append("showinfo")
    # Keep the demuxer's original timeline even when decoding from stream start.
    # FFmpeg otherwise rebases a non-zero first presentation timestamp to zero,
    # which breaks FrameRef joins for VFR streams whose first frame was dropped.
    command = [str(ffmpeg_bin), "-hide_banner", "-loglevel", "info", "-copyts"]
    if seek_sec is not None and float(seek_sec) > 0.0:
        command.extend(["-ss", f"{float(seek_sec):.12f}"])
    command.extend([
        "-i", str(video_path),
        "-map", f"0:{int(stream_index)}",
        "-vf", ",".join(filters),
        "-fps_mode", "passthrough",
        "-frames:v", str(len(values)),
        "-f", "rawvideo",
        "-pix_fmt", "bgr24",
        "-",
    ])
    started = time.perf_counter()
    proc = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    stderr = proc.stderr.decode("utf-8", errors="replace")
    if proc.returncode != 0 and "Unrecognized option 'fps_mode'" in stderr:
        sync_index = command.index("-fps_mode")
        fallback_command = command[:sync_index] + ["-vsync", "0"] + command[sync_index + 2:]
        proc = subprocess.run(
            fallback_command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        stderr = proc.stderr.decode("utf-8", errors="replace")
    elapsed = time.perf_counter() - started
    if proc.returncode != 0:
        tail = "\n".join(stderr.strip().splitlines()[-12:])
        raise RuntimeError(f"ffmpeg strict decode failed ({proc.returncode}): {tail}")
    frames, pts = _parse_decoded_frames(
        proc.stdout,
        stderr,
        width=int(width),
        height=int(height),
        expected_count=len(values),
    )
    return frames, pts, float(elapsed)


def _span_seek_seconds(packet_index: PacketRAPIndex, start_packet: int) -> float:
    start = int(start_packet)
    timestamps = [
        value
        for value in (packet_index.packet_dts[start], packet_index.packet_pts[start])
        if value is not None
    ]
    if not timestamps:
        if start == 0:
            return 0.0
        raise ValueError(f"safe start packet {start} has no PTS/DTS")
    ticks = min(int(value) for value in timestamps)
    seconds = Fraction(ticks) * packet_index.time_base
    return max(0.0, float(seconds))


def decode_h264_pixels(
    video_path: Path,
    packet_index: PacketRAPIndex,
    alignments: TargetAlignmentSet,
    plan: DecodePlan,
    out_w: int,
    out_h: int,
    source_w: int,
    source_h: int,
    ffmpeg_bin: str = "ffmpeg",
) -> PixelBatch:
    """Decode and strictly verify every requested FrameRef without substitution."""

    packet_index.validate()
    alignments.validate()
    if tuple(alignments.requested_refs()) != tuple(plan.requested_refs):
        raise ValueError("decode plan requested refs do not match target alignments")
    if plan.selected_mode not in {"sequential", "sparse"}:
        raise ValueError(f"invalid selected decode mode: {plan.selected_mode!r}")

    by_token: Dict[Tuple[str, int, str, int], np.ndarray] = {}
    observed_pts_by_token: Dict[Tuple[str, int, str, int], int] = {}
    elapsed = 0.0
    decode_invocations = 0
    input_w = int(source_w)
    input_h = int(source_h)
    if plan.selected_mode == "sequential":
        refs = tuple(sorted(plan.unique_refs, key=lambda ref: int(ref.global_presentation_ordinal)))
        frames, observed_pts, call_elapsed = _run_decode(
            Path(video_path),
            stream_index=int(packet_index.stream_index),
            select_key="n",
            select_values=[int(ref.global_presentation_ordinal) for ref in refs],
            width=int(out_w),
            height=int(out_h),
            source_width=input_w,
            source_height=input_h,
            ffmpeg_bin=ffmpeg_bin,
        )
        elapsed += call_elapsed
        decode_invocations += 1
        for ref, frame, actual_pts in zip(refs, frames, observed_pts):
            if ref.pts is None or int(actual_pts) != int(ref.pts):
                raise RuntimeError(
                    "sequential FrameRef PTS mismatch: "
                    f"frame={ref.global_presentation_ordinal} requested={ref.pts} actual={actual_pts}"
                )
            by_token[ref.join_token] = frame
            observed_pts_by_token[ref.join_token] = int(actual_pts)
    else:
        if not plan.safe_for_sparse:
            raise ValueError(f"unsafe sparse plan: {plan.safety_reasons}")
        for span in plan.spans:
            refs = tuple(sorted(span.target_refs, key=lambda ref: int(ref.pts)))
            pts_values = [int(ref.pts) for ref in refs if ref.pts is not None]
            if len(pts_values) != len(refs) or len(pts_values) != len(set(pts_values)):
                raise ValueError("sparse span requires unique valid target PTS")
            frames, observed_pts, call_elapsed = _run_decode(
                Path(video_path),
                stream_index=int(packet_index.stream_index),
                select_key="pts",
                select_values=pts_values,
                width=int(out_w),
                height=int(out_h),
                source_width=input_w,
                source_height=input_h,
                ffmpeg_bin=ffmpeg_bin,
                seek_sec=_span_seek_seconds(packet_index, int(span.start_packet)),
            )
            elapsed += call_elapsed
            decode_invocations += 1
            if len(observed_pts) != len(set(observed_pts)):
                raise RuntimeError(f"sparse decode produced duplicate target PTS: {observed_pts}")
            frame_by_pts = {int(pts): frame for pts, frame in zip(observed_pts, frames)}
            if set(frame_by_pts) != set(pts_values):
                raise RuntimeError(
                    f"sparse target PTS mismatch: requested={sorted(pts_values)} actual={sorted(frame_by_pts)}"
                )
            for ref in refs:
                actual_pts = int(ref.pts)
                by_token[ref.join_token] = frame_by_pts[actual_pts]
                observed_pts_by_token[ref.join_token] = actual_pts

    missing = [ref.join_token for ref in plan.requested_refs if ref.join_token not in by_token]
    if missing:
        raise RuntimeError(f"strict pixel join missing requested FrameRefs: {missing}")
    actual_refs = tuple(plan.requested_refs)
    frames_out = tuple(np.ascontiguousarray(by_token[ref.join_token]) for ref in plan.requested_refs)
    for requested, actual in zip(plan.requested_refs, actual_refs):
        if requested.join_token != actual.join_token:
            raise RuntimeError("requested/actual FrameRef join token mismatch")
        if requested.pts is None or observed_pts_by_token[requested.join_token] != int(requested.pts):
            raise RuntimeError("requested/actual FrameRef PTS mismatch")

    diagnostics = {
        "requested_mode": plan.requested_mode,
        "selected_mode": plan.selected_mode,
        "reason": plan.reason,
        "safe_for_sparse": bool(plan.safe_for_sparse),
        "safety_reasons": list(plan.safety_reasons),
        "seek_count": int(plan.seek_count if plan.selected_mode == "sparse" else 0),
        "decode_invocations": int(decode_invocations),
        "dependency_packet_estimate": int(
            plan.sparse_packet_count if plan.selected_mode == "sparse" else plan.sequential_packet_count
        ),
        "target_exported_unique": int(len(plan.unique_refs)),
        "target_exported_requested": int(len(plan.requested_refs)),
        "substitution_count": 0,
        "requested_actual_join": [
            {
                "requested": _ref_evidence(requested),
                "actual": _ref_evidence(actual),
                "matched": requested.join_token == actual.join_token and requested.pts == actual.pts,
            }
            for requested, actual in zip(plan.requested_refs, actual_refs)
        ],
        "decode_wall_sec": float(elapsed),
        "plan": plan.to_dict(),
    }
    return PixelBatch(
        requested_refs=tuple(plan.requested_refs),
        actual_refs=actual_refs,
        frames_bgr=frames_out,
        substituted=tuple(False for _ in plan.requested_refs),
        substitution_reason=tuple(None for _ in plan.requested_refs),
        diagnostics=diagnostics,
    )
