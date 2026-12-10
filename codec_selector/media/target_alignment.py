"""Exact presentation alignment for requested H.264 candidate spans."""

from __future__ import annotations

from collections import Counter, defaultdict, deque
from dataclasses import asdict, dataclass
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

from codec_selector.contracts import FrameRef

from .packet_rap_index import (
    PacketRAPIndex,
    ffprobe_build_id,
    source_fingerprint,
)


TARGET_ALIGNMENT_SCHEMA_VERSION = 1


# Compatibility import for downstream callers; this is an alias, not a second
# frame-identity type.
AlignmentFrameRef = FrameRef


@dataclass(frozen=True)
class TargetAlignmentIndex:
    """Presentation map stored only for one requested candidate span."""

    alignment_span_id: str
    candidate_gop_id: int
    candidate_span_start_packet: int
    conservative_start_packet: int
    end_packet: int
    seek_policy: str
    fallback_reason: Optional[str]
    target_frame_ids: Tuple[int, ...]
    frame_refs: Tuple[FrameRef, ...]
    observed_decode_ordinal: Tuple[Optional[int], ...]
    observed_presentation_ordinal: Tuple[int, ...]
    observed_pts: Tuple[Optional[int], ...]
    observed_pixel_hash: Tuple[Optional[str], ...]

    def validate(self) -> None:
        if not self.frame_refs:
            raise ValueError(f"target alignment {self.alignment_span_id} has no frames")
        lengths = {
            len(self.frame_refs),
            len(self.observed_decode_ordinal),
            len(self.observed_presentation_ordinal),
            len(self.observed_pts),
            len(self.observed_pixel_hash),
        }
        if len(lengths) != 1:
            raise ValueError(f"target alignment column length mismatch: {sorted(lengths)}")
        if int(self.conservative_start_packet) > int(self.candidate_span_start_packet):
            raise ValueError("conservative start cannot follow the candidate span start")
        if int(self.candidate_span_start_packet) > int(self.end_packet):
            raise ValueError("candidate span start cannot follow its end")
        tokens = [frame.join_token for frame in self.frame_refs]
        if len(tokens) != len(set(tokens)):
            raise ValueError(f"duplicate alignment join token in {self.alignment_span_id}")
        if tuple(self.observed_presentation_ordinal) != tuple(range(len(self.frame_refs))):
            raise ValueError("observed presentation ordinals must be local, dense, and ordered")
        available = {int(frame.global_presentation_ordinal) for frame in self.frame_refs}
        missing = [frame_id for frame_id in self.target_frame_ids if int(frame_id) not in available]
        if missing:
            raise ValueError(f"target alignment missing requested frames: {missing}")

    def target_refs(self) -> Tuple[FrameRef, ...]:
        by_frame = {int(frame.global_presentation_ordinal): frame for frame in self.frame_refs}
        return tuple(by_frame[int(frame_id)] for frame_id in self.target_frame_ids)

    def to_dict(self) -> Dict[str, Any]:
        value = asdict(self)
        value["frame_refs"] = [
            frame.to_alignment_dict() for frame in self.frame_refs
        ]
        return value

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "TargetAlignmentIndex":
        values = dict(payload)
        values["target_frame_ids"] = tuple(values.get("target_frame_ids", ()))
        values["frame_refs"] = tuple(
            FrameRef(**frame) if isinstance(frame, dict) else frame
            for frame in values.get("frame_refs", ())
        )
        for name in (
            "observed_decode_ordinal",
            "observed_presentation_ordinal",
            "observed_pts",
            "observed_pixel_hash",
        ):
            values[name] = tuple(values.get(name, ()))
        alignment = cls(**values)
        alignment.validate()
        return alignment


@dataclass(frozen=True)
class TargetAlignmentSet:
    """Alignment result and cache identity for one requested frame sequence."""

    schema_version: int
    source_fingerprint: str
    video_stream_ordinal: int
    stream_index: int
    ffprobe_build_id: str
    requested_frame_ids: Tuple[int, ...]
    alignments: Tuple[TargetAlignmentIndex, ...]

    def validate(self) -> None:
        if int(self.schema_version) != TARGET_ALIGNMENT_SCHEMA_VERSION:
            raise ValueError(f"unsupported target alignment schema: {self.schema_version}")
        if self.video_stream_ordinal < 0 or self.stream_index < 0:
            raise ValueError("target alignment stream identifiers must be non-negative")
        if not self.requested_frame_ids:
            raise ValueError("target alignment request must not be empty")
        for alignment in self.alignments:
            alignment.validate()
            for frame in alignment.frame_refs:
                if frame.source_fingerprint != self.source_fingerprint:
                    raise ValueError("target alignment source fingerprint mismatch")
                if int(frame.stream_index) != int(self.stream_index):
                    raise ValueError("target alignment stream mismatch")
        available = {
            int(frame.global_presentation_ordinal)
            for alignment in self.alignments
            for frame in alignment.frame_refs
        }
        missing = [frame_id for frame_id in self.requested_frame_ids if int(frame_id) not in available]
        if missing:
            raise ValueError(f"target alignment set missing requested frames: {missing}")

    def requested_refs(self) -> Tuple[FrameRef, ...]:
        by_frame = {
            int(frame.global_presentation_ordinal): frame
            for alignment in self.alignments
            for frame in alignment.frame_refs
        }
        return tuple(by_frame[int(frame_id)] for frame_id in self.requested_frame_ids)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": int(self.schema_version),
            "source_fingerprint": self.source_fingerprint,
            "video_stream_ordinal": int(self.video_stream_ordinal),
            "stream_index": int(self.stream_index),
            "ffprobe_build_id": self.ffprobe_build_id,
            "requested_frame_ids": list(self.requested_frame_ids),
            "alignments": [alignment.to_dict() for alignment in self.alignments],
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "TargetAlignmentSet":
        values = dict(payload)
        values["requested_frame_ids"] = tuple(values.get("requested_frame_ids", ()))
        values["alignments"] = tuple(
            TargetAlignmentIndex.from_dict(alignment)
            for alignment in values.get("alignments", ())
        )
        result = cls(**values)
        result.validate()
        return result


def _optional_int(value: Any) -> Optional[int]:
    if value is None or str(value).strip().upper() in {"", "N/A"}:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _serial_frame_metadata(
    video_path: Path,
    video_stream_ordinal: int,
    ffprobe_bin: str,
) -> List[Dict[str, Any]]:
    command = [
        str(ffprobe_bin), "-v", "error", "-select_streams", f"v:{int(video_stream_ordinal)}",
        "-show_entries",
        "frame=best_effort_timestamp,pts,pkt_dts,pkt_pos,key_frame,pict_type,coded_picture_number",
        "-show_frames", "-of", "json", str(video_path),
    ]
    proc = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip() or "ffprobe frame scan failed")
    try:
        payload = json.loads(proc.stdout or "{}")
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"invalid ffprobe frame JSON: {exc}") from exc
    frames = payload.get("frames") if isinstance(payload, dict) else None
    if not isinstance(frames, list) or not frames:
        raise ValueError(f"no decoded video frames found: {video_path}")
    return [frame for frame in frames if isinstance(frame, dict)]


def _packet_ordinal_for_frames(
    frames: Sequence[Dict[str, Any]],
    packet_index: PacketRAPIndex,
) -> Tuple[Optional[int], ...]:
    by_pos = {
        int(pos): int(ordinal)
        for ordinal, pos in enumerate(packet_index.packet_pos)
        if pos is not None
    }
    by_pts: Dict[int, Deque[int]] = defaultdict(deque)
    for ordinal, pts in enumerate(packet_index.packet_pts):
        if pts is not None:
            by_pts[int(pts)].append(int(ordinal))
    result: List[Optional[int]] = []
    used = set()
    for frame in frames:
        pos = _optional_int(frame.get("pkt_pos"))
        ordinal = by_pos.get(int(pos)) if pos is not None else None
        if ordinal is None:
            pts = _optional_int(frame.get("best_effort_timestamp"))
            if pts is None:
                pts = _optional_int(frame.get("pts"))
            queue = by_pts.get(int(pts)) if pts is not None else None
            while queue and queue[0] in used:
                queue.popleft()
            ordinal = queue.popleft() if queue else None
        if ordinal is not None:
            used.add(int(ordinal))
        result.append(ordinal)
    return tuple(result)


def _conservative_start(packet_index: PacketRAPIndex, candidate_start: int) -> Tuple[int, str, Optional[str]]:
    start = int(candidate_start)
    if packet_index.random_access_type[start] == "idr":
        return start, "confirmed_idr", None
    previous_idr = [
        ordinal
        for ordinal in range(0, start + 1)
        if packet_index.random_access_type[ordinal] == "idr"
    ]
    if previous_idr:
        return int(previous_idr[-1]), "previous_confirmed_idr", "candidate_not_confirmed_idr"
    return 0, "stream_start", "no_confirmed_idr_before_candidate"


def _alignment_span_id(
    packet_index: PacketRAPIndex,
    candidate_start: int,
    conservative_start: int,
    end_packet: int,
) -> str:
    payload = json.dumps({
        "schema": TARGET_ALIGNMENT_SCHEMA_VERSION,
        "source": packet_index.source_fingerprint,
        "stream": packet_index.stream_index,
        "candidate_start": int(candidate_start),
        "conservative_start": int(conservative_start),
        "end": int(end_packet),
    }, sort_keys=True, separators=(",", ":"))
    return f"align-v{TARGET_ALIGNMENT_SCHEMA_VERSION}-{hashlib.sha256(payload.encode('utf-8')).hexdigest()[:24]}"


def build_target_alignments(
    video_path: Path,
    packet_index: PacketRAPIndex,
    target_frame_ids: Sequence[int],
    ffprobe_bin: str = "ffprobe",
) -> TargetAlignmentSet:
    """Serially validate presentation identity, retaining only requested spans."""

    packet_index.validate()
    requested = tuple(int(frame_id) for frame_id in target_frame_ids)
    if not requested:
        raise ValueError("target_frame_ids must not be empty")
    if min(requested) < 0:
        raise ValueError(f"negative target frame id: {min(requested)}")
    frames = _serial_frame_metadata(
        Path(video_path),
        packet_index.video_stream_ordinal,
        ffprobe_bin,
    )
    if max(requested) >= len(frames):
        raise ValueError(
            f"missing requested frame {max(requested)}; serial presentation frame count={len(frames)}"
        )
    packet_ordinals = _packet_ordinal_for_frames(frames, packet_index)
    unresolved_targets = [frame_id for frame_id in requested if packet_ordinals[int(frame_id)] is None]
    if unresolved_targets:
        raise ValueError(f"ambiguous packet alignment for requested frames: {unresolved_targets}")

    target_gops = {
        int(packet_index.candidate_gop_id[int(packet_ordinals[frame_id])])
        for frame_id in requested
    }
    pts_values = [
        _optional_int(frame.get("best_effort_timestamp"))
        if _optional_int(frame.get("best_effort_timestamp")) is not None
        else _optional_int(frame.get("pts"))
        for frame in frames
    ]
    pts_counts = Counter(value for value in pts_values if value is not None)
    pts_occurrence: Dict[int, int] = defaultdict(int)
    frame_occurrences: List[Optional[int]] = []
    for pts in pts_values:
        if pts is None:
            frame_occurrences.append(None)
            continue
        frame_occurrences.append(int(pts_occurrence[int(pts)]))
        pts_occurrence[int(pts)] += 1

    alignments: List[TargetAlignmentIndex] = []
    for gop_id in sorted(target_gops):
        first_packet = packet_index.candidate_gop_id.index(int(gop_id))
        candidate_start = int(packet_index.candidate_span_start_packet[first_packet])
        end_packet = int(packet_index.candidate_span_end_packet[first_packet])
        conservative_start, seek_policy, fallback_reason = _conservative_start(packet_index, candidate_start)
        span_id = _alignment_span_id(packet_index, candidate_start, conservative_start, end_packet)
        global_indices = [
            global_index
            for global_index, packet_ordinal in enumerate(packet_ordinals)
            if packet_ordinal is not None
            and int(conservative_start) <= int(packet_ordinal) <= int(end_packet)
        ]
        if not global_indices:
            raise ValueError(f"no presentation frames resolved for candidate GOP {gop_id}")
        refs: List[FrameRef] = []
        decode_ordinals: List[Optional[int]] = []
        observed_pts: List[Optional[int]] = []
        for local_index, global_index in enumerate(global_indices):
            frame = frames[global_index]
            packet_ordinal = packet_ordinals[global_index]
            pts = pts_values[global_index]
            pts_state = "missing" if pts is None else "duplicate" if pts_counts[int(pts)] > 1 else "valid"
            refs.append(FrameRef(
                source_fingerprint=packet_index.source_fingerprint,
                stream_index=int(packet_index.stream_index),
                alignment_span_id=span_id,
                presentation_ordinal_in_span=int(local_index),
                global_presentation_ordinal=int(global_index),
                pts=pts,
                pts_state=pts_state,
                pts_occurrence=frame_occurrences[global_index],
                dts_hint=_optional_int(frame.get("pkt_dts")),
                packet_ordinal_hint=packet_ordinal,
                packet_pos_hint=_optional_int(frame.get("pkt_pos")),
                frame_id_compat=int(global_index),
            ))
            decode_ordinal = _optional_int(frame.get("coded_picture_number"))
            decode_ordinals.append(packet_ordinal if decode_ordinal is None else decode_ordinal)
            observed_pts.append(pts)
        alignment_targets = tuple(
            int(frame_id)
            for frame_id in dict.fromkeys(requested)
            if int(packet_index.candidate_gop_id[int(packet_ordinals[frame_id])]) == int(gop_id)
        )
        alignment = TargetAlignmentIndex(
            alignment_span_id=span_id,
            candidate_gop_id=int(gop_id),
            candidate_span_start_packet=int(candidate_start),
            conservative_start_packet=int(conservative_start),
            end_packet=int(end_packet),
            seek_policy=seek_policy,
            fallback_reason=fallback_reason,
            target_frame_ids=alignment_targets,
            frame_refs=tuple(refs),
            observed_decode_ordinal=tuple(decode_ordinals),
            observed_presentation_ordinal=tuple(range(len(refs))),
            observed_pts=tuple(observed_pts),
            observed_pixel_hash=tuple(None for _ in refs),
        )
        alignment.validate()
        alignments.append(alignment)

    result = TargetAlignmentSet(
        schema_version=TARGET_ALIGNMENT_SCHEMA_VERSION,
        source_fingerprint=packet_index.source_fingerprint,
        video_stream_ordinal=int(packet_index.video_stream_ordinal),
        stream_index=int(packet_index.stream_index),
        ffprobe_build_id=packet_index.ffprobe_build_id,
        requested_frame_ids=requested,
        alignments=tuple(alignments),
    )
    result.validate()
    return result


def _cache_path(cache_dir: Path, packet_index: PacketRAPIndex, requested: Sequence[int]) -> Path:
    payload = json.dumps({
        "schema": TARGET_ALIGNMENT_SCHEMA_VERSION,
        "source": packet_index.source_fingerprint,
        "stream": packet_index.stream_index,
        "video_stream_ordinal": packet_index.video_stream_ordinal,
        "ffprobe": packet_index.ffprobe_build_id,
        "targets": [int(frame_id) for frame_id in requested],
    }, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]
    return Path(cache_dir) / f"target_alignment_v{TARGET_ALIGNMENT_SCHEMA_VERSION}.{digest}.json.gz"


def _write_gzip_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        with gzip.open(temporary, "wt", encoding="utf-8") as output:
            json.dump(payload, output, sort_keys=True, separators=(",", ":"))
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _read_gzip_json(path: Path) -> Dict[str, Any]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError("target alignment sidecar root must be an object")
    return payload


def load_or_build_target_alignments(
    video_path: Path,
    packet_index: PacketRAPIndex,
    target_frame_ids: Sequence[int],
    cache_dir: Path,
    ffprobe_bin: str = "ffprobe",
) -> Tuple[TargetAlignmentSet, Dict[str, Any]]:
    """Load a build-bound alignment cache or build the serial ground truth."""

    started = time.perf_counter()
    packet_index.validate()
    fingerprint, size, mtime_ns = source_fingerprint(Path(video_path))
    if fingerprint != packet_index.source_fingerprint:
        raise ValueError("PacketRAPIndex source fingerprint does not match video")
    if (size, mtime_ns) != (packet_index.source_size, packet_index.source_mtime_ns):
        raise ValueError("PacketRAPIndex source stat does not match video")
    current_build = ffprobe_build_id(ffprobe_bin)
    if current_build != packet_index.ffprobe_build_id:
        raise ValueError("PacketRAPIndex ffprobe build does not match current ffprobe")
    validation_elapsed = time.perf_counter() - started
    requested = tuple(int(frame_id) for frame_id in target_frame_ids)
    sidecar = _cache_path(cache_dir, packet_index, requested)
    miss_reason: Optional[str] = None
    load_started = time.perf_counter()
    if sidecar.exists():
        try:
            result = TargetAlignmentSet.from_dict(_read_gzip_json(sidecar))
            if result.source_fingerprint != fingerprint:
                raise ValueError("source fingerprint mismatch")
            if result.stream_index != packet_index.stream_index:
                raise ValueError("stream index mismatch")
            if result.video_stream_ordinal != packet_index.video_stream_ordinal:
                raise ValueError("video stream ordinal mismatch")
            if result.ffprobe_build_id != current_build:
                raise ValueError("ffprobe build mismatch")
            if result.requested_frame_ids != requested:
                raise ValueError("requested frame sequence mismatch")
            return result, {
                "cache_status": "hit",
                "sidecar_path": str(sidecar),
                "index_validate_sec": float(validation_elapsed),
                "sidecar_load_validate_sec": float(time.perf_counter() - load_started),
                "cold_build_sec": 0.0,
                "miss_reason": None,
            }
        except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
            miss_reason = f"invalid_sidecar:{type(exc).__name__}:{exc}"
    else:
        miss_reason = "not_found"

    load_validate_elapsed = time.perf_counter() - load_started
    build_started = time.perf_counter()
    result = build_target_alignments(
        Path(video_path),
        packet_index=packet_index,
        target_frame_ids=requested,
        ffprobe_bin=ffprobe_bin,
    )
    _write_gzip_json(sidecar, result.to_dict())
    return result, {
        "cache_status": "miss",
        "sidecar_path": str(sidecar),
        "index_validate_sec": float(validation_elapsed),
        "sidecar_load_validate_sec": float(load_validate_elapsed),
        "cold_build_sec": float(time.perf_counter() - build_started),
        "miss_reason": miss_reason,
    }
