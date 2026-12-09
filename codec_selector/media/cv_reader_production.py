"""Production-facing H.264 cv_reader decode with strict sequential fallback."""

from __future__ import annotations

import hashlib
import importlib
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from codec_selector.contracts import BackendCapabilities, FrameRef

from .cv_reader_segment import decode_h264_cv_reader_segments
from .packet_rap_index import load_or_build_packet_rap_index
from .sparse_decode import plan_h264_decode
from .target_alignment import TargetAlignmentSet
from .target_alignment import load_or_build_target_alignments


NativeSequentialReader = Callable[..., Sequence[Dict[str, Any]]]
NativeSegmentReader = Callable[..., Sequence[Dict[str, Any]]]

# PR12B calibrated the in-process exact-PTS startup cost independently. The
# production enablement contract nevertheless keeps short inputs sequential;
# measured regret is reported by the gate instead of weakening this safety rule.
CV_READER_STARTUP_OVERHEAD_COST = 8.0
CV_READER_SHORT_VIDEO_MAX_DURATION_SEC = 60.0


@lru_cache(maxsize=1)
def cv_reader_fast_build_id() -> str:
    """Return a content-derived identity for the usable native reader.

    A separately installed ``cv_reader_fast`` package may shadow the extension
    used by the production decode path.  Only accept a candidate that exports
    the exact selected-frame primitive required by this caller.
    """

    module = None
    import_errors: List[str] = []
    for module_name in ("cv_reader_fast", "codec_video_prep.cv_reader_fast"):
        try:
            candidate = importlib.import_module(module_name)
        except ImportError as exc:
            import_errors.append(f"{module_name}:import_error:{exc}")
            continue
        if not callable(getattr(candidate, "read_video_fast_selected", None)):
            import_errors.append(
                f"{module_name}:missing_read_video_fast_selected"
            )
            continue
        module = candidate
        break
    if module is None:
        detail = ";".join(import_errors) or "no_candidates"
        raise RuntimeError(f"native_cv_reader_build_unavailable:{detail}")

    module_path_value = getattr(module, "__file__", None)
    if not module_path_value:
        raise RuntimeError("native_cv_reader_build_path_unavailable")
    module_path = Path(str(module_path_value)).resolve()
    digest = hashlib.sha256(module_path.read_bytes()).hexdigest()
    return f"{module.__name__}:{module_path.name}:sha256={digest}"


def h264_cv_reader_capabilities(build_id: str) -> BackendCapabilities:
    """Declare the strict H.264 production caller's auditable capabilities."""

    capabilities = BackendCapabilities(
        backend="cv_reader_pixels",
        codec="h264",
        signals=("bitcost", "motion_vectors", "pict_type"),
        decode_modes=("sequential", "selected", "sparse_by_gop"),
        pixel_scopes=("selected", "sampled"),
        pixel_formats=("bgr24",),
        resize=True,
        thread_modes=("slice", "frame"),
        frame_identity="frame_id_compat+exact_pts",
        build_id=str(build_id),
    )
    capabilities.validate()
    return capabilities


def hevc_cv_reader_capabilities(build_id: str) -> BackendCapabilities:
    """Declare the validated HEVC sequential selected-export capabilities."""

    capabilities = BackendCapabilities(
        backend="cv_reader_pixels",
        codec="hevc",
        signals=("bitcost", "motion_vectors", "pict_type"),
        decode_modes=("sequential", "selected"),
        pixel_scopes=("selected", "sampled"),
        pixel_formats=("bgr24",),
        resize=True,
        thread_modes=("slice",),
        frame_identity="frame_id_compat",
        build_id=str(build_id),
    )
    capabilities.validate()
    return capabilities


@dataclass(frozen=True)
class CvReaderProductionBatch:
    """Strictly ordered native items plus selector and fallback evidence."""

    requested_refs: Tuple[FrameRef, ...]
    actual_refs: Tuple[FrameRef, ...]
    items: Tuple[Dict[str, Any], ...]
    diagnostics: Dict[str, Any]


def _load_sequential_reader() -> NativeSequentialReader:
    try:
        from cv_reader_fast import read_video_fast_selected
    except ImportError:
        try:
            from codec_video_prep.cv_reader_fast import read_video_fast_selected
        except ImportError as exc:
            raise RuntimeError("native_sequential_api_unavailable") from exc
    return read_video_fast_selected


def _valid_exact_pts(refs: Sequence[FrameRef]) -> bool:
    if not all(ref.pts_state == "valid" and ref.pts is not None for ref in refs):
        return False
    unique_tokens = {
        (int(ref.frame_id_compat), int(ref.pts))
        for ref in refs
        if ref.pts is not None
    }
    return len({pts for _, pts in unique_tokens}) == len(unique_tokens)


def _order_sequential_items(
    requested_frame_ids: Sequence[int],
    items: Sequence[Dict[str, Any]],
    alignments: Optional[TargetAlignmentSet],
) -> Tuple[Tuple[FrameRef, ...], Tuple[Dict[str, Any], ...], str]:
    requested_ids = tuple(int(value) for value in requested_frame_ids)
    actual_counts = Counter(int(item.get("frame_idx", -1)) for item in items)
    requested_counts = Counter(requested_ids)
    if actual_counts != requested_counts:
        raise RuntimeError(
            "strict sequential frame multiplicity mismatch: "
            f"requested={dict(requested_counts)} actual={dict(actual_counts)}"
        )

    refs = tuple(alignments.requested_refs()) if alignments is not None else ()
    if refs and _valid_exact_pts(refs):
        expected_tokens = Counter(
            (int(ref.frame_id_compat), int(ref.pts))
            for ref in refs
            if ref.pts is not None
        )
        actual_tokens = Counter()
        by_token: Dict[Tuple[int, int], List[Dict[str, Any]]] = defaultdict(list)
        for item in items:
            if item.get("actual_pts") is None:
                raise RuntimeError("strict sequential item missing actual_pts")
            token = (int(item["frame_idx"]), int(item["actual_pts"]))
            actual_tokens[token] += 1
            by_token[token].append(dict(item))
        if actual_tokens != expected_tokens:
            raise RuntimeError(
                "strict sequential PTS identity mismatch: "
                f"requested={dict(expected_tokens)} actual={dict(actual_tokens)}"
            )
        ordered = tuple(
            by_token[(int(ref.frame_id_compat), int(ref.pts))].pop(0)
            for ref in refs
            if ref.pts is not None
        )
        return refs, ordered, "frame_id_compat+exact_pts"

    by_frame: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for item in items:
        by_frame[int(item["frame_idx"])].append(dict(item))
    ordered = tuple(by_frame[int(frame_id)].pop(0) for frame_id in requested_ids)
    return refs, ordered, "frame_id_compat+strict_multiplicity"


def _sequential_batch(
    video_path: Path,
    requested_frame_ids: Sequence[int],
    alignments: Optional[TargetAlignmentSet],
    *,
    requested_mode: str,
    selector_diagnostics: Optional[Dict[str, Any]],
    fallback_reason: Optional[str],
    fallback_stage: Optional[str],
    packet_diagnostics: Optional[Dict[str, Any]],
    alignment_diagnostics: Optional[Dict[str, Any]],
    export_pixels: int,
    export_mv: int,
    out_w: int,
    out_h: int,
    bitcost_grid: str,
    thread_count: int,
    thread_type: str,
    sequential_reader: Optional[NativeSequentialReader],
) -> CvReaderProductionBatch:
    reader = sequential_reader or _load_sequential_reader()
    items = list(reader(
        str(video_path),
        [int(value) for value in requested_frame_ids],
        thread_count=int(thread_count),
        export_bitcost=1,
        export_mv=int(export_mv),
        thread_type=str(thread_type),
        export_pixels=int(export_pixels),
        out_w=int(out_w),
        out_h=int(out_h),
        bitcost_grid=str(bitcost_grid),
    ))
    requested_refs, ordered, identity_contract = _order_sequential_items(
        requested_frame_ids,
        items,
        alignments,
    )
    diagnostics = {
        "backend": "cv_reader_pixels",
        "requested_mode": str(requested_mode),
        "selector_selected_mode": (
            None if selector_diagnostics is None
            else selector_diagnostics.get("selected_mode")
        ),
        "selected_mode": "sequential",
        "selector": selector_diagnostics,
        "fallback_used": fallback_reason is not None,
        "fallback_stage": fallback_stage,
        "fallback_reason": fallback_reason,
        "identity_contract": identity_contract,
        "packet_rap_cache": packet_diagnostics,
        "target_alignment_cache": alignment_diagnostics,
        "target_exported_requested": len(ordered),
        "target_exported_unique": len({
            (int(item["frame_idx"]), item.get("actual_pts"))
            for item in ordered
        }),
        "substitution_count": 0,
        "segment_execution": "serial",
    }
    return CvReaderProductionBatch(
        requested_refs=requested_refs,
        actual_refs=requested_refs,
        items=ordered,
        diagnostics=diagnostics,
    )


def decode_h264_cv_reader_production(
    video_path: Path,
    requested_frame_ids: Sequence[int],
    cache_dir: Path,
    *,
    mode: str = "auto",
    switch_margin: float = 0.90,
    seek_overhead_packets: float = 64.0,
    merge_gap_packets: int = 0,
    source_width: int = 0,
    source_height: int = 0,
    source_duration_sec: Optional[float] = None,
    export_pixels: int = 0,
    export_mv: int = 0,
    out_w: int = 0,
    out_h: int = 0,
    bitcost_grid: str = "all",
    thread_count: int = 1,
    thread_type: str = "slice",
    sequential_reader: Optional[NativeSequentialReader] = None,
    segment_reader: Optional[NativeSegmentReader] = None,
) -> CvReaderProductionBatch:
    """Run the H.264 selector and fail closed to strict sequential decode."""

    requested_mode = str(mode).lower().strip()
    if requested_mode not in {"auto", "sparse"}:
        raise ValueError(
            "production H.264 cv_reader mode must be 'auto' or 'sparse'"
        )
    requested = tuple(int(value) for value in requested_frame_ids)
    if not requested:
        raise ValueError("production H.264 cv_reader request must not be empty")

    packet_diagnostics: Optional[Dict[str, Any]] = None
    alignment_diagnostics: Optional[Dict[str, Any]] = None
    alignments: Optional[TargetAlignmentSet] = None
    try:
        packet_index, packet_diagnostics = load_or_build_packet_rap_index(
            Path(video_path),
            Path(cache_dir) / "packet_rap",
        )
        alignments, alignment_diagnostics = load_or_build_target_alignments(
            Path(video_path),
            packet_index,
            requested,
            Path(cache_dir) / "target_alignment",
        )
        plan = plan_h264_decode(
            packet_index,
            alignments,
            mode=requested_mode,
            switch_margin=float(switch_margin),
            seek_overhead_packets=float(seek_overhead_packets),
            merge_gap_packets=int(merge_gap_packets),
            source_width=int(source_width),
            source_height=int(source_height),
            source_duration_sec=source_duration_sec,
            startup_overhead_cost=CV_READER_STARTUP_OVERHEAD_COST,
            short_video_max_duration_sec=CV_READER_SHORT_VIDEO_MAX_DURATION_SEC,
        )
    except Exception as exc:
        return _sequential_batch(
            Path(video_path),
            requested,
            alignments,
            requested_mode=requested_mode,
            selector_diagnostics=None,
            fallback_reason=f"planning_error:{type(exc).__name__}:{exc}",
            fallback_stage="planning",
            packet_diagnostics=packet_diagnostics,
            alignment_diagnostics=alignment_diagnostics,
            export_pixels=export_pixels,
            export_mv=export_mv,
            out_w=out_w,
            out_h=out_h,
            bitcost_grid=bitcost_grid,
            thread_count=thread_count,
            thread_type=thread_type,
            sequential_reader=sequential_reader,
        )

    selector_diagnostics = plan.to_dict()
    if plan.selected_mode != "sparse":
        return _sequential_batch(
            Path(video_path),
            requested,
            alignments,
            requested_mode=requested_mode,
            selector_diagnostics=selector_diagnostics,
            fallback_reason=(
                None if plan.reason == "estimated_sequential_not_slower"
                or plan.reason == "short_video_fixed_overhead_guard"
                else f"selector_fallback:{plan.reason}"
            ),
            fallback_stage=(
                None if plan.reason == "estimated_sequential_not_slower"
                or plan.reason == "short_video_fixed_overhead_guard"
                else "selector"
            ),
            packet_diagnostics=packet_diagnostics,
            alignment_diagnostics=alignment_diagnostics,
            export_pixels=export_pixels,
            export_mv=export_mv,
            out_w=out_w,
            out_h=out_h,
            bitcost_grid=bitcost_grid,
            thread_count=thread_count,
            thread_type=thread_type,
            sequential_reader=sequential_reader,
        )

    try:
        segment_batch = decode_h264_cv_reader_segments(
            Path(video_path),
            packet_index,
            alignments,
            export_pixels=int(export_pixels),
            export_mv=int(export_mv),
            out_w=int(out_w),
            out_h=int(out_h),
            bitcost_grid=str(bitcost_grid),
            thread_count=int(thread_count),
            thread_type=str(thread_type),
            native_reader=segment_reader,
        )
    except Exception as exc:
        return _sequential_batch(
            Path(video_path),
            requested,
            alignments,
            requested_mode=requested_mode,
            selector_diagnostics=selector_diagnostics,
            fallback_reason=f"segment_error:{type(exc).__name__}:{exc}",
            fallback_stage="segment_decode",
            packet_diagnostics=packet_diagnostics,
            alignment_diagnostics=alignment_diagnostics,
            export_pixels=export_pixels,
            export_mv=export_mv,
            out_w=out_w,
            out_h=out_h,
            bitcost_grid=bitcost_grid,
            thread_count=thread_count,
            thread_type=thread_type,
            sequential_reader=sequential_reader,
        )

    diagnostics = dict(segment_batch.diagnostics)
    diagnostics.update({
        "requested_mode": requested_mode,
        "selector_selected_mode": plan.selected_mode,
        "selected_mode": "conservative_segment",
        "selector": selector_diagnostics,
        "fallback_used": False,
        "fallback_stage": None,
        "fallback_reason": None,
        "packet_rap_cache": packet_diagnostics,
        "target_alignment_cache": alignment_diagnostics,
    })
    return CvReaderProductionBatch(
        requested_refs=segment_batch.requested_refs,
        actual_refs=segment_batch.actual_refs,
        items=segment_batch.items,
        diagnostics=diagnostics,
    )
