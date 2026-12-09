"""Canonical frame identity shared by planning, alignment, and decode."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple


@dataclass(frozen=True)
class FrameRef:
    """One frame identity across sampled planning and presentation alignment.

    ``frame_id_compat`` remains the compatibility coordinate. ``sample_index``
    identifies a frame inside the sampled planning domain. The remaining fields
    carry exact presentation evidence when a backend can provide it.
    """

    frame_id_compat: int
    sample_index: Optional[int] = None
    source_fingerprint: str = ""
    stream_index: int = 0
    alignment_span_id: str = ""
    presentation_ordinal_in_span: Optional[int] = None
    global_presentation_ordinal: Optional[int] = None
    pts: Optional[int] = None
    pts_state: str = "unknown"
    pts_occurrence: Optional[int] = None
    dts_hint: Optional[int] = None
    packet_ordinal_hint: Optional[int] = None
    packet_pos_hint: Optional[int] = None
    time_base: Optional[Tuple[int, int]] = None

    @property
    def join_token(self) -> Tuple[str, int, str, int]:
        """Return the strongest deterministic join token available."""

        if (
            self.source_fingerprint
            and self.alignment_span_id
            and self.presentation_ordinal_in_span is not None
        ):
            return (
                self.source_fingerprint,
                int(self.stream_index),
                self.alignment_span_id,
                int(self.presentation_ordinal_in_span),
            )
        ordinal = (
            int(self.sample_index)
            if self.sample_index is not None
            else int(self.frame_id_compat)
        )
        return ("sampled", int(self.stream_index), "sampled", ordinal)

    def to_plan_dict(self) -> Dict[str, Any]:
        """Preserve the version-1 SelectionPlan wire representation."""

        return {
            "frame_id_compat": int(self.frame_id_compat),
            "sample_index": (
                None if self.sample_index is None else int(self.sample_index)
            ),
            "requested_pts": None if self.pts is None else int(self.pts),
            "time_base": (
                None
                if self.time_base is None
                else [int(self.time_base[0]), int(self.time_base[1])]
            ),
        }
    def to_alignment_dict(self) -> Dict[str, Any]:
        """Preserve the version-1 TargetAlignment sidecar representation."""

        return {
            "source_fingerprint": self.source_fingerprint,
            "stream_index": int(self.stream_index),
            "alignment_span_id": self.alignment_span_id,
            "presentation_ordinal_in_span": self.presentation_ordinal_in_span,
            "global_presentation_ordinal": self.global_presentation_ordinal,
            "pts": self.pts,
            "pts_state": self.pts_state,
            "pts_occurrence": self.pts_occurrence,
            "dts_hint": self.dts_hint,
            "packet_ordinal_hint": self.packet_ordinal_hint,
            "packet_pos_hint": self.packet_pos_hint,
            "frame_id_compat": int(self.frame_id_compat),
        }
