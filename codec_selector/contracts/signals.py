"""Codec signal and requested/actual delivery records."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence, Tuple

from .frame import FrameRef


@dataclass(frozen=True)
class FrameDeliveryRecord:
    """Auditable result for one requested frame."""

    requested: FrameRef
    actual: Optional[FrameRef]
    status: str
    substitution_reason: Optional[str] = None

    def validate(self) -> None:
        if self.status not in {"exact", "missing"}:
            raise ValueError(f"unsupported frame delivery status: {self.status!r}")
        if self.status == "exact":
            if self.actual is None:
                raise ValueError("exact frame delivery must include an actual FrameRef")
            if self.requested.frame_id_compat != self.actual.frame_id_compat:
                raise ValueError("exact frame delivery changed frame_id_compat")
            if (
                self.requested.pts is not None
                and self.actual.pts is not None
                and self.requested.pts != self.actual.pts
            ):
                raise ValueError("exact frame delivery changed PTS")
            if self.substitution_reason is not None:
                raise ValueError("exact frame delivery cannot record substitution")
        elif self.actual is not None:
            raise ValueError("missing frame delivery cannot include an actual FrameRef")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "requested": self.requested.to_alignment_dict(),
            "actual": (
                None if self.actual is None else self.actual.to_alignment_dict()
            ),
            "status": self.status,
            "substitution_reason": self.substitution_reason,
        }

@dataclass(frozen=True)
class CodecSignalBatch:
    """Signals plus exact frame-delivery evidence from one backend call."""

    backend: str
    codec: str
    build_id: str
    requested_refs: Tuple[FrameRef, ...]
    actual_refs: Tuple[FrameRef, ...]
    records: Tuple[FrameDeliveryRecord, ...]
    items: Tuple[Dict[str, Any], ...]
    diagnostics: Dict[str, Any]

    def validate(self) -> None:
        if not self.backend:
            raise ValueError("CodecSignalBatch backend must not be empty")
        if not self.codec:
            raise ValueError("CodecSignalBatch codec must not be empty")
        if not self.build_id:
            raise ValueError("CodecSignalBatch build_id must not be empty")
        lengths = {
            len(self.requested_refs),
            len(self.actual_refs),
            len(self.records),
            len(self.items),
        }
        if len(lengths) != 1:
            raise ValueError(f"CodecSignalBatch length mismatch: {sorted(lengths)}")
        for requested, actual, record in zip(
            self.requested_refs,
            self.actual_refs,
            self.records,
        ):
            record.validate()
            if record.requested != requested or record.actual != actual:
                raise ValueError("CodecSignalBatch record/ref mismatch")

    @classmethod
    def exact(
        cls,
        *,
        backend: str,
        codec: str,
        build_id: str,
        requested_refs: Sequence[FrameRef],
        actual_refs: Sequence[FrameRef],
        items: Sequence[Dict[str, Any]],
        diagnostics: Dict[str, Any],
    ) -> "CodecSignalBatch":
        requested = tuple(requested_refs)
        actual = tuple(actual_refs)
        records = tuple(
            FrameDeliveryRecord(
                requested=requested_ref,
                actual=actual_ref,
                status="exact",
            )
            for requested_ref, actual_ref in zip(requested, actual)
        )
        batch = cls(
            backend=str(backend),
            codec=str(codec),
            build_id=str(build_id),
            requested_refs=requested,
            actual_refs=actual,
            records=records,
            items=tuple(dict(item) for item in items),
            diagnostics=dict(diagnostics),
        )
        batch.validate()
        return batch

    def evidence_dict(self) -> Dict[str, Any]:
        """Serialize identity evidence without embedding numpy signal payloads."""

        return {
            "backend": self.backend,
            "codec": self.codec,
            "build_id": self.build_id,
            "record_count": len(self.records),
            "records": [record.to_dict() for record in self.records],
            "substitution_count": sum(
                record.substitution_reason is not None for record in self.records
            ),
            "diagnostics": dict(self.diagnostics),
        }
