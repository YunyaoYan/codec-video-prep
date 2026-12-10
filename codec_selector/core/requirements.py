"""Pipeline-facing strategy/backend requirements negotiation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional, Sequence, Tuple

from codec_selector.contracts import (
    BackendCapabilities,
    RequirementNegotiationError,
    StrategyRequirements,
    negotiate_strategy_requirements,
)
from codec_selector.strategies.pwindow import PWindowStrategy
from codec_selector.strategies.rdo_event_sparse_gop import (
    RdoEventSparseGopStrategy,
)


@dataclass(frozen=True)
class PipelineDecodeExecution:
    """Authoritative decode arguments derived from negotiation or legacy scope."""

    backend: str
    codec: str
    configured_decode_mode: str
    contract_decode_mode: Optional[str]
    frame_decode_mode: str
    cv_reader_decode_mode: str
    effective_decode_mode: str
    dispatch_policy: str
    source: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _normalize_codec_name(codec_name: str) -> str:
    codec = str(codec_name).lower().strip()
    return "hevc" if codec == "h265" else codec


def pipeline_strategy_requirements(
    config: Any,
) -> Optional[Tuple[str, StrategyRequirements]]:
    """Return the declared strategy contract used by the current pipeline."""

    grouping_mode = str(config.grouping_mode)
    if grouping_mode in {"pwindow", "adaptive_pwindow"}:
        return grouping_mode, PWindowStrategy.requirements
    if grouping_mode == "event_sparse_gop" and bool(config.event_rdo_pack):
        return (
            "rdo_event_sparse_gop",
            RdoEventSparseGopStrategy.requirements,
        )
    return None


def summarize_target_span(
    frame_ids: Sequence[int],
    total_frames: int,
) -> Dict[str, Any]:
    """Describe the consumer request shape without reading codec packets."""

    requested = tuple(int(value) for value in frame_ids)
    unique = tuple(sorted(set(requested)))
    if not unique:
        return {
            "requested_count": 0,
            "unique_count": 0,
            "first_frame_id": None,
            "last_frame_id": None,
            "span_frames": 0,
            "span_ratio_of_video": 0.0,
        }
    first = int(unique[0])
    last = int(unique[-1])
    span_frames = int(last - first + 1)
    denominator = max(1, int(total_frames))
    return {
        "requested_count": int(len(requested)),
        "unique_count": int(len(unique)),
        "first_frame_id": first,
        "last_frame_id": last,
        "span_frames": span_frames,
        "span_ratio_of_video": float(span_frames / denominator),
    }


def negotiate_pipeline_requirements(
    config: Any,
    *,
    codec_name: str,
    frame_ids: Sequence[int],
    total_frames: int,
    capabilities: Optional[BackendCapabilities] = None,
) -> Optional[Dict[str, Any]]:
    """Resolve an in-scope pipeline pair or record why it is not negotiated."""

    declared = pipeline_strategy_requirements(config)
    if declared is None:
        return None
    strategy_name, requirements = declared
    backend = str(config.decode_backend)
    codec = str(codec_name).lower().strip()
    if codec == "h265":
        codec = "hevc"
    requested_mode = str(config.decode_mode).lower().strip()
    request = {
        "strategy": strategy_name,
        "requirements": requirements.to_dict(),
        "backend": backend,
        "codec": codec,
        "configured_decode_mode": requested_mode,
        "target_span": summarize_target_span(frame_ids, total_frames),
    }

    if backend != "cv_reader_pixels" or codec not in {"h264", "hevc"}:
        return {
            "status": "not_negotiated",
            "reason": "capability_declaration_unavailable",
            **request,
        }
    if capabilities is None:
        raise ValueError(
            f"{codec.upper()} cv_reader capability declaration is required "
            "before decode"
        )
    if capabilities.backend != backend or capabilities.codec != codec:
        raise RequirementNegotiationError(
            "pipeline capability declaration mismatch: "
            f"requested={backend}/{codec} "
            f"declared={capabilities.backend}/{capabilities.codec}"
        )

    if codec == "h264":
        contract_decode_mode = (
            "sequential"
            if requested_mode == "sequential"
            else "sparse_by_gop"
        )
        required_identity = (
            "frame_id_compat"
            if requested_mode == "sequential"
            else "frame_id_compat+exact_pts"
        )
    else:
        # HEVC auto retains the established sequential fallback. Sparse remains
        # unsupported until CRA/open-GOP safe-start and exact-PTS gates exist.
        contract_decode_mode = (
            "sparse_by_gop"
            if requested_mode == "sparse"
            else "sequential"
        )
        required_identity = "frame_id_compat"
    resolved = negotiate_strategy_requirements(
        requirements,
        capabilities,
        requested_decode_mode=contract_decode_mode,
        required_identity=required_identity,
    )
    return {
        "status": "resolved",
        **request,
        "contract_decode_mode": contract_decode_mode,
        "required_identity": required_identity,
        "capabilities": capabilities.to_dict(),
        "resolved": resolved.to_dict(),
    }


def resolve_pipeline_decode_execution(
    config: Any,
    *,
    codec_name: str,
    negotiation: Optional[Dict[str, Any]],
) -> PipelineDecodeExecution:
    """Map one negotiated contract to the exact existing decoder call modes."""

    backend = str(config.decode_backend)
    codec = _normalize_codec_name(codec_name)
    configured_mode = str(config.decode_mode).lower().strip()
    if configured_mode not in {"sequential", "auto", "sparse"}:
        raise RequirementNegotiationError(
            f"unsupported configured decode mode: {configured_mode!r}"
        )

    status = None if negotiation is None else negotiation.get("status")
    in_scope = (
        pipeline_strategy_requirements(config) is not None
        and backend == "cv_reader_pixels"
        and codec in {"h264", "hevc"}
    )
    if in_scope and status != "resolved":
        raise RequirementNegotiationError(
            "in-scope decode execution requires resolved negotiation: "
            f"backend={backend} codec={codec} status={status!r}"
        )

    if status != "resolved":
        return PipelineDecodeExecution(
            backend=backend,
            codec=codec,
            configured_decode_mode=configured_mode,
            contract_decode_mode=None,
            frame_decode_mode=configured_mode,
            cv_reader_decode_mode=(
                configured_mode
                if backend == "cv_reader_pixels"
                else "sequential"
            ),
            effective_decode_mode="legacy_configured",
            dispatch_policy="legacy_config_compatibility",
            source="config_compatibility",
        )

    if negotiation is None:
        raise RequirementNegotiationError("resolved negotiation payload is missing")
    declared_backend = str(negotiation.get("backend", ""))
    declared_codec = _normalize_codec_name(str(negotiation.get("codec", "")))
    declared_configured_mode = str(
        negotiation.get("configured_decode_mode", "")
    )
    if (
        declared_backend != backend
        or declared_codec != codec
        or declared_configured_mode != configured_mode
    ):
        raise RequirementNegotiationError(
            "decode execution negotiation mismatch: "
            f"configured={backend}/{codec}/{configured_mode} "
            f"negotiated={declared_backend}/{declared_codec}/"
            f"{declared_configured_mode}"
        )

    contract_mode = str(negotiation.get("contract_decode_mode", ""))
    resolved = negotiation.get("resolved")
    if not isinstance(resolved, dict):
        raise RequirementNegotiationError(
            "resolved negotiation is missing its resolved contract"
        )
    if (
        str(resolved.get("backend", "")) != backend
        or _normalize_codec_name(str(resolved.get("codec", ""))) != codec
        or str(resolved.get("decode_mode", "")) != contract_mode
    ):
        raise RequirementNegotiationError(
            "decode execution resolved contract mismatch"
        )

    if codec == "h264":
        if configured_mode == "sequential" and contract_mode == "sequential":
            effective_mode = "sequential"
            policy = "explicit_sequential"
        elif configured_mode == "auto" and contract_mode == "sparse_by_gop":
            effective_mode = "auto_selector"
            policy = "h264_auto_selector"
        elif configured_mode == "sparse" and contract_mode == "sparse_by_gop":
            effective_mode = "sparse_by_gop"
            policy = "h264_forced_sparse"
        else:
            raise RequirementNegotiationError(
                "unsupported H.264 negotiated dispatch mapping: "
                f"configured={configured_mode} contract={contract_mode}"
            )
    elif codec == "hevc":
        if (
            configured_mode not in {"sequential", "auto"}
            or contract_mode != "sequential"
        ):
            raise RequirementNegotiationError(
                "unsupported HEVC negotiated dispatch mapping: "
                f"configured={configured_mode} contract={contract_mode}"
            )
        effective_mode = "sequential"
        policy = (
            "hevc_auto_sequential_fallback"
            if configured_mode == "auto"
            else "explicit_sequential"
        )
    else:
        raise RequirementNegotiationError(
            f"resolved execution is unsupported for codec {codec!r}"
        )

    return PipelineDecodeExecution(
        backend=backend,
        codec=codec,
        configured_decode_mode=configured_mode,
        contract_decode_mode=contract_mode,
        frame_decode_mode=configured_mode,
        cv_reader_decode_mode=configured_mode,
        effective_decode_mode=effective_mode,
        dispatch_policy=policy,
        source="requirements_negotiation",
    )
