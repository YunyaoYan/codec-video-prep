"""Fail-closed strategy requirements and backend capability negotiation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Tuple


_SIGNALS = frozenset({"bitcost", "motion_vectors", "residuals", "pict_type"})
_DECODE_MODES = frozenset({"sequential", "selected", "sparse_by_gop"})
_PIXEL_SCOPES = frozenset({"none", "selected", "sampled", "all"})
_IDENTITY_CONTRACTS = (
    "none",
    "frame_id_compat",
    "frame_id_compat+exact_pts",
)
_PLANNING_SCOPES = frozenset({"sampled_frames", "video"})


class RequirementNegotiationError(ValueError):
    """Raised when a backend cannot satisfy a strategy request exactly."""


def _validate_unique_members(
    values: Tuple[str, ...],
    allowed: frozenset[str],
    field_name: str,
) -> None:
    if len(values) != len(set(values)):
        raise ValueError(f"{field_name} must not contain duplicates")
    unknown = sorted(set(values) - allowed)
    if unknown:
        raise ValueError(f"unsupported {field_name}: {unknown}")


@dataclass(frozen=True)
class StrategyRequirements:
    """Signals and decode scope needed before a strategy can create a plan."""

    bitcost: bool = False
    motion_vectors: bool = False
    residuals: bool = False
    preview_pixels: bool = False
    full_pixels_before_plan: bool = False
    planning_scope: str = "sampled_frames"

    def validate(self) -> None:
        for name in (
            "bitcost",
            "motion_vectors",
            "residuals",
            "preview_pixels",
            "full_pixels_before_plan",
        ):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"strategy requirement {name} must be boolean")
        if self.planning_scope not in _PLANNING_SCOPES:
            raise ValueError(
                f"unsupported strategy planning_scope: {self.planning_scope!r}"
            )

    def required_signals(self) -> Tuple[str, ...]:
        return tuple(
            name
            for name, required in (
                ("bitcost", self.bitcost),
                ("motion_vectors", self.motion_vectors),
                ("residuals", self.residuals),
            )
            if required
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BackendCapabilities:
    """Stable capability declaration for one codec/backend/build."""

    backend: str
    codec: str
    signals: Tuple[str, ...]
    decode_modes: Tuple[str, ...]
    pixel_scopes: Tuple[str, ...]
    pixel_formats: Tuple[str, ...]
    resize: bool
    thread_modes: Tuple[str, ...]
    frame_identity: str
    build_id: str

    def validate(self) -> None:
        if not self.backend.strip():
            raise ValueError("backend capability name must not be empty")
        if not self.codec.strip():
            raise ValueError("backend capability codec must not be empty")
        if not self.build_id.strip():
            raise ValueError("backend capability build_id must not be empty")
        _validate_unique_members(self.signals, _SIGNALS, "signals")
        _validate_unique_members(self.decode_modes, _DECODE_MODES, "decode_modes")
        _validate_unique_members(self.pixel_scopes, _PIXEL_SCOPES, "pixel_scopes")
        if "none" in self.pixel_scopes and len(self.pixel_scopes) != 1:
            raise ValueError("pixel scope 'none' cannot be combined with other scopes")
        if self.frame_identity not in _IDENTITY_CONTRACTS:
            raise ValueError(
                f"unsupported frame identity contract: {self.frame_identity!r}"
            )
        if not isinstance(self.resize, bool):
            raise ValueError("backend capability resize must be boolean")
        if any(not value.strip() for value in self.pixel_formats):
            raise ValueError("pixel_formats must not contain empty values")
        if len(self.pixel_formats) != len(set(self.pixel_formats)):
            raise ValueError("pixel_formats must not contain duplicates")
        if any(not value.strip() for value in self.thread_modes):
            raise ValueError("thread_modes must not contain empty values")
        if len(self.thread_modes) != len(set(self.thread_modes)):
            raise ValueError("thread_modes must not contain duplicates")

    def to_dict(self) -> Dict[str, Any]:
        value = asdict(self)
        for name in (
            "signals",
            "decode_modes",
            "pixel_scopes",
            "pixel_formats",
            "thread_modes",
        ):
            value[name] = list(value[name])
        return value


@dataclass(frozen=True)
class ResolvedStrategyRequirements:
    """Auditable result of matching a strategy request to a backend."""

    backend: str
    codec: str
    build_id: str
    required_signals: Tuple[str, ...]
    decode_mode: str
    pixel_scope_before_plan: str
    frame_identity: str
    planning_scope: str

    def to_dict(self) -> Dict[str, Any]:
        value = asdict(self)
        value["required_signals"] = list(self.required_signals)
        return value


def _pixel_scope_supported(
    requested: str,
    available: Tuple[str, ...],
) -> bool:
    if requested == "none":
        return True
    if requested in available:
        return True
    if "all" in available:
        return True
    return requested == "selected" and "sampled" in available


def negotiate_strategy_requirements(
    requirements: StrategyRequirements,
    capabilities: BackendCapabilities,
    *,
    requested_decode_mode: str = "sequential",
    required_identity: str = "frame_id_compat",
) -> ResolvedStrategyRequirements:
    """Resolve a strategy/backend pair or fail before decode begins."""

    requirements.validate()
    capabilities.validate()
    decode_mode = str(requested_decode_mode)
    if decode_mode not in _DECODE_MODES:
        raise RequirementNegotiationError(
            f"unsupported requested decode mode: {decode_mode!r}"
        )
    if decode_mode not in capabilities.decode_modes:
        raise RequirementNegotiationError(
            f"backend {capabilities.backend!r} does not support "
            f"decode mode {decode_mode!r}"
        )

    required_signals = requirements.required_signals()
    missing_signals = sorted(set(required_signals) - set(capabilities.signals))
    if missing_signals:
        raise RequirementNegotiationError(
            f"backend {capabilities.backend!r} is missing required signals: "
            f"{missing_signals}"
        )

    if requirements.full_pixels_before_plan:
        pixel_scope = "all"
    elif requirements.preview_pixels:
        pixel_scope = "sampled"
    else:
        pixel_scope = "none"
    if not _pixel_scope_supported(pixel_scope, capabilities.pixel_scopes):
        raise RequirementNegotiationError(
            f"backend {capabilities.backend!r} cannot provide pixel scope "
            f"{pixel_scope!r} before planning"
        )

    if required_identity not in _IDENTITY_CONTRACTS:
        raise RequirementNegotiationError(
            f"unsupported required identity contract: {required_identity!r}"
        )
    available_identity_rank = _IDENTITY_CONTRACTS.index(
        capabilities.frame_identity
    )
    required_identity_rank = _IDENTITY_CONTRACTS.index(required_identity)
    if available_identity_rank < required_identity_rank:
        raise RequirementNegotiationError(
            f"backend {capabilities.backend!r} identity "
            f"{capabilities.frame_identity!r} is weaker than "
            f"{required_identity!r}"
        )

    return ResolvedStrategyRequirements(
        backend=capabilities.backend,
        codec=capabilities.codec,
        build_id=capabilities.build_id,
        required_signals=required_signals,
        decode_mode=decode_mode,
        pixel_scope_before_plan=pixel_scope,
        frame_identity=capabilities.frame_identity,
        planning_scope=requirements.planning_scope,
    )
