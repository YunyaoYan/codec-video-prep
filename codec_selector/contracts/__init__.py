"""Shared identity, capability, and requirements contracts."""

from .frame import FrameRef
from .requirements import (
    BackendCapabilities,
    RequirementNegotiationError,
    ResolvedStrategyRequirements,
    StrategyRequirements,
    negotiate_strategy_requirements,
)
from .signals import CodecSignalBatch, FrameDeliveryRecord

__all__ = [
    "BackendCapabilities",
    "CodecSignalBatch",
    "FrameDeliveryRecord",
    "FrameRef",
    "RequirementNegotiationError",
    "ResolvedStrategyRequirements",
    "StrategyRequirements",
    "negotiate_strategy_requirements",
]
