from dataclasses import replace

import pytest

from codec_selector.contracts import (
    RequirementNegotiationError,
    StrategyRequirements,
    negotiate_strategy_requirements,
)
from codec_selector.strategies.pwindow import PWindowStrategy
from codec_selector.media import (
    h264_cv_reader_capabilities,
    hevc_cv_reader_capabilities,
)
from codec_selector.strategies.rdo_event_sparse_gop import (
    RdoEventSparseGopStrategy,
)


def _h264_cv_reader_capabilities(**overrides):
    return replace(
        h264_cv_reader_capabilities("fixture-build"),
        **overrides,
    )


def _hevc_cv_reader_capabilities(**overrides):
    return replace(
        hevc_cv_reader_capabilities("fixture-build"),
        **overrides,
    )


def test_existing_strategy_requirement_payloads_remain_compatible():
    expected = {
        "bitcost": True,
        "motion_vectors": False,
        "residuals": False,
        "preview_pixels": False,
        "full_pixels_before_plan": False,
        "planning_scope": "sampled_frames",
    }

    assert PWindowStrategy.requirements.to_dict() == expected
    assert RdoEventSparseGopStrategy.requirements.to_dict() == expected


def test_h264_cv_reader_negotiates_current_pwindow_contract():
    resolved = negotiate_strategy_requirements(
        PWindowStrategy.requirements,
        _h264_cv_reader_capabilities(),
        requested_decode_mode="sparse_by_gop",
        required_identity="frame_id_compat+exact_pts",
    )

    assert resolved.to_dict() == {
        "backend": "cv_reader_pixels",
        "codec": "h264",
        "build_id": "fixture-build",
        "required_signals": ["bitcost"],
        "decode_mode": "sparse_by_gop",
        "pixel_scope_before_plan": "none",
        "frame_identity": "frame_id_compat+exact_pts",
        "planning_scope": "sampled_frames",
    }


def test_hevc_cv_reader_declares_only_validated_sequential_capabilities():
    capabilities = _hevc_cv_reader_capabilities()

    assert capabilities.to_dict() == {
        "backend": "cv_reader_pixels",
        "codec": "hevc",
        "signals": ["bitcost", "motion_vectors", "pict_type"],
        "decode_modes": ["sequential", "selected"],
        "pixel_scopes": ["selected", "sampled"],
        "pixel_formats": ["bgr24"],
        "resize": True,
        "thread_modes": ["slice"],
        "frame_identity": "frame_id_compat",
        "build_id": "fixture-build",
    }
    resolved = negotiate_strategy_requirements(
        PWindowStrategy.requirements,
        capabilities,
        requested_decode_mode="sequential",
        required_identity="frame_id_compat",
    )
    assert resolved.to_dict()["decode_mode"] == "sequential"
    assert resolved.to_dict()["frame_identity"] == "frame_id_compat"


def test_hevc_cv_reader_rejects_sparse_and_exact_pts_claims():
    capabilities = _hevc_cv_reader_capabilities()

    with pytest.raises(
        RequirementNegotiationError,
        match="does not support decode mode",
    ):
        negotiate_strategy_requirements(
            PWindowStrategy.requirements,
            capabilities,
            requested_decode_mode="sparse_by_gop",
            required_identity="frame_id_compat",
        )
    with pytest.raises(RequirementNegotiationError, match="is weaker than"):
        negotiate_strategy_requirements(
            PWindowStrategy.requirements,
            capabilities,
            requested_decode_mode="sequential",
            required_identity="frame_id_compat+exact_pts",
        )


@pytest.mark.parametrize(
    ("requirements", "capability_overrides", "message"),
    [
        (
            StrategyRequirements(residuals=True),
            {},
            "missing required signals",
        ),
        (
            StrategyRequirements(bitcost=True),
            {"decode_modes": ("sequential",)},
            "does not support decode mode",
        ),
        (
            StrategyRequirements(preview_pixels=True),
            {"pixel_scopes": ("none",)},
            "cannot provide pixel scope",
        ),
        (
            StrategyRequirements(bitcost=True),
            {"frame_identity": "frame_id_compat"},
            "is weaker than",
        ),
    ],
)
def test_requirement_negotiation_fails_closed(
    requirements,
    capability_overrides,
    message,
):
    with pytest.raises(RequirementNegotiationError, match=message):
        negotiate_strategy_requirements(
            requirements,
            _h264_cv_reader_capabilities(**capability_overrides),
            requested_decode_mode="sparse_by_gop",
            required_identity="frame_id_compat+exact_pts",
        )


def test_capability_declaration_rejects_unknown_or_ambiguous_values():
    with pytest.raises(ValueError, match="unsupported signals"):
        _h264_cv_reader_capabilities(signals=("bitcost", "unknown")).validate()
    with pytest.raises(ValueError, match="cannot be combined"):
        _h264_cv_reader_capabilities(
            pixel_scopes=("none", "sampled"),
        ).validate()
    with pytest.raises(ValueError, match="must not contain duplicates"):
        _h264_cv_reader_capabilities(
            decode_modes=("sequential", "sequential"),
        ).validate()
