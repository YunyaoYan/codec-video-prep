import hashlib
from dataclasses import replace
from types import SimpleNamespace

import pytest

from codec_selector.contracts import RequirementNegotiationError
from codec_selector.core import pipeline as pipeline_module
from codec_selector.core.config import BitcostReadinessConfig, VideoMetadata
from codec_selector.core.requirements import (
    PipelineDecodeExecution,
    negotiate_pipeline_requirements,
    pipeline_strategy_requirements,
    resolve_pipeline_decode_execution,
    summarize_target_span,
)
from codec_selector.media import (
    h264_cv_reader_capabilities,
    hevc_cv_reader_capabilities,
)
from codec_selector.media import cv_reader_production


def _config(**overrides):
    values = {
        "video": "fixture.mp4",
        "out_dir": "out",
        "grouping_mode": "pwindow",
        "decode_backend": "cv_reader_pixels",
        "decode_mode": "auto",
    }
    values.update(overrides)
    return BitcostReadinessConfig(**values).normalized()


def test_pipeline_contract_records_resolved_request_and_target_span():
    cfg = _config()
    result = negotiate_pipeline_requirements(
        cfg,
        codec_name="h264",
        frame_ids=[0, 25, 50, 99],
        total_frames=100,
        capabilities=h264_cv_reader_capabilities("fixture-build"),
    )

    assert result is not None
    assert result["status"] == "resolved"
    assert result["strategy"] == "pwindow"
    assert result["contract_decode_mode"] == "sparse_by_gop"
    assert result["required_identity"] == "frame_id_compat+exact_pts"
    assert result["target_span"] == {
        "requested_count": 4,
        "unique_count": 4,
        "first_frame_id": 0,
        "last_frame_id": 99,
        "span_frames": 100,
        "span_ratio_of_video": 1.0,
    }
    assert result["resolved"]["required_signals"] == ["bitcost"]


def test_pipeline_contract_preserves_unscoped_backend_and_codec_behavior():
    vp9 = negotiate_pipeline_requirements(
        _config(),
        codec_name="vp9",
        frame_ids=[2, 8],
        total_frames=10,
    )
    ffmpeg = negotiate_pipeline_requirements(
        _config(decode_backend="ffmpeg_native"),
        codec_name="h264",
        frame_ids=[2, 8],
        total_frames=10,
    )
    fixed = negotiate_pipeline_requirements(
        _config(grouping_mode="fixed"),
        codec_name="h264",
        frame_ids=[2, 8],
        total_frames=10,
    )

    assert vp9 is not None
    assert vp9["status"] == "not_negotiated"
    assert vp9["reason"] == "capability_declaration_unavailable"
    assert ffmpeg is not None
    assert ffmpeg["status"] == "not_negotiated"
    assert fixed is None


@pytest.mark.parametrize("configured_mode", ["sequential", "auto"])
def test_hevc_pipeline_contract_resolves_to_sequential(configured_mode):
    result = negotiate_pipeline_requirements(
        _config(decode_mode=configured_mode),
        codec_name="hevc",
        frame_ids=[0, 5, 9],
        total_frames=10,
        capabilities=hevc_cv_reader_capabilities("fixture-build"),
    )

    assert result is not None
    assert result["status"] == "resolved"
    assert result["configured_decode_mode"] == configured_mode
    assert result["contract_decode_mode"] == "sequential"
    assert result["required_identity"] == "frame_id_compat"
    assert result["resolved"]["codec"] == "hevc"
    assert result["resolved"]["frame_identity"] == "frame_id_compat"


def test_hevc_pipeline_contract_rejects_sparse_before_decode():
    with pytest.raises(
        RequirementNegotiationError,
        match="does not support decode mode",
    ):
        negotiate_pipeline_requirements(
            _config(decode_mode="sparse"),
            codec_name="hevc",
            frame_ids=[0, 5, 9],
            total_frames=10,
            capabilities=hevc_cv_reader_capabilities("fixture-build"),
        )


@pytest.mark.parametrize(
    (
        "codec_name",
        "configured_mode",
        "expected_contract_mode",
        "expected_effective_mode",
        "expected_policy",
    ),
    [
        (
            "h264",
            "sequential",
            "sequential",
            "sequential",
            "explicit_sequential",
        ),
        (
            "h264",
            "auto",
            "sparse_by_gop",
            "auto_selector",
            "h264_auto_selector",
        ),
        (
            "h264",
            "sparse",
            "sparse_by_gop",
            "sparse_by_gop",
            "h264_forced_sparse",
        ),
        (
            "hevc",
            "sequential",
            "sequential",
            "sequential",
            "explicit_sequential",
        ),
        (
            "hevc",
            "auto",
            "sequential",
            "sequential",
            "hevc_auto_sequential_fallback",
        ),
    ],
)
def test_resolved_negotiation_maps_to_authoritative_decode_execution(
    codec_name,
    configured_mode,
    expected_contract_mode,
    expected_effective_mode,
    expected_policy,
):
    cfg = _config(decode_mode=configured_mode)
    capabilities = (
        h264_cv_reader_capabilities("fixture-build")
        if codec_name == "h264"
        else hevc_cv_reader_capabilities("fixture-build")
    )
    negotiation = negotiate_pipeline_requirements(
        cfg,
        codec_name=codec_name,
        frame_ids=[0, 5, 9],
        total_frames=10,
        capabilities=capabilities,
    )
    execution = resolve_pipeline_decode_execution(
        cfg,
        codec_name=codec_name,
        negotiation=negotiation,
    )

    assert execution.to_dict() == {
        "backend": "cv_reader_pixels",
        "codec": codec_name,
        "configured_decode_mode": configured_mode,
        "contract_decode_mode": expected_contract_mode,
        "frame_decode_mode": configured_mode,
        "cv_reader_decode_mode": configured_mode,
        "effective_decode_mode": expected_effective_mode,
        "dispatch_policy": expected_policy,
        "source": "requirements_negotiation",
    }


def test_unscoped_execution_preserves_legacy_backend_modes():
    cfg = _config(decode_backend="ffmpeg_native", decode_mode="auto")
    negotiation = negotiate_pipeline_requirements(
        cfg,
        codec_name="vp9",
        frame_ids=[0, 5, 9],
        total_frames=10,
    )
    execution = resolve_pipeline_decode_execution(
        cfg,
        codec_name="vp9",
        negotiation=negotiation,
    )

    assert execution.to_dict() == {
        "backend": "ffmpeg_native",
        "codec": "vp9",
        "configured_decode_mode": "auto",
        "contract_decode_mode": None,
        "frame_decode_mode": "auto",
        "cv_reader_decode_mode": "sequential",
        "effective_decode_mode": "legacy_configured",
        "dispatch_policy": "legacy_config_compatibility",
        "source": "config_compatibility",
    }

    fixed_cfg = _config(
        grouping_mode="fixed",
        decode_backend="cv_reader_pixels",
        decode_mode="sequential",
    )
    fixed_execution = resolve_pipeline_decode_execution(
        fixed_cfg,
        codec_name="h264",
        negotiation=None,
    )
    assert fixed_execution.source == "config_compatibility"
    assert fixed_execution.cv_reader_decode_mode == "sequential"


def test_in_scope_execution_rejects_missing_or_mismatched_negotiation():
    cfg = _config(decode_mode="auto")
    with pytest.raises(
        RequirementNegotiationError,
        match="requires resolved negotiation",
    ):
        resolve_pipeline_decode_execution(
            cfg,
            codec_name="h264",
            negotiation=None,
        )

    negotiation = negotiate_pipeline_requirements(
        cfg,
        codec_name="h264",
        frame_ids=[0, 5, 9],
        total_frames=10,
        capabilities=h264_cv_reader_capabilities("fixture-build"),
    )
    assert negotiation is not None
    mismatched = dict(negotiation)
    mismatched["configured_decode_mode"] = "sequential"
    with pytest.raises(
        RequirementNegotiationError,
        match="negotiation mismatch",
    ):
        resolve_pipeline_decode_execution(
            cfg,
            codec_name="h264",
            negotiation=mismatched,
        )


def test_pipeline_contract_rejects_mismatched_codec_declaration():
    with pytest.raises(
        RequirementNegotiationError,
        match="capability declaration mismatch",
    ):
        negotiate_pipeline_requirements(
            _config(decode_mode="sequential"),
            codec_name="hevc",
            frame_ids=[0, 5, 9],
            total_frames=10,
            capabilities=h264_cv_reader_capabilities("fixture-build"),
        )


def test_rdo_contract_is_scoped_only_when_rdo_packer_is_enabled():
    disabled = _config(grouping_mode="event_sparse_gop", event_rdo_pack=False)
    enabled = _config(grouping_mode="event_sparse_gop", event_rdo_pack=True)

    assert pipeline_strategy_requirements(disabled) is None
    declared = pipeline_strategy_requirements(enabled)
    assert declared is not None
    assert declared[0] == "rdo_event_sparse_gop"
    assert declared[1].to_dict()["bitcost"] is True


def test_target_span_handles_duplicates_and_empty_requests():
    assert summarize_target_span([9, 1, 9, 5], 20) == {
        "requested_count": 4,
        "unique_count": 3,
        "first_frame_id": 1,
        "last_frame_id": 9,
        "span_frames": 9,
        "span_ratio_of_video": 0.45,
    }
    assert summarize_target_span([], 0)["span_ratio_of_video"] == 0.0


def test_pipeline_negotiation_fails_before_native_decode(
    tmp_path,
    monkeypatch,
):
    cfg = _config(out_dir=str(tmp_path / "out"))
    meta = VideoMetadata(
        video=cfg.video,
        total_frames=100,
        fps=25.0,
        height=64,
        width=64,
        codec_name="h264",
    )
    monkeypatch.setattr(pipeline_module, "probe_video", lambda _path: meta)
    monkeypatch.setattr(
        pipeline_module,
        "sample_frames",
        lambda _meta, _cfg: ([0, 50, 99], {"mode": "fixture"}),
    )
    monkeypatch.setattr(
        pipeline_module,
        "cv_reader_fast_build_id",
        lambda: "fixture-build",
    )
    insufficient = replace(
        h264_cv_reader_capabilities("fixture-build"),
        signals=(),
    )
    monkeypatch.setattr(
        pipeline_module,
        "h264_cv_reader_capabilities",
        lambda _build_id: insufficient,
    )

    def decode_must_not_run(*_args, **_kwargs):
        raise AssertionError("native decode ran before requirement negotiation")

    monkeypatch.setattr(
        pipeline_module,
        "cv_reader_fetch_bitcost_result",
        decode_must_not_run,
    )

    with pytest.raises(RequirementNegotiationError, match="missing required signals"):
        pipeline_module.run_bitcost_readiness(cfg)


def test_hevc_sparse_negotiation_fails_before_native_decode(
    tmp_path,
    monkeypatch,
):
    cfg = _config(
        out_dir=str(tmp_path / "out"),
        decode_mode="sparse",
    )
    meta = VideoMetadata(
        video=cfg.video,
        total_frames=100,
        fps=25.0,
        height=64,
        width=64,
        codec_name="hevc",
    )
    monkeypatch.setattr(pipeline_module, "probe_video", lambda _path: meta)
    monkeypatch.setattr(
        pipeline_module,
        "sample_frames",
        lambda _meta, _cfg: ([0, 50, 99], {"mode": "fixture"}),
    )
    monkeypatch.setattr(
        pipeline_module,
        "cv_reader_fast_build_id",
        lambda: "fixture-build",
    )

    def decode_must_not_run(*_args, **_kwargs):
        raise AssertionError("native decode ran before requirement negotiation")

    monkeypatch.setattr(
        pipeline_module,
        "cv_reader_fetch_bitcost_result",
        decode_must_not_run,
    )

    with pytest.raises(
        RequirementNegotiationError,
        match="does not support decode mode",
    ):
        pipeline_module.run_bitcost_readiness(cfg)


def test_pipeline_dispatch_uses_execution_contract_not_config(
    tmp_path,
    monkeypatch,
):
    class DispatchObserved(RuntimeError):
        pass

    cfg = _config(out_dir=str(tmp_path / "out"), decode_mode="auto")
    meta = VideoMetadata(
        video=cfg.video,
        total_frames=100,
        fps=25.0,
        height=64,
        width=64,
        codec_name="h264",
    )
    monkeypatch.setattr(pipeline_module, "probe_video", lambda _path: meta)
    monkeypatch.setattr(
        pipeline_module,
        "sample_frames",
        lambda _meta, _cfg: ([0, 50, 99], {"mode": "fixture"}),
    )
    monkeypatch.setattr(
        pipeline_module,
        "cv_reader_fast_build_id",
        lambda: "fixture-build",
    )
    controlled = PipelineDecodeExecution(
        backend="cv_reader_pixels",
        codec="h264",
        configured_decode_mode="auto",
        contract_decode_mode="sparse_by_gop",
        frame_decode_mode="sequential",
        cv_reader_decode_mode="sequential",
        effective_decode_mode="sequential",
        dispatch_policy="test_controlled",
        source="test",
    )
    monkeypatch.setattr(
        pipeline_module,
        "resolve_pipeline_decode_execution",
        lambda *_args, **_kwargs: controlled,
    )

    def observe_dispatch(*_args, **kwargs):
        assert kwargs["decode_mode"] == "sequential"
        raise DispatchObserved

    monkeypatch.setattr(
        pipeline_module,
        "cv_reader_fetch_bitcost_result",
        observe_dispatch,
    )

    with pytest.raises(DispatchObserved):
        pipeline_module.run_bitcost_readiness(cfg)


def test_native_build_identity_is_content_derived(tmp_path, monkeypatch):
    native = tmp_path / "cv_reader_fast.fixture.so"
    native.write_bytes(b"fixture-native-build")
    module = SimpleNamespace(
        __name__="cv_reader_fast",
        __file__=str(native),
        read_video_fast_selected=lambda *_args, **_kwargs: [],
    )
    monkeypatch.setattr(
        cv_reader_production.importlib,
        "import_module",
        lambda _name: module,
    )
    cv_reader_production.cv_reader_fast_build_id.cache_clear()
    try:
        assert cv_reader_production.cv_reader_fast_build_id() == (
            "cv_reader_fast:cv_reader_fast.fixture.so:sha256="
            + hashlib.sha256(b"fixture-native-build").hexdigest()
        )
    finally:
        cv_reader_production.cv_reader_fast_build_id.cache_clear()


def test_native_build_identity_skips_shadow_package_without_selected_primitive(
    tmp_path,
    monkeypatch,
):
    shadow = tmp_path / "__init__.py"
    shadow.write_text("# shadow package without native primitive\n", encoding="utf-8")
    native = tmp_path / "cv_reader_fast.fixture.so"
    native.write_bytes(b"usable-native-build")
    modules = {
        "cv_reader_fast": SimpleNamespace(
            __name__="cv_reader_fast",
            __file__=str(shadow),
        ),
        "codec_video_prep.cv_reader_fast": SimpleNamespace(
            __name__="codec_video_prep.cv_reader_fast",
            __file__=str(native),
            read_video_fast_selected=lambda *_args, **_kwargs: [],
        ),
    }
    monkeypatch.setattr(
        cv_reader_production.importlib,
        "import_module",
        lambda name: modules[name],
    )
    cv_reader_production.cv_reader_fast_build_id.cache_clear()
    try:
        assert cv_reader_production.cv_reader_fast_build_id() == (
            "codec_video_prep.cv_reader_fast:"
            "cv_reader_fast.fixture.so:sha256="
            + hashlib.sha256(b"usable-native-build").hexdigest()
        )
    finally:
        cv_reader_production.cv_reader_fast_build_id.cache_clear()
