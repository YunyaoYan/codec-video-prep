from __future__ import annotations

import json
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest
import yaml

import codec_video_prep.cli as cli_module
from codec_video_prep.api import PreinferResult
from codec_video_prep.cli import build_parser, main
from codec_video_prep.config import (
    ConfigError,
    legacy_namespace_to_preinfer_config,
    load_run_config,
    run_config_to_preinfer_config,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_ROOT = REPO_ROOT / "configs"


def _load(preset: str, *overrides: str):
    return load_run_config(
        preset=preset,
        config_root=CONFIG_ROOT,
        overrides=overrides,
    )


def test_common_preset_override_precedence_and_mapping(tmp_path: Path) -> None:
    resolved = _load(
        "pwindow_tc64_train",
        "strategy.pwindow.windows=5",
        "decode.threads=8",
        "decode.backend=ffmpeg_native",
        "decode.mode=auto",
        "decode.index_cache_dir=/cache/h264-index",
        "decode.sparse_switch_margin=0.8",
        "decode.sparse_seek_overhead_packets=72",
        "decode.sparse_merge_gap_packets=2",
        f"input.video={json.dumps('/videos/a.mp4')}",
        f"output.root={json.dumps(str(tmp_path))}",
        "output.run_name=null",
    )
    assert resolved.config.pipeline.strategy == "pwindow"
    assert resolved.config.grouping.target_canvas == 64
    assert resolved.config.strategy.pwindow is not None
    assert resolved.config.strategy.pwindow.windows == 5
    assert resolved.config.decode.threads == 8
    assert resolved.config.decode.mode == "auto"
    mapped = run_config_to_preinfer_config(resolved)
    assert mapped.video == "/videos/a.mp4"
    assert mapped.out_dir == str(tmp_path)
    assert mapped.grouping_mode == "pwindow"
    assert mapped.pwindow_windows == 5
    assert mapped.target_canvas == 64
    assert mapped.decode_backend == "ffmpeg_native"
    assert mapped.decode_mode == "auto"
    assert mapped.decode_index_cache_dir == "/cache/h264-index"
    assert mapped.decode_sparse_switch_margin == pytest.approx(0.8)
    assert mapped.decode_sparse_seek_overhead_packets == pytest.approx(72.0)
    assert mapped.decode_sparse_merge_gap_packets == 2


def test_sparse_decode_config_supports_opt_in_cv_reader_production_caller() -> None:
    cv_reader = _load("pwindow_tc64_train", "decode.mode=auto")
    assert cv_reader.config.decode.backend == "cv_reader_pixels"
    assert cv_reader.config.decode.mode == "auto"
    with pytest.raises(ConfigError, match="sparse_switch_margin"):
        _load(
            "pwindow_tc64_train",
            "decode.backend=ffmpeg_native",
            "decode.mode=auto",
            "decode.sparse_switch_margin=1.5",
        )


def test_schema_is_frozen() -> None:
    resolved = _load("pwindow_tc64_train")
    with pytest.raises(FrozenInstanceError):
        resolved.config.pipeline.strategy = "fixed"  # type: ignore[misc]


def test_unknown_field_has_near_match_hint(tmp_path: Path) -> None:
    config = tmp_path / "typo.yaml"
    config.write_text(
        """
schema_version: 1
preset_name: typo
pipeline:
  strategy: fixed
sampling:
  num_frams: 10
strategy:
  fixed: {}
""".strip()
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match=r"num_frams.*num_frames"):
        load_run_config(config_path=config, config_root=CONFIG_ROOT)


def test_cross_strategy_fields_are_rejected(tmp_path: Path) -> None:
    config = tmp_path / "cross.yaml"
    config.write_text(
        """
schema_version: 1
preset_name: cross
pipeline:
  strategy: pwindow
strategy:
  readiness: {}
""".strip()
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="exactly the selected strategy 'pwindow'"):
        load_run_config(config_path=config, config_root=CONFIG_ROOT)


def test_recursive_extends_is_rejected(tmp_path: Path) -> None:
    config = tmp_path / "extends.yaml"
    config.write_text("schema_version: 1\nextends: other.yaml\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="does not support recursive extends"):
        load_run_config(config_path=config, config_root=CONFIG_ROOT)


def test_production_override_allowlist() -> None:
    allowed = _load(
        "production_rdo_tc64",
        "input.video=/videos/a.mp4",
        "output.root=/outputs/run-a",
        "output.run_name=null",
        "decode.threads=8",
        "profiler.enabled=true",
    )
    assert allowed.config.decode.threads == 8
    assert allowed.config.profiler.enabled is True
    with pytest.raises(ConfigError, match="correctness-sensitive"):
        _load("production_rdo_tc64", "strategy.rdo_event_sparse_gop.temporal_order=legacy")
    with pytest.raises(ConfigError, match="correctness-sensitive"):
        _load("production_rdo_tc64", "decode.backend=ffmpeg_native")

    pwindow = _load(
        "production_pwindow_tc64",
        "input.video=/videos/a.mp4",
        "output.root=/outputs/pwindow-a",
        "output.run_name=null",
    )
    mapped = run_config_to_preinfer_config(pwindow)
    assert mapped.max_pixels == 200000
    assert mapped.pwindow_min_groups == 12
    assert mapped.pwindow_max_groups == 45
    assert mapped.pwindow_anchor_policy == "start"
    assert mapped.pwindow_compress_filler_timestamps is False
    with pytest.raises(ConfigError, match="correctness-sensitive"):
        _load(
            "production_pwindow_tc64",
            "strategy.pwindow.compress_filler_timestamps=true",
        )


def test_h264_canary_and_sequential_safety_presets_are_isolated() -> None:
    canary = _load(
        "production_pwindow_tc64_h264_cv_reader_auto_canary_v1",
        "input.video=/videos/a.mp4",
        "output.root=/outputs/canary-a",
        "output.run_name=null",
        "decode.index_cache_dir=/cache/canary-a",
    )
    canary_other_runtime_path = _load(
        "production_pwindow_tc64_h264_cv_reader_auto_canary_v1",
        "input.video=/videos/b.mp4",
        "output.root=/outputs/canary-b",
        "output.run_name=null",
        "decode.index_cache_dir=/cache/canary-b",
    )
    safety = _load(
        "production_pwindow_tc64_h264_sequential_safety_v1",
        "input.video=/videos/a.mp4",
        "output.root=/outputs/safety-a",
        "output.run_name=null",
        "decode.index_cache_dir=/cache/safety-a",
    )

    assert canary.config.decode.backend == "cv_reader_pixels"
    assert canary.config.decode.mode == "auto"
    assert canary.config.decode.parallel_segments == 0
    assert canary.config.decode.threads_per_segment == 1
    assert safety.config.decode.backend == "cv_reader_pixels"
    assert safety.config.decode.mode == "sequential"
    assert safety.config.decode.parallel_segments == 0
    assert safety.config.decode.threads_per_segment == 1
    assert canary.config_hash == canary_other_runtime_path.config_hash
    assert canary.config_hash != safety.config_hash
    assert (
        run_config_to_preinfer_config(canary).decode_index_cache_dir
        == "/cache/canary-a"
    )


def test_phase2_production_safety_preset_is_plan_first_and_serial() -> None:
    phase2 = _load(
        "production_pwindow_tc64_phase2_sequential_safety_v2",
        "input.video=/videos/a.mp4",
        "output.root=/outputs/phase2-a",
        "output.run_name=null",
        "decode.index_cache_dir=/cache/phase2-a",
    )
    legacy_safety = _load(
        "production_pwindow_tc64_h264_sequential_safety_v1",
        "input.video=/videos/a.mp4",
        "output.root=/outputs/legacy-safety-a",
        "output.run_name=null",
        "decode.index_cache_dir=/cache/legacy-safety-a",
    )

    assert phase2.config.decode.mode == "sequential"
    assert phase2.config.decode.parallel_segments == 0
    assert phase2.config.decode.two_stage_pixels is True
    assert phase2.config_hash != legacy_safety.config_hash


def test_semantic_hash_is_stable_across_runtime_paths() -> None:
    first = _load(
        "pwindow_tc64_train",
        "input.video=/videos/a.mp4",
        "output.root=/outputs/a",
        "output.run_name=null",
    )
    second = _load(
        "pwindow_tc64_train",
        "input.video=/videos/b.mp4",
        "output.root=/outputs/b",
        "output.run_name=null",
    )
    changed = _load("pwindow_tc64_train", "strategy.pwindow.windows=4")
    assert first.config_hash == second.config_hash
    assert first.config_hash != changed.config_hash
    assert len(first.config_hash) == 64


def test_legacy_cli_adapter_preserves_current_defaults() -> None:
    args = build_parser().parse_args(["--video", "a.mp4", "--out_dir", "out"])
    direct = vars(args).copy()
    direct.pop("no_avoid_keyframes")
    adapted = legacy_namespace_to_preinfer_config(args)
    assert {key: getattr(adapted, key) for key in direct} == direct


def test_legacy_cli_no_avoid_keyframes_pair() -> None:
    args = build_parser().parse_args(
        ["--video", "a.mp4", "--out_dir", "out", "--no_avoid_keyframes"]
    )
    adapted = legacy_namespace_to_preinfer_config(args)
    assert adapted.avoid_keyframes is False


def test_resolve_only_writes_resolved_config_and_manifest(tmp_path: Path, capsys) -> None:
    out_dir = tmp_path / "resolved"
    main(
        [
            "--preset",
            "pwindow_tc64_train",
            "--config-root",
            str(CONFIG_ROOT),
            "--video",
            "/videos/a.mp4",
            "--out_dir",
            str(out_dir),
            "--resolve-only",
        ]
    )
    printed = json.loads(capsys.readouterr().out)
    assert printed["status"] == "resolved"
    resolved = yaml.safe_load((out_dir / "resolved_config.yaml").read_text(encoding="utf-8"))
    manifest = json.loads((out_dir / "run_manifest.json").read_text(encoding="utf-8"))
    assert resolved["config_hash"] == printed["config_hash"]
    assert manifest["config_hash"] == printed["config_hash"]
    assert manifest["status"] == "resolved"
    assert manifest["explicit_overrides"][-1] == "output.run_name=null"


def test_rdo_strict_gop_rejects_cross_gop_filler(tmp_path: Path) -> None:
    config = tmp_path / "bad-rdo.yaml"
    source = yaml.safe_load((CONFIG_ROOT / "presets" / "rdo_event_tc64_uniform.yaml").read_text())
    source["strategy"]["rdo_event_sparse_gop"]["allow_cross_gop_filler"] = True
    config.write_text(yaml.safe_dump(source, sort_keys=False), encoding="utf-8")
    with pytest.raises(ConfigError, match="conflicts with temporal_order=strict_gop"):
        load_run_config(config_path=config, config_root=CONFIG_ROOT)


def test_rdo_preset_maps_current_strict_source_time_fields(tmp_path: Path) -> None:
    resolved = _load(
        "rdo_event_tc64_uniform",
        "input.video=/videos/a.mp4",
        f"output.root={json.dumps(str(tmp_path))}",
        "output.run_name=null",
    )
    mapped = run_config_to_preinfer_config(resolved)
    assert mapped.grouping_mode == "event_sparse_gop"
    assert mapped.patch == 16
    assert mapped.block_size == 3
    assert mapped.event_rdo_pack is True
    assert mapped.event_rdo_global_max_canvas == 64
    assert mapped.event_rdo_temporal_order == "strict_gop"
    assert mapped.event_rdo_layout_order == "source_time"


def test_config_cli_records_complete_manifest(tmp_path: Path, monkeypatch, capsys) -> None:
    out_dir = tmp_path / "complete"

    def fake_run(config):
        meta_path = Path(config.out_dir) / "meta.json"
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        meta_path.write_text("{}\n", encoding="utf-8")
        return PreinferResult(
            out_dir=config.out_dir,
            meta_path=str(meta_path),
            canvas_files=[str(Path(config.out_dir) / "canvas_000000.png")],
            summary={
                "timings": {"pipeline.total": 0.01},
                "requirements_negotiation": {
                    "status": "resolved",
                    "strategy": "pwindow",
                },
            },
        )

    monkeypatch.setattr(cli_module, "run_preinfer_config", fake_run)
    main(
        [
            "--preset",
            "benchmark_debug_small",
            "--config-root",
            str(CONFIG_ROOT),
            "--video",
            "/videos/a.mp4",
            "--out_dir",
            str(out_dir),
        ]
    )
    printed = json.loads(capsys.readouterr().out)
    manifest = json.loads((out_dir / "run_manifest.json").read_text(encoding="utf-8"))
    assert printed["config_hash"] == manifest["config_hash"]
    assert manifest["status"] == "complete"
    assert manifest["result"]["canvas_count"] == 1
    assert manifest["result"]["requirements_negotiation"] == {
        "status": "resolved",
        "strategy": "pwindow",
    }


def test_config_cli_records_failed_manifest(tmp_path: Path, monkeypatch) -> None:
    out_dir = tmp_path / "failed"

    def fake_run(_config):
        raise RuntimeError("synthetic pipeline failure")

    monkeypatch.setattr(cli_module, "run_preinfer_config", fake_run)
    with pytest.raises(RuntimeError, match="synthetic pipeline failure"):
        main(
            [
                "--preset",
                "benchmark_debug_small",
                "--config-root",
                str(CONFIG_ROOT),
                "--video",
                "/videos/a.mp4",
                "--out_dir",
                str(out_dir),
            ]
        )
    manifest = json.loads((out_dir / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "failed"
    assert manifest["error"] == "RuntimeError: synthetic pipeline failure"
