"""Strict decoding and cross-field validation for config v1."""

from __future__ import annotations

import difflib
from dataclasses import fields, is_dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Type, TypeVar, Union, get_args, get_origin, get_type_hints

from .schema import (
    ErrorPolicyConfig,
    FixedStrategyConfig,
    HybridPWindowStrategyConfig,
    PWindowStrategyConfig,
    RdoEventStrategyConfig,
    ReadinessStrategyConfig,
    RunConfig,
    StrategyConfig,
)


class ConfigError(ValueError):
    """Raised when a versioned config is unknown, ill-typed, or inconsistent."""


T = TypeVar("T")
STRATEGY_TYPES: Dict[str, Type[Any]] = {
    "fixed": FixedStrategyConfig,
    "readiness": ReadinessStrategyConfig,
    "pwindow": PWindowStrategyConfig,
    "hybrid_pwindow": HybridPWindowStrategyConfig,
    "rdo_event_sparse_gop": RdoEventStrategyConfig,
}


def _unknown(path: str, key: str, choices: list[str]) -> ConfigError:
    match = difflib.get_close_matches(key, choices, n=1)
    hint = f"; did you mean '{match[0]}'?" if match else ""
    return ConfigError(f"unknown field '{path}.{key}'{hint}")


def _decode_value(expected: Any, value: Any, path: str) -> Any:
    origin = get_origin(expected)
    args = get_args(expected)
    if origin is Union and type(None) in args:
        if value is None:
            return None
        expected = next(arg for arg in args if arg is not type(None))
    if is_dataclass(expected):
        return decode_dataclass(expected, value, path)
    if expected is bool:
        if type(value) is not bool:
            raise ConfigError(f"field '{path}' must be bool, got {type(value).__name__}")
        return value
    if expected is int:
        if type(value) is not int:
            raise ConfigError(f"field '{path}' must be int, got {type(value).__name__}")
        return value
    if expected is float:
        if type(value) not in {int, float}:
            raise ConfigError(f"field '{path}' must be float, got {type(value).__name__}")
        return float(value)
    if expected is str:
        if type(value) is not str:
            raise ConfigError(f"field '{path}' must be str, got {type(value).__name__}")
        return value
    return value


def decode_dataclass(cls: Type[T], data: Any, path: str) -> T:
    if data is None:
        data = {}
    if not isinstance(data, Mapping):
        raise ConfigError(f"field '{path}' must be a mapping")
    known = {item.name: item for item in fields(cls)}
    for key in data:
        if key not in known:
            raise _unknown(path, str(key), sorted(known))
    hints = get_type_hints(cls)
    kwargs = {
        key: _decode_value(hints[key], value, f"{path}.{key}")
        for key, value in data.items()
    }
    return cls(**kwargs)


def decode_run_config(data: Mapping[str, Any]) -> RunConfig:
    if not isinstance(data, Mapping):
        raise ConfigError("config document must be a mapping")
    if "extends" in data:
        raise ConfigError("config v1 does not support 'extends'; use common.yaml plus one preset")
    top_fields = {item.name: item for item in fields(RunConfig)}
    for key in data:
        if key not in top_fields:
            raise _unknown("config", str(key), sorted(top_fields))
    schema_version = data.get("schema_version", 1)
    if type(schema_version) is not int or schema_version != 1:
        raise ConfigError(f"unsupported schema_version {schema_version!r}; expected 1")

    pipeline_type = get_type_hints(RunConfig)["pipeline"]
    pipeline = decode_dataclass(pipeline_type, data.get("pipeline", {}), "pipeline")
    strategy_name = pipeline.strategy
    if strategy_name not in STRATEGY_TYPES:
        raise ConfigError(
            f"field 'pipeline.strategy' must be one of {sorted(STRATEGY_TYPES)}, got {strategy_name!r}"
        )
    strategy_data = data.get("strategy", {})
    if not isinstance(strategy_data, Mapping):
        raise ConfigError("field 'strategy' must be a mapping")
    for key in strategy_data:
        if key not in STRATEGY_TYPES:
            raise _unknown("strategy", str(key), sorted(STRATEGY_TYPES))
    present = [key for key in STRATEGY_TYPES if key in strategy_data]
    if present != [strategy_name]:
        raise ConfigError(
            "strategy section must contain exactly the selected strategy "
            f"'{strategy_name}', found {present or 'none'}"
        )
    selected = decode_dataclass(
        STRATEGY_TYPES[strategy_name], strategy_data[strategy_name], f"strategy.{strategy_name}"
    )
    strategy = StrategyConfig(name=strategy_name, **{strategy_name: selected})

    kwargs: Dict[str, Any] = {
        "schema_version": schema_version,
        "preset_name": _decode_value(Optional[str], data.get("preset_name"), "preset_name"),
        "override_policy": _decode_value(str, data.get("override_policy", "open"), "override_policy"),
        "pipeline": pipeline,
        "strategy": strategy,
    }
    hints = get_type_hints(RunConfig)
    for name in (
        "input",
        "sampling",
        "decode",
        "score",
        "geometry",
        "grouping",
        "output",
        "profiler",
        "error_policy",
    ):
        kwargs[name] = decode_dataclass(hints[name], data.get(name, {}), name)
    config = RunConfig(**kwargs)
    validate_config(config)
    return config


def _positive(name: str, value: float, allow_zero: bool = False) -> None:
    if value < 0 or (not allow_zero and value == 0):
        relation = "non-negative" if allow_zero else "positive"
        raise ConfigError(f"field '{name}' must be {relation}, got {value}")


def validate_config(config: RunConfig) -> None:
    if config.override_policy not in {"open", "production"}:
        raise ConfigError("field 'override_policy' must be 'open' or 'production'")
    if config.pipeline.strategy != config.strategy.name:
        raise ConfigError("pipeline.strategy and strategy section disagree")
    if config.sampling.mode not in {
        "uniform_count",
        "fps",
        "pkt_size_peak",
        "fps_plus_pkt_size_peak",
        "all_frames",
    }:
        raise ConfigError(f"unsupported sampling.mode {config.sampling.mode!r}")
    if config.decode.backend not in {"ffmpeg_native", "cv_reader_pixels"}:
        raise ConfigError(f"unsupported decode.backend {config.decode.backend!r}")
    if config.decode.mode not in {"sequential", "auto", "sparse"}:
        raise ConfigError(f"unsupported decode.mode {config.decode.mode!r}")
    if not (0.0 < config.decode.sparse_switch_margin <= 1.0):
        raise ConfigError("decode.sparse_switch_margin must be in (0, 1]")
    if config.decode.thread_type not in {"auto", "slice", "frame"}:
        raise ConfigError(f"unsupported decode.thread_type {config.decode.thread_type!r}")
    if config.score.bitcost_grid not in {"sub", "mb", "ctu", "adaptive"}:
        raise ConfigError(f"unsupported score.bitcost_grid {config.score.bitcost_grid!r}")
    if config.output.canvas_format not in {"jpg", "png", "npy", "npy_chunk"}:
        raise ConfigError(f"unsupported output.canvas_format {config.output.canvas_format!r}")
    _positive("sampling.sample_fps", config.sampling.sample_fps)
    _positive("sampling.num_frames", config.sampling.num_frames, allow_zero=True)
    _positive("decode.threads", config.decode.threads)
    _positive("decode.parallel_segments", config.decode.parallel_segments, allow_zero=True)
    _positive("decode.threads_per_segment", config.decode.threads_per_segment)
    _positive(
        "decode.sparse_seek_overhead_packets",
        config.decode.sparse_seek_overhead_packets,
        allow_zero=True,
    )
    _positive(
        "decode.sparse_merge_gap_packets",
        config.decode.sparse_merge_gap_packets,
        allow_zero=True,
    )
    _positive("geometry.patch", config.geometry.patch)
    _positive("geometry.block_size", config.geometry.block_size)
    _positive("geometry.max_pixels", config.geometry.max_pixels)
    _positive("geometry.images_per_group", config.geometry.images_per_group)
    _positive("grouping.group_size", config.grouping.group_size)
    _positive("grouping.min_group_frames", config.grouping.min_group_frames)
    if config.grouping.max_group_frames < config.grouping.min_group_frames:
        raise ConfigError("grouping.max_group_frames must be >= grouping.min_group_frames")
    if not config.output.root.strip():
        raise ConfigError("output.root must not be empty")
    policies = config.error_policy
    _validate_error_policy(policies)

    selected = getattr(config.strategy, config.strategy.name)
    if isinstance(selected, ReadinessStrategyConfig):
        if selected.sum_threshold_mode not in {"legacy", "auto", "fixed", "clamped_sqrt_bpppf"}:
            raise ConfigError(f"unsupported strategy.readiness.sum_threshold_mode {selected.sum_threshold_mode!r}")
    if isinstance(selected, PWindowStrategyConfig):
        if selected.score_agg not in {"max", "mean"}:
            raise ConfigError(f"unsupported PWindow score_agg {selected.score_agg!r}")
        if selected.order not in {"anchor_first", "time_order"}:
            raise ConfigError(f"unsupported PWindow order {selected.order!r}")
        if selected.window_mode not in {"uniform", "energy"}:
            raise ConfigError(f"unsupported PWindow window_mode {selected.window_mode!r}")
        if selected.max_groups < selected.min_groups:
            raise ConfigError("PWindow max_groups must be >= min_groups")
    if isinstance(selected, RdoEventStrategyConfig):
        if selected.objective != "absolute_gain":
            raise ConfigError("config v1 only supports RDO objective=absolute_gain")
        if selected.anchor_budget_mode not in {"legacy_sec_gap", "sampled_gap", "sampled_gap_budget"}:
            raise ConfigError(
                f"unsupported RDO anchor_budget_mode {selected.anchor_budget_mode!r}"
            )
        if selected.min_anchor_gap_sampled > selected.max_anchor_gap_sampled:
            raise ConfigError("RDO min_anchor_gap_sampled must be <= max_anchor_gap_sampled")
        if not (
            selected.anchor_min_count
            <= selected.anchor_target_count
            <= selected.anchor_max_count
        ):
            raise ConfigError(
                "RDO anchor counts must satisfy min_count <= target_count <= max_count"
            )
        _positive("RDO p_reservoir_multiplier", selected.p_reservoir_multiplier, allow_zero=True)
        _positive("RDO p_reservoir_max_patches", selected.p_reservoir_max_patches, allow_zero=True)
        _positive(
            "RDO p_reservoir_min_score_ratio",
            selected.p_reservoir_min_score_ratio,
            allow_zero=True,
        )
        if selected.temporal_order not in {"legacy", "strict_gop"}:
            raise ConfigError(f"unsupported RDO temporal_order {selected.temporal_order!r}")
        if selected.layout_order not in {"gain", "source_time"}:
            raise ConfigError(f"unsupported RDO layout_order {selected.layout_order!r}")
        if selected.temporal_order == "strict_gop" and selected.allow_cross_gop_filler:
            raise ConfigError(
                "strategy.rdo_event_sparse_gop.allow_cross_gop_filler=true conflicts with temporal_order=strict_gop"
            )
        if selected.canvas_max_count < selected.canvas_min_count:
            raise ConfigError("RDO canvas_max_count must be >= canvas_min_count")


def _validate_error_policy(policy: ErrorPolicyConfig) -> None:
    if policy.missing_frame not in {"fail"}:
        raise ConfigError("config v1 only supports error_policy.missing_frame=fail")
    if policy.ambiguous_frame not in {"fail"}:
        raise ConfigError("config v1 only supports error_policy.ambiguous_frame=fail")
    if policy.substitution not in {"forbid"}:
        raise ConfigError("config v1 only supports error_policy.substitution=forbid")
    if policy.corrupt_video not in {"fail"}:
        raise ConfigError("config v1 only supports error_policy.corrupt_video=fail")


def validate_runtime_paths(config: RunConfig) -> None:
    if not config.input.video or not config.input.video.strip():
        raise ConfigError("input.video is required to execute the pipeline")
    if config.output.run_name and Path(config.output.run_name).is_absolute():
        raise ConfigError("output.run_name must be relative; use output.root for an absolute path")
