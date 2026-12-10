"""Load common + one preset + explicit overrides into config v1."""

from __future__ import annotations

import copy
import hashlib
import importlib.metadata
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, MutableMapping, Optional, Sequence, Tuple

import yaml

from .schema import ResolvedRunConfig, RunConfig
from .validation import ConfigError, decode_run_config


PRODUCTION_OVERRIDE_ALLOWLIST = frozenset(
    {
        "input.video",
        "output.root",
        "output.run_name",
        "decode.index_cache_dir",
        "decode.threads",
        "profiler.enabled",
    }
)


class _UniqueKeyLoader(yaml.SafeLoader):
    pass


def _construct_mapping(loader: yaml.SafeLoader, node: yaml.Node, deep: bool = False) -> Dict[str, Any]:
    mapping: Dict[str, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in mapping:
            raise ConfigError(f"duplicate YAML key {key!r} at line {key_node.start_mark.line + 1}")
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


_UniqueKeyLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_mapping,
)


def _load_yaml(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        raise ConfigError(f"config file does not exist: {path}")
    try:
        data = yaml.load(path.read_text(encoding="utf-8"), Loader=_UniqueKeyLoader)
    except yaml.YAMLError as exc:
        raise ConfigError(f"invalid YAML in {path}: {exc}") from exc
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigError(f"config file must contain a mapping: {path}")
    return data


def _deep_merge(base: Mapping[str, Any], overlay: Mapping[str, Any]) -> Dict[str, Any]:
    merged = copy.deepcopy(dict(base))
    for key, value in overlay.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _candidate_config_roots(explicit: Optional[Path]) -> Iterable[Path]:
    if explicit is not None:
        yield explicit
        return
    yield Path(__file__).resolve().parents[3] / "configs"
    yield Path(sys.prefix) / "share" / "codec-video-prep" / "configs"


def _resolve_config_root(explicit: Optional[Path]) -> Path:
    candidates = list(_candidate_config_roots(explicit))
    for candidate in candidates:
        if (candidate / "common.yaml").is_file():
            return candidate.resolve()
    joined = ", ".join(str(path) for path in candidates)
    raise ConfigError(f"could not find configs/common.yaml; checked: {joined}")


def _parse_override(text: str) -> Tuple[str, Any]:
    if "=" not in text:
        raise ConfigError(f"override must use key=value syntax: {text!r}")
    path, raw = text.split("=", 1)
    path = path.strip()
    if not path or any(not part for part in path.split(".")):
        raise ConfigError(f"invalid override path: {path!r}")
    try:
        value = yaml.safe_load(raw)
    except yaml.YAMLError as exc:
        raise ConfigError(f"invalid override value for {path}: {exc}") from exc
    return path, value


def _apply_override(document: MutableMapping[str, Any], path: str, value: Any) -> None:
    parts = path.split(".")
    current: MutableMapping[str, Any] = document
    for part in parts[:-1]:
        if part not in current:
            raise ConfigError(f"override path does not exist: {path}")
        next_value = current[part]
        if not isinstance(next_value, MutableMapping):
            raise ConfigError(f"override path is not a mapping: {'.'.join(parts[:-1])}")
        current = next_value
    if parts[-1] not in current:
        raise ConfigError(f"override path does not exist: {path}")
    current[parts[-1]] = value


def semantic_config_hash(config: RunConfig) -> str:
    payload = config.to_dict()
    payload["preset_name"] = None
    payload["override_policy"] = "open"
    payload["input"] = {"video": None}
    payload["output"]["root"] = None
    payload["output"]["run_name"] = None
    payload["decode"]["index_cache_dir"] = ""
    payload.pop("profiler", None)
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def load_run_config(
    *,
    preset: Optional[str] = None,
    config_path: Optional[Path] = None,
    config_root: Optional[Path] = None,
    overrides: Sequence[str] = (),
) -> ResolvedRunConfig:
    if bool(preset) == bool(config_path):
        raise ConfigError("select exactly one of preset or config_path")
    root = _resolve_config_root(config_root)
    common_path = root / "common.yaml"
    selected_path = Path(config_path).resolve() if config_path else root / "presets" / f"{preset}.yaml"
    common = _load_yaml(common_path)
    selected = _load_yaml(selected_path)
    if "extends" in selected:
        raise ConfigError("config v1 does not support recursive extends")
    merged = _deep_merge(common, selected)
    policy = merged.get("override_policy", "open")
    parsed = [_parse_override(item) for item in overrides]
    if policy == "production":
        rejected = [path for path, _ in parsed if path not in PRODUCTION_OVERRIDE_ALLOWLIST]
        if rejected:
            raise ConfigError(
                "production preset forbids correctness-sensitive overrides: " + ", ".join(rejected)
            )
    for path, value in parsed:
        _apply_override(merged, path, value)
    config = decode_run_config(merged)
    return ResolvedRunConfig(
        config=config,
        config_hash=semantic_config_hash(config),
        source_files=(str(common_path.resolve()), str(selected_path.resolve())),
        explicit_overrides=tuple(item for item in overrides),
    )


def _package_version() -> str:
    try:
        return importlib.metadata.version("codec-video-prep")
    except importlib.metadata.PackageNotFoundError:
        return "source-tree"


def write_resolved_artifacts(
    resolved: ResolvedRunConfig,
    out_dir: Path,
    *,
    status: str,
    result: Optional[Mapping[str, Any]] = None,
    error: Optional[str] = None,
) -> Tuple[Optional[Path], Optional[Path]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    resolved_path = out_dir / "resolved_config.yaml"
    manifest_path = out_dir / "run_manifest.json"
    if resolved.config.output.save_resolved_config:
        payload = {"config_hash": resolved.config_hash, **resolved.config.to_dict()}
        resolved_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    else:
        resolved_path = None

    previous: Dict[str, Any] = {}
    if manifest_path.is_file():
        try:
            previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            previous = {}
    now = datetime.now(timezone.utc).isoformat()
    manifest = {
        "manifest_version": 1,
        "schema_version": resolved.config.schema_version,
        "preset_name": resolved.config.preset_name,
        "config_hash": resolved.config_hash,
        "source_files": list(resolved.source_files),
        "explicit_overrides": list(resolved.explicit_overrides),
        "status": status,
        "started_at": previous.get("started_at", now),
        "updated_at": now,
        "runtime": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "package_version": _package_version(),
        },
    }
    if result is not None:
        manifest["result"] = dict(result)
    if error is not None:
        manifest["error"] = error
    if resolved.config.output.save_run_manifest:
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    else:
        manifest_path = None
    return resolved_path, manifest_path


__all__ = [
    "ConfigError",
    "PRODUCTION_OVERRIDE_ALLOWLIST",
    "load_run_config",
    "semantic_config_hash",
    "write_resolved_artifacts",
]
