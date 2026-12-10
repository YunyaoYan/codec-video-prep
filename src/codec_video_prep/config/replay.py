"""Replay a reviewed legacy core command against a config-v1 preset."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Mapping

import yaml

from codec_selector.core.cli import build_parser as build_core_parser

from codec_video_prep.api import preinfer_config_to_core_config

from .loader import load_run_config
from .migration import run_config_to_preinfer_config


def load_migration_manifest(path: Path) -> Mapping[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"migration manifest must be a mapping: {path}")
    if int(payload.get("migration_version", 0)) != 1:
        raise ValueError(f"unsupported migration_version in {path}")
    if not payload.get("preset") or not isinstance(payload.get("legacy_args"), list):
        raise ValueError(f"migration manifest is missing preset or legacy_args: {path}")
    fields = payload.get("compare_fields")
    if not isinstance(fields, list) or not fields:
        raise ValueError(f"migration manifest has no compare_fields: {path}")
    return payload


def replay_legacy_migration(path: Path, config_root: Path) -> Dict[str, Any]:
    manifest = load_migration_manifest(path)
    video = "/migration-replay/input.mp4"
    out_dir = "/migration-replay/output"
    legacy_args = [str(value) for value in manifest["legacy_args"]]
    legacy_namespace = build_core_parser().parse_args(
        ["--video", video, "--out_dir", out_dir, *legacy_args]
    )

    resolved = load_run_config(
        preset=str(manifest["preset"]),
        config_root=config_root,
        overrides=[
            f"input.video={json.dumps(video)}",
            f"output.root={json.dumps(out_dir)}",
            "output.run_name=null",
        ],
    )
    migrated = preinfer_config_to_core_config(run_config_to_preinfer_config(resolved))

    differences: Dict[str, Dict[str, Any]] = {}
    checked: Dict[str, Any] = {}
    for raw_field in manifest["compare_fields"]:
        field = str(raw_field)
        if not hasattr(legacy_namespace, field) or not hasattr(migrated, field):
            raise ValueError(f"unknown replay field {field!r}")
        legacy_value = getattr(legacy_namespace, field)
        migrated_value = getattr(migrated, field)
        checked[field] = migrated_value
        if legacy_value != migrated_value:
            differences[field] = {
                "legacy": legacy_value,
                "preset": migrated_value,
            }

    return {
        "migration": str(manifest.get("name") or path.stem),
        "preset": str(manifest["preset"]),
        "status": "pass" if not differences else "fail",
        "checked_field_count": len(checked),
        "config_hash": resolved.config_hash,
        "differences": differences,
    }


__all__ = ["load_migration_manifest", "replay_legacy_migration"]
