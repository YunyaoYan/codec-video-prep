#!/usr/bin/env python3
"""Verify that a production preset replays a reviewed legacy core command."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
for import_root in (REPO_ROOT / "src", REPO_ROOT):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from codec_video_prep.config.replay import replay_legacy_migration


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--migration", required=True)
    parser.add_argument("--config-root", type=Path, default=REPO_ROOT / "configs")
    args = parser.parse_args()
    manifest = args.config_root / "migrations" / f"{args.migration}_legacy.yaml"
    report = replay_legacy_migration(manifest, args.config_root)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
