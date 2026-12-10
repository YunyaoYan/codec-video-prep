#!/usr/bin/env python3
"""Generate or verify the checked-in Tier 0 codec fixtures."""

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from codec_selector.benchmark.tier0_fixtures import (
    generate_tier0_fixtures,
    verify_fixture_manifest,
    verify_reproducible,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="tests/fixtures/codec")
    parser.add_argument("--verify", action="store_true", help="verify existing files without regenerating")
    parser.add_argument("--verify-reproducible", action="store_true", help="regenerate in a temp directory and compare hashes")
    args = parser.parse_args()
    manifest = Path(args.output_dir) / "manifest.json"
    if args.verify_reproducible:
        result = verify_reproducible(manifest)
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0 if result["status"] == "pass" else 1
    if args.verify:
        failures = verify_fixture_manifest(manifest)
        print(json.dumps({"status": "pass" if not failures else "fail", "failures": failures}, indent=2))
        return 0 if not failures else 1
    result = generate_tier0_fixtures(Path(args.output_dir))
    print(json.dumps({"status": "generated", "case_count": len(result["cases"])}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
