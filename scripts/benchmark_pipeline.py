#!/usr/bin/env python3
"""Run the Tier 0 behavior snapshot and serial correctness oracle suite."""

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from codec_selector.benchmark.tier0 import run_tier0_suite


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixture-manifest")
    parser.add_argument("--corpus-manifest")
    parser.add_argument("--golden-root", default="tests/regression/tier0")
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--case", action="append", dest="cases")
    parser.add_argument(
        "--oracle-only",
        action="store_true",
        help="For external Tier 1 corpora, require only the independent serial correctness oracle.",
    )
    parser.add_argument(
        "--update-behavior-snapshots",
        action="store_true",
        help="explicitly replace checked behavior snapshots; never implied by a normal run",
    )
    args = parser.parse_args()
    if args.fixture_manifest and args.corpus_manifest:
        parser.error("use only one of --fixture-manifest and --corpus-manifest")
    manifest_path = args.corpus_manifest or args.fixture_manifest or "tests/fixtures/codec/manifest.json"
    result = run_tier0_suite(
        Path(manifest_path),
        Path(args.output_root),
        Path(args.golden_root),
        cases=args.cases,
        update_snapshots=args.update_behavior_snapshots,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    if args.oracle_only:
        return 0 if result["correctness_oracle"] == "pass" else 1
    return 0 if result["behavior_snapshot"] == "match" and result["correctness_oracle"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
