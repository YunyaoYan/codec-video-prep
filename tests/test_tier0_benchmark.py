import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from codec_selector.benchmark.tier0 import (
    _alignment_records,
    _oracle_result,
    _pixel_hash,
    run_tier0_case,
    run_tier0_suite,
)
from codec_selector.benchmark.tier0_fixtures import verify_fixture_manifest


ROOT = Path(__file__).resolve().parents[1]
FIXTURE_MANIFEST = ROOT / "tests" / "fixtures" / "codec" / "manifest.json"
GOLDEN_ROOT = ROOT / "tests" / "regression" / "tier0"


pytestmark = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="Tier 0 real-codec tests require ffmpeg and ffprobe",
)


def test_checked_tier0_fixtures_match_manifest():
    assert verify_fixture_manifest(FIXTURE_MANIFEST) == []


def test_tier0_suite_separates_behavior_snapshot_and_oracle(tmp_path):
    summary = run_tier0_suite(FIXTURE_MANIFEST, tmp_path / "runs", GOLDEN_ROOT)

    assert summary["case_count"] == 3
    assert summary["behavior_snapshot"] == "match"
    assert summary["correctness_oracle"] == "pass"
    for case in summary["cases"]:
        case_root = tmp_path / "runs" / case["name"]
        behavior = json.loads((case_root / "behavior_snapshot" / "result.json").read_text())
        oracle = json.loads((case_root / "correctness_oracle" / "oracle_result.json").read_text())
        report = json.loads((case_root / "stage_report.json").read_text())
        assert behavior["status"] == "match"
        assert oracle["status"] == "pass"
        assert oracle["substituted_count"] == 0
        assert report["stage_sec"]["decode.serial_pixels"] > 0
        assert report["stage_sec"]["write.artifacts"] > 0


def test_substitution_can_match_behavior_but_never_pass_oracle(tmp_path):
    manifest = json.loads(FIXTURE_MANIFEST.read_text())
    case = manifest["cases"][0]
    video = FIXTURE_MANIFEST.parent / case["file"]
    snapshot = tmp_path / "golden" / "snapshot.json"

    first = run_tier0_case(
        video,
        [-1, 0, int(case["total_frames"]) + 7],
        tmp_path / "capture",
        expected_snapshot=snapshot,
        update_snapshot=True,
    )
    second = run_tier0_case(
        video,
        [-1, 0, int(case["total_frames"]) + 7],
        tmp_path / "compare",
        expected_snapshot=snapshot,
    )

    assert first["behavior_snapshot"] == "match"
    assert second["behavior_snapshot"] == "match"
    assert second["correctness_oracle"] == "fail"
    oracle = json.loads(
        (tmp_path / "compare" / "correctness_oracle" / "oracle_result.json").read_text()
    )
    alignments = [
        json.loads(line)
        for line in (tmp_path / "compare" / "correctness_oracle" / "frame_alignment.jsonl")
        .read_text()
        .splitlines()
    ]
    assert oracle["substituted_count"] == 2
    assert [record["substituted"] for record in alignments] == [True, False, True]
    assert alignments[0]["actual_frame_id_compat"] == 0
    assert alignments[-1]["actual_frame_id_compat"] == int(case["total_frames"]) - 1


def test_behavior_snapshot_mismatch_is_not_auto_updated(tmp_path):
    manifest = json.loads(FIXTURE_MANIFEST.read_text())
    case = manifest["cases"][1]
    video = FIXTURE_MANIFEST.parent / case["file"]
    expected = tmp_path / "snapshot.json"
    expected.write_text('{"artifact_schema_version": 1, "fixture_sha256": "wrong", "records": []}\n')

    result = run_tier0_case(
        video,
        case["request_frame_ids"],
        tmp_path / "run",
        expected_snapshot=expected,
    )

    assert result["behavior_snapshot"] == "mismatch"
    assert result["correctness_oracle"] == "pass"
    assert json.loads(expected.read_text())["fixture_sha256"] == "wrong"


def test_behavior_comparison_keeps_exact_hash_artifact_but_tolerates_build_hash_drift(tmp_path):
    manifest = json.loads(FIXTURE_MANIFEST.read_text())
    case = manifest["cases"][0]
    video = FIXTURE_MANIFEST.parent / case["file"]
    expected = tmp_path / "snapshot.json"
    source = GOLDEN_ROOT / case["name"] / "behavior_snapshot" / "snapshot.json"
    payload = json.loads(source.read_text())
    payload["records"][0]["actual_pixel_hash"] = "different-ffmpeg-build-hash"
    expected.write_text(json.dumps(payload))

    result = run_tier0_case(
        video,
        case["request_frame_ids"],
        tmp_path / "run",
        expected_snapshot=expected,
    )

    behavior = json.loads((tmp_path / "run" / "behavior_snapshot" / "result.json").read_text())
    observed = json.loads((tmp_path / "run" / "behavior_snapshot" / "observed.json").read_text())
    assert result["behavior_snapshot"] == "match"
    assert behavior["comparison_ignored_fields"] == ["records[].actual_pixel_hash"]
    assert observed["records"][0]["actual_pixel_hash"] != "different-ffmpeg-build-hash"


def test_external_read_only_corpus_manifest(tmp_path):
    fixture_manifest = json.loads(FIXTURE_MANIFEST.read_text())
    fixture = fixture_manifest["cases"][0]
    video = (FIXTURE_MANIFEST.parent / fixture["file"]).resolve()
    corpus = {
        "corpus_schema_version": 1,
        "cases": [
            {
                "name": "external_h264",
                "path": str(video),
                "sha256": fixture["sha256"],
                "request_frame_ids": fixture["request_frame_ids"],
            }
        ],
    }
    corpus_path = tmp_path / "corpus.json"
    corpus_path.write_text(json.dumps(corpus))
    golden_root = tmp_path / "golden"

    captured = run_tier0_suite(
        corpus_path,
        tmp_path / "capture",
        golden_root,
        update_snapshots=True,
    )
    compared = run_tier0_suite(corpus_path, tmp_path / "compare", golden_root)

    assert captured["corpus_kind"] == "external"
    assert compared["behavior_snapshot"] == "match"
    assert compared["correctness_oracle"] == "pass"
    assert verify_fixture_manifest(FIXTURE_MANIFEST) == []


def test_ambiguous_duplicate_pixels_are_unknown_not_proven_substitution():
    pixels = np.zeros((2, 2, 3), dtype=np.uint8)
    pixel_hash = _pixel_hash(pixels)
    serial_refs = [
        {
            "pts": ordinal,
            "pts_state": "valid",
            "time_base": "1/30",
            "presentation_ordinal": ordinal,
            "pixel_hash": pixel_hash,
        }
        for ordinal in range(2)
    ]

    record = _alignment_records([0], [pixels], serial_refs)[0]
    oracle = _oracle_result([record])

    assert record["actual_candidate_ordinals"] == [0, 1]
    assert record["substituted"] is None
    assert oracle["status"] == "inconclusive"
    assert oracle["substituted_count"] == 0
    assert oracle["substitution_unknown_count"] == 1
