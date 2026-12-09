#!/usr/bin/env python3
"""Generate the deterministic, real-codec Tier 0 fixture corpus."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

from codec_selector.core.probe import probe_video


FIXTURE_SCHEMA_VERSION = 1
GENERATOR_VERSION = 1

FIXTURE_SPECS: List[Dict[str, Any]] = [
    {
        "name": "h264_no_b",
        "description": "H.264 CFR, closed short GOP, no B-frames",
        "source": "testsrc2=size=96x64:rate=12:duration=1.0",
        "video_filter": None,
        "gop": 6,
        "bframes": 0,
    },
    {
        "name": "h264_b_frames",
        "description": "H.264 CFR, closed short GOP, two B-frames",
        "source": "testsrc2=size=96x64:rate=12:duration=1.0",
        "video_filter": None,
        "gop": 6,
        "bframes": 2,
    },
    {
        "name": "h264_vfr",
        "description": "H.264 VFR with presentation timestamp gaps",
        "source": "testsrc2=size=96x64:rate=12:duration=1.25",
        "video_filter": "select=not(eq(n\\,3)+eq(n\\,8))",
        "gop": 6,
        "bframes": 2,
    },
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _ffmpeg_version() -> str:
    proc = subprocess.run(
        ["ffmpeg", "-version"],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    return (proc.stdout or "").splitlines()[0].strip()


def _fixture_command(spec: Dict[str, Any], output_path: Path) -> List[str]:
    x264_params = ":".join(
        [
            f"keyint={int(spec['gop'])}",
            f"min-keyint={int(spec['gop'])}",
            "scenecut=0",
            f"bframes={int(spec['bframes'])}",
            "open-gop=0",
            "nal-hrd=none",
        ]
    )
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        str(spec["source"]),
    ]
    if spec.get("video_filter"):
        command.extend(["-vf", str(spec["video_filter"]), "-fps_mode", "vfr"])
    command.extend(
        [
            "-an",
            "-map_metadata",
            "-1",
            "-fflags",
            "+bitexact",
            "-flags:v",
            "+bitexact",
            "-c:v",
            "libx264",
            "-preset",
            "veryslow",
            "-pix_fmt",
            "yuv420p",
            "-threads",
            "1",
            "-x264-params",
            x264_params,
            "-video_track_timescale",
            "12000",
            "-metadata",
            "creation_time=1970-01-01T00:00:00Z",
            "-y",
            str(output_path),
        ]
    )
    return command


def _canonical_command(spec: Dict[str, Any]) -> List[str]:
    command = _fixture_command(spec, Path("<OUTPUT>.mp4"))
    return command


def _request_frame_ids(total_frames: int) -> List[int]:
    candidates = [0, 1, total_frames // 2, total_frames - 1]
    return list(dict.fromkeys(int(x) for x in candidates if 0 <= int(x) < total_frames))


def generate_tier0_fixtures(
    output_dir: Path,
    *,
    expected_manifest: Optional[Path] = None,
) -> Dict[str, Any]:
    """Generate all fixtures and optionally require their hashes to match a manifest."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    records: List[Dict[str, Any]] = []

    for spec in FIXTURE_SPECS:
        output_path = output_dir / f"{spec['name']}.mp4"
        subprocess.run(_fixture_command(spec, output_path), check=True)
        meta = probe_video(str(output_path))
        records.append(
            {
                "name": str(spec["name"]),
                "description": str(spec["description"]),
                "file": output_path.name,
                "sha256": sha256_file(output_path),
                "size_bytes": output_path.stat().st_size,
                "codec_name": meta.codec_name,
                "width": meta.width,
                "height": meta.height,
                "total_frames": meta.total_frames,
                "fps": meta.fps,
                "duration": meta.duration,
                "request_frame_ids": _request_frame_ids(meta.total_frames),
                "generation_command": _canonical_command(spec),
            }
        )

    manifest: Dict[str, Any] = {
        "fixture_schema_version": FIXTURE_SCHEMA_VERSION,
        "generator_version": GENERATOR_VERSION,
        "ffmpeg_build": _ffmpeg_version(),
        "cases": records,
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    if expected_manifest is not None:
        expected = json.loads(Path(expected_manifest).read_text(encoding="utf-8"))
        expected_hashes = {item["name"]: item["sha256"] for item in expected.get("cases", [])}
        actual_hashes = {item["name"]: item["sha256"] for item in records}
        if actual_hashes != expected_hashes:
            raise RuntimeError(
                "regenerated fixture checksums differ from the expected manifest: "
                f"expected={expected_hashes}, actual={actual_hashes}"
            )
    return manifest


def verify_fixture_manifest(manifest_path: Path) -> List[str]:
    """Return human-readable checksum/schema failures for an existing corpus."""

    manifest_path = Path(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    failures: List[str] = []
    if int(manifest.get("fixture_schema_version", -1)) != FIXTURE_SCHEMA_VERSION:
        failures.append("unsupported fixture_schema_version")
    seen = set()
    for case in manifest.get("cases", []):
        name = str(case.get("name", ""))
        seen.add(name)
        path = manifest_path.parent / str(case.get("file", ""))
        if not path.is_file():
            failures.append(f"{name}: missing file {path.name}")
            continue
        actual = sha256_file(path)
        if actual != str(case.get("sha256", "")):
            failures.append(f"{name}: checksum mismatch")
    expected_names = {str(spec["name"]) for spec in FIXTURE_SPECS}
    if seen != expected_names:
        failures.append(f"fixture set mismatch: expected={sorted(expected_names)}, actual={sorted(seen)}")
    return failures


def verify_reproducible(manifest_path: Path) -> Dict[str, Any]:
    """Regenerate twice and verify checksums are stable for the active FFmpeg build."""

    manifest_path = Path(manifest_path).resolve()
    failures = verify_fixture_manifest(manifest_path)
    if failures:
        return {"status": "fail", "failures": failures}
    temp_root = Path(tempfile.mkdtemp(prefix="codec-tier0-regen-"))
    try:
        first = generate_tier0_fixtures(temp_root / "first")
        second = generate_tier0_fixtures(temp_root / "second")
        first_hashes = {item["name"]: item["sha256"] for item in first["cases"]}
        second_hashes = {item["name"]: item["sha256"] for item in second["cases"]}
        expected = json.loads(manifest_path.read_text(encoding="utf-8"))
        expected_hashes = {item["name"]: item["sha256"] for item in expected["cases"]}
        if first_hashes != second_hashes:
            return {
                "status": "fail",
                "failures": ["two regenerations produced different binary checksums"],
                "first_hashes": first_hashes,
                "second_hashes": second_hashes,
            }
        return {
            "status": "pass",
            "case_count": len(first["cases"]),
            "ffmpeg_build": first["ffmpeg_build"],
            "stable_hashes": first_hashes,
            "matches_checked_in_manifest": first_hashes == expected_hashes,
        }
    except Exception as exc:
        return {"status": "fail", "failures": [str(exc)]}
    finally:
        shutil.rmtree(temp_root, ignore_errors=True)
