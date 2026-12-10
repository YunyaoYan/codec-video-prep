#!/usr/bin/env python3
"""Tier 0 behavior snapshot and independent serial correctness oracle."""

from __future__ import annotations

import hashlib
import json
import re
import resource
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, DefaultDict, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from codec_selector.benchmark.tier0_fixtures import sha256_file, verify_fixture_manifest
from codec_selector.core.decode import decode_frames_bgr_ffmpeg
from codec_selector.core.probe import probe_video


ARTIFACT_SCHEMA_VERSION = 1


def _json_dump(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _jsonl_dump(path: Path, values: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for value in values:
            handle.write(json.dumps(value, sort_keys=True) + "\n")


def _pixel_hash(frame: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(frame)
    return hashlib.sha256(contiguous.tobytes(order="C")).hexdigest()


def _tool_version(binary: str) -> str:
    proc = subprocess.run(
        [binary, "-version"],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    return (proc.stdout or "").splitlines()[0].strip()


def _optional_int(value: Any) -> Optional[int]:
    if value is None or value == "N/A" or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _probe_presentation_frames(video_path: Path) -> Tuple[str, List[Dict[str, Any]]]:
    command = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        (
            "stream=time_base:"
            "frame=pts,best_effort_timestamp,pkt_dts,pict_type,key_frame,"
            "coded_picture_number,display_picture_number"
        ),
        "-show_streams",
        "-show_frames",
        "-of",
        "json",
        str(video_path),
    ]
    proc = subprocess.run(command, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    payload = json.loads(proc.stdout or "{}")
    streams = payload.get("streams") if isinstance(payload.get("streams"), list) else []
    stream = streams[0] if streams and isinstance(streams[0], dict) else {}
    time_base = str(stream.get("time_base", "unknown"))
    frames = payload.get("frames") if isinstance(payload.get("frames"), list) else []

    parsed: List[Dict[str, Any]] = []
    pts_counts: DefaultDict[int, int] = defaultdict(int)
    for raw in frames:
        if not isinstance(raw, dict) or raw.get("media_type", "video") not in {"video", None}:
            continue
        pts = _optional_int(raw.get("pts"))
        if pts is None:
            pts = _optional_int(raw.get("best_effort_timestamp"))
        if pts is not None:
            pts_counts[pts] += 1
        parsed.append(
            {
                "pts": pts,
                "pkt_dts": _optional_int(raw.get("pkt_dts")),
                "pict_type": raw.get("pict_type"),
                "key_frame": bool(int(raw.get("key_frame", 0) or 0)),
                "coded_picture_number": _optional_int(raw.get("coded_picture_number")),
                "display_picture_number": _optional_int(raw.get("display_picture_number")),
            }
        )
    for ordinal, frame in enumerate(parsed):
        pts = frame["pts"]
        frame["presentation_ordinal"] = ordinal
        frame["frame_id_compat"] = ordinal
        frame["time_base"] = time_base
        frame["pts_state"] = "missing" if pts is None else ("duplicate" if pts_counts[pts] > 1 else "valid")
    return time_base, parsed


def _serial_decode_frame_hashes(video_path: Path, width: int, height: int) -> List[str]:
    command = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(video_path),
        "-vsync",
        "0",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-",
    ]
    frame_bytes = int(width) * int(height) * 3
    if frame_bytes <= 0:
        raise RuntimeError(f"invalid serial decode frame size: {width}x{height}")

    hashes: List[str] = []
    with tempfile.TemporaryFile() as stderr_file:
        proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=stderr_file)
        assert proc.stdout is not None
        while True:
            chunks = bytearray()
            while len(chunks) < frame_bytes:
                chunk = proc.stdout.read(frame_bytes - len(chunks))
                if not chunk:
                    break
                chunks.extend(chunk)
            if not chunks:
                break
            if len(chunks) != frame_bytes:
                proc.kill()
                proc.wait()
                raise RuntimeError(
                    "serial decode returned a partial frame: "
                    f"bytes={len(chunks)}, frame_bytes={frame_bytes}"
                )
            hashes.append(hashlib.sha256(chunks).hexdigest())
        return_code = proc.wait()
        if return_code:
            stderr_file.seek(0)
            error = stderr_file.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"serial ffmpeg decode failed: {error.strip()}")
    return hashes


def build_serial_oracle(video_path: Path) -> Tuple[List[Dict[str, Any]], Dict[str, float]]:
    """Decode from the beginning and return presentation-order identities and hashes."""

    stages: Dict[str, float] = {}
    started = time.perf_counter()
    meta = probe_video(str(video_path))
    time_base, frame_refs = _probe_presentation_frames(video_path)
    stages["probe.container_and_frames"] = time.perf_counter() - started

    started = time.perf_counter()
    decoded_hashes = _serial_decode_frame_hashes(video_path, meta.width, meta.height)
    stages["decode.serial_pixels"] = time.perf_counter() - started
    if len(decoded_hashes) != len(frame_refs):
        raise RuntimeError(
            "serial decode/frame metadata count mismatch: "
            f"decoded={len(decoded_hashes)}, ffprobe={len(frame_refs)}"
        )
    for frame_ref, pixel_hash in zip(frame_refs, decoded_hashes):
        frame_ref["pixel_hash"] = pixel_hash
        frame_ref["pixel_format"] = "bgr24"
        frame_ref["width"] = meta.width
        frame_ref["height"] = meta.height
    return frame_refs, stages


def _request_ref(requested_id: int, serial_refs: Sequence[Dict[str, Any]], time_base: str) -> Dict[str, Any]:
    if 0 <= requested_id < len(serial_refs):
        ref = serial_refs[requested_id]
        return {
            "requested_frame_id_compat": requested_id,
            "requested_pts": ref["pts"],
            "requested_pts_state": ref["pts_state"],
            "requested_time_base": ref["time_base"],
            "requested_ordinal_hint": requested_id,
            "requested_pixel_hash": ref["pixel_hash"],
        }
    return {
        "requested_frame_id_compat": requested_id,
        "requested_pts": None,
        "requested_pts_state": "out_of_range",
        "requested_time_base": time_base,
        "requested_ordinal_hint": requested_id,
        "requested_pixel_hash": None,
    }


def _alignment_records(
    request_ids: Sequence[int],
    behavior_frames: Sequence[np.ndarray],
    serial_refs: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    if len(request_ids) != len(behavior_frames):
        raise RuntimeError("behavior decoder did not preserve request cardinality")
    time_base = str(serial_refs[0]["time_base"]) if serial_refs else "unknown"
    hash_to_ids: DefaultDict[str, List[int]] = defaultdict(list)
    for ref in serial_refs:
        hash_to_ids[str(ref["pixel_hash"])].append(int(ref["presentation_ordinal"]))

    records: List[Dict[str, Any]] = []
    for request_id, pixels in zip(request_ids, behavior_frames):
        request_id = int(request_id)
        output_hash = _pixel_hash(pixels)
        candidates = hash_to_ids.get(output_hash, [])
        actual_id: Optional[int] = candidates[0] if len(candidates) == 1 else None
        confidence = "exact" if len(candidates) == 1 else ("ambiguous" if candidates else "unresolved")
        actual_ref = serial_refs[actual_id] if actual_id is not None else None
        if actual_id is not None:
            substituted: Optional[bool] = actual_id != request_id
        elif candidates and request_id not in candidates:
            substituted = True
        else:
            substituted = None
        if actual_id is None:
            substitution_reason = "pixel_hash_ambiguous" if candidates else "pixel_hash_not_in_serial_oracle"
        elif actual_id != request_id and not (0 <= request_id < len(serial_refs)):
            substitution_reason = "request_clamped_or_fallback"
        elif actual_id != request_id:
            substitution_reason = "decoder_returned_different_presentation_frame"
        else:
            substitution_reason = None

        record = _request_ref(request_id, serial_refs, time_base)
        record.update(
            {
                "actual_frame_id_compat": actual_id,
                "actual_pts": actual_ref["pts"] if actual_ref is not None else None,
                "actual_pts_state": actual_ref["pts_state"] if actual_ref is not None else "unresolved",
                "actual_time_base": actual_ref["time_base"] if actual_ref is not None else time_base,
                "actual_presentation_ordinal": actual_id,
                "actual_pixel_hash": output_hash,
                "actual_candidate_ordinals": candidates,
                "substituted": substituted,
                "substitution_reason": substitution_reason,
                "alignment_method": "serial_bgr24_pixel_sha256",
                "alignment_confidence": confidence,
            }
        )
        records.append(record)
    return records


def _oracle_result(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    failures: List[Dict[str, Any]] = []
    inconclusive: List[Dict[str, Any]] = []
    for index, record in enumerate(records):
        if record["alignment_confidence"] != "exact":
            inconclusive.append(
                {
                    "request_index": index,
                    "requested_frame_id_compat": record["requested_frame_id_compat"],
                    "reason": record["substitution_reason"],
                }
            )
            continue
        reasons = []
        if record["substituted"]:
            reasons.append(record["substitution_reason"] or "substituted")
        if record["requested_pixel_hash"] != record["actual_pixel_hash"]:
            reasons.append("requested_actual_pixel_hash_mismatch")
        if reasons:
            failures.append(
                {
                    "request_index": index,
                    "requested_frame_id_compat": record["requested_frame_id_compat"],
                    "actual_frame_id_compat": record["actual_frame_id_compat"],
                    "reasons": reasons,
                }
            )
    status = "fail" if failures else ("inconclusive" if inconclusive else "pass")
    return {
        "status": status,
        "request_count": len(records),
        "resolved_count": sum(record["alignment_confidence"] == "exact" for record in records),
        "substituted_count": sum(record["substituted"] is True for record in records),
        "substitution_unknown_count": sum(record["substituted"] is None for record in records),
        "failure_count": len(failures),
        "inconclusive_count": len(inconclusive),
        "failures": failures,
        "inconclusive": inconclusive,
    }


def _snapshot_payload(video_sha256: str, records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    stable_records = []
    for record in records:
        stable_records.append(
            {
                key: record[key]
                for key in (
                    "requested_frame_id_compat",
                    "requested_pts",
                    "requested_pts_state",
                    "requested_time_base",
                    "requested_ordinal_hint",
                    "actual_frame_id_compat",
                    "actual_pts",
                    "actual_pts_state",
                    "actual_time_base",
                    "actual_presentation_ordinal",
                    "actual_pixel_hash",
                    "actual_candidate_ordinals",
                    "substituted",
                    "substitution_reason",
                    "alignment_method",
                    "alignment_confidence",
                )
            }
        )
    return {
        "artifact_schema_version": ARTIFACT_SCHEMA_VERSION,
        "fixture_sha256": video_sha256,
        "records": stable_records,
    }


def _behavior_result(observed: Dict[str, Any], expected_path: Optional[Path]) -> Dict[str, Any]:
    ignored_fields = ["records[].actual_pixel_hash"]
    if expected_path is None or not expected_path.is_file():
        return {
            "status": "not_run",
            "expected_snapshot": None,
            "difference": "expected snapshot absent",
            "comparison_ignored_fields": ignored_fields,
        }
    expected = json.loads(expected_path.read_text(encoding="utf-8"))

    def comparable(snapshot: Dict[str, Any]) -> Dict[str, Any]:
        normalized = json.loads(json.dumps(snapshot))
        for record in normalized.get("records", []):
            record.pop("actual_pixel_hash", None)
        return normalized

    if comparable(observed) == comparable(expected):
        return {
            "status": "match",
            "expected_snapshot": str(expected_path),
            "difference": None,
            "comparison_ignored_fields": ignored_fields,
        }
    return {
        "status": "mismatch",
        "expected_snapshot": str(expected_path),
        "comparison_ignored_fields": ignored_fields,
        "difference": {
            "expected_fixture_sha256": expected.get("fixture_sha256"),
            "observed_fixture_sha256": observed.get("fixture_sha256"),
            "expected_record_count": len(expected.get("records", [])),
            "observed_record_count": len(observed.get("records", [])),
        },
    }


def _usage_snapshot() -> Dict[str, float]:
    own = resource.getrusage(resource.RUSAGE_SELF)
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    max_rss = max(float(own.ru_maxrss), float(children.ru_maxrss))
    if sys.platform == "darwin":
        max_rss /= 1024.0
    return {
        "user_sec": float(own.ru_utime + children.ru_utime),
        "system_sec": float(own.ru_stime + children.ru_stime),
        "max_rss_kb": max_rss,
    }


def run_tier0_case(
    video_path: Path,
    request_ids: Sequence[int],
    output_dir: Path,
    *,
    expected_snapshot: Optional[Path] = None,
    expected_video_sha256: Optional[str] = None,
    update_snapshot: bool = False,
) -> Dict[str, Any]:
    """Run one fixture through separate snapshot and correctness gates."""

    video_path = Path(video_path).resolve()
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    total_started = time.perf_counter()
    usage_before = _usage_snapshot()

    started = time.perf_counter()
    video_sha256 = sha256_file(video_path)
    hash_elapsed = time.perf_counter() - started
    if expected_video_sha256 is not None and video_sha256 != expected_video_sha256:
        raise RuntimeError(
            f"input checksum mismatch for {video_path}: "
            f"expected={expected_video_sha256}, actual={video_sha256}"
        )
    serial_refs, stages = build_serial_oracle(video_path)
    stages["probe.input_sha256"] = hash_elapsed
    meta = probe_video(str(video_path))
    started = time.perf_counter()
    behavior_frames = decode_frames_bgr_ffmpeg(str(video_path), list(request_ids), meta)
    stages["decode.behavior_selected_pixels"] = time.perf_counter() - started
    records = _alignment_records(request_ids, behavior_frames, serial_refs)

    write_started = time.perf_counter()
    behavior_dir = output_dir / "behavior_snapshot"
    oracle_dir = output_dir / "correctness_oracle"
    observed = _snapshot_payload(video_sha256, records)
    _json_dump(behavior_dir / "observed.json", observed)
    if update_snapshot:
        if expected_snapshot is None:
            raise ValueError("update_snapshot requires an explicit expected_snapshot path")
        _json_dump(expected_snapshot, observed)
    behavior = _behavior_result(observed, expected_snapshot)
    _json_dump(behavior_dir / "result.json", behavior)

    oracle = _oracle_result(records)
    _json_dump(oracle_dir / "oracle_result.json", oracle)
    time_base = str(serial_refs[0]["time_base"]) if serial_refs else "unknown"
    _jsonl_dump(
        oracle_dir / "requested_frame_refs.jsonl",
        (_request_ref(int(fid), serial_refs, time_base) for fid in request_ids),
    )
    _jsonl_dump(oracle_dir / "actual_frame_refs.jsonl", records)
    _jsonl_dump(oracle_dir / "frame_alignment.jsonl", records)
    _jsonl_dump(oracle_dir / "serial_pixel_hashes.jsonl", serial_refs)
    stages["write.artifacts"] = time.perf_counter() - write_started

    usage_after = _usage_snapshot()
    total_wall = time.perf_counter() - total_started
    stages["pipeline.total"] = total_wall
    report = {
        "artifact_schema_version": ARTIFACT_SCHEMA_VERSION,
        "stage_sec": stages,
        "resource": {
            "wall_sec": total_wall,
            "user_sec": max(0.0, usage_after["user_sec"] - usage_before["user_sec"]),
            "system_sec": max(0.0, usage_after["system_sec"] - usage_before["system_sec"]),
            "max_rss_kb": usage_after["max_rss_kb"],
            "serial_frames": len(serial_refs),
            "requested_frames": len(request_ids),
        },
    }
    _json_dump(output_dir / "stage_report.json", report)

    summary = {
        "artifact_schema_version": ARTIFACT_SCHEMA_VERSION,
        "video": str(video_path),
        "fixture_sha256": video_sha256,
        "request_frame_ids": [int(x) for x in request_ids],
        "behavior_snapshot": behavior["status"],
        "correctness_oracle": oracle["status"],
        "toolchain": {
            "ffmpeg": _tool_version("ffmpeg"),
            "ffprobe": _tool_version("ffprobe"),
        },
        "artifacts": {
            "behavior_snapshot": "behavior_snapshot/",
            "correctness_oracle": "correctness_oracle/",
            "stage_report": "stage_report.json",
        },
    }
    _json_dump(output_dir / "run_manifest.json", summary)
    return summary


def _case_video_path(manifest_path: Path, case: Dict[str, Any]) -> Path:
    if case.get("path"):
        return Path(str(case["path"])).expanduser().resolve()
    if case.get("file"):
        return (manifest_path.parent / str(case["file"])).resolve()
    raise ValueError(f"case {case.get('name')!r} has neither path nor file")


def _verify_corpus_manifest(manifest_path: Path, manifest: Dict[str, Any]) -> List[str]:
    if "fixture_schema_version" in manifest:
        return verify_fixture_manifest(manifest_path)
    failures: List[str] = []
    if int(manifest.get("corpus_schema_version", -1)) != 1:
        failures.append("unsupported corpus_schema_version")
    cases = manifest.get("cases")
    if not isinstance(cases, list) or not cases:
        return failures + ["corpus cases must be a non-empty list"]
    seen = set()
    for index, case in enumerate(cases):
        if not isinstance(case, dict):
            failures.append(f"case {index}: expected an object")
            continue
        name = str(case.get("name", ""))
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", name):
            failures.append(f"case {index}: invalid name {name!r}")
        elif name in seen:
            failures.append(f"case {index}: duplicate name {name!r}")
        seen.add(name)
        try:
            video_path = _case_video_path(manifest_path, case)
        except ValueError as exc:
            failures.append(str(exc))
            continue
        if not video_path.is_file():
            failures.append(f"{name}: missing video {video_path}")
        request_ids = case.get("request_frame_ids")
        if not isinstance(request_ids, list) or not request_ids:
            failures.append(f"{name}: request_frame_ids must be a non-empty list")
        else:
            try:
                [int(value) for value in request_ids]
            except (TypeError, ValueError):
                failures.append(f"{name}: request_frame_ids must contain integers")
        checksum = case.get("sha256")
        if checksum is not None and not re.fullmatch(r"[0-9a-f]{64}", str(checksum)):
            failures.append(f"{name}: invalid sha256")
    return failures


def run_tier0_suite(
    fixture_manifest: Path,
    output_root: Path,
    golden_root: Path,
    *,
    cases: Optional[Sequence[str]] = None,
    update_snapshots: bool = False,
) -> Dict[str, Any]:
    """Run selected manifest cases and write a compact suite summary."""

    fixture_manifest = Path(fixture_manifest).resolve()
    manifest = json.loads(fixture_manifest.read_text(encoding="utf-8"))
    fixture_failures = _verify_corpus_manifest(fixture_manifest, manifest)
    if fixture_failures:
        raise RuntimeError("invalid fixture corpus: " + "; ".join(fixture_failures))
    selected = set(cases or [])
    results = []
    for case in manifest["cases"]:
        name = str(case["name"])
        if selected and name not in selected:
            continue
        expected = Path(golden_root).resolve() / name / "behavior_snapshot" / "snapshot.json"
        result = run_tier0_case(
            _case_video_path(fixture_manifest, case),
            [int(x) for x in case["request_frame_ids"]],
            Path(output_root).resolve() / name,
            expected_snapshot=expected,
            expected_video_sha256=str(case["sha256"]) if case.get("sha256") else None,
            update_snapshot=update_snapshots,
        )
        result["name"] = name
        results.append(result)
    if selected - {item["name"] for item in results}:
        raise ValueError(f"unknown Tier 0 cases: {sorted(selected - {item['name'] for item in results})}")
    oracle_statuses = [item["correctness_oracle"] for item in results]
    if not results or "fail" in oracle_statuses:
        suite_oracle_status = "fail"
    elif "inconclusive" in oracle_statuses:
        suite_oracle_status = "inconclusive"
    else:
        suite_oracle_status = "pass"
    summary = {
        "artifact_schema_version": ARTIFACT_SCHEMA_VERSION,
        "corpus_manifest": str(fixture_manifest),
        "corpus_kind": "built_in_fixture" if "fixture_schema_version" in manifest else "external",
        "case_count": len(results),
        "behavior_snapshot": (
            "match" if results and all(item["behavior_snapshot"] == "match" for item in results) else "mismatch"
        ),
        "correctness_oracle": suite_oracle_status,
        "cases": results,
    }
    _json_dump(Path(output_root).resolve() / "suite_summary.json", summary)
    return summary
