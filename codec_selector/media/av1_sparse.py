"""Opt-in AV1 MP4 packet-PTS sparse decode, with a sequential fallback.

Only streams with one monotonically ordered presentation sample per MP4 sample
are accepted. No FPS rounding or nearest-frame substitution is used. The index
is built from packets, never by decoding frames. Output is joined by exact PTS.
"""
from __future__ import annotations

import bisect
import json
import subprocess
import tempfile
import time
from collections import Counter


def _packet_lines(path):
    # Stream metadata: materializing/splitting all ffprobe output can add hundreds
    # of MB to each worker on multi-hour inputs.
    with tempfile.TemporaryFile(mode="w+") as errors:
        process = subprocess.Popen([
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_packets", "-show_entries", "packet=pts,dts,flags",
            "-of", "compact=p=0:nk=0", path,
        ], stdout=subprocess.PIPE, stderr=errors, text=True)
        try:
            yield from process.stdout
            if process.wait() != 0:
                errors.seek(0)
                raise RuntimeError("AV1 packet probe failed: " + errors.read(2048))
        finally:
            process.stdout.close()
            if process.poll() is None:
                process.terminate()
            process.wait()


def packet_index(path: str) -> tuple[list[int], list[int]]:
    probe = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=codec_name,nb_frames:format=format_name",
        "-of", "json", path,
    ], text=True))
    stream = probe["streams"][0]
    if stream["codec_name"] != "av1" or "mov" not in probe["format"]["format_name"]:
        raise ValueError("AV1 sparse requires an indexed MP4/MOV input")
    count = int(stream["nb_frames"])
    pts, keys = [], []
    for line in _packet_lines(path):
        row = dict(part.split("=", 1) for part in line.split("|") if "=" in part)
        timestamp = int(row["pts"])
        if timestamp != int(row["dts"]) or (pts and timestamp <= pts[-1]):
            raise ValueError("AV1 sparse requires ordered unique PTS equal to DTS")
        if "D" in row["flags"] or "C" in row["flags"]:
            raise ValueError("discard/corrupt packet is not eligible for sparse decode")
        if "K" in row["flags"]:
            keys.append(len(pts))
        pts.append(timestamp)
    if len(pts) != count or not keys or keys[0] != 0:
        raise ValueError("incomplete AV1 presentation index or missing initial keyframe")
    return pts, keys


def plan_spans(frame_ids, pts, keys, seek_overhead=64):
    ids = sorted(set(frame_ids))
    if not ids or ids[0] < 0 or ids[-1] >= len(pts):
        raise ValueError("AV1 frame IDs outside the packet presentation index")
    spans = []
    for fid in ids:
        key = keys[bisect.bisect_right(keys, fid) - 1]
        if spans and key <= spans[-1][1] + seek_overhead:
            spans[-1][1] = fid
            spans[-1][2].append(fid)
        else:
            spans.append([key, fid, [fid]])
    return spans


def read_av1_selected(path, frame_ids, *, reader, **kwargs):
    """Return (items, diagnostics); retry the whole request on any sparse failure."""
    ids = [int(fid) for fid in frame_ids]
    diagnostic = {"backend": "av1_packet_pts", "selected_mode": "sequential",
                  "substitution_count": 0, "fallback_used": False}
    if not ids:
        return [], diagnostic
    start = time.perf_counter()
    indexed = {}
    try:
        pts, keys = packet_index(str(path))
        spans = plan_spans(ids, pts, keys)
        diagnostic["index_seconds"] = time.perf_counter() - start
        work = sum(end - begin + 1 + 64 for begin, end, _ in spans)
        diagnostic.update(span_count=len(spans), estimated_frames=work,
                          sequential_frames=max(ids) + 1)
        if work >= 0.8 * (max(ids) + 1):
            diagnostic["fallback_reason"] = "insufficient_skipped_decode_work"
        else:
            counts = Counter(ids)
            for begin, _, targets in spans:
                batch = reader.read_video_fast_selected_segment_pts(
                    str(path), targets, [pts[fid] for fid in targets], pts[begin],
                    allow_av1=1, **kwargs)
                if [item["frame_idx"] for item in batch] != targets:
                    raise ValueError("AV1 sparse target multiplicity/order mismatch")
                for item in batch:
                    fid = item["frame_idx"]
                    if item.get("actual_pts") != pts[fid]:
                        raise ValueError("AV1 sparse actual PTS mismatch")
                    if kwargs.get("export_bitcost"):
                        grid = kwargs.get("bitcost_grid", "all")
                        required = "ctu_bit_cost" if grid == "ctu" else "sub_mb_bit_cost"
                        if required not in (item.get("bitcost") or {}):
                            raise ValueError("AV1 sparse missing requested bitcost grid")
                    indexed[fid] = item
            diagnostic["selected_mode"] = "sparse"
            diagnostic["identity_contract"] = "packet_presentation_ordinal+exact_pts"
            return [indexed[fid] for fid in sorted(counts) for _ in range(counts[fid])], diagnostic
    except (OSError, ValueError, KeyError, IndexError, TypeError, RuntimeError, AttributeError,
            subprocess.SubprocessError) as exc:
        diagnostic.update(fallback_used=True, fallback_reason=str(exc))
    indexed.clear()  # Do not retain partial pixel/map arrays during a full retry.
    return reader.read_video_fast_selected(str(path), ids, **kwargs), diagnostic
