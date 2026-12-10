#!/usr/bin/env python3
"""Compare H.264 streaming bitcost and presentation identity in isolated processes.

Pixels are diagnostic only. The default baseline uses the candidate build with
one thread; --reference-runtime can select an independently built older reader.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib
import json
from pathlib import Path
import pickle
import subprocess
import sys

import numpy as np

IDENTITY = ("frame_idx", "source_time_s", "actual_pts", "best_effort_timestamp",
            "frame_pts", "pict_type", "width", "height", "codec_name")


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_reader(runtime):
    if runtime:
        sys.path.insert(0, str(Path(runtime).resolve()))
    try:
        return importlib.import_module("cv_reader_fast")
    except ModuleNotFoundError as exc:
        if exc.name != "cv_reader_fast":
            raise
        return importlib.import_module("codec_video_prep.cv_reader_fast")


def compare_records(reference, candidate):
    a, b = reference["bitcost"], candidate["bitcost"]
    if a.dtype != np.float32 or b.dtype != np.float32 or a.ndim != 2 or a.shape != b.shape:
        raise ValueError("invalid or mismatched sub-bitcost grid")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("non-finite sub-bitcost")
    difference = np.abs(a.astype(np.float64) - b.astype(np.float64)) if not np.array_equal(a, b) else None
    return {
        "identity_equal": reference["identity"] == candidate["identity"],
        "grid_metadata_equal": reference["grid_metadata"] == candidate["grid_metadata"],
        "elements": int(a.size),
        "different_elements": int(np.count_nonzero(difference)) if difference is not None else 0,
        "max_abs_error": float(difference.max()) if difference is not None else 0.,
        "abs_error_sum": float(difference.sum()) if difference is not None else 0.,
        "pixel_hash_equal": reference["pixel_sha256"] == candidate["pixel_sha256"],
    }


def worker(args):
    reader = load_reader(args.runtime)
    maps = Path("/proc/self/maps")
    libraries = sorted({line.split()[-1] for line in maps.read_text().splitlines()
                        if "libavcodec.so" in line}) if maps.exists() else []
    output = sys.stdout.buffer
    def emit(value):
        pickle.dump(value, output, protocol=5)
        output.flush()
    emit({"kind": "provenance", "extension": reader.__file__,
          "extension_sha256": sha256(reader.__file__),
          "libraries": {p: sha256(p) for p in libraries}})
    def callback(frame):
        bitcost = frame["bitcost"]
        if bitcost is None:
            raise ValueError("missing bitcost")
        emit({"kind": "frame", "identity": {k: frame[k] for k in IDENTITY},
              "bitcost": bitcost["sub_mb_bit_cost"],
              "grid_metadata": {k: v for k, v in bitcost.items() if not isinstance(v, np.ndarray)},
              "pixel_sha256": hashlib.sha256(frame["pixels"].tobytes()).hexdigest()})
        return True
    kwargs = dict(sample_fps=1000., max_seconds=args.max_seconds, out_w=672,
                  out_h=384, export_bitcost=1, paced=0)
    if not args.legacy:
        kwargs.update(decode_threads=args.worker_threads,
                      decode_mode="slice" if args.worker_threads == 1 else "frame")
    emit({"kind": "eof", "stats": reader.read_video_stream(args.video[0], callback, **kwargs)})


def verify_video(args, video, index):
    directory = Path(args.output_dir)
    prefix = f"video{index:03d}"
    processes, logs = [], []
    settings = [(1, args.reference_runtime or args.runtime, args.reference_legacy)]
    settings += [(n, args.runtime, False) for n in args.threads]
    totals = {n: {"frames": 0, "identity_mismatches": 0, "metadata_mismatches": 0,
                  "different_elements": 0, "elements": 0, "max_abs_error": 0.,
                  "abs_error_sum": 0., "pixel_mismatch_frames": 0} for n in args.threads}
    count, nonzero = 0, 0
    types = {"I": 0, "P": 0, "B": 0}
    source_hash = sha256(video)
    try:
        for n, runtime, legacy in settings:
            command = [sys.executable, str(Path(__file__).resolve()), "--worker", "--video", video,
                       "--worker-threads", str(n), "--max-seconds", str(args.max_seconds)]
            if runtime:
                command += ["--runtime", runtime]
            if legacy:
                command += ["--legacy"]
            log = (directory / f"{prefix}_t{n}.log").open("wb")
            logs.append(log)
            processes.append(subprocess.Popen(command, stdout=subprocess.PIPE, stderr=log))
        provenance = [pickle.load(p.stdout) for p in processes]
        assert all(x["kind"] == "provenance" for x in provenance)
        with gzip.open(directory / f"{prefix}_frames.jsonl.gz", "wt") as trace:
            while True:
                frames = [pickle.load(p.stdout) for p in processes]
                if frames[0]["kind"] == "eof":
                    assert all(f["kind"] == "eof" for f in frames), "extra frames"
                    eof = frames
                    break
                assert all(f["kind"] == "frame" for f in frames), "missing frames"
                reference = frames[0]
                assert reference["identity"]["frame_idx"] == count, "source frames skipped by sampling"
                nonzero += int(np.any(reference["bitcost"]))
                kind = reference["identity"]["pict_type"]
                types[kind] = types.get(kind, 0) + 1
                results = {}
                for n, candidate in zip(args.threads, frames[1:]):
                    result = compare_records(reference, candidate)
                    results[n] = result
                    total = totals[n]
                    total["frames"] += 1
                    total["identity_mismatches"] += int(not result["identity_equal"])
                    total["metadata_mismatches"] += int(not result["grid_metadata_equal"])
                    total["pixel_mismatch_frames"] += int(not result["pixel_hash_equal"])
                    for key in ("different_elements", "elements", "abs_error_sum"):
                        total[key] += result[key]
                    total["max_abs_error"] = max(total["max_abs_error"], result["max_abs_error"])
                trace.write(json.dumps({"identity": reference["identity"], "comparisons": results}) + "\n")
                count += 1
                if count % 1000 == 0:
                    print(json.dumps({"video_index": index, "frames": count}), flush=True)
        assert count > 0, "empty video"
        for (n, _, _), end, process in zip(settings, eof, processes):
            assert process.wait(timeout=30) == 0
            assert end["stats"]["candidate_frames"] == count
            if n > 1:
                assert end["stats"]["active_thread_type"] == 1
                assert end["stats"]["actual_threads"] == n
        assert sha256(video) == source_hash, "source changed during comparison"
        for total in totals.values():
            total["mae"] = total["abs_error_sum"] / total["elements"]
        passed = all(t["identity_mismatches"] == t["metadata_mismatches"] == t["different_elements"] == 0
                     for t in totals.values())
        result = {"status": "PASS_EXACT" if passed else "REVIEW_REQUIRED", "video": video,
                  "source_sha256": source_hash, "frames": count, "frame_types": types,
                  "nonzero_bitcost_frames": nonzero, "max_seconds": args.max_seconds,
                  "comparisons": totals, "provenance": provenance, "eof": eof}
        (directory / f"{prefix}.json").write_text(json.dumps(result, indent=2))
        return result
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()
        for process in processes:
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            process.stdout.close()
        for log in logs:
            log.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", action="append", required=True)
    parser.add_argument("--runtime", help="candidate module directory; default: installed package")
    parser.add_argument("--reference-runtime", help="optional independently built single-thread module directory")
    parser.add_argument("--reference-legacy", action="store_true", help="old reference stream API lacks thread arguments")
    parser.add_argument("--threads", type=int, nargs="+", default=[2, 4, 8])
    parser.add_argument("--max-seconds", type=float, default=0., help="0 means full file")
    parser.add_argument("--output-dir")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--worker-threads", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--legacy", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not np.isfinite(args.max_seconds) or args.max_seconds < 0:
        parser.error("max-seconds must be finite and nonnegative")
    if args.worker:
        worker(args)
        return
    if not args.output_dir or any(n not in range(2, 9) for n in args.threads) or len(set(args.threads)) != len(args.threads):
        parser.error("provide a new output-dir and unique thread counts in 2..8")
    Path(args.output_dir).mkdir(parents=True, exist_ok=False)
    try:
        results = [verify_video(args, str(Path(v).resolve()), i) for i, v in enumerate(args.video)]
        summary = {"status": "PASS_EXACT" if all(r["status"] == "PASS_EXACT" for r in results) else "REVIEW_REQUIRED",
                   "videos": len(results), "reference_frames": sum(r["frames"] for r in results),
                   "compared_frame_pairs": sum(r["frames"] for r in results) * len(args.threads),
                   "threads": args.threads, "pixel_differences_are_diagnostic_only": True,
                   "runner_sha256": sha256(__file__), "results": results}
        (Path(args.output_dir) / "validation.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps({k: v for k, v in summary.items() if k != "results"}), flush=True)
        if summary["status"] != "PASS_EXACT":
            raise SystemExit(2)
    except Exception as exc:
        (Path(args.output_dir) / "FAILED.json").write_text(json.dumps({"status": "FAILED", "error": str(exc)}))
        raise


if __name__ == "__main__":
    main()
