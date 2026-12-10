#!/usr/bin/env python3
"""H.264 stream -> one-second windows -> PWindow canvases, CPU only.

The consumer receives actual canvas/position arrays. No model or encoding is
involved. --selection-workers overlaps window processing using a bounded queue.
"""
from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import math
import multiprocessing as mp
from pathlib import Path
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from codec_selector.core.config import BitcostReadinessConfig
from codec_selector.plugins.scorers.bitcost import bitcost_items_to_score_maps
from codec_selector.strategies.pwindow import PWindowStrategy, materialize_pwindow_plan
from validate_h264_frame_streaming import load_reader


def prepare_window(records, window, video):
    cv2.setNumThreads(1)
    ids = [int(record["frame_idx"]) for record in records]
    cfg = BitcostReadinessConfig(
        video=video, out_dir="unused", grouping_mode="pwindow", patch=16,
        block_size=3, target_canvas=4, pwindow_segments=1, pwindow_windows=3,
        pwindow_anchor_policy="start", pwindow_order="time_order",
        pwindow_max_groups=45, pwindow_fill_canvas=True,
        pwindow_compress_filler_timestamps=False,
    )
    maps = bitcost_items_to_score_maps(
        [record["bitcost"] for record in records], 384, 672, "sub", 99, True, "h264")
    plan = PWindowStrategy().build_plan(ids, maps, cfg, 24, 42)
    _, _, canvases, _, positions = materialize_pwindow_plan(
        plan, ids, [record["pixels"] for record in records], 16, 3, 24, 42)
    return {"window": window, "canvases": canvases, "positions": positions,
            "frame_ids": ids, "source_times_s": [r["source_time_s"] for r in records]}


def stream_windows(reader, video, consume, *, threads=4, fps=24., seconds=0.,
                   paced=False, selection_workers=0):
    """Call consume(window) in source order; at most 2*workers futures queued."""
    pool = ProcessPoolExecutor(max_workers=selection_workers, mp_context=mp.get_context("spawn")) if selection_workers else None
    pending = deque()
    records, current = [], None
    def collect():
        consume(pending.popleft().result())
    def close_window():
        nonlocal records
        if not records:
            return
        if pool:
            if len(pending) >= 2 * selection_workers:
                collect()
            pending.append(pool.submit(prepare_window, records, current, video))
        else:
            consume(prepare_window(records, current, video))
        records = []
    def callback(record):
        nonlocal current
        window = math.floor(record["source_time_s"] + 1e-9)
        if current is not None and window != current:
            close_window()
        current = window
        records.append(record)
        return True
    try:
        stats = reader.read_video_stream(
            video, callback, sample_fps=fps, out_w=672, out_h=384,
            max_seconds=seconds, export_bitcost=1, paced=int(paced),
            decode_threads=threads, decode_mode="slice" if threads == 1 else "frame")
        close_window()
        while pending:
            collect()
        return stats
    finally:
        if pool:
            pool.shutdown(wait=True, cancel_futures=True)


def main():
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video")
    parser.add_argument("--runtime", help="module directory, or use the installed package")
    parser.add_argument("--threads", type=int, choices=range(1, 9), default=4)
    parser.add_argument("--fps", type=float, default=24.)
    parser.add_argument("--max-seconds", type=float, default=0.)
    parser.add_argument("--paced", action="store_true", help="feed packets according to DTS")
    parser.add_argument("--selection-workers", type=int, choices=[0, 1, 2], default=0)
    parser.add_argument("--output-dir", help="optionally save per-window canvases and patch positions")
    args = parser.parse_args()
    reader = load_reader(args.runtime)
    cv2.setNumThreads(1)
    if args.output_dir:
        Path(args.output_dir).mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    def consume(window):
        ready = time.perf_counter() - start
        if args.output_dir:
            np.savez(Path(args.output_dir) / f"window_{window['window']:06d}.npz",
                     canvases=np.stack(window["canvases"]), positions=np.stack(window["positions"]),
                     frame_ids=window["frame_ids"], source_times_s=window["source_times_s"])
        row = {"window": window["window"], "candidates": len(window["frame_ids"]),
               "canvas_shapes": [list(x.shape) for x in window["canvases"]], "ready_wall_s": ready}
        if args.paced:
            row["window_end_to_consumer_ms"] = (ready - window["window"] - 1) * 1000
        print(json.dumps(row), flush=True)
    stats = stream_windows(reader, args.video, consume, threads=args.threads, fps=args.fps,
                           seconds=args.max_seconds, paced=args.paced,
                           selection_workers=args.selection_workers)
    print(json.dumps({"native_stats": stats, "model": "NOT_RUN"}), flush=True)


if __name__ == "__main__":
    main()
