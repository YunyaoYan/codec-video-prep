"""Installation diagnostics for codec-video-prep."""

from __future__ import annotations

import importlib
import os
import shutil
from pathlib import Path

from .config import PreinferConfig
from typing import Dict, List, Tuple


def check() -> List[Tuple[str, bool, str]]:
    rows: List[Tuple[str, bool, str]] = []
    ffprobe = shutil.which("ffprobe")
    rows.append(("ffprobe executable", ffprobe is not None, ffprobe or "install system ffmpeg"))
    try:
        importlib.import_module("codec_video_prep.cv_reader_fast")
        rows.append(("cv_reader_fast import", True, "OK"))
    except Exception as exc:
        rows.append(("cv_reader_fast import", False, str(exc)))

    libs_dir = Path(__file__).resolve().parent / "libs"
    libs = [p for pat in ("libav*.so*", "libsw*.so*", "libav*.dylib", "libsw*.dylib") for p in libs_dir.glob(pat)]
    rows.append(("bundled FFmpeg libs", bool(libs), f"{len(libs)} found" if libs else "missing"))
    try:
        reader = importlib.import_module("codec_video_prep.cv_reader_fast")
        api = (
            "read_video_fast",
            "read_video_fast_selected",
            "read_video_fast_selected_segment",
            "read_video_fast_selected_segment_pts",
            "read_video_stream",
        )
        missing = [name for name in api if not callable(getattr(reader, name, None))]
        rows.append(("native reader API", not missing, "complete" if not missing else "missing " + ", ".join(missing)))
    except Exception as exc:
        rows.append(("native reader API", False, str(exc)))

    cfg = PreinferConfig(video="", out_dir="")
    rows.append(("thread_type", cfg.thread_type in {"auto", "slice", "frame"}, cfg.thread_type))
    rows.append(("thread_count", cfg.thread_count == 1, str(cfg.thread_count)))
    target_only = os.environ.get("CVR_DISABLE_TARGET_ONLY", "default disabled under frame threading")
    rows.append(("frame-thread target-only policy", True, target_only))
    return rows


def main() -> None:
    failed = False
    for name, ok, detail in check():
        failed = failed or not ok
        print(f"{name}: {'OK' if ok else 'FAIL'} ({detail})")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
