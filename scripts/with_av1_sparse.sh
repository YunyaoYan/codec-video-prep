#!/usr/bin/env bash
# Requires the native extension rebuilt from this source, including allow_av1.
# Keep one decoder thread per worker for dataset throughput.
set -euo pipefail
if [ "$#" -eq 0 ]; then
    echo "Usage: $0 <existing adaptive PWindow command and arguments>" >&2
    exit 2
fi
export CV_READER_AV1_SPARSE=1
export CV_READER_AV1_THREAD_COUNT="${CV_READER_AV1_THREAD_COUNT:-1}"
# OpenCV may load the system libdav1d.so.7 before the native reader is imported.
# Pin the bundled ABI-compatible patched library before starting Python.
av1_lib_dir="${CV_READER_AV1_LIB_DIR:-}"
if [ -z "$av1_lib_dir" ]; then
    av1_lib_dir="$("${CV_READER_PYTHON:-python3}" -c '
import importlib.util
from pathlib import Path
spec = importlib.util.find_spec("codec_video_prep")
if spec is None or spec.origin is None:
    raise SystemExit("codec_video_prep is not installed in this Python environment")
print(Path(spec.origin).resolve().parent / "libs")
')"
fi
if [ ! -f "$av1_lib_dir/libdav1d.so.7" ]; then
    echo "Patched AV1 library not found: $av1_lib_dir/libdav1d.so.7" >&2
    echo "Set CV_READER_AV1_LIB_DIR to the validated AV1 build's library directory." >&2
    exit 2
fi
export LD_LIBRARY_PATH="$av1_lib_dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
"${CV_READER_PYTHON:-python3}" -c '
from codec_video_prep import cv_reader_fast
cv_reader_fast.read_video_fast_selected_segment_pts("", [], [], None, allow_av1=1)
'
exec "$@"
