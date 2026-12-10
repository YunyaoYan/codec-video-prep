"""Opt-in tests against a real built extension and existing H.264 video."""
import importlib
import os
from pathlib import Path
import sys

import pytest


@pytest.fixture(scope="module")
def stream():
    runtime, video = os.environ.get("CVR_STREAM_RUNTIME"), os.environ.get("CVR_STREAM_TEST_VIDEO")
    if not runtime or not video:
        pytest.skip("set CVR_STREAM_RUNTIME and CVR_STREAM_TEST_VIDEO for native integration")
    sys.path.insert(0, runtime)
    reader = importlib.import_module("cv_reader_fast")
    assert Path(reader.__file__).resolve().is_relative_to(Path(runtime).resolve())
    return reader, video


@pytest.mark.parametrize("options", [
    {"sample_fps": float("nan")}, {"max_seconds": -1}, {"out_w": 0},
    {"decode_threads": 0}, {"decode_mode": "unknown"},
])
def test_invalid_options(stream, options):
    reader, video = stream
    with pytest.raises(ValueError):
        reader.read_video_stream(video, lambda frame: True, **options)


def test_stop_exception_and_reopen(stream):
    reader, video = stream
    frames = []
    def stop(frame):
        frames.append(frame)
        return len(frames) < 5
    stats = reader.read_video_stream(video, stop, decode_threads=4, decode_mode="frame")
    assert stats["candidate_frames"] == 5
    held = frames[0]["bitcost"]["sub_mb_bit_cost"].copy()
    def fail(frame):
        raise RuntimeError("intentional callback failure")
    with pytest.raises(RuntimeError, match="intentional callback failure"):
        reader.read_video_stream(video, fail, decode_threads=4, decode_mode="frame")
    assert reader.read_video_stream(video, lambda frame: True, max_seconds=1,
                                    decode_threads=4, decode_mode="frame")["candidate_frames"] > 0
    assert (held == frames[0]["bitcost"]["sub_mb_bit_cost"]).all()
