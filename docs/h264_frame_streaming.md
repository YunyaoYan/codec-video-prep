# H.264 streaming with frame threading

The reader continuously decodes an existing H.264 bitstream and extracts codec features. The example selects patches for each one-second window and passes the assembled canvases to a consumer. Encoding and model inference are outside this example's scope.

## Implementation

- `ffmpeg_patch/bitcost_only/h264_frame_thread_bitcost.patch` allocates the bitcost buffer before publishing the picture to other frame threads. This fixes missing bitcost in frame-threaded mode.
- `build_pixel_ffmpeg.sh` applies the frame-threading fix after the original bitcost structure patch.
- `native/cv_reader_stream.h` implements `read_video_stream` with the existing pixel and feature exporters. It uses one continuous decode session and provides PTS-based sampling, callbacks, EOF draining, thread settings, and per-stage timing.
- `scripts/demo_h264_streaming.py` builds one anchor and three PWindow canvases per second. It supports optional selection workers, a bounded queue, and consumption in source order.
- `scripts/validate_h264_frame_streaming.py` compares single-threaded and multithreaded results frame by frame in separate processes.

The original collector allocated `H264Picture.bitcost_buf` during macroblock decoding, after some picture references had already been copied with a null buffer. Software frame threading now allocates and initializes the same version-2 layout in `alloc_picture`. The existing CABAC and CAVLC writers share the buffer through the picture's reference counting. Single-threaded and slice decoding continue to use their existing collectors and selected-frame defaults.

Validation covers H.264 with the pixel-capable, bitcost-only FFmpeg build. Full-skip builds, other codecs, exhaustive H.264 profile coverage, damaged bitstreams, and selective collector bitmaps are outside the validated scope.

## Build

Run these commands in a fresh checkout. The build script recreates the build and installation directories in that checkout.

```bash
CVR_BUILD_JOBS=4 bash build_pixel_ffmpeg.sh
python -m pip install -e .
```

Update the FFmpeg libraries and Python extension together. In frame-threaded mode, the extension raises an error if the libraries omit bitcost. Load one matching set of FFmpeg libraries per process. Use a fresh process to verify which libraries are loaded.

## Native API

```python
from codec_video_prep import cv_reader_fast

def consume(frame):
    pts = frame["actual_pts"]
    source_time = frame["source_time_s"]
    bgr = frame["pixels"]
    costs = frame["bitcost"]["sub_mb_bit_cost"]
    # Store or process the owned arrays here.
    return True  # Return False to stop. Exceptions propagate after cleanup.

stats = cv_reader_fast.read_video_stream(
    "input.mp4", consume,
    sample_fps=24.0,
    out_w=672, out_h=384,
    max_seconds=0.0,          # Use 0 to read through EOF.
    export_bitcost=1,
    paced=0,                  # Use 1 to feed packets according to DTS.
    decode_threads=4,         # Accepts 1 through 8.
    decode_mode="frame",     # Defaults to slice mode with one thread.
)
```

- `frame_idx` is the decoded output frame index within the session. `source_time_s` is relative to the first output frame's PTS. `actual_pts`, `frame_pts`, and `best_effort_timestamp` retain their original integer timestamp values.
- `sample_fps` controls which candidates the reader exports. It still decodes the reference frames required by the bitstream. `max_seconds` limits how long the reader exports frames. Decoding remains continuous across windows.
- `pixels` contains BGR data and the bitcost sub-grid uses `float32`. Both arrays own their memory, so they remain valid as decoding continues and after the reader closes.
- Reconstruction uses `skip_loop_filter=AVDISCARD_ALL` in both the single-threaded and multithreaded runs.
- `paced=1` uses each packet's DTS relative to the first packet's DTS. Packets need DTS values to simulate their arrival over time.
- Reported statistics include `actual_threads`, `active_thread_type`, frame and packet counts, and timings such as `probe_s`, `read_s`, `send_s`, `receive_s`, `feature_s`, `pixels_s`, and `callback_s`. Decoder threads can run during callbacks. The send and receive timings measure wall-clock time spent in those calls.

## One-second window demo

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python scripts/demo_h264_streaming.py input.mp4 \
  --threads 4 --fps 24 --max-seconds 30 --paced \
  --selection-workers 1 --output-dir output/stream-demo
```

By default, the demo reports the candidate count, canvas dimensions, and wall-clock time when each window is ready. With `--paced` it also reports the elapsed time from the nominal end of the window to consumption. Provide `--output-dir` with a new directory to save NPZ files containing the canvases, source patch positions, and a mapping from frame IDs to source timestamps. The final partial window can report a negative latency because it closes before its nominal one-second boundary. Exclude it when computing latency for full windows.

Each window produces four 672×384 canvases using patch size 16 and a spatial merge size of 3. A candidate from the next window closes the current one, and EOF flushes the final partial window. `--selection-workers 0` selects patches in the main process. With 1 or 2 workers, the demo queues at most twice the number of workers in windows and delivers results in submission order. Workers return the canvas and position arrays via interprocess copies.

The consumer passed to `stream_windows(..., consume=...)` receives these arrays and can pass them to a model processor or GPU inference service. The demo ends at the consumer and exercises CPU preprocessing only.

## Validate output consistency

```bash
python scripts/validate_h264_frame_streaming.py \
  --video first.mp4 --video second.mp4 \
  --threads 2 4 8 --output-dir output/frame-validation
```

By default, the validator uses the installed reader in single-threaded mode as its reference and decodes every source frame in each video. Use `--max-seconds 6` for a shorter check. To compare with a separately installed older reader, run the following command.

```bash
python scripts/validate_h264_frame_streaming.py \
  --runtime /path/to/new/runtime \
  --reference-runtime /path/to/old/runtime --reference-legacy \
  --video input.mp4 --threads 2 4 8 \
  --output-dir output/old-vs-new
```

Use `--reference-legacy` only when the reference streaming API predates the thread settings. Each runtime directory must contain an importable `cv_reader_fast` extension or `codec_video_prep` package.

The validator compares the sub-grid bitcost arrays and records maximum absolute error, mean absolute error, and the number of differing elements. It checks frame indices, PTS, source times, picture types, dimensions, codec and grid metadata, EOF, and frame count. Pixel hashes are diagnostic only. The bitcost and frame identity checks run independently of pixel differences.

`PASS_EXACT` means that bitcost and frame identity match exactly. Numerical differences produce `REVIEW_REQUIRED` and a nonzero exit code so that the magnitude and timing can be inspected. Missing features, nonfinite values, invalid grids, and decode errors produce `FAILED.json`. The validator reports numerical differences directly to keep frame mismatches visible.

Outputs include results for each video, compressed per-frame traces, and the paths and hashes of the reader extension and loaded libavcodec in the single-threaded and multithreaded processes. On Linux, the validator checks `/proc/self/maps` for the loaded library. On other platforms, verify the loaded library separately. Review the reports for local input and library paths before sharing them.
