# codec-video-prep — portable build (0.3.0+portable.1)

This branch makes codec-video-prep build and run on **macOS (arm64, x86_64)** and **Linux (x86_64, aarch64)** for CPython 3.10–3.13. It also lets the package share one environment with PyTorch / vLLM (NumPy 2).

Upstream: https://github.com/YunyaoYan/codec-video-prep. The request for the 0.3.0 source is tracked in https://github.com/YunyaoYan/codec-video-prep/issues/6.

## Why a separate branch

The public GitHub source stops at 0.2.5. The 0.3.0 wheels on TestPyPI (`manylinux x86_64`, cp310/cp311 only) are newer in two ways:

- **More Python modules:** among them the `rdo` event canvas packer that onevision-streaming's codec mode imports.
- **More native API:** `read_video_stream`, `read_video_fast_selected_segment_pts`, and `export_mv` / `bitcost_grid` on the existing readers.

The 0.3.0 C++ source is not published.

This branch therefore:

1. **Takes the pure-Python sources of the 0.3.0 wheel unchanged.** `codec_selector/`, `src/codec_video_prep/` and `src/compressed_video_preinfer/` are platform independent and declared MIT in the wheel metadata.
2. **Reimplements the missing native API in `native/cv_reader_fast.cpp`.** The contracts come from the 0.3.0 docstrings and from how its Python callers and `ov_streaming.codec` use the results:
   - `read_video_stream(path, callback, sample_fps=24, out_w=672, out_h=384, max_seconds=0, export_bitcost=1, paced=0, decode_threads=1, decode_mode="slice")`
     - H.264 only.
     - Calls `callback(record)` with `frame_idx`, `source_time_s`, `pixels` (BGR), `bitcost`, `pict_type` and timestamps.
     - A falsy return stops decoding.
     - Returns stats including `last_decoded_time_s`.
   - `read_video_fast_selected_segment_pts(path, frame_ids, target_pts, seek_ts, ...)`
     - Strict H.264 join by presentation timestamp: exactly one item per target, with no substitution.
     - `seek_ts` is the safe IDR packet timestamp, or `None` to decode from the start.
   - `export_mv=1` adds `motion_vectors` = `{"motion_vectors": int32[N, 8], ...}` with columns `src_x, src_y, dst_x, dst_y, motion_x, motion_y, width, height`.
   - `bitcost_grid` (`all` / `sub` / `mb` / `ctu`) limits which bitcost arrays are returned. A grid the codec does not have returns all of them.
   - Every frame dict carries `actual_pts`, `frame_pts`, `best_effort_timestamp` and `pkt_dts`.
   - The positional argument order follows the 0.3.0 docstrings.
3. **Fixes a bitcost bug from the public source.** In 0.2.5, the target-only bitcost pruning matched targets against the decoder's output counter with a tolerance of 1. With B-frames, reference frames lag their display index by more than that, so selected P frames came back with `bitcost=None`. The official 0.3.0 binary does not have this problem. The window is now widened by the stream's reorder depth, and `tests/test_native_reader.py` checks that pruned and unpruned decodes give identical bitcost for every requested frame.

**Verified against the official binary.** On Linux x86_64, the official 0.3.0 wheel (cp311, NumPy 1.26) and this build (cp310, NumPy 2.2) decoded the same 1080p H.264 clip. For 86 selected frames, `read_video_fast_selected` returned identical picture types, `mb`/`sub` bitcost and BGR pixels. `read_video_stream` returned 91/91 records with identical `frame_idx`, `source_time_s`, bitcost, pixels and field names. The stats use the same field names as the official binary.

When upstream publishes the 0.3.0 source, the plan is to rebase the build and packaging changes onto it and drop the reimplementations.

## Build changes

- `scripts/build_ffmpeg.sh` is one FFmpeg build for macOS and Linux. It uses the same `bitcost_only` patch set with a minimal component list:
  - decoders: H.264, HEVC, VP9 and MPEG-2 (MPEG-2 pulls in the helpers H.264 motion-vector export needs);
  - demuxers: mov, matroska, raw H.264/HEVC and MPEG-TS;
  - protocols: `file` and `pipe`, for live stdin input.

  On macOS the dylibs get `@rpath` install names. Only the SONAME-named library is copied, so each library is stored once per wheel.
- `ffmpeg_patch/portable/x86-mathops-binutils-2.41.patch` backports an FFmpeg fix. Without it, FFmpeg 5.1 fails to assemble on x86 with binutils ≥ 2.41 (manylinux_2_28 and current distros).
- `setup.py` gets a darwin branch: `-Wl,-rpath,@loader_path/libs` instead of the GNU ld flags, and `.dylib` package data.
- The build uses NumPy ≥ 2. The extension then also runs on NumPy 1.x, so the `numpy<2` and `opencv-python-headless<4.12` pins are gone.
- Packaging metadata now lives only in `pyproject.toml`. The license expression is `MIT AND LGPL-2.1-or-later`; the bundled FFmpeg notice is in `LICENSES/`.
  - The upstream repository has no license file. Its wheels declare MIT, but no MIT text with a copyright line is shipped here.
- `doctor` accepts `.dylib` libraries and checks that all five native functions are present.

## Building

| Target | Command | Output |
|---|---|---|
| macOS (host arch) | `bash scripts/build_macos_wheels.sh` (needs Xcode CLT and uv) | `wheelhouse/macos-<arch>/` |
| Linux x86_64 | `bash scripts/build_linux_wheels.sh x86_64` (Docker) | `wheelhouse/linux-x86_64/` |
| Linux aarch64 | `bash scripts/build_linux_wheels.sh aarch64` (Docker) | `wheelhouse/linux-aarch64/` |

`.github/workflows/build-portable-wheels.yml` builds and tests all four targets. On a `v*` tag it attaches the wheels to a GitHub release.

## Runtime requirements

- `ffprobe` on `PATH`. Both the Python pipeline and onevision-streaming call it, so install the system `ffmpeg` package.
- Windows is not supported yet: the patched FFmpeg needs an MSYS2/MinGW build.

## Tests

```bash
pip install pytest && pytest tests
```

The tests generate a short H.264 clip with B-frames using the system `ffmpeg`, and are skipped without it.
