# Inference integration guide

`codec-video-prep` converts a local video into RGB canvases and their source patch positions. The Python API supports `adaptive_pwindow`, `adaptive_rdo`, and `readiness`. Pass its output to the input builder for your model checkpoint. The package covers video preprocessing.

## Install

The validated wheels target Linux x86_64 and CPython 3.10 or 3.11. Use the `cp310` wheel for Python 3.10 and the `cp311` wheel for Python 3.11. The wheel bundles the native extension and patched FFmpeg shared libraries. Builds with AV1 support also include dav1d.

Run these commands in the directory containing the wheel. To use Python 3.11, change the interpreter and wheel tag to match.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
# Match exactly one wheel for the current interpreter.
python -m pip install ./codec_video_prep-0.3.1-cp310-cp310-*.whl
codec-video-prep-doctor
```

Install system FFmpeg so that `ffprobe` is available for reading video metadata. On Ubuntu and Debian, run `sudo apt-get install ffmpeg`. On other systems, use the system package manager. The wheel's patched libraries perform bitcost decoding. The package requires NumPy `>=1.23,<2`. If the inference service uses NumPy 2, run preprocessing in a separate environment.

Use an existing 0.3.1 wheel or [build it from source](../README.md#build-from-source). [TestPyPI](https://test.pypi.org/project/codec-video-prep/0.3.0/) provides the 0.3.0 wheels. For an offline installation, download the Python dependencies in advance and install with `--no-index --find-links`.

## Quickstart

```python
from codec_video_prep import prepare_video

result = prepare_video(
    video="demo.mp4",
    out_dir="prepared/demo_adaptive_pwindow",
    strategy="adaptive_pwindow",
    target_canvas=64,
    num_sampled_frames=512,
    patch=16,
    block_size=3,
    max_pixels=313600,
)

images = result.images                 # RGB PIL images in output order
src_positions = result.src_positions   # int32 array of shape (total_patches, 3)
payload = result.as_model_payload()    # images, src_positions, fps, and meta
print(len(images), src_positions.shape, result.timings)
```

Use a new or empty `out_dir` for each video, strategy, and budget. If preprocessing fails, files written so far are kept and `inference_manifest.json` records `FAILED`. Fix the cause and retry with a new directory. To reuse a completed output, load it explicitly with `load_inference_result()`.

The CLI provides the same entry point.

```bash
codec-video-prep-infer \
  --video demo.mp4 \
  --out-dir prepared/demo_adaptive_pwindow \
  --strategy adaptive_pwindow \
  --target-canvas 64 \
  --num-sampled-frames 512 \
  --patch 16 --block-size 3 --max-pixels 313600
```

`python -m codec_video_prep.inference` accepts the same arguments. The `codec-video-prep` and `cv-preinfer` commands and the earlier Python API are also available.

## Choose a strategy

| Strategy | How it works | Canvas budget |
| --- | --- | --- |
| `adaptive_pwindow` | Keeps one full-frame anchor per segment and distributes PWindow canvases across segments according to bitcost energy. | The default budget of 64 uses 16 segments and 48 PWindow canvases. Each segment receives 0 to 7 PWindow canvases by default, within a feasible global budget. |
| `adaptive_rdo` | Forms event sparse GOP candidates, applies RDO selection, and packs dense canvases in source-time order. It uses adaptive anchor proposals. | `target_canvas` sets the global RDO cap. The output count can be lower. |
| `readiness` | Groups frames by content using an automatic threshold, typically with 32 to 64 sampled frames per group, and packs patches in source-time order. | By default, the threshold, group count, and canvases per group determine the actual count independently of `target_canvas`. |

To switch strategies, change the strategy and output directory.

```python
rdo = prepare_video("demo.mp4", "prepared/demo_rdo",
                    strategy="adaptive_rdo")
ready = prepare_video("demo.mp4", "prepared/demo_readiness",
                      strategy="readiness")
```

The defaults reproduce the documented configuration with 512 candidate frames, a 64-canvas target, patch size 16, 3×3 patch blocks, and a 313600-pixel budget. For an existing checkpoint, use the sampling, geometry, strategy, and timestamp convention it was trained with. Short videos or limited candidates can yield fewer canvases, so use the actual output count.

## Integrate with model inference

Run codec preprocessing before building the model inputs. Pass the checkpoint's existing codec input builder as `make_model_inputs`.

```python
from codec_video_prep import prepare_video


def infer_video(video, output_dir, question, *, model, make_model_inputs,
                strategy="adaptive_pwindow"):
    prepared = prepare_video(video, output_dir, strategy=strategy,
                             target_canvas=64, num_sampled_frames=512,
                             patch=16, block_size=3, max_pixels=313600)
    model_inputs = make_model_inputs(
        question=question,
        images=prepared.images,
        src_positions=prepared.src_positions,
        fps=prepared.fps,
        meta=prepared.meta,
    )
    return model.generate(**model_inputs)
```

Patches in a single canvas can come from different source frames. Pass the canvases and their source positions together so the input builder can produce position encodings, timestamp text, and visual placeholders according to the checkpoint's training protocol. Derive source times from the source frame data.

The package includes `prepare_llava_onevision_inputs` for earlier LLaVA-OneVision checkpoints that use per-segment timestamp text and a `patch_positions` input.

```python
from codec_video_prep.integrations.llava_onevision import prepare_llava_onevision_inputs

# Build text with the checkpoint's chat template and include visual placeholders.
inputs = prepare_llava_onevision_inputs(
    processor=processor,
    text=text,
    codec_result=result.as_model_payload(),
    max_pixels=313600,
    spatial_merge_size=2,
    timestamp_decimals=1,
)
# Move inputs to the model device using the framework, then call model.generate(**inputs).
```

The helper uses per-segment `<seconds>` text. For OV2.1 or OV2.5 checkpoints trained with a different convention, such as H0 point or range timestamps, use the checkpoint's existing serializer. Match the processor's patch size and spatial merge to the canvas grid. If position lengths differ, check the geometry and serialization protocol before passing the inputs to the model.

## Results and output files

| Field | Value |
| --- | --- |
| `images` | RGB PIL images in manifest order. Each access reloads them from disk. |
| `canvas_files` | Absolute paths to canvas files for deferred loading. |
| `src_positions` | Rows of `(zero-based source frame index, source patch row, source patch column)` in canvas raster order. |
| `frame_ids` | Zero-based indices of the sampled source frames. |
| `fps` | Average frame rate reported by the video probe. |
| `patch_times_seconds` | Source frame index divided by FPS, with `-1` for invalid positions. Variable-frame-rate video needs actual PTS for precise timing. |
| `meta` | Contents of `meta.json`, including grouping, canvas geometry, decoding, and timing. |
| `timings` | Elapsed time for each stage, in seconds. |

The default output contains `inference_manifest.json`, `meta.json`, `canvas_*.png`, `src_patch_position.npy`, and `frame_ids.npy`. RDO also writes sidecar files for events and selected units. The default PNG format preserves pixels. Set `canvas_format="npy"` for RGB `uint8` arrays or `canvas_format="jpg"` to match a JPEG cache.

Move the entire output directory together and load it from its new location.

```python
from codec_video_prep import load_inference_result
result = load_inference_result("prepared/demo_adaptive_pwindow")
```

The loader checks the completion marker, the presence of files, image dimensions, and the length of the position array. It loads the saved files directly.

## Adjust parameters

Pass these options to `prepare_video()`.

| Parameter | Default | Meaning |
| --- | --- | --- |
| `target_canvas` | 64 | Canvas budget. See the strategy table for how each strategy applies it. |
| `num_sampled_frames` | 512 | Number of candidates sampled by `uniform_count`. |
| `patch` | 16 | Patch side length. Match the model. |
| `block_size` | 3 | Patch-block side length. A value of 3 means a 3×3 block. |
| `max_pixels` | 313600 | Pixel budget for preprocessing. The final canvas dimensions depend on grid alignment. |
| `thread_type`, `thread_count` | `slice`, 1 | Thread settings for the native reader. |
| `canvas_format` | `png` | `png`, `jpg`, or `npy`. |
| `pwindow_window_mode` | `uniform` | Window placement within each segment. Set to `energy` to follow bitcost energy within the segment. Allocation across segments is a separate setting. |
| `adaptive_pwindow_min_windows`, `adaptive_pwindow_max_windows` | 0, 7 | Lower and upper limits on PWindow canvases per segment. |
| `adaptive_pwindow_allocation_power` | 1.0 | Exponent used to allocate windows across segments by energy. |
| `readiness_sum_threshold_mode` | `auto` for the Readiness preset | Threshold mode for content-based grouping. |

Advanced options use the `BitcostReadinessConfig` field names. An unknown option raises an error. To inspect the complete configuration before decoding, call `build_inference_config()`.

```python
from dataclasses import asdict
from codec_video_prep import build_inference_config

cfg = build_inference_config("demo.mp4", "prepared/inspect",
                             strategy="adaptive_rdo")
print(asdict(cfg))
```

The CLI accepts advanced options from `--options-json options.json`, for example `{"canvas_format": "npy", "pwindow_window_mode": "energy"}`. Select the algorithm with `--strategy`, which sets the corresponding `grouping_mode`. Use a new output directory after changing parameters. Native thread settings use process-wide environment variables. Use the same settings across threads in a service, or separate processes for different settings.

## Video support and troubleshooting

The AV1-enabled wheel supports bitcost extraction for H.264, HEVC, VP9, and AV1. Check the actual codec before processing. Container extensions such as `.mp4`, `.mkv`, and `.ts` can contain other codecs, including MPEG-2.

```bash
ffprobe -v error -select_streams v:0 -show_entries stream=codec_name \
  -of default=noprint_wrappers=1 demo.mp4
```

The default decode path is sequential. Adaptive budget allocation and sparse decoding are independent options. The AV1 sparse environment switch and parallel segment decoding require explicit opt-in. Whole-video sampling and cross-segment budget allocation require candidates from the complete file, so use this API for offline preprocessing.

| Problem | What to check |
| --- | --- |
| `not a supported wheel` | Match the wheel tag to the Python ABI and Linux x86_64 platform. |
| `ffprobe` is missing | Install system FFmpeg and put `ffprobe` on `PATH`. |
| Native import fails or a shared library is missing | Install the matching wheel in a clean environment and run `codec-video-prep-doctor`. Use the patched libraries bundled with the wheel. |
| Bitcost is missing or the codec is unsupported | Check the actual stream codec and keep the failed output directory for diagnosis. Treat missing bitcost as an error. |
| `out_dir must be empty` | Use a new output directory or load a completed run with `load_inference_result()`. |
| GPU memory or context budget is exhausted | Lower the canvas and pixel budgets, then measure visual and text tokens together with the actual processor. |

Preprocessing runs on the CPU. You can run it in a separate CPU process and pass the saved output to a GPU inference process.
