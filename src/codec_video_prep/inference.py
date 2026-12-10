"""Model-independent inference entry point for the three supported strategies."""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields
import json
import hashlib
import importlib.metadata
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

STRATEGIES = ("adaptive_pwindow", "adaptive_rdo", "readiness")


def build_inference_config(
    video: str, out_dir: str, *, strategy: str = "adaptive_pwindow",
    target_canvas: int = 64, num_sampled_frames: int = 512,
    patch: int = 16, block_size: int = 3, max_pixels: int = 313600,
    **options: Any,
):
    """Create an inspectable core config; decoding starts only in prepare_video.

    ``options`` accepts BitcostReadinessConfig fields, except video, out_dir,
    and grouping_mode. The strategy owns grouping_mode to prevent mislabeling.
    """
    from codec_selector.core.config import BitcostReadinessConfig

    if strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy {strategy!r}; choose from {STRATEGIES}")
    for name, value in (("target_canvas", target_canvas), ("num_sampled_frames", num_sampled_frames),
                        ("patch", patch), ("block_size", block_size), ("max_pixels", max_pixels)):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if strategy == "adaptive_pwindow" and target_canvas < 2:
        raise ValueError("adaptive_pwindow requires target_canvas >= 2")
    allowed = {f.name for f in fields(BitcostReadinessConfig)} - {"video", "out_dir", "grouping_mode", "extra"}
    unknown = set(options) - allowed
    if unknown:
        raise TypeError(f"unsupported inference options: {', '.join(sorted(unknown))}")
    if any(isinstance(v, float) and not math.isfinite(v) for v in options.values()):
        raise ValueError("inference options must be finite")
    values = dict(video=str(video), out_dir=str(out_dir), frame_sampling_mode="uniform_count",
                  num_sampled_frames=num_sampled_frames, target_canvas=target_canvas,
                  patch=patch, block_size=block_size, max_pixels=max_pixels,
                  avoid_keyframes=False, bitcost_grid="sub", canvas_format="png",
                  decode_backend="cv_reader_pixels", decode_mode="sequential",
                  parallel_segments=0, threads_per_segment=1, save_reconstruction_payload=False,
                  save_lost_info_report=True)
    if strategy == "adaptive_pwindow":
        values.update(grouping_mode="adaptive_pwindow", pwindow_segments=max(1, target_canvas // 4),
                      pwindow_windows=3, pwindow_min_groups=12, pwindow_max_groups=45,
                      pwindow_fill_canvas=True, pwindow_order="anchor_first",
                      pwindow_anchor_policy="start", pwindow_window_mode="uniform",
                      adaptive_pwindow_min_windows=0, adaptive_pwindow_max_windows=7,
                      adaptive_pwindow_allocation_power=1.0)
    elif strategy == "adaptive_rdo":
        # Matches the deployed fixed-canvas protocol: adaptive anchor proposals,
        # fixed global RDO budget, dense source-time layout.
        values.update(grouping_mode="event_sparse_gop", temporal_pack_order=True,
                      event_rdo_pack=True, event_sparse_dense_pack=True,
                      event_rdo_global_max_canvas=target_canvas, event_rdo_max_canvas_per_group=8,
                      event_rdo_anchor_canvas_count=max(1, target_canvas // 4),
                      event_rdo_temporal_order="strict_gop", event_rdo_layout_order="source_time",
                      event_p_reservoir_enable=True, event_p_reservoir_multiplier=1.0,
                      event_p_reservoir_max_patches=256, event_adaptive_canvas_budget=True,
                      event_canvas_base_count=target_canvas,
                      event_canvas_min_count=max(1, target_canvas // 2),
                      event_canvas_max_count=target_canvas)
    else:
        values.update(grouping_mode="readiness", min_group_frames=32, max_group_frames=64,
                      readiness_sum_threshold_mode="auto", readiness_norm_sum_threshold=2250000.0,
                      temporal_pack_order=True)
    values.update(options)
    if values["canvas_format"] not in {"png", "jpg", "npy"}:
        raise ValueError("canvas_format must be png, jpg, or npy")
    if strategy == "adaptive_rdo" and not (values["event_rdo_pack"] and values["event_sparse_dense_pack"]):
        raise ValueError("adaptive_rdo requires event_rdo_pack and event_sparse_dense_pack")
    return BitcostReadinessConfig(**values)


@dataclass
class InferenceResult:
    """RGB canvas files and aligned source (frame ordinal, patch row, patch col)."""
    out_dir: str
    canvas_files: list[str]
    src_positions: np.ndarray
    frame_ids: np.ndarray
    fps: float
    meta: dict[str, Any]
    strategy: str

    @property
    def images(self) -> list[Image.Image]:
        """Load canvases in manifest order as independent RGB PIL images."""
        result = []
        for name in self.canvas_files:
            path = Path(name)
            if path.suffix == ".npy":
                result.append(Image.fromarray(np.load(path, allow_pickle=False)).convert("RGB"))
            else:
                with Image.open(path) as im:
                    result.append(im.convert("RGB"))
        return result

    @property
    def patch_times_seconds(self) -> np.ndarray:
        """Approximate times from source frame ordinals / average FPS; -1 for padding."""
        if not math.isfinite(self.fps) or self.fps <= 0:
            raise ValueError("valid FPS required to derive frame-ordinal times")
        return np.where(self.src_positions[:, 0] >= 0, self.src_positions[:, 0] / self.fps, -1.0)

    @property
    def timings(self) -> dict[str, Any]:
        return dict(self.meta.get("timing_sec", {}))

    def as_model_payload(self) -> dict[str, Any]:
        """Model-specific adapters must still preserve positions and training time format."""
        return {"images": self.images, "src_positions": self.src_positions,
                "fps": self.fps, "meta": self.meta}


def load_inference_result(out_dir: str) -> InferenceResult:
    """Read only a completed inference output, checking canvas/position geometry."""
    root = Path(out_dir).resolve()
    manifest = json.loads((root / "inference_manifest.json").read_text())
    if manifest.get("status") != "COMPLETE":
        raise RuntimeError("inference output is incomplete; inspect inference_manifest.json")
    meta = json.loads((root / "meta.json").read_text())
    names = meta["canvas_files"]
    if not names:
        raise RuntimeError("inference output contains no canvases")
    paths = []
    for name in names:
        path = (root / name).resolve()
        if path.parent != root or not path.is_file():
            raise RuntimeError(f"invalid or missing canvas: {name}")
        paths.append(str(path))
    positions = np.load(root / "src_patch_position.npy", allow_pickle=False)
    frame_ids = np.load(root / "frame_ids.npy", allow_pickle=False)
    expected = len(names) * int(meta["S_full"])
    if positions.shape != (expected, 3) or positions.dtype.kind not in "iu":
        raise RuntimeError(f"canvas/position mismatch: {positions.shape}, expected {(expected, 3)}")
    hb, wb = map(int, meta["hb_wb"])
    patch = int(meta["patch"])
    for path in paths:
        if Path(path).suffix == ".npy":
            shape = np.load(path, allow_pickle=False, mmap_mode="r").shape
        else:
            with Image.open(path) as im:
                shape = (im.height, im.width, len(im.getbands()))
        if shape != (hb * patch, wb * patch, 3):
            raise RuntimeError(f"unexpected canvas geometry: {path}: {shape}")
    return InferenceResult(str(root), paths, positions, frame_ids, float(meta["fps"]),
                           meta, manifest["strategy"])


def prepare_video(video: str, out_dir: str, *, thread_type: str = "slice",
                  thread_count: int = 1, disable_target_only: bool = False, **kwargs: Any) -> InferenceResult:
    """Preprocess one local video into model-independent canvases and source positions.

    out_dir must be absent or empty. Failed outputs are preserved for diagnosis;
    use a new empty directory to retry. This function does not run a model.
    """
    from codec_selector.core.pipeline import run_bitcost_readiness
    from .api import _configure_native_threads

    config = build_inference_config(video, out_dir, **kwargs)
    source = Path(config.video).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    root = Path(out_dir).expanduser().resolve()
    if root == source.parent or root in source.parents:
        raise ValueError("out_dir must not contain the input video")
    # Atomic exclusive directory creation prevents simultaneous producers.
    if root.exists():
        if not root.is_dir() or any(root.iterdir()):
            raise FileExistsError(f"out_dir must be empty: {root}")
        root.rmdir()
    root.mkdir(parents=True)
    config.video, config.out_dir = str(source), str(root)
    config_payload = asdict(config)
    semantic = {k: v for k, v in config_payload.items() if k not in {"video", "out_dir"}}
    semantic.update(thread_type=thread_type, thread_count=thread_count,
                    disable_target_only=disable_target_only)
    config_hash = hashlib.sha256(json.dumps(semantic, sort_keys=True).encode()).hexdigest()
    try:
        version = importlib.metadata.version("codec-video-prep")
    except importlib.metadata.PackageNotFoundError:
        version = "source-tree"
    manifest = {"api_version": 1, "package_version": version, "config_hash": config_hash,
                "threads": {"type": thread_type, "count": thread_count}, "strategy": kwargs.get("strategy", "adaptive_pwindow"),
                "status": "RUNNING", "config": config_payload}
    manifest_path = root / "inference_manifest.json"
    def save():
        tmp = manifest_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
        tmp.replace(manifest_path)
    save()
    try:
        from .config import PreinferConfig
        if thread_type not in {"slice", "frame", "auto"} or thread_count < 1:
            raise ValueError("invalid thread_type or thread_count")
        _configure_native_threads(PreinferConfig(video=str(source), out_dir=str(root),
                                                thread_type=thread_type, thread_count=thread_count,
                                                disable_target_only=disable_target_only))
        run_bitcost_readiness(config)
        manifest["status"] = "COMPLETE"
        save()
        return load_inference_result(str(root))
    except Exception as exc:
        manifest.update(status="FAILED", error=f"{type(exc).__name__}: {exc}")
        save()
        raise


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description="Prepare codec canvases for model inference")
    parser.add_argument("--video", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--strategy", choices=STRATEGIES, default="adaptive_pwindow")
    parser.add_argument("--target-canvas", type=int, default=64)
    parser.add_argument("--num-sampled-frames", type=int, default=512)
    parser.add_argument("--patch", type=int, default=16)
    parser.add_argument("--block-size", type=int, default=3)
    parser.add_argument("--max-pixels", type=int, default=313600)
    parser.add_argument("--thread-type", choices=("slice", "frame", "auto"), default="slice")
    parser.add_argument("--thread-count", type=int, default=1)
    parser.add_argument("--disable-target-only", action="store_true")
    parser.add_argument("--options-json", type=Path, help="JSON mapping of advanced core options")
    args = vars(parser.parse_args())
    path = args.pop("options_json")
    options = json.loads(path.read_text()) if path else {}
    if not isinstance(options, dict):
        parser.error("--options-json must contain an object")
    duplicate = set(options) & set(args)
    if duplicate:
        parser.error(f"set these options through CLI flags: {sorted(duplicate)}")
    result = prepare_video(**args, **options)
    print(json.dumps({"out_dir": result.out_dir, "strategy": result.strategy,
                      "canvases": len(result.canvas_files), "patches": len(result.src_positions)},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
