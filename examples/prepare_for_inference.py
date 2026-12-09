"""python prepare_for_inference.py VIDEO OUT_DIR --strategy adaptive_pwindow"""
import argparse
from codec_video_prep import prepare_video

parser = argparse.ArgumentParser()
parser.add_argument("video")
parser.add_argument("out_dir")
parser.add_argument("--strategy", default="adaptive_pwindow",
                    choices=("adaptive_pwindow", "adaptive_rdo", "readiness"))
args = parser.parse_args()
result = prepare_video(args.video, args.out_dir, strategy=args.strategy,
                       target_canvas=64, num_sampled_frames=512,
                       patch=16, block_size=3, max_pixels=313600)
# Pass this payload to the inference framework's model-specific input builder.
# Keep positions and training-compatible timestamp serialization together.
payload = result.as_model_payload()
print({"strategy": result.strategy, "images": len(payload["images"]),
       "positions": payload["src_positions"].shape, "fps": payload["fps"]})
