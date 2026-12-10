"""setuptools configuration for codec-video-prep.

This file handles the C++ extension build and FFmpeg library bundling.
PEP 517 metadata is defined in pyproject.toml.
"""

from pathlib import Path

import numpy
from setuptools import Extension, find_packages, setup

ROOT = Path(__file__).parent
ffmpeg_root = ROOT / "build_ffmpeg_install"
dav1d_root = ROOT / "build_dav1d_install"

extra_link_args = [
    "-Wl,--no-as-needed",
    str(ffmpeg_root / "lib" / "libavformat.so"),
    str(ffmpeg_root / "lib" / "libavcodec.so"),
    str(ffmpeg_root / "lib" / "libswscale.so"),
    str(ffmpeg_root / "lib" / "libswresample.so"),
    str(ffmpeg_root / "lib" / "libavutil.so"),
    "-Wl,--as-needed",
    "-Wl,-rpath,$ORIGIN/libs",
    "-Wl,-Bsymbolic",
]

dav1d_shared = dav1d_root / "lib" / "libdav1d.so"
if dav1d_shared.exists():
    # Keep libdav1d as a direct dependency so the extension's $ORIGIN/libs
    # runtime path also resolves the bundled AV1 decoder library.
    extra_link_args.insert(2, str(dav1d_shared))

ext = Extension(
    "codec_video_prep.cv_reader_fast",
    sources=["native/cv_reader_fast.cpp"],
    depends=["native/cv_reader_stream.h"],
    include_dirs=[
        str(ffmpeg_root / "include"),
        numpy.get_include(),
    ],
    library_dirs=[],
    libraries=[],
    language="c++",
    extra_compile_args=["-std=c++11", "-O3"],
    extra_link_args=extra_link_args,
)

# Packages from src/ (codec_video_prep, compressed_video_preinfer)
src_packages = find_packages("src")

# codec_selector is still part of the runtime pipeline used by codec_video_prep.api.
root_packages = find_packages(".", include=["codec_selector", "codec_selector.*"])

packages = src_packages + root_packages

package_dir = {
    "codec_video_prep": "src/codec_video_prep",
    "compressed_video_preinfer": "src/compressed_video_preinfer",
}

setup(
    name="codec-video-prep",
    version="0.3.1",
    description="Codec-aware video preprocessing for training and inference",
    python_requires=">=3.10",
    install_requires=[
        "numpy>=1.23,<2.0",
        "opencv-python-headless<4.12",
        "Pillow",
        "PyYAML>=6.0,<7.0",
    ],
    entry_points={
        "console_scripts": [
            "codec-video-prep-infer=codec_video_prep.inference:main",
            "codec-video-prep=codec_video_prep.cli:main",
            "codec-video-prep-doctor=codec_video_prep.doctor:main",
            "cv-preinfer=compressed_video_preinfer.cli:main",
            "cv-preinfer-doctor=compressed_video_preinfer.doctor:main",
        ],
    },
    packages=packages,
    package_dir=package_dir,
    package_data={
        "codec_video_prep": ["libs/*.so*"],
        "codec_selector": [],
    },
    data_files=[
        ("share/codec-video-prep/docs", ["docs/inference_wheel_guide_zh.md"]),
        ("share/codec-video-prep/examples", ["examples/prepare_for_inference.py"]),
        ("share/codec-video-prep/licenses", [str(p.relative_to(ROOT)) for p in sorted((ROOT / "third_party" / "licenses").glob("*.txt"))]),
        ("share/codec-video-prep/configs", ["configs/common.yaml"]),
        (
            "share/codec-video-prep/configs/presets",
            [str(path.relative_to(ROOT)) for path in sorted((ROOT / "configs" / "presets").glob("*.yaml"))],
        ),
        (
            "share/codec-video-prep/configs/migrations",
            [str(path.relative_to(ROOT)) for path in sorted((ROOT / "configs" / "migrations").glob("*.yaml"))],
        ),
    ],
    ext_modules=[ext],
    zip_safe=False,
)
