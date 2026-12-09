"""setuptools configuration for codec-video-prep.

This file handles the C++ extension build and FFmpeg library bundling.
PEP 517 metadata is defined in pyproject.toml.
"""

import sys
from pathlib import Path

import numpy
from setuptools import Extension, find_packages, setup

ROOT = Path(__file__).parent
ffmpeg_root = ROOT / "build_ffmpeg_install"

if sys.platform == "darwin":
    # Apple ld: no --as-needed/-Bsymbolic; dylibs carry @rpath install names.
    extra_link_args = [
        f"-L{ffmpeg_root / 'lib'}",
        "-lavformat",
        "-lavcodec",
        "-lswscale",
        "-lavutil",
        "-Wl,-rpath,@loader_path/libs",
    ]
    bundled_libs = ["libs/*.dylib"]
else:
    extra_link_args = [
        f"-L{ffmpeg_root / 'lib'}",
        "-Wl,--no-as-needed",
        "-lavformat",
        "-lavcodec",
        "-lswscale",
        "-lavutil",
        "-Wl,--as-needed",
        "-Wl,-rpath,$ORIGIN/libs",
        "-Wl,-Bsymbolic",
    ]
    bundled_libs = ["libs/*.so*"]

ext = Extension(
    "codec_video_prep.cv_reader_fast",
    sources=["native/cv_reader_fast.cpp"],
    include_dirs=[
        str(ffmpeg_root / "include"),
        numpy.get_include(),
    ],
    library_dirs=[],
    libraries=[],
    language="c++",
    extra_compile_args=["-std=c++11", "-O3"],
    define_macros=[("NPY_NO_DEPRECATED_API", "NPY_1_7_API_VERSION")],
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
    # Name, version, dependencies and scripts live in pyproject.toml.
    packages=packages,
    package_dir=package_dir,
    package_data={
        "codec_video_prep": bundled_libs,
        "codec_selector": [],
    },
    ext_modules=[ext],
    zip_safe=False,
)
