#!/usr/bin/env bash
# Run INSIDE manylinux2014_x86_64 with this source at the current directory.
# Requires nasm, meson, ninja and patched FFmpeg built by build_pixel_ffmpeg.sh.
# For the AV1 build set ENABLE_AV1_BITCOST=1 DAV1D_SOURCE_DIR=/path/to/dav1d-1.4.1.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p dist wheelhouse
# Every bundled library must resolve its own transitive dependencies.
for library in src/codec_video_prep/libs/*.so*; do
    patchelf --force-rpath --set-rpath '$ORIGIN' "$library"
done
for tag in cp310-cp310 cp311-cp311; do
    py="/opt/python/$tag/bin/python"
    "$py" -m pip install build setuptools wheel 'numpy==1.26.4'
    rm -rf build/lib.* build/temp.* codec_video_prep.egg-info src/codec_video_prep.egg-info
    "$py" -m build --wheel --no-isolation --outdir "dist/$tag"
    LD_LIBRARY_PATH="$PWD/build_ffmpeg_install/lib:$PWD/build_dav1d_install/lib" \
        auditwheel repair -w wheelhouse "dist/$tag/"*.whl
    auditwheel show wheelhouse/*"$tag"*.whl
 done
