#!/usr/bin/env bash
# Build manylinux wheels for one architecture in Docker.
#   scripts/build_linux_wheels.sh x86_64|aarch64 [cp310 cp311 cp312 cp313]
# The source tree is copied into the container, so host build outputs
# (macOS dylibs in src/codec_video_prep/libs, build/) are never touched.
# Wheels land in wheelhouse/linux-<arch>/.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ARCH="${1:?usage: build_linux_wheels.sh x86_64|aarch64 [pythons...]}"
shift
PYTHONS="${*:-cp310 cp311 cp312 cp313}"
IMAGE="${MANYLINUX_IMAGE:-quay.io/pypa/manylinux_2_28_${ARCH}}"
case "$ARCH" in
  x86_64) PLATFORM=linux/amd64 ;;
  aarch64) PLATFORM=linux/arm64 ;;
  *) echo "unsupported arch: $ARCH" >&2; exit 2 ;;
esac
OUT="$ROOT/wheelhouse/linux-$ARCH"
mkdir -p "$OUT"

docker run --rm --platform "$PLATFORM" \
  -e PIP_INDEX_URL="${PIP_INDEX_URL:-}" \
  -e PYTHONS="$PYTHONS" \
  -v "$ROOT:/src:ro" -v "$OUT:/out" \
  "$IMAGE" bash -euo pipefail -c '
    mkdir -p /build && cd /src
    tar --exclude=./build --exclude=./build_ffmpeg_install --exclude=./dist \
        --exclude=./wheelhouse --exclude=./src/codec_video_prep/libs \
        --exclude="*.egg-info" --exclude=__pycache__ -cf - . | tar -xf - -C /build
    cd /build
    bash scripts/build_ffmpeg.sh > /out/ffmpeg-build.log 2>&1 || { tail -40 /out/ffmpeg-build.log; exit 1; }
    for tag in $PYTHONS; do
      py=/opt/python/$tag-$tag/bin/python
      rm -rf dist build/lib.* build/temp.* build/bdist.*
      "$py" -m pip install -q build
      "$py" -m build --wheel
      LD_LIBRARY_PATH=/build/build_ffmpeg_install/lib auditwheel repair -w /out dist/*.whl
    done
    ls -l /out/*.whl
  '
