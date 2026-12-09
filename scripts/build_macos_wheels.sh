#!/usr/bin/env bash
# Build macOS wheels for the host architecture (arm64 or x86_64).
#   scripts/build_macos_wheels.sh [3.10 3.11 3.12 3.13]
# Requires Xcode command line tools and uv (https://docs.astral.sh/uv/).
# Wheels land in wheelhouse/macos-<arch>/.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PYTHONS="${*:-3.10 3.11 3.12 3.13}"
ARCH="$(uname -m)"
OUT="$ROOT/wheelhouse/macos-$ARCH"
export MACOSX_DEPLOYMENT_TARGET="${MACOSX_DEPLOYMENT_TARGET:-12.0}"

cd "$ROOT"
bash scripts/build_ffmpeg.sh
mkdir -p "$OUT"
for py in $PYTHONS; do
  rm -rf build/lib.* build/temp.* build/bdist.*
  # --managed-python: a Homebrew/system Python stamps its own macOS version into
  # the wheel tag (e.g. macosx_26_0) instead of MACOSX_DEPLOYMENT_TARGET.
  uv build --wheel --managed-python --python "$py" --out-dir "$OUT"
done
ls -l "$OUT"
