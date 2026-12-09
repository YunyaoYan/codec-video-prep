#!/usr/bin/env bash
# Build the bitcost_only-patched FFmpeg 5.1 used by cv_reader_fast, on macOS
# (arm64/x86_64) and Linux (x86_64/aarch64, incl. manylinux containers), and
# copy the shared libraries into src/codec_video_prep/libs/.
#
# Same patch set as build_pixel_ffmpeg.sh. Differences: a minimal component
# set (H.264/HEVC/VP9 decode, plus MPEG-2 which pulls in the mpegvideodec
# helpers H.264 motion-vector export depends on; mov/matroska/raw/MPEG-TS demux; file+pipe
# input), @rpath install names on macOS, and only the SONAME-named library
# copied so wheels do not carry several copies of each library.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BUILD="$ROOT/build/ffmpeg_pixel"
INSTALL="$ROOT/build_ffmpeg_install"
PATCHDIR="$ROOT/ffmpeg_patch/bitcost_only"
LIBS="$ROOT/src/codec_video_prep/libs"
OS="$(uname -s)"

rm -rf "${BUILD:?}" "${INSTALL:?}"
mkdir -p "$BUILD"
tar xf "$ROOT/ffmpeg/ffmpeg-snapshot.tar.bz2" -C "$BUILD" --strip-components=1
cd "$BUILD"

cp "$PATCHDIR"/h264_cavlc.c "$PATCHDIR"/h264_cabac.c "$PATCHDIR"/hevcdec.c \
   "$PATCHDIR"/hevcdec.h "$PATCHDIR"/hevc_refs.c "$PATCHDIR"/vp9.c \
   "$PATCHDIR"/vp9shared.h "$PATCHDIR"/vp9dec.h libavcodec/
patch -p1 < "$PATCHDIR/h264_bitcost_only.patch"
# Portability fixes for newer toolchains (see the header of each patch).
for fix in "$ROOT"/ffmpeg_patch/portable/*.patch; do
  patch -p1 < "$fix"
done

EXTRA=()
if [[ "$OS" == "Darwin" ]]; then
  export MACOSX_DEPLOYMENT_TARGET="${MACOSX_DEPLOYMENT_TARGET:-12.0}"
  EXTRA+=(--install-name-dir='@rpath')
  NPROC="$(sysctl -n hw.ncpu)"
else
  NPROC="$(nproc 2>/dev/null || echo 4)"
fi
case "$(uname -m)" in
  x86_64|amd64)
    command -v nasm >/dev/null 2>&1 || EXTRA+=(--disable-x86asm) ;;
esac
if [[ -n "${FFMPEG_ARCH:-}" ]]; then
  EXTRA+=(--arch="$FFMPEG_ARCH" --enable-cross-compile)
fi
if [[ -n "${FFMPEG_EXTRA_CFLAGS:-}" ]]; then
  EXTRA+=(--extra-cflags="$FFMPEG_EXTRA_CFLAGS")
fi
if [[ -n "${FFMPEG_EXTRA_LDFLAGS:-}" ]]; then
  EXTRA+=(--extra-ldflags="$FFMPEG_EXTRA_LDFLAGS")
fi

./configure --prefix="$INSTALL" \
  --enable-shared --disable-static --enable-pic \
  --disable-programs --disable-doc --disable-debug --disable-autodetect \
  --disable-everything --disable-avdevice --disable-avfilter --disable-postproc \
  --enable-avcodec --enable-avformat --enable-avutil --enable-swresample --enable-swscale \
  --enable-protocol=file --enable-protocol=pipe \
  --enable-demuxer=mov --enable-demuxer=matroska --enable-demuxer=h264 \
  --enable-demuxer=hevc --enable-demuxer=mpegts \
  --enable-parser=h264 --enable-parser=hevc --enable-parser=vp9 \
  --enable-decoder=h264 --enable-decoder=hevc --enable-decoder=vp9 \
  --enable-decoder=mpeg2video \
  "${EXTRA[@]}"

make -j"$NPROC"
make install

mkdir -p "$LIBS"
rm -f "${LIBS:?}"/* 2>/dev/null || true
for f in "$INSTALL"/lib/lib*; do
  base="$(basename "$f")"
  if [[ "$OS" == "Darwin" && "$base" =~ ^lib[a-z]+\.[0-9]+\.dylib$ ]] ||
     [[ "$OS" != "Darwin" && "$base" =~ ^lib[a-z]+\.so\.[0-9]+$ ]]; then
    cp -L "$f" "$LIBS/$base"
  fi
done
ls -l "$LIBS"
echo "FFmpeg build complete ($OS $(uname -m)): $INSTALL"
