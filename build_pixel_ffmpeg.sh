#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
BUILD="$ROOT/build/ffmpeg_pixel"
INSTALL="$ROOT/build_ffmpeg_install"
PATCHDIR="$ROOT/ffmpeg_patch/bitcost_only"
ENABLE_AV1_BITCOST="${ENABLE_AV1_BITCOST:-0}"
DAV1D_SOURCE_DIR="${DAV1D_SOURCE_DIR:-}"
DAV1D_BUILD="$ROOT/build/dav1d_av1"
DAV1D_INSTALL="$ROOT/build_dav1d_install"
BUILD_JOBS="${CVR_BUILD_JOBS:-$(sysctl -n hw.ncpu 2>/dev/null || nproc 2>/dev/null || echo 4)}"

FFMPEG_AV1_ARGS=()
if [ "$ENABLE_AV1_BITCOST" = "1" ]; then
    if [ -z "$DAV1D_SOURCE_DIR" ] || [ ! -f "$DAV1D_SOURCE_DIR/meson.build" ]; then
        echo "ENABLE_AV1_BITCOST=1 requires DAV1D_SOURCE_DIR pointing to dav1d 1.4.1" >&2
        exit 2
    fi
    rm -rf "$DAV1D_BUILD" "$DAV1D_INSTALL"
    mkdir -p "$DAV1D_BUILD"
    cp -a "$DAV1D_SOURCE_DIR/." "$DAV1D_BUILD/"
    patch -d "$DAV1D_BUILD" -p1 < "$PATCHDIR/dav1d_bitcost_only.patch"
    meson setup "$DAV1D_BUILD/build" "$DAV1D_BUILD" \
        --prefix="$DAV1D_INSTALL" \
        --libdir=lib \
        -Ddefault_library=shared \
        -Denable_tools=false \
        -Denable_tests=false \
        -Denable_examples=false
    ninja -C "$DAV1D_BUILD/build" -j"$BUILD_JOBS"
    ninja -C "$DAV1D_BUILD/build" install
    export PKG_CONFIG_PATH="$DAV1D_INSTALL/lib/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"
    export LD_LIBRARY_PATH="$DAV1D_INSTALL/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    FFMPEG_AV1_ARGS=(
        --enable-libdav1d
        --enable-decoder=libdav1d
        --enable-parser=av1
    )
fi

rm -rf "$BUILD" "$INSTALL"
mkdir -p "$BUILD"

tar xf "$ROOT/ffmpeg/ffmpeg-snapshot.tar.bz2" -C "$BUILD" --strip-components=1

cd "$BUILD"

# Copy pure-additive bitcost collectors (no reconstruction skipping)
cp "$PATCHDIR"/h264_cavlc.c libavcodec/
cp "$PATCHDIR"/h264_cabac.c libavcodec/
cp "$PATCHDIR"/hevcdec.c libavcodec/
cp "$PATCHDIR"/hevcdec.h libavcodec/
cp "$PATCHDIR"/hevc_refs.c libavcodec/
cp "$PATCHDIR"/vp9.c libavcodec/
cp "$PATCHDIR"/vp9shared.h libavcodec/
cp "$PATCHDIR"/vp9dec.h libavcodec/
if [ "$ENABLE_AV1_BITCOST" = "1" ]; then
    cp "$PATCHDIR"/libdav1d.c libavcodec/
fi

# Apply header/struct patch for bitcost_buf (H.264 only; HEVC structs are in hevcdec.h)
patch -p1 < "$PATCHDIR/h264_bitcost_only.patch"
# Publish each H.264 bitcost buffer before frame-thread picture references.
patch -p1 < "$PATCHDIR/h264_frame_thread_bitcost.patch"
patch -p1 < "$PATCHDIR/gcc13_mathops_compat.patch"

./configure \
  --prefix="$INSTALL" \
  --enable-shared \
  --disable-static \
  --disable-programs \
  --disable-doc \
  --disable-debug \
  --enable-avcodec \
  --enable-avformat \
  --enable-avutil \
  --enable-swresample \
  --enable-swscale \
  --enable-protocol=file \
  --enable-demuxer=mov \
  --enable-demuxer=matroska \
  --enable-demuxer=h264 \
  --enable-demuxer=hevc \
  --enable-parser=h264 \
  --enable-parser=hevc \
  --enable-decoder=h264 \
  --enable-decoder=hevc \
  --enable-decoder=vp9 \
  "${FFMPEG_AV1_ARGS[@]}"

make -j"$BUILD_JOBS"
make install

mkdir -p "$ROOT/src/codec_video_prep/libs"
rm -f "$ROOT/src/codec_video_prep/libs/"* 2>/dev/null || true

cp -P "$INSTALL"/lib/libavcodec.so* "$ROOT/src/codec_video_prep/libs/"
cp -P "$INSTALL"/lib/libavformat.so* "$ROOT/src/codec_video_prep/libs/"
cp -P "$INSTALL"/lib/libavutil.so* "$ROOT/src/codec_video_prep/libs/"
cp -P "$INSTALL"/lib/libswresample.so* "$ROOT/src/codec_video_prep/libs/" 2>/dev/null || true
cp -P "$INSTALL"/lib/libswscale.so* "$ROOT/src/codec_video_prep/libs/"
if [ "$ENABLE_AV1_BITCOST" = "1" ]; then
    cp -P "$DAV1D_INSTALL"/lib/libdav1d.so* "$ROOT/src/codec_video_prep/libs/"
fi

echo "Pixel-capable FFmpeg build complete: $INSTALL"
