# Bundled FFmpeg

Wheels of codec-video-prep include shared libraries built from FFmpeg 5.1
(libavcodec, libavformat, libavutil, libswresample, libswscale).

- License: GNU LGPL version 2.1 or later (`FFmpeg-LGPL-2.1.txt`). The build
  enables no GPL or nonfree components (`--enable-gpl` and `--enable-nonfree`
  are not used); `scripts/build_ffmpeg.sh` lists the exact configure flags.
- Source: the unmodified snapshot `ffmpeg/ffmpeg-snapshot.tar.bz2` plus the
  patches in `ffmpeg_patch/bitcost_only/` and `ffmpeg_patch/portable/`, all
  shipped in this repository and in the source distribution.
- The libraries are loaded as separate shared objects from
  `codec_video_prep/libs/`, so they can be replaced with a compatible build.
