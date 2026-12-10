FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    CVR_BUILD_JOBS=2 \
    ENABLE_AV1_BITCOST=1 \
    DAV1D_SOURCE_DIR=/opt/src/dav1d-1.4.1 \
    PATH=/opt/venv/bin:$PATH

RUN sed -i 's/^Types: deb$/Types: deb deb-src/' \
        /etc/apt/sources.list.d/ubuntu.sources \
    && apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential \
        bzip2 \
        ca-certificates \
        dpkg-dev \
        ffmpeg \
        meson \
        nasm \
        ninja-build \
        pkg-config \
        python3-dev \
        python3-pip \
        python3-venv \
        yasm \
    && mkdir -p /opt/src \
    && cd /opt/src \
    && apt-get source dav1d=1.4.1-1build1 \
    && test -f /opt/src/dav1d-1.4.1/meson.build \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace
COPY . /workspace

RUN bash build_pixel_ffmpeg.sh \
    && python3 -m venv /opt/venv \
    && python -m pip install --upgrade pip setuptools wheel \
    && python -m pip install -e . pytest

CMD ["bash"]
