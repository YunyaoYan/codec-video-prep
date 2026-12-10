"""Opt-in canary checks against an installed wheel, including silent overruns.

Set CVR_NATIVE_GUARD_RUN=1 and CVR_BGR_TEST_VIDEO to a 32-frame H.264 fixture.
Run outside the source tree with the installed wheel on the import path.
"""
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import pytest


@pytest.fixture(scope="module")
def guard(tmp_path_factory):
    if os.environ.get("CVR_NATIVE_GUARD_RUN") != "1":
        pytest.skip("set CVR_NATIVE_GUARD_RUN=1 for installed-wheel native canary checks")
    import codec_video_prep

    video = Path(os.environ["CVR_BGR_TEST_VIDEO"]).resolve()
    assert video.is_file()
    directory = tmp_path_factory.mktemp("bgr-guard")
    hook = directory / "guard.so"
    subprocess.run(["gcc", "-shared", "-fPIC", "-O2", "-o", str(hook),
                    str(Path(__file__).with_name("native_bgr_guard.c")), "-ldl"], check=True)
    env = dict(os.environ, LD_PRELOAD=str(hook),
               CVR_GUARD_LIB_DIR=str(Path(codec_video_prep.__file__).parent / "libs"),
               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    return str(video), env


@pytest.mark.parametrize("width,height", [
    (224, 196), (252, 224), (280, 224), (308, 224),
    (336, 224), (420, 336), (448, 336),
])
def test_installed_native_bgr_stays_inside_buffer(guard, width, height):
    video, env = guard
    code = """
import json, resource, sys
resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
from codec_video_prep.cv_reader_fast import read_video_fast_selected
w, h = int(sys.argv[2]), int(sys.argv[3])
items = read_video_fast_selected(sys.argv[1], [1, 7, 15], thread_count=1,
    thread_type='slice', export_bitcost=1, export_pixels=1, out_w=w, out_h=h)
assert len(items) == 3
for item in items:
    assert item['pixels'].shape == (h, w, 3)
    assert item['pixels'].dtype.name == 'uint8'
    assert item['pixels'].flags.c_contiguous
print(json.dumps([list(item['pixels'].shape) for item in items]))
"""
    run = subprocess.run([sys.executable, "-c", code, video, str(width), str(height)],
                         env=env, text=True, capture_output=True, timeout=60)
    assert run.returncode == 0, run.stderr
    assert json.loads(run.stdout) == [[height, width, 3]] * 3
    observations = re.findall(r"BGR_GUARD .* beyond=(\d+)", run.stderr)
    assert len(observations) == 3, run.stderr
    assert all(int(n) == 0 for n in observations), run.stderr
