import pytest

doctor = pytest.importorskip("codec_video_prep.doctor")


def test_doctor_native_rows_pass():
    rows = {name: (ok, detail) for name, ok, detail in doctor.check()}
    for name in ("cv_reader_fast import", "bundled FFmpeg libs", "native reader API", "thread_type"):
        assert rows[name][0], (name, rows[name][1])
