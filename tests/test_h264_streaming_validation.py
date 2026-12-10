"""Negative controls for the actual numeric/identity comparator."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location(
    "stream_validator", Path(__file__).resolve().parents[1] / "scripts/validate_h264_frame_streaming.py")
validator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(validator)


def frame():
    return {"identity": {"frame_idx": 4, "actual_pts": 1024, "pict_type": "B"},
            "bitcost": np.array([[0, 1], [2, 3]], dtype=np.float32),
            "grid_metadata": {"sub_width": 2}, "pixel_sha256": "same"}


def test_wrong_frame_is_detected_even_when_features_are_equal():
    a, b = frame(), frame()
    b["identity"]["actual_pts"] += 512
    result = validator.compare_records(a, b)
    assert not result["identity_equal"]
    assert result["different_elements"] == 0


def test_bitcost_error_is_measured_without_pixel_gate():
    a, b = frame(), frame()
    b["bitcost"][1, 1] += 7
    b["pixel_sha256"] = "minor-pixel-difference"
    result = validator.compare_records(a, b)
    assert result["identity_equal"]
    assert result["different_elements"] == 1
    assert result["max_abs_error"] == result["abs_error_sum"] == 7
    assert not result["pixel_hash_equal"]


def test_pixel_difference_does_not_change_feature_or_identity_result():
    a, b = frame(), frame()
    b["pixel_sha256"] = "different"
    result = validator.compare_records(a, b)
    assert result["identity_equal"] and result["different_elements"] == 0
    assert not result["pixel_hash_equal"]


def test_nonfinite_bitcost_is_rejected():
    a, b = frame(), frame()
    b["bitcost"][0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        validator.compare_records(a, b)
