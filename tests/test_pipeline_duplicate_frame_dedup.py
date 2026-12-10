from codec_selector.core.pipeline import _dedup_frame_ids_preserve_order


def test_dedup_frame_ids_preserves_first_occurrence_order():
    assert _dedup_frame_ids_preserve_order([0, 0, 2, 1, 2, 1, 3]) == [0, 2, 1, 3]


def test_dedup_frame_ids_handles_empty_input():
    assert _dedup_frame_ids_preserve_order([]) == []
