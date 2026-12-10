from codec_selector.plugins.packers.event_sparse_gop import _dense_candidate_frame_indices


def test_dense_candidates_skip_repeated_sample_frames_by_default():
    assert _dense_candidate_frame_indices(
        [0, 0, 1, 1, 2, 2], allow_duplicates=False,
    ) == [0, 2, 4]


def test_dense_candidates_keep_repeated_samples_when_budget_requires_it():
    assert _dense_candidate_frame_indices(
        [0, 0, 1, 1], allow_duplicates=True,
    ) == [0, 1, 2, 3]
