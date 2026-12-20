from src.hybrid import rrf_fuse


def test_rrf_prefers_ids_in_both_lists():
    # 1 and 3 appear in both rankings, so they outrank 2 and 4 (one ranking each).
    assert rrf_fuse([[1, 2, 3], [3, 4, 1]])[:2] == [1, 3]


def test_rrf_single_list_keeps_order():
    assert rrf_fuse([[5, 6, 7]]) == [5, 6, 7]


def test_rrf_empty_list_ignored():
    assert rrf_fuse([[], [9, 8]]) == [9, 8]
