from src.rerank import apply_rerank_order


def test_rerank_order_respected():
    assert apply_rerank_order([1, 2, 3, 4], [3, 1], 3) == [3, 1, 2]


def test_unknown_and_duplicate_ids_ignored():
    assert apply_rerank_order([1, 2, 3], [9, 2, 2], 3) == [2, 1, 3]


def test_short_reply_filled_from_fused():
    assert apply_rerank_order(list(range(20)), [7], 8) == [7, 0, 1, 2, 3, 4, 5, 6]
