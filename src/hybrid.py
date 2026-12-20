"""Hybrid (keyword + vector) search for contract chunks."""

RRF_K = 60


def rrf_fuse(rankings: list[list[int]], k: int = RRF_K) -> list[int]:
    """Blends several rankings of ids with Reciprocal Rank Fusion.

    Each id scores the sum of 1 / (k + rank) over the rankings it appears in (rank
    counts from 1), so ids ranked well by several searches rise to the top. Ties keep
    the order in which ids were first seen.
    """
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, item_id in enumerate(ranking, start=1):
            scores[item_id] = scores.get(item_id, 0.0) + 1.0 / (k + rank)
    # sorted() is stable and dicts keep insertion order, so ties stay first-seen.
    return sorted(scores, key=lambda item_id: -scores[item_id])
