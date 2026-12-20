import asyncio
import os

import pytest

from src.database import database_connect
from src.hybrid import hybrid_contract_search, keyword_query_is_empty, rrf_fuse


def test_rrf_prefers_ids_in_both_lists():
    # 1 and 3 appear in both rankings, so they outrank 2 and 4 (one ranking each).
    assert rrf_fuse([[1, 2, 3], [3, 4, 1]])[:2] == [1, 3]


def test_rrf_single_list_keeps_order():
    assert rrf_fuse([[5, 6, 7]]) == [5, 6, 7]


def test_rrf_empty_list_ignored():
    assert rrf_fuse([[], [9, 8]]) == [9, 8]


# --- Database-backed tests (need the ingested contracts; skipped without Postgres) ---

needs_db = pytest.mark.skipif(
    not os.getenv("POSTGRES_SERVER_DSN"), reason="needs Postgres (POSTGRES_SERVER_DSN)"
)
# Every embedding is the same distance from the zero vector, so vector ranking adds
# nothing and keyword ranking alone decides which chunks come back.
ZERO_EMBEDDING = "[" + ",".join(["0"] * 1536) + "]"
ABILITY = "ABILITYINC_06_15_2020-EX-4.25-SERVICES AGREEMENT.txt"


def _run(fn):
    async def go():
        async with database_connect(False, min_size=1, max_size=2) as pool:
            return await fn(pool)

    return asyncio.run(go())


@needs_db
def test_keyword_finds_exact_party_name():
    rows = _run(
        lambda pool: hybrid_contract_search(
            pool,
            ZERO_EMBEDDING,
            "Premier Nutrition Company",
            document_name=None,
            category=None,
        )
    )
    assert any(r["document_name"].startswith("BELLRINGBRANDS") for r in rows)


@needs_db
def test_empty_tsquery_falls_back_to_vector():
    rows = _run(
        lambda pool: hybrid_contract_search(
            pool, ZERO_EMBEDDING, "?", document_name=None, category=None
        )
    )
    assert len(rows) == 8


@needs_db
def test_filters_apply_to_both_rankings():
    rows = _run(
        lambda pool: hybrid_contract_search(
            pool,
            ZERO_EMBEDDING,
            "termination notice",
            document_name=ABILITY,
            category=None,
        )
    )
    assert rows
    assert all(r["document_name"] == ABILITY for r in rows)


@needs_db
def test_keyword_query_is_empty_for_punctuation_and_stop_words():
    assert _run(lambda pool: keyword_query_is_empty(pool, "?")) is True
    assert _run(lambda pool: keyword_query_is_empty(pool, "the")) is True
    assert _run(lambda pool: keyword_query_is_empty(pool, "termination")) is False
