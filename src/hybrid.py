"""Hybrid (keyword + vector) search for contract chunks."""

from typing import Any

import asyncpg

from src.database import fetch_vector_search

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


CANDIDATES = 30


def _filters(document_name: str | None, category: str | None) -> tuple[str, list[Any]]:
    """Builds the shared `AND ...` filter for queries whose only other parameter is $1."""
    clauses: list[str] = []
    values: list[Any] = []
    if document_name:
        values.append(document_name)
        clauses.append(f"document_name = ${len(values) + 1}")
    if category:
        values.append(category)
        clauses.append(f"${len(values) + 1} = ANY(category)")
    return "".join(f" AND {c}" for c in clauses), values


async def keyword_query_is_empty(pool: asyncpg.Pool, query: str) -> bool:
    """True when the text has no searchable words (only punctuation or stop words)."""
    return await pool.fetchval(
        "SELECT numnode(websearch_to_tsquery('english', $1)) = 0", query
    )


async def hybrid_contract_search(
    pool: asyncpg.Pool,
    embedding_json: str,
    query: str,
    *,
    document_name: str | None,
    category: str | None,
    limit: int = 8,
    candidates: int = CANDIDATES,
) -> list[asyncpg.Record]:
    """Searches contract chunks by meaning and by keywords, and blends the two rankings.

    Takes the top `candidates` by vector distance and the top `candidates` by
    full-text rank (same filters on both), fuses them with RRF and returns the best
    `limit` rows in fused order. Each row has `distance` (vector distance), also for
    chunks only the keyword search found. With no searchable words in the query it
    is a plain vector search.
    """
    extra_where, values = _filters(document_name, category)
    filtered = bool(values)

    vector_rows = await fetch_vector_search(
        pool,
        f"""
        SELECT contract_id FROM contracts
        WHERE true{extra_where}
        ORDER BY embedding <-> $1
        LIMIT {candidates}
        """,
        embedding_json,
        *values,
        filtered=filtered,
    )
    rankings = [[r["contract_id"] for r in vector_rows]]

    if not await keyword_query_is_empty(pool, query):
        keyword_rows = await pool.fetch(
            f"""
            SELECT contract_id FROM contracts
            WHERE tsv @@ websearch_to_tsquery('english', $1){extra_where}
            ORDER BY ts_rank_cd(tsv, websearch_to_tsquery('english', $1)) DESC
            LIMIT {candidates}
            """,
            query,
            *values,
        )
        rankings.append([r["contract_id"] for r in keyword_rows])

    top_ids = rrf_fuse(rankings)[:limit]
    if not top_ids:
        return []
    rows = await pool.fetch(
        """
        SELECT contract_id, document_name, chunk_id, page, text, category,
               (embedding <-> $1) AS distance
        FROM contracts
        WHERE contract_id = ANY($2::int[])
        """,
        embedding_json,
        top_ids,
    )
    by_id = {r["contract_id"]: r for r in rows}
    return [by_id[i] for i in top_ids if i in by_id]
