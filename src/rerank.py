"""LLM reranking of contract chunks for searches across all contracts."""

import logging
import os

import asyncpg
from openai import AsyncOpenAI
from pydantic import BaseModel

logger = logging.getLogger("agentic_rag.rerank")

RERANK_MODEL = "gpt-4o-mini"
RERANK_CANDIDATES = 20
# How much of each chunk the reranker reads; chunks average ~3,600 characters.
RERANK_CHARS_PER_CHUNK = 1500
RERANK_ENABLED = os.getenv("RERANK_ENABLED", "false").strip().lower() in (
    "1",
    "true",
    "yes",
)


class _RerankReply(BaseModel):
    ranked_ids: list[int]


def apply_rerank_order(
    candidate_ids: list[int], ranked_ids: list[int], top_n: int
) -> list[int]:
    """Orders candidates by the reranker's reply, tolerating a sloppy reply.

    Ids the reranker returned come first (unknown ids and repeats are ignored); any
    candidates it left out follow in their original order, so the result always has
    min(top_n, len(candidate_ids)) unique ids.
    """
    known = set(candidate_ids)
    ordered: list[int] = []
    for item_id in [*ranked_ids, *candidate_ids]:
        if item_id in known and item_id not in ordered:
            ordered.append(item_id)
    return ordered[:top_n]


async def rerank_chunks(
    openai: AsyncOpenAI, query: str, rows: list[asyncpg.Record], top_n: int = 8
) -> list[asyncpg.Record]:
    """Asks the LLM to order chunks by how well they answer the query; keeps the best `top_n`.

    On any failure the incoming (fused) order is kept, so reranking can only help.
    """
    if len(rows) <= 1:
        return rows[:top_n]
    passages = "\n\n".join(
        f"[{r['contract_id']}] {r['document_name']} (chunk {r['chunk_id']})\n"
        f"{r['text'][:RERANK_CHARS_PER_CHUNK]}"
        for r in rows
    )
    try:
        completion = await openai.chat.completions.parse(
            model=RERANK_MODEL,
            temperature=0,
            response_format=_RerankReply,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You rank contract passages for a search. Return the ids of the "
                        "passages that best answer the query, most useful first. Judge by "
                        "whether the passage itself contains the answer, not by shared words."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Query: {query}\n\nPassages:\n\n{passages}",
                },
            ],
        )
        reply = completion.choices[0].message.parsed
        ranked_ids = reply.ranked_ids if reply else []
    except Exception as exc:  # noqa: BLE001 - reranking is optional; keep the fused order
        logger.warning("Reranking failed, keeping fused order: %s", exc)
        return rows[:top_n]

    by_id = {r["contract_id"]: r for r in rows}
    order = apply_rerank_order(list(by_id), ranked_ids, top_n)
    return [by_id[i] for i in order]
