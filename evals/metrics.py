"""Deterministic retrieval metrics, exposed as a Langfuse experiment evaluator.

All four metrics compare the retrieved chunk list (output of the retrieval task)
against the relevant chunks stored as the dataset item's expected_output
(built by retrieval_cases.py).

A chunk is identified by its (document_name, chunk_id) pair. chunk_id restarts
at 0 in every contract, so matching on chunk_id alone would count chunk 3 of an
unrelated contract as a hit whenever chunk 3 of the gold contract is relevant.

Metric definitions
──────────────────
  Recall@K     = |relevant ∩ retrieved[:K]| / |relevant|
  Precision@K  = |relevant ∩ retrieved[:K]| / K
  MRR          = 1 / rank_of_first_relevant   (0.0 if none in top-K)
  nDCG@K       = DCG@K / IDCG@K
                 DCG@K  = Σ rel_i / log2(i+1)  for i=1..K  (binary relevance)
                 IDCG@K = Σ 1     / log2(i+1)  for i=1..min(K, |relevant|)

The metric functions are pure Python (no LLM calls). `make_retrieval_evaluator`
wraps them in the function shape Langfuse's `run_experiment` expects: it is
called once per dataset item and returns one `Evaluation` per metric, and each
`Evaluation` is stored as a score on that item's trace in Langfuse.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Hashable, List, Optional, Set, Tuple

from langfuse import Evaluation


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


ChunkKey = Tuple[str, int]


def _retrieved_keys(
    output: Optional[List[Dict[str, Any]]], k: int
) -> List[ChunkKey]:
    """Extract the top-K (document_name, chunk_id) keys from the task output."""
    return [(r["document_name"], r["chunk_id"]) for r in (output or [])[:k]]


def _relevant_keys(expected_output: Optional[Dict[str, Any]]) -> Set[ChunkKey]:
    """Build the set of relevant (document_name, chunk_id) keys for one item."""
    expected = expected_output or {}
    doc = expected.get("document_name")
    if doc is None:
        raise ValueError(
            "expected_output has no document_name; re-sync the retrieval "
            "dataset so its items carry (document_name, chunk_id) labels"
        )
    return {(doc, cid) for cid in expected.get("relevant_chunk_ids", [])}


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def recall_at_k(retrieved: List[Hashable], relevant: Set[Hashable]) -> float:
    """Fraction of relevant chunks that appear in the retrieved list.

    Returns 1.0 when there are no relevant chunks (trivially satisfied).
    """
    if not relevant:
        return 1.0
    return len(relevant & set(retrieved)) / len(relevant)


def precision_at_k(retrieved: List[Hashable], relevant: Set[Hashable]) -> float:
    """Fraction of the retrieved chunks that are relevant."""
    if not retrieved:
        return 0.0
    return sum(1 for key in retrieved if key in relevant) / len(retrieved)


def mrr(retrieved: List[Hashable], relevant: Set[Hashable]) -> float:
    """Reciprocal rank of the first relevant result (0.0 if none)."""
    for rank, key in enumerate(retrieved, start=1):
        if key in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved: List[Hashable], relevant: Set[Hashable], k: int) -> float:
    """Normalised Discounted Cumulative Gain @ K (binary relevance).

    Returns 1.0 when there are no relevant chunks (trivially perfect).
    Returns 0.0 when IDCG=0 (degenerate edge case).
    """
    if not relevant:
        return 1.0

    dcg = sum(
        (1.0 if key in relevant else 0.0) / math.log2(i + 2)
        for i, key in enumerate(retrieved)
    )
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_hits))

    if idcg == 0.0:
        return 0.0
    return dcg / idcg


# ---------------------------------------------------------------------------
# Langfuse evaluator
# ---------------------------------------------------------------------------


def make_retrieval_evaluator(k: int):
    """Return a Langfuse item-level evaluator computing all four metrics at K."""

    def retrieval_metrics(
        *,
        input: Any,
        output: Optional[List[Dict[str, Any]]],
        expected_output: Optional[Dict[str, Any]],
        metadata: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> List[Evaluation]:
        relevant = _relevant_keys(expected_output)
        retrieved = _retrieved_keys(output, k)

        return [
            Evaluation(name=f"recall@{k}", value=recall_at_k(retrieved, relevant)),
            Evaluation(
                name=f"precision@{k}", value=precision_at_k(retrieved, relevant)
            ),
            Evaluation(name="mrr", value=mrr(retrieved, relevant)),
            Evaluation(name=f"ndcg@{k}", value=ndcg_at_k(retrieved, relevant, k)),
        ]

    return retrieval_metrics
