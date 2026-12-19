"""Build retrieval evaluation cases from CUAD annotations + live DB chunks.

Evaluation design — Oracle / Evidence Retrieval Benchmark
──────────────────────────────────────────────────────────
Query     = annotation text (the gold clause span verbatim)
Category  = annotation category (passed as metadata filter to the retrieval tool)
Ground truth = (document_name, chunk_id) pairs from the DB whose text overlaps
               the gold span (chunk_ids are only unique within a document)

Why gold text as the query?
  This is the hardest meaningful test: if the vector store cannot surface the
  chunk containing the very clause text that was ingested, something is wrong
  with chunking, embedding, or distance thresholds.  It gives an upper-bound
  ("oracle") estimate of achievable recall — any realistic NL query will score
  equal to or lower than this.

Relevance labelling — three signals (descending priority)
────────────────────────────────────────────────────────
  1. Character-offset overlap  (DB chunks store ingestion offsets via
     chunk_start / chunk_end columns; exact same logic as ingestion.py)
  2. Normalised substring containment  (fallback when offset columns absent)
  3. Token overlap ratio ≥ 0.50        (soft fallback)

All three signals are checked per chunk; a chunk is "relevant" if ANY signal fires.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, FrozenSet, List, Optional

import asyncpg

from evals.cuad_loader import (
    Annotation,
    is_relevant_chunk,
    load_annotations,
    sample_annotations,
)
from evals.langfuse_datasets import EvalItem, make_item_id
from src.database import database_connect

logger = logging.getLogger("evals.retrieval_cases")


# ---------------------------------------------------------------------------
# Dataset item shape
# ---------------------------------------------------------------------------
#
#   input            {"query": <gold clause text>, "category": <CUAD category>,
#                     "document_name": <source contract>}
#   expected_output  {"document_name": <source contract>,
#                     "relevant_chunk_ids": [<chunk_id>, ...]}
#
# chunk_id is numbered per document (every contract has a chunk 0, 1, 2, ...),
# so a relevant chunk is identified by the (document_name, chunk_id) pair, not
# by chunk_id alone. metrics.py matches retrieved chunks on that pair.
#   metadata         {"category", "document_name", "start_char"}
#
# K (retrieval depth) is deliberately not part of the item: it is a run
# setting, recorded in the experiment run's metadata instead, so changing
# --k does not rewrite the dataset.

DATASET_NAME = "cuad-retrieval"
DATASET_DESCRIPTION = (
    "Oracle retrieval benchmark: gold CUAD clause text as the query, "
    "relevant (document_name, chunk_id) pairs as the expected output."
)


# ---------------------------------------------------------------------------
# DB helpers
# ---------------------------------------------------------------------------

# Query includes chunk_start / chunk_end when available (Stage 2+ schema).
# COALESCE guards against older schemas where those columns don't exist yet.
_FETCH_CHUNKS_SQL = """
    SELECT
        chunk_id,
        document_name,
        text,
        category,
        COALESCE(chunk_start, NULL) AS chunk_start,
        COALESCE(chunk_end,   NULL) AS chunk_end
    FROM contracts
    ORDER BY document_name, chunk_id
"""

# Fallback for schemas without chunk_start/chunk_end columns
_FETCH_CHUNKS_FALLBACK_SQL = """
    SELECT chunk_id, document_name, text, category
    FROM contracts
    ORDER BY document_name, chunk_id
"""


async def _fetch_all_chunks(pool: asyncpg.Pool) -> Dict[str, List[Dict[str, Any]]]:
    """Fetch all contract chunks from DB, grouped by document_name.

    Tries to retrieve chunk_start/chunk_end (offset-based relevance signal).
    Falls back gracefully if those columns are absent.

    Returns:
        Dict[document_name → List[chunk_dict]]
    """
    try:
        rows = await pool.fetch(_FETCH_CHUNKS_SQL)
        has_offsets = True
    except Exception:
        logger.info(
            "chunk_start/chunk_end columns not found; using text-only relevance signals"
        )
        rows = await pool.fetch(_FETCH_CHUNKS_FALLBACK_SQL)
        has_offsets = False

    chunks_by_doc: Dict[str, List[Dict[str, Any]]] = {}
    for row in rows:
        doc = row["document_name"]
        entry: Dict[str, Any] = {
            "chunk_id": row["chunk_id"],
            "text": row["text"],
            "category": list(row["category"]) if row["category"] else [],
        }
        if has_offsets:
            entry["chunk_start"] = row["chunk_start"]
            entry["chunk_end"] = row["chunk_end"]
        chunks_by_doc.setdefault(doc, []).append(entry)

    logger.info(
        "Fetched chunks for %d documents (offsets available: %s)",
        len(chunks_by_doc),
        has_offsets,
    )
    return chunks_by_doc


# ---------------------------------------------------------------------------
# Relevance labelling
# ---------------------------------------------------------------------------


def _label_relevant_chunks(
    annotation: Annotation,
    doc_chunks: List[Dict[str, Any]],
    token_threshold: float = 0.5,
) -> FrozenSet[int]:
    """Return chunk_ids that are relevant to the given annotation.

    Passes chunk_start/chunk_end to is_relevant_chunk when available so the
    offset-overlap signal (strongest) fires first.
    """
    relevant: set = set()
    for chunk in doc_chunks:
        relevant_flag, _ = is_relevant_chunk(
            annotation=annotation,
            chunk_text=chunk["text"],
            chunk_start=chunk.get("chunk_start"),
            chunk_end=chunk.get("chunk_end"),
            token_threshold=token_threshold,
        )
        if relevant_flag:
            relevant.add(chunk["chunk_id"])
    return frozenset(relevant)


# ---------------------------------------------------------------------------
# Dataset builder
# ---------------------------------------------------------------------------


async def build_retrieval_items(
    categories: Optional[List[str]] = None,
    limit_per_category: int = 50,
    token_threshold: float = 0.5,
) -> List[EvalItem]:
    """Build retrieval eval items (Langfuse dataset item shape).

    Steps:
      1. Load CUAD annotations and sample up to limit_per_category per category.
      2. Query DB once for ALL chunks, grouped by document name.
      3. For each annotation, label relevant chunk_ids via multi-signal matching.
      4. Return one EvalItem per annotation with at least one relevant chunk.

    Annotations are skipped (with a warning) when:
      - The document has no chunks in the DB (not yet ingested)
      - No chunk in the document passes the relevance threshold (chunking gap)

    Args:
        categories:          Optional category filter.
        limit_per_category:  Max annotations per category (default 50).
        token_threshold:     Min token overlap to mark a chunk relevant (default 0.5).
    """
    # 1. Sample annotations
    data = load_annotations()
    sampled = sample_annotations(
        data, categories=categories, limit_per_category=limit_per_category
    )
    logger.info("Sampled %d annotations across categories", len(sampled))

    # 2. Fetch all chunks once
    async with database_connect(False) as pool:
        chunks_by_doc = await _fetch_all_chunks(pool)

    # 3. Build items
    items: List[EvalItem] = []
    seen_ids: set[str] = set()
    skipped_no_doc = 0
    skipped_no_match = 0

    for doc_name, ann in sampled:
        doc_chunks = chunks_by_doc.get(doc_name, [])
        if not doc_chunks:
            skipped_no_doc += 1
            continue

        relevant_ids = _label_relevant_chunks(ann, doc_chunks, token_threshold)
        if not relevant_ids:
            skipped_no_match += 1
            continue

        item_id = make_item_id(DATASET_NAME, doc_name, ann.category, ann.start_char)
        if item_id in seen_ids:
            continue
        seen_ids.add(item_id)

        items.append(
            EvalItem(
                id=item_id,
                input={
                    "query": ann.text,
                    "category": ann.category,
                    "document_name": doc_name,
                },
                expected_output={
                    "document_name": doc_name,
                    "relevant_chunk_ids": sorted(relevant_ids),
                },
                metadata={
                    "category": ann.category,
                    "document_name": doc_name,
                    "start_char": ann.start_char,
                },
            )
        )

    logger.info(
        "Retrieval items: %d built, %d skipped (no doc in DB), "
        "%d skipped (no chunk match)",
        len(items),
        skipped_no_doc,
        skipped_no_match,
    )
    if skipped_no_doc:
        logger.warning(
            "%d annotations skipped — their documents are not ingested yet. "
            "Run `make backend-contracts` first.",
            skipped_no_doc,
        )

    return items
