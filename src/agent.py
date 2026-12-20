import difflib
import json
import logging
import math
import time
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from decimal import Decimal
from typing import Any, Literal

import asyncpg
import pydantic_core
from langfuse.openai import AsyncOpenAI
from pydantic_ai import Agent, ModelRetry, RunContext
from pydantic_ai.messages import ToolCallPart, ToolReturnPart

from src.citations import extract_citations, normalize_doc_name, verify_citations
from src.database import database_connect, fetch_vector_search
from src.hybrid import hybrid_contract_search
from src.memory import to_model_messages
from src.models import Deps
from src.rerank import RERANK_CANDIDATES, RERANK_ENABLED, rerank_chunks
from src.run_limits import run_with_step_cap
from src.tracing import get_langfuse, observe

logger = logging.getLogger("agentic_rag.agent")

EMBEDDING_MODEL = "text-embedding-3-small"
RESULT_LIMIT = 8
MAX_PRODUCT_LIMIT = 20
MAX_CONTEXT_WINDOW = 3
# How many times the model may be told to fix a tool call (ModelRetry) before the
# tool stops asking and reports "no results" as a normal answer instead.
TOOL_RETRIES = 2

# L2 distance above which the *closest* hit is treated as "probably not relevant".
# Calibrated on text-embedding-3-small (unit-length vectors) against this database:
# on-topic queries have a best hit around 0.9–1.1, off-topic ones ("chocolate cake
# recipe" vs. contracts, "quantum physics textbook" vs. products) sit at ≥ 1.25.
WEAK_MATCH_DISTANCE = 1.25

# Each agent run and direct search opens its own pool for the length of one request.
# Three connections cover the agent's parallel tool calls; with the eval's 8
# concurrent cases that is at most 24 connections, instead of 80 with asyncpg's
# default pool of 10 (Postgres allows 100 by default).
REQUEST_POOL_SIZE = {"min_size": 1, "max_size": 3}

# Most questions need 2–4 model requests; past 8 the agent is going in circles.
AGENT_REQUEST_LIMIT = 8
STEP_LIMIT_ANSWER = (
    "I couldn't finish this within the step limit. Please narrow the question, "
    "for example by naming the contract."
)
# Tools whose results are contract text that answers can be cited from.
CONTRACT_TEXT_TOOLS = ("retrieve_contracts", "get_chunk_context")

ProductGender = Literal["Men", "Women", "Unisex", "Kids"]


# ---------------------------------------------------------------------------
# Small shared helpers
# ---------------------------------------------------------------------------

_CACHE_TTL_SECONDS = 300
_cache: dict[str, tuple[float, Any]] = {}


async def _cached(key: str, loader: Callable[[], Awaitable[Any]]) -> Any:
    """Caches slow-changing lookups (categories, document names) for a few minutes.

    Empty results are not cached, so a lookup made before ingestion doesn't stick.
    """
    hit = _cache.get(key)
    if hit and time.monotonic() - hit[0] < _CACHE_TTL_SECONDS:
        return hit[1]
    value = await loader()
    if value:
        _cache[key] = (time.monotonic(), value)
    return value


async def _embed(openai: AsyncOpenAI, text: str) -> str:
    """Embeds text and returns it in the JSON form pgvector accepts as a parameter."""
    embedding = await openai.embeddings.create(input=text, model=EMBEDDING_MODEL)
    return pydantic_core.to_json(embedding.data[0].embedding).decode()


def _retry_or_report(context: RunContext[Deps], message: str) -> str:
    """Sends the model back to fix its call while it has retries left.

    Once they are used up, the message comes back as an ordinary tool result, so a
    question that genuinely has no answer in the data never fails the whole run.
    """
    if context.retry < context.max_retries:
        raise ModelRetry(message)
    return f"NO RESULTS: {message}"


def _weak_match_note(best_distance: float) -> str:
    if best_distance <= WEAK_MATCH_DISTANCE:
        return ""
    return (
        f"⚠️ LOW RELEVANCE: the closest match is at distance {best_distance:.3f} "
        f"(relevant matches are usually below {WEAK_MATCH_DISTANCE}). These results are "
        "probably not what was asked for: try different wording or filters, or tell the "
        "user nothing relevant was found.\n\n"
    )


@contextmanager
def _tool_span(name: str, span_input: dict[str, Any]) -> Iterator[Any]:
    """Wraps a tool body in a Langfuse tool observation that records retries and errors."""
    lf = get_langfuse()
    with lf.start_as_current_observation(
        name=name, as_type="tool", input=span_input
    ) as span:
        try:
            yield span
        except ModelRetry as exc:
            span.update(
                output={"retry": exc.message},
                level="WARNING",
                status_message=exc.message,
            )
            raise
        except Exception as exc:
            span.update(
                output={"error": str(exc)}, level="ERROR", status_message=str(exc)
            )
            raise


# ---------------------------------------------------------------------------
# Contract categories and document names
# ---------------------------------------------------------------------------


async def _valid_categories(pool: asyncpg.Pool) -> list[str]:
    async def load() -> list[str]:
        rows = await pool.fetch(
            "SELECT DISTINCT cat FROM contracts, unnest(category) AS cat ORDER BY cat"
        )
        return [r["cat"] for r in rows if r["cat"]]

    return await _cached("contract_categories", load)


async def _resolve_category(pool, requested: str) -> tuple[str, bool]:
    """Fuzzy-match a requested category string against all valid categories in the DB.

    Returns:
        (resolved_category, was_corrected) where `was_corrected` is True if the
        original string was different from the best match found.
    """
    valid_categories = await _valid_categories(pool)

    if not valid_categories:
        logger.warning(
            '_resolve_category: no categories found in DB, using requested value as-is: "%s"',
            requested,
        )
        return requested, False

    # Exact match (case-sensitive) — fast path
    if requested in valid_categories:
        return requested, False

    # Case-insensitive exact match
    lower_map = {cat.lower(): cat for cat in valid_categories}
    if requested.lower() in lower_map:
        resolved = lower_map[requested.lower()]
        logger.info(
            '🔧 [Category Resolved] Case-insensitive match: "%s" → "%s"',
            requested,
            resolved,
        )
        return resolved, True

    # Fuzzy match — finds the closest valid category by character similarity
    matches = difflib.get_close_matches(requested, valid_categories, n=1, cutoff=0.6)
    if matches:
        resolved = matches[0]
        logger.info(
            '🔧 [Category Resolved] Fuzzy match: "%s" → "%s" (similarity cutoff=0.6)',
            requested,
            resolved,
        )
        return resolved, True

    # No match found — log a warning; the query will return 0 results rather than wrong results
    logger.warning(
        '⚠️ [Category Unresolved] No close match found for "%s" among %d valid categories. '
        "Will query as-is (expect 0 results). Valid categories: %s",
        requested,
        len(valid_categories),
        valid_categories,
    )
    return requested, False


async def _document_names(pool: asyncpg.Pool) -> list[str]:
    async def load() -> list[str]:
        rows = await pool.fetch(
            "SELECT DISTINCT document_name FROM contracts ORDER BY document_name"
        )
        return [r["document_name"] for r in rows]

    return await _cached("contract_document_names", load)


async def _match_documents(
    pool: asyncpg.Pool, name_query: str, limit: int
) -> list[tuple[str, float]]:
    """Finds contracts whose file name matches a company, party or title description.

    Returns (document_name, score) pairs, best first:
      2.0  the whole name matches;
      1.5  the query appears inside the name (e.g. a shortened name);
      0–1  the share of the query's words found in the name, each word weighted by
           how rare it is across all names, so "inc" or "agreement" (in almost every
           name) count for little and "ability" counts for a lot. Words are matched
           inside the name with its spaces removed, so "Lime Energy" finds
           "LIMEENERGYCO_...". Names scoring below 0.5 are dropped.
    """
    query = normalize_doc_name(name_query)
    if not query:
        return []
    names = await _document_names(pool)
    normalized = {name: normalize_doc_name(name) for name in names}

    exact = [name for name, norm in normalized.items() if norm == query]
    if exact:
        return [(name, 2.0) for name in exact[:limit]]

    contained = [name for name, norm in normalized.items() if query in norm]
    if contained:
        return [(name, 1.5) for name in contained[:limit]]

    words = set(query.split())
    compact = {name: norm.replace(" ", "") for name, norm in normalized.items()}
    total = len(compact)
    weight = {
        word: math.log((total + 1) / (1 + sum(word in c for c in compact.values())))
        for word in words
    }
    if sum(weight.values()) == 0:  # every word is in every name: count them equally
        weight = dict.fromkeys(words, 1.0)
    weight_sum = sum(weight.values())

    scored = []
    for name, norm in normalized.items():
        score = (
            sum(w for word, w in weight.items() if word in compact[name]) / weight_sum
        )
        if score >= 0.5:
            ratio = difflib.SequenceMatcher(None, query, norm).ratio()
            scored.append((score, ratio, name))
    scored.sort(key=lambda s: (-s[0], -s[1]))
    return [(name, score) for score, _, name in scored[:limit]]


async def _resolve_document(
    context: RunContext[Deps], document_name: str
) -> tuple[str | None, str]:
    """Pins a model-supplied document name to exactly one contract.

    Returns (document_name, "") on success. Otherwise returns (None, message), where
    the message lists the candidates so the model can choose or call list_contracts.
    """
    matches = await _match_documents(context.deps.pool, document_name, limit=6)
    if not matches:
        return None, (
            f'No contract matches "{document_name}". Call list_contracts with a company '
            "or party name to find the exact document_name."
        )
    if len(matches) == 1 or matches[0][1] > matches[1][1]:
        return matches[0][0], ""
    candidates = "\n".join(f"- {name}" for name, _ in matches)
    return None, (
        f'"{document_name}" matches more than one contract. Call again with one of '
        f"these exact document_name values:\n{candidates}"
    )


def _format_contract_rows(rows: list[asyncpg.Record]) -> str:
    return "\n\n".join(
        f"# {row['document_name']} (chunk {row['chunk_id']}, page ~{row['page'] or 'N/A'}) "
        f"[Categories: {', '.join(row['category'])}]\n{row['text']}\n"
        for row in rows
    )


SYSTEM_PROMPT = """\
You are a research assistant with tools over two data sources. Work step by step: find
out what exists, narrow the search, check what came back, and search again if needed
before you answer.

## Product catalog (clothing, shoes, accessories; prices in INR)
- `retrieve_products`: search by meaning. Put what the item *is* in `search_query`
  ("running shoes", "floral dress") and hard constraints in the filters (price range,
  brand, gender, colour), not in the query text.
- If a filtered search finds nothing, relax one filter at a time and tell the user
  which constraint you relaxed.

## Legal contracts (CUAD business agreements: licensing, distribution, franchise, etc.)
- `list_contracts`: find contracts by company/party name or title words, or by a clause
  category they contain. When the user names or describes a specific contract, call
  this FIRST to get its exact `document_name`.
- `list_contract_categories`: the exact clause categories you can filter on. Call it
  when you are not sure of a category's exact name.
- `retrieve_contracts`: search contract text by meaning, optionally restricted to one
  `document_name` and/or one clause `category`. Always pass `document_name` when the
  question is about a specific contract.
- `get_chunk_context`: read the chunks around a result when a clause looks cut off or
  refers to definitions or sections you have not seen.

## Answering
- Answer only from retrieved text. Cite contracts by document name and chunk (pages
  are approximate).
- If a tool reports LOW RELEVANCE or NO RESULTS, say you could not find it rather than
  guessing.
- If the question spans both sources, use both.
- If the user refers to "the" contract but list_contracts finds several, ask which one
  they mean (show a few names) instead of searching all of them.
"""

_agent: Agent | None = None


def get_agent() -> Agent:
    """Lazily initializes and returns the Pydantic AI Agent with its tools attached."""
    global _agent
    if _agent is not None:
        return _agent

    agent = Agent(
        "openai:gpt-4o-mini",
        deps_type=Deps,
        # Plain-text answers: asking gpt-4o-mini for a structured answer with citations
        # (output tool or native JSON) made it read chunk after chunk, 6.6-7.6 tool
        # calls per question instead of 2.1. Citations are extracted afterwards.
        instructions=SYSTEM_PROMPT,
    )

    @agent.tool(retries=TOOL_RETRIES)
    async def retrieve_products(
        context: RunContext[Deps],
        search_query: str,
        min_price_inr: float | None = None,
        max_price_inr: float | None = None,
        brand: str | None = None,
        gender: ProductGender | None = None,
        color: str | None = None,
        limit: int = RESULT_LIMIT,
    ) -> str:
        """Search the product catalog by meaning, optionally narrowed by structured filters.

        Use this for products, clothing, shoes, accessories, brands, prices or shopping.
        Each result shows brand, gender, price (INR), colour and description.

        Args:
            search_query: What the product is, e.g. "running shoes" or "floral summer dress".
            min_price_inr: Lowest price in INR, inclusive.
            max_price_inr: Highest price in INR, inclusive.
            brand: Brand name; partial and case-insensitive (e.g. "nike").
            gender: Men, Women, Unisex or Kids. Men and Women also include Unisex items.
            color: Primary colour; partial and case-insensitive (e.g. "black", "navy").
            limit: How many products to return, 1 to 20.
        """
        filters = {
            "min_price_inr": min_price_inr,
            "max_price_inr": max_price_inr,
            "brand": brand,
            "gender": gender,
            "color": color,
        }
        active_filters = {k: v for k, v in filters.items() if v is not None}
        logger.info(
            'Tool [retrieve_products] search_query="%s" filters=%s',
            search_query,
            active_filters,
        )
        with _tool_span(
            "tool_retrieve_products",
            {"search_query": search_query, "filters": active_filters, "limit": limit},
        ) as span:
            params: list[Any] = [await _embed(context.deps.openai, search_query)]
            conditions: list[str] = []

            def where(condition: str, value: Any) -> None:
                params.append(value)
                conditions.append(condition.replace("?", f"${len(params)}"))

            if min_price_inr is not None:
                where("priceinr >= ?", Decimal(str(min_price_inr)))
            if max_price_inr is not None:
                where("priceinr <= ?", Decimal(str(max_price_inr)))
            if brand:
                where("productbrand ILIKE ?", f"%{brand.strip()}%")
            if gender in ("Men", "Women"):
                where("gender = ANY(?)", [gender, "Unisex"])
            elif gender:
                where("gender = ?", gender)
            if color:
                where("primarycolor ILIKE ?", f"%{color.strip()}%")
            params.append(max(1, min(limit, MAX_PRODUCT_LIMIT)))

            where_sql = f"WHERE {' AND '.join(conditions)}" if conditions else ""
            rows = await fetch_vector_search(
                context.deps.pool,
                f"""
                SELECT productid, productname, productbrand, gender, priceinr,
                       primarycolor, description, (embedding <-> $1) AS distance
                FROM products
                {where_sql}
                ORDER BY embedding <-> $1
                LIMIT ${len(params)}
                """,
                *params,
                filtered=bool(conditions),
            )
            logger.info("Tool [retrieve_products] retrieved %d product rows", len(rows))
            span.update(
                output={"retrieved_count": len(rows), "filters": active_filters}
            )

            if not rows:
                return _retry_or_report(
                    context,
                    f"No products match the filters {active_filters}. Relax or drop one "
                    "filter (e.g. widen the price range or remove the colour) and search "
                    "again, then tell the user which constraint you relaxed.",
                )

            return _weak_match_note(float(rows[0]["distance"])) + "\n\n".join(
                f"# {row['productid']} {row['productname']}\n"
                f"Brand: {row['productbrand']} | Gender: {row['gender']} | "
                f"Price: ₹{float(row['priceinr']):,.0f} | Colour: {row['primarycolor']}\n"
                f"{row['description']}\n"
                for row in rows
            )

    @agent.tool(retries=TOOL_RETRIES)
    async def retrieve_contracts(
        context: RunContext[Deps],
        search_query: str,
        category: str | None = None,
        document_name: str | None = None,
    ) -> str:
        """Search legal contract text by meaning, optionally within one contract and/or clause category.

        Use this for contracts, agreements, clauses, legal terms, licensing, franchising or
        any business/legal topic.

        Args:
            search_query: What the clause or passage is about, e.g. "termination on 30 days notice".
            category: Optional clause category to filter by, e.g. "Governing Law" or
                "Cap On Liability". Call list_contract_categories for the full list.
            document_name: Optional contract to search within. Prefer the exact name from
                list_contracts; a company name or close variant also works if it is unambiguous.
        """
        filter_active = bool(category or document_name)
        logger.info(
            '🔍 [Metadata Filtering %s] Tool [retrieve_contracts] search_query="%s" category=%s document=%s',
            "ACTIVE" if filter_active else "INACTIVE",
            search_query,
            category,
            document_name,
        )

        with _tool_span(
            "tool_retrieve_contracts",
            {
                "search_query": search_query,
                "category": category,
                "document_name": document_name,
                "metadata_filter_active": filter_active,
            },
        ) as span:
            pool = context.deps.pool
            embedding_json = await _embed(context.deps.openai, search_query)

            if document_name:
                resolved, problem = await _resolve_document(context, document_name)
                if resolved is None:
                    return _retry_or_report(context, problem)
                document_name = resolved

            if category:
                # Validate & fuzzy-correct the LLM-provided category before querying
                category, was_corrected = await _resolve_category(pool, category)
                if was_corrected:
                    logger.info(
                        'Category auto-corrected to "%s" via fuzzy matching', category
                    )

            # Meaning (vector) and exact wording (full-text) rankings, blended. Across
            # all contracts, a wider pool is reranked by the LLM before the top 8 return.
            rerank = RERANK_ENABLED and not document_name
            rows = await hybrid_contract_search(
                pool,
                embedding_json,
                search_query,
                document_name=document_name,
                category=category,
                limit=RERANK_CANDIDATES if rerank else RESULT_LIMIT,
            )
            if rerank:
                with get_langfuse().start_as_current_observation(
                    name="rerank_contract_chunks",
                    as_type="span",
                    input={
                        "query": search_query,
                        "fused_ids": [r["contract_id"] for r in rows],
                    },
                ) as rerank_span:
                    rows = await rerank_chunks(
                        context.deps.openai, search_query, rows, top_n=RESULT_LIMIT
                    )
                    rerank_span.update(
                        output={"reranked_ids": [r["contract_id"] for r in rows]}
                    )

            logger.info(
                '📊 [Metadata Filtering Results] Retrieved %d contract chunks (category="%s", document="%s")',
                len(rows),
                category or "None",
                document_name or "None",
            )
            for idx, row in enumerate(rows, 1):
                has_target = category in row["category"] if category else True
                logger.info(
                    '  ├─ [%d/%d] doc="%s" chunk=%d page=%s dist=%.4f cats=%s %s',
                    idx,
                    len(rows),
                    row["document_name"],
                    row["chunk_id"],
                    row["page"] or "N/A",
                    float(row["distance"]),
                    row["category"],
                    "✅ MATCH" if has_target else "❌ MISMATCH",
                )

            span.update(
                output={
                    "retrieved_count": len(rows),
                    "category": category,
                    "document_name": document_name,
                    "filter_active": filter_active,
                }
            )

            if not rows:
                if document_name and category:
                    hint = (
                        f'"{document_name}" has no chunk tagged "{category}". Search the '
                        "same document without the category; the clause may be untagged "
                        "or the contract may simply not have one."
                    )
                elif category:
                    hint = (
                        f'No chunks are tagged "{category}". Call list_contract_categories '
                        "for the exact names, or search without a category."
                    )
                else:
                    hint = "Nothing matched. Try different wording or fewer filters."
                return _retry_or_report(context, hint)

            # Blended order isn't distance order, so judge relevance by the closest row.
            best = min(float(r["distance"]) for r in rows)
            return _weak_match_note(best) + _format_contract_rows(rows)

    @agent.tool(retries=TOOL_RETRIES)
    async def list_contracts(
        context: RunContext[Deps],
        name_query: str | None = None,
        category: str | None = None,
        limit: int = 20,
    ) -> str:
        """Find contracts by company/party name or title words, and/or by a clause category they contain.

        Call this before retrieve_contracts whenever the user refers to a specific contract,
        so you can pass its exact document_name. With no arguments it lists contracts.

        Args:
            name_query: Company, party or title words, e.g. "Lime Energy distributor".
            category: Only contracts with at least one chunk tagged with this clause category.
            limit: Maximum contracts to list, 1 to 50.
        """
        limit = max(1, min(limit, 50))
        with _tool_span(
            "tool_list_contracts",
            {"name_query": name_query, "category": category, "limit": limit},
        ) as span:
            pool = context.deps.pool
            if category:
                category, _ = await _resolve_category(pool, category)

            if name_query:
                candidates = [
                    name
                    for name, _ in await _match_documents(pool, name_query, limit=200)
                ]
            else:
                candidates = await _document_names(pool)

            if category:
                with_category = {
                    r["document_name"]
                    for r in await pool.fetch(
                        "SELECT DISTINCT document_name FROM contracts WHERE $1 = ANY(category)",
                        category,
                    )
                }
                candidates = [name for name in candidates if name in with_category]

            span.update(output={"matched_count": len(candidates)})
            if not candidates:
                criteria = " and ".join(
                    part
                    for part in (
                        f'name "{name_query}"' if name_query else "",
                        f'category "{category}"' if category else "",
                    )
                    if part
                )
                return _retry_or_report(
                    context,
                    f"No contracts match {criteria}. Try fewer or different name words "
                    "(a company name alone usually works best).",
                )

            shown = candidates[:limit]
            rows = await pool.fetch(
                """
                SELECT c.document_name,
                       count(DISTINCT c.chunk_id) AS chunks,
                       array_remove(array_agg(DISTINCT cat ORDER BY cat), 'Uncategorized') AS cats
                FROM contracts c
                LEFT JOIN LATERAL unnest(c.category) AS cat ON true
                WHERE c.document_name = ANY($1)
                GROUP BY c.document_name
                """,
                shown,
            )
            by_name = {r["document_name"]: r for r in rows}
            lines = [
                f"{len(candidates)} contract(s) match"
                + (
                    f"; showing the first {len(shown)}"
                    if len(candidates) > len(shown)
                    else ""
                )
                + ". Pass the exact document_name to retrieve_contracts or get_chunk_context."
            ]
            for name in shown:
                row = by_name.get(name)
                if row is None:
                    continue
                cats = ", ".join(row["cats"] or []) or "none tagged"
                lines.append(
                    f"- {name} ({row['chunks']} chunks) — clause categories: {cats}"
                )
            return "\n".join(lines)

    @agent.tool(retries=TOOL_RETRIES)
    async def list_contract_categories(context: RunContext[Deps]) -> str:
        """List every clause category you can filter contracts by, with how many contracts contain each."""
        with _tool_span("tool_list_contract_categories", {}) as span:

            async def load() -> list[tuple[str, int]]:
                rows = await context.deps.pool.fetch(
                    """
                    SELECT cat, count(DISTINCT document_name) AS contracts
                    FROM contracts, unnest(category) AS cat
                    WHERE cat <> 'Uncategorized'
                    GROUP BY cat
                    ORDER BY cat
                    """
                )
                return [(r["cat"], r["contracts"]) for r in rows]

            categories = await _cached("contract_category_counts", load)
            span.update(output={"category_count": len(categories)})
            if not categories:
                return "NO RESULTS: no contract chunks are tagged with categories yet."
            return "Clause categories (contracts containing each):\n" + "\n".join(
                f"- {cat} ({count})" for cat, count in categories
            )

    @agent.tool(retries=TOOL_RETRIES)
    async def get_chunk_context(
        context: RunContext[Deps],
        document_name: str,
        chunk_id: int,
        window: int = 1,
    ) -> str:
        """Read a contract chunk together with its neighbouring chunks, in document order.

        Use this when a retrieved clause looks cut off, or refers to definitions or sections
        you have not seen. Adjacent chunks overlap slightly.

        Args:
            document_name: The contract, as shown in a retrieve_contracts or list_contracts result.
            chunk_id: The chunk number shown in that result.
            window: How many chunks to include on each side, 1 to 3.
        """
        window = max(1, min(window, MAX_CONTEXT_WINDOW))
        with _tool_span(
            "tool_get_chunk_context",
            {"document_name": document_name, "chunk_id": chunk_id, "window": window},
        ) as span:
            resolved, problem = await _resolve_document(context, document_name)
            if resolved is None:
                return _retry_or_report(context, problem)

            rows = await context.deps.pool.fetch(
                """
                SELECT document_name, chunk_id, page, text, category
                FROM contracts
                WHERE document_name = $1 AND chunk_id BETWEEN $2 AND $3
                ORDER BY chunk_id
                """,
                resolved,
                chunk_id - window,
                chunk_id + window,
            )
            span.update(output={"document_name": resolved, "chunk_count": len(rows)})
            if not rows:
                last = await context.deps.pool.fetchval(
                    "SELECT max(chunk_id) FROM contracts WHERE document_name = $1",
                    resolved,
                )
                return _retry_or_report(
                    context,
                    f'"{resolved}" has chunks 0 to {last}; chunk {chunk_id} is out of range.',
                )
            return _format_contract_rows(rows)

    _agent = agent
    return _agent


async def run_agent(question: str) -> str:
    """Executes the Pydantic AI agent against the catalog database."""
    details = await run_agent_with_details(question)
    return details["output"]


def _collect_tool_calls(messages: list[Any]) -> list[dict[str, Any]]:
    """Pairs each tool call in a run with its result, in call order."""
    tool_calls: list[dict[str, Any]] = []
    call_map: dict[str, dict[str, Any]] = {}
    for msg in messages:
        if not hasattr(msg, "parts"):
            continue
        for part in msg.parts:
            if isinstance(part, ToolCallPart):
                tool_data = {
                    "tool_name": part.tool_name,
                    "args": part.args if isinstance(part.args, dict) else {},
                    "tool_call_id": getattr(part, "tool_call_id", None),
                    "result": None,
                }
                if isinstance(part.args, str):
                    try:
                        tool_data["args"] = json.loads(part.args)
                    except Exception:
                        tool_data["args"] = {"raw": part.args}
                tool_calls.append(tool_data)
                if tool_data["tool_call_id"]:
                    call_map[tool_data["tool_call_id"]] = tool_data
            elif isinstance(part, ToolReturnPart):
                call_id = getattr(part, "tool_call_id", None)
                if call_id and call_id in call_map:
                    call_map[call_id]["result"] = part.content
                else:
                    for tc in reversed(tool_calls):
                        if tc["tool_name"] == part.tool_name and tc["result"] is None:
                            tc["result"] = part.content
                            break
    return tool_calls


def contract_passages(tool_calls: list[dict[str, Any]]) -> str:
    """The contract text the agent retrieved, with chunk headings, for citing."""
    return "\n\n".join(
        tc["result"]
        for tc in tool_calls
        if tc["tool_name"] in CONTRACT_TEXT_TOOLS and isinstance(tc.get("result"), str)
    )


@observe(name="run_agent_with_details", as_type="agent")
async def run_agent_with_details(
    question: str, history: list[dict[str, Any]] | None = None
) -> dict[str, Any]:
    """Executes the Pydantic AI agent and returns answer, tool execution trace, and usage."""
    logger.info('Starting agent execution for question="%s"', question)

    lf = get_langfuse()
    lf.set_current_trace_io(input={"question": question})

    openai = AsyncOpenAI()

    async with database_connect(False, **REQUEST_POOL_SIZE) as pool:
        deps = Deps(openai=openai, pool=pool)
        run = await run_with_step_cap(
            get_agent(),
            question,
            deps=deps,
            message_history=to_model_messages(history) or None,
            request_limit=AGENT_REQUEST_LIMIT,
            fallback=STEP_LIMIT_ANSWER,
        )
        tool_calls = _collect_tool_calls(run.messages)
        citations: list[dict[str, Any]] = []
        passages = contract_passages(tool_calls)
        if passages and not run.capped:
            found = await extract_citations(openai, question, run.output, passages)
            citations = await verify_citations(pool, found)

    if run.capped:
        logger.warning(
            'Agent hit the %d-request cap for question="%s"',
            AGENT_REQUEST_LIMIT,
            question,
        )
    output_text = run.output
    usage = run.usage

    input_tokens = getattr(usage, "input_tokens", 0) or 0
    output_tokens = getattr(usage, "output_tokens", 0) or 0
    usage_dict = {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
        "requests": getattr(usage, "requests", 0) or 1,
        "tool_calls_count": len(tool_calls),
    }

    logger.info(
        'Agent completed question="%s" with %d tool calls and %d total tokens',
        question,
        len(tool_calls),
        usage_dict["total_tokens"],
    )

    # Update trace output and usage in Langfuse
    lf.set_current_trace_io(output={"answer": output_text})
    lf.update_current_span(
        metadata={
            "model": "openai:gpt-4o-mini",
            "capped": run.capped,
            "tool_calls_count": len(tool_calls),
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
        }
    )

    return {
        "output": output_text,
        "citations": citations,
        "tool_calls": tool_calls,
        "usage": usage_dict,
        "capped": run.capped,
    }


@observe(name="search_products_direct", as_type="retriever")
async def search_products_direct(query: str, limit: int = 8) -> list[dict[str, Any]]:
    """Performs direct vector similarity search on the products table."""
    logger.info('Direct product search: query="%s", limit=%d', query, limit)

    lf = get_langfuse()
    lf.set_current_trace_io(input={"query": query, "limit": limit})

    openai = AsyncOpenAI()
    embedding = await openai.embeddings.create(
        input=query,
        model="text-embedding-3-small",
    )
    embedding_json = pydantic_core.to_json(embedding.data[0].embedding).decode()

    async with database_connect(False, **REQUEST_POOL_SIZE) as pool:
        rows = await pool.fetch(
            """
            SELECT productid, productname, productbrand, gender, priceinr, description, primarycolor,
                   (embedding <-> $1) AS distance
            FROM products
            ORDER BY embedding <-> $1
            LIMIT $2
            """,
            embedding_json,
            limit,
        )

    results = [
        {
            "productid": r["productid"],
            "productname": r["productname"],
            "productbrand": r["productbrand"],
            "gender": r["gender"],
            "priceinr": float(r["priceinr"]),
            "description": r["description"],
            "primarycolor": r["primarycolor"],
            "distance": float(r["distance"]),
        }
        for r in rows
    ]
    logger.info("Direct product search returned %d items", len(results))
    lf.set_current_trace_io(output={"result_count": len(results)})
    return results


@observe(name="search_contracts_direct", as_type="retriever")
async def search_contracts_direct(
    query: str,
    limit: int = 8,
    category: str | None = None,
) -> list[dict[str, Any]]:
    """Performs direct vector similarity search on the contracts table with optional category filtering."""
    filter_active = bool(category)
    if filter_active:
        logger.info(
            '🔍 [Metadata Filtering ACTIVE] Direct contracts search: category="%s", query="%s", limit=%d',
            category,
            query,
            limit,
        )
    else:
        logger.info(
            '🔍 [Metadata Filtering INACTIVE] Direct contracts search: unconstrained query="%s", limit=%d',
            query,
            limit,
        )

    lf = get_langfuse()
    lf.set_current_trace_io(
        input={"query": query, "limit": limit, "category": category}
    )

    openai = AsyncOpenAI()
    embedding = await openai.embeddings.create(
        input=query,
        model="text-embedding-3-small",
    )
    embedding_json = pydantic_core.to_json(embedding.data[0].embedding).decode()

    async with database_connect(False, **REQUEST_POOL_SIZE) as pool:
        if category:
            logger.info(
                '⚡ Executing GIN-indexed array containment query: WHERE $3 = ANY(category) [category="%s"]',
                category,
            )
            rows = await pool.fetch(
                """
                SELECT contract_id, document_name, chunk_id, page, text, category,
                       (embedding <-> $1) AS distance
                FROM contracts
                WHERE $3 = ANY(category)
                ORDER BY embedding <-> $1
                LIMIT $2
                """,
                embedding_json,
                limit,
                category,
            )
        else:
            logger.info(
                "⚡ Executing standard vector distance query without category filter"
            )
            rows = await pool.fetch(
                """
                SELECT contract_id, document_name, chunk_id, page, text, category,
                       (embedding <-> $1) AS distance
                FROM contracts
                ORDER BY embedding <-> $1
                LIMIT $2
                """,
                embedding_json,
                limit,
            )

    results = [
        {
            "contract_id": r["contract_id"],
            "document_name": r["document_name"],
            "chunk_id": r["chunk_id"],
            "page": r["page"],
            "text": r["text"],
            "category": list(r["category"]) if r["category"] else [],
            "distance": float(r["distance"]),
        }
        for r in rows
    ]

    logger.info(
        '📊 [Metadata Filtering Results] Direct search returned %d items (category_filter="%s")',
        len(results),
        category or "None",
    )
    for idx, r in enumerate(results, 1):
        has_target = category in r["category"] if category else True
        logger.info(
            '  ├─ [%d/%d] doc="%s" chunk=%d page=%s dist=%.4f cats=%s %s',
            idx,
            len(results),
            r["document_name"],
            r["chunk_id"],
            r["page"] or "N/A",
            r["distance"],
            r["category"],
            "✅ MATCH" if has_target else "❌ MISMATCH",
        )

    lf.set_current_trace_io(
        output={"result_count": len(results), "category": category}
    )
    return results


async def get_contract_categories() -> list[str]:
    """Returns a sorted list of all distinct contract categories currently in the database."""
    async with database_connect(False, **REQUEST_POOL_SIZE) as pool:
        has_cat = await pool.fetchval(
            "SELECT 1 FROM information_schema.columns "
            "WHERE table_name = 'contracts' AND column_name = 'category'"
        )
        if not has_cat:
            return []
        rows = await pool.fetch(
            "SELECT DISTINCT cat FROM contracts, unnest(category) AS cat ORDER BY cat"
        )
        return [r["cat"] for r in rows if r["cat"]]
