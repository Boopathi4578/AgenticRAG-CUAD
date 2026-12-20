# Tier 2: hybrid search, reranking, checked citations, memory, step cap

Status: approved 2026-12-20. Builds on Tier 1 (commit 40280d6).

## Why

Tier 1 lifted the answer eval from correctness 0.22 / faithfulness 0.28 to
0.62 / 0.86, mainly because the agent now finds the right contract (36% → 96%).
Tier 2 aims to push correctness past the 0.65 target, make every answer checkable
against the source text, and let follow-up questions work in the chat.

## Goals

- Better ranking on searches across all contracts (no `document_name`): party
  names, exact legal terms, "which contracts mention …".
- Answers carry citations (contract, chunk, quote); each quote is verified against
  the stored chunk text.
- The chat remembers the recent conversation, so "what about its termination
  clause?" works.
- A question can never loop the agent indefinitely.

## Non-goals

- Keyword search for products (50 rows; vector search is enough).
- Persisting conversations beyond the browser session.
- Changing the planner's routing logic.

## Anti-goals

- Breaking consumers of `run_agent_with_details` / `run_planned_agent`: `output`
  stays a plain string.
- Keeping reranking if the answer eval doesn't improve: it roughly doubles a
  cross-contract search's cost.
- Touching the uncommitted routing-eval work in `evals/run_eval.py` and `Makefile`
  beyond the one place citations must be passed through.

## Constraints

- Postgres 18 + pgvector 0.8.6; no BM25 extension. Built-in full-text search
  (`tsvector`, `ts_rank_cd`) is available.
- Chunks average ~900 tokens. Local cross-encoders read ~512.
- The retrieval eval queries with the exact gold clause text, so it overstates
  keyword search. The answer eval is the yardstick.
- Pydantic AI only applies `system_prompt` when a run starts without history, so
  agents that take `message_history` must use `instructions`.

## Approaches considered (reranking)

| Approach | Trade-off | Decision |
|---|---|---|
| LLM rerank (gpt-4o-mini), cross-contract searches only | Best quality; ~18k extra tokens on those searches | **Chosen**, behind a switch, kept only if the answer eval improves |
| Local cross-encoder | No per-call cost; adds torch (1–2 GB), sees half of each chunk | Rejected |
| No reranking | Free | Fallback if the eval says reranking doesn't pay |

## Design

1. **Hybrid contract search.**
   - Alembic migration `003`: a generated `tsv tsvector` column on `contracts`
     (`to_tsvector('english', text)`) plus a GIN index; `schema.sql` matches.
   - `retrieve_contracts`: top 30 by vector distance and top 30 by
     `ts_rank_cd(tsv, websearch_to_tsquery('english', query))`, same filters on
     both, fused with Reciprocal Rank Fusion (k = 60), top 8 returned.
   - The LOW RELEVANCE check keeps using the best vector distance.
   - If the keyword query matches nothing, it falls back to vector-only.
2. **Reranking** (`RERANK_ENABLED`, default from the eval result). Only when
   `document_name` is not given: fused top 20 → one gpt-4o-mini call returning
   the ordered chunk ids → top 8. On any reranker failure, keep the fused order.
3. **Checked citations.**
   - The agent's `output_type` becomes `Answer(answer: str, citations:
     list[Citation])`, with `Citation(document_name, chunk_id, quote)`.
   - After the run, each quote is checked against that chunk's stored text
     (whitespace- and case-normalised substring); each citation gets `verified`.
   - `run_agent_with_details` returns `output` (the answer string, unchanged
     contract), plus `citations` (list of dicts with `verified`).
   - `run_planned_agent` passes `citations` through (empty for planner replies).
   - The chat page lists citations under the answer, marking unverified ones.
   - The answer eval adds a deterministic `citation_verified_rate` score.
4. **Memory.**
   - `run_planned_agent(question, history=None)` and
     `run_agent_with_details(question, history=None)`, where `history` is a list
     of `{"role": "user"|"assistant", "content": str}`; the last 6 messages are
     converted to Pydantic AI messages and passed as `message_history` to both the
     planner and the retrieval agent.
   - Only plain question/answer text is kept, never tool output, so history stays
     small and the agent re-retrieves what it needs.
   - Both agents switch from `system_prompt` to `instructions`.
   - The chat page passes `st.session_state.messages`; the CLI passes nothing.
5. **Step cap.** `UsageLimits(request_limit=8)` on each retrieval-agent run. When
   it is exceeded, the run returns a short "couldn't finish within the step limit"
   answer with whatever tool calls were made, instead of raising.

## Measurement

Answer eval (410 cases) after steps 1, 2 and 3; compare with the Tier 1 run
(`answer-2026-12-19_19-57-55`: correctness 0.617, faithfulness 0.861). Reranking
stays on only if it beats hybrid-only on correctness without hurting faithfulness.

## Left to the builder

Prompt wording, the reranker prompt, RRF candidate counts within reason, how
citations are laid out on the chat page, tests for the pure functions (RRF fusion,
quote verification, history conversion).
