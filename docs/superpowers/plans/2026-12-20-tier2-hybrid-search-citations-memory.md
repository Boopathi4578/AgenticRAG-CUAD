# Tier 2: Hybrid Search, Reranking, Citations, Memory, Step Cap — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Rank cross-contract searches better, attach verified citations to every answer, remember the recent conversation, and cap agent steps, without changing the `output` string contract.

**Architecture:** New logic lives in small focused modules (`src/hybrid.py`, `src/rerank.py`, `src/citations.py`, `src/memory.py`, `src/run_limits.py`) with pure, unit-tested cores; `src/agent.py` and `src/planner.py` wire them in. Keyword search uses a generated `tsvector` column fused with vector results by Reciprocal Rank Fusion.

**Tech Stack:** Python 3.13, Pydantic AI 2.44, asyncpg, Postgres 18 + pgvector 0.8.6, Alembic, OpenAI `gpt-4o-mini` / `text-embedding-3-small`, Langfuse v4, Streamlit, pytest (new, dev only).

**Spec:** `docs/superpowers/specs/2026-12-20-tier2-hybrid-search-citations-memory-design.md`

## Global Constraints

- `run_agent_with_details` / `run_planned_agent` keep returning `output` as a plain string; new data goes in new keys.
- RRF: k = 60, 30 candidates per ranking, top 8 returned. Rerank: fused top 20 → top 8, only when `document_name` is not given.
- History: last 6 messages, plain `{"role", "content"}` text only.
- Step cap: `UsageLimits(request_limit=8)` per retrieval-agent run.
- Products stay vector-only. Conversations are not persisted.
- Models: `openai:gpt-4o-mini` for agent and reranker; planner keeps `PLANNER_MODEL`.
- `evals/run_eval.py`, `README.md`, `evals/README.md` and `Makefile` carry someone else's uncommitted routing-eval work. Never `git add` those files whole: stage only this plan's hunks (`git diff <file> > /tmp/x.patch`, delete foreign hunks, `git apply --cached /tmp/x.patch`). Don't edit `Makefile`.
- Load env for any command that touches DB/OpenAI: `uv run --env-file .env …`; set `PYDANTIC_AI_NO_BANNER=1`.
- Never run two answer evals at once.

## Review Focus

1. A query with no searchable words ("?", "the", "AT&T's") makes `websearch_to_tsquery` empty → search must fall back to vector-only, never raise. (Task 2)
2. Quotes the model copies with curly quotes, ellipses or re-wrapped lines → still verified when every segment appears in the chunk. (Task 4)
3. A citation naming a contract by short name or a chunk that doesn't exist → `verified: False`, no crash. (Task 4)
4. A reranker reply with unknown, duplicate or too few ids → result is still 8 unique rows, filled from fused order. (Task 3)
5. Long earlier answers in history → each message truncated so history can't blow up the prompt. (Task 6)

---

### Task 1: Test harness and RRF fusion

**Files:**
- Modify: `pyproject.toml` (dev group: `pytest>=8`), `uv.lock` (via `uv lock`)
- Modify: `src/database.py` (move `fetch_vector_search` here from `src/agent.py`; `src/agent.py` imports it so `from src.agent import fetch_vector_search` in `evals/run_eval.py` keeps working)
- Create: `src/hybrid.py`, `tests/__init__.py`, `tests/test_hybrid.py`

**Interfaces:**
- Produces: `rrf_fuse(rankings: list[list[int]], k: int = 60) -> list[int]` — ids ordered by summed `1/(k + rank)` (rank from 1); ties keep first-seen order; ids in several rankings accumulate.
- Produces: `fetch_vector_search(pool, sql, *params, filtered: bool) -> list[asyncpg.Record]` in `src/database.py` (unchanged behaviour).

- [ ] **Step 1: Write failing tests** in `tests/test_hybrid.py`:
  - `test_rrf_prefers_ids_in_both_lists`: `rrf_fuse([[1, 2, 3], [3, 4, 1]])[:2] == [1, 3]`
  - `test_rrf_single_list_keeps_order`: `rrf_fuse([[5, 6, 7]]) == [5, 6, 7]`
  - `test_rrf_empty_list_ignored`: `rrf_fuse([[], [9, 8]]) == [9, 8]`
- [ ] **Step 2:** `uv run pytest tests/test_hybrid.py -q` → FAIL (import error).
- [ ] **Step 3:** Implement `rrf_fuse`; move `fetch_vector_search`.
- [ ] **Step 4:** `uv run pytest -q` → 3 passed; `uv run python -c "from src.agent import fetch_vector_search"` → no error.
- [ ] **Step 5: Commit** `pyproject.toml uv.lock src/database.py src/agent.py src/hybrid.py tests/` — "feat: RRF fusion and pytest harness".

### Task 2: Hybrid contract search

**Files:**
- Create: `alembic/versions/003_hybrid_search.py` (revision `"003_hybrid_search"`, down `"002_stage_2"`)
- Modify: `schema.sql`, `src/hybrid.py`, `src/agent.py` (`retrieve_contracts`), `tests/test_hybrid.py`

**Interfaces:**
- Consumes: `rrf_fuse`, `fetch_vector_search` (Task 1).
- Produces: `async hybrid_contract_search(pool, embedding_json: str, query: str, *, document_name: str | None, category: str | None, limit: int = 8, candidates: int = 30) -> list[asyncpg.Record]` — rows with `contract_id, document_name, chunk_id, page, text, category, distance` (vector distance; computed for keyword-only hits too), in fused order.
- Produces: `keyword_query_is_empty(pool, query: str) -> bool` (true when `websearch_to_tsquery('english', $1)` has no lexemes, i.e. `numnode(...) = 0`).

- [ ] **Step 1:** Migration: `ALTER TABLE contracts ADD COLUMN tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', text)) STORED;` + `CREATE INDEX idx_contracts_tsv ON contracts USING GIN (tsv);` downgrade drops both. Mirror in `schema.sql`.
- [ ] **Step 2:** `uv run --env-file .env alembic upgrade head` → `003_hybrid_search` current; `SELECT count(*) FROM contracts WHERE tsv IS NULL` → 0.
- [ ] **Step 3: Write failing DB-backed tests** (skip with `pytest.mark.skipif` when `POSTGRES_SERVER_DSN` is unset; run with `asyncio.run`):
  - `test_keyword_finds_exact_party_name`: query `"Premier Nutrition Company"` with a zero vector embedding → a `BELLRINGBRANDS` chunk is in the results.
  - `test_empty_tsquery_falls_back_to_vector`: query `"?"` → returns 8 rows, no exception (Review Focus 1).
  - `test_filters_apply_to_both_rankings`: `document_name="ABILITYINC_06_15_2020-EX-4.25-SERVICES AGREEMENT.txt"` → every row has that name.
- [ ] **Step 4:** Run → FAIL. Implement: both candidate queries share the WHERE built from `document_name`/`category`; keyword ranking `ORDER BY ts_rank_cd(tsv, websearch_to_tsquery('english', $q)) DESC` with `tsv @@ query`; fuse by `contract_id`; fetch final rows (with distance) for the fused top `limit`, preserving fused order.
- [ ] **Step 5:** Switch `retrieve_contracts` to `hybrid_contract_search`; LOW RELEVANCE note uses `min(distance)` over returned rows; all existing retry/empty messages unchanged. Update the Tier 1 README tools paragraph (hunk-staged) with one sentence on hybrid search.
- [ ] **Step 6:** `uv run --env-file .env pytest -q` → all pass. Re-run the scripted tool check (`retrieve_contracts` cases from Tier 1: Lime Energy governing law, ambiguous "distributor agreement", "chocolate cake recipe") → same behaviour, chocolate still LOW RELEVANCE.
- [ ] **Step 7: Commit** migration, `schema.sql`, `src/hybrid.py`, `src/agent.py`, tests, README hunk — "feat: hybrid keyword + vector contract search".
- [ ] **Step 8: Measure.** `PYTHONUNBUFFERED=1 uv run --env-file .env python -u -m evals.run_eval --mode answer --answer-limit 10` (background, ~13 min). Record correctness, faithfulness vs Tier 1 (0.617 / 0.861).

### Task 3: LLM reranking for cross-contract searches

**Files:**
- Create: `src/rerank.py`, `tests/test_rerank.py`
- Modify: `src/agent.py` (`retrieve_contracts`). `.env.example` has someone else's edits: document `RERANK_ENABLED` in the README (Task 7), not there.

**Interfaces:**
- Produces: `apply_rerank_order(candidate_ids: list[int], ranked_ids: list[int], top_n: int) -> list[int]` — valid unique ids from `ranked_ids` first, then the rest of `candidate_ids` in order, cut to `top_n`.
- Produces: `async rerank_chunks(openai, query: str, rows: list[asyncpg.Record], top_n: int = 8) -> list[asyncpg.Record]` — one `gpt-4o-mini` call with structured output `{"ranked_ids": list[int]}` (use `client.beta.chat.completions.parse` or `response_format` JSON); on any exception logs a warning and returns `rows[:top_n]`.
- Produces: `RERANK_ENABLED: bool` in `src/rerank.py`, from env `RERANK_ENABLED` (default `"true"` until Step 6 decides).

- [ ] **Step 1: Failing tests** in `tests/test_rerank.py`:
  - `test_rerank_order_respected`: `apply_rerank_order([1,2,3,4], [3,1], 3) == [3,1,2]`
  - `test_unknown_and_duplicate_ids_ignored`: `apply_rerank_order([1,2,3], [9,2,2], 3) == [2,1,3]` (Review Focus 4)
  - `test_short_reply_filled_from_fused`: `apply_rerank_order(list(range(20)), [7], 8) == [7,0,1,2,3,4,5,6]`
- [ ] **Step 2:** Run → FAIL. Implement both functions. Reranker prompt shows each chunk as `[id] document (chunk n)\n<first 1500 chars>`.
- [ ] **Step 3:** In `retrieve_contracts`: when `RERANK_ENABLED` and no `document_name`, call `hybrid_contract_search(..., limit=20)` then `rerank_chunks(..., top_n=8)`; otherwise `limit=8` as before. Wrap the reranker in a Langfuse span `rerank_contract_chunks` with input/output ids.
- [ ] **Step 4:** `uv run pytest -q` → pass. Scripted check: `retrieve_contracts {"search_query": "most favored nation pricing"}` returns 8 rows and the span shows reranked ids.
- [ ] **Step 5: Commit** — "feat: LLM reranking for cross-contract searches".
- [ ] **Step 6: Measure and decide.** Run the answer eval (as Task 2 Step 8). Keep `RERANK_ENABLED` default `true` only if correctness > Task 2's and faithfulness doesn't drop by more than 0.01; otherwise set default `"false"` and commit that one-line change with the numbers in the message.

### Task 4: Checked citations

**Files:**
- Create: `src/citations.py`, `tests/test_citations.py`
- Modify: `src/agent.py`, `src/planner.py`, `evals/answer_evaluators.py`, `evals/run_eval.py` (only `answer_task` and the answer `evaluators=[...]` list; hunk-stage), `app.py` (citations under each answer)

**Interfaces:**
- Produces in `src/citations.py`: `class Citation(BaseModel): document_name: str; chunk_id: int; quote: str`; `class Answer(BaseModel): answer: str; citations: list[Citation] = []`.
- Produces: `quote_in_text(quote: str, text: str) -> bool` — normalise both (casefold, straight quotes for `‘’“”`, collapse whitespace); split the quote on `...`/`…`; true only if every non-empty segment is a substring.
- Produces: `normalize_doc_name(name: str) -> str`, moved here from `src/agent.py` (`_normalize_doc_name`); `src/agent.py` imports it, which avoids a circular import.
- Produces: `async verify_citations(pool, citations: list[Citation]) -> list[dict]` — each dict is `Citation.model_dump() | {"verified": bool}`; looks up the chunk by exact `document_name` first, then by `normalize_doc_name` equality; missing chunk → `False`.
- Produces: `run_agent_with_details(...)` result gains `"citations": list[dict]`; `run_planned_agent` result gains `"citations"` (`[]` for clarification/direct replies).
- Produces in `evals/answer_evaluators.py`: `async citation_check(*, output, **kwargs) -> list[Evaluation]` → one `Evaluation(name="citation_verified_rate", value=verified/total)`; `0.0` with comment "no citations" when the list is empty.

- [ ] **Step 1: Failing tests** in `tests/test_citations.py`:
  - `test_exact_quote_verified`, `test_curly_quotes_and_wrapping_verified`: quote `“shall be governed by\n the laws”` vs text `... "Shall be governed by the laws of Illinois" ...` → True (Review Focus 2)
  - `test_ellipsis_segments_all_required`: `"governed by … Illinois"` True; `"governed by … Texas"` False
  - `test_paraphrase_not_verified`: `"is under Illinois law"` → False
  - DB-backed (skip without DSN): `test_unknown_chunk_is_unverified`: chunk 999 of ABILITYINC → `verified False`; `test_short_doc_name_resolves`: `"ABILITYINC 06 15 2020 EX 4.25 SERVICES AGREEMENT"` chunk 3 with a real quote → True (Review Focus 3)
- [ ] **Step 2:** Run → FAIL; implement `src/citations.py`.
- [ ] **Step 3:** Agent: `output_type=Answer`, `instructions=SYSTEM_PROMPT` (drop `system_prompt`); prompt adds: "Return the answer and, for every contract fact, a citation with the exact document_name, chunk_id and a short verbatim quote from that chunk." In `run_agent_with_details`: `output = run_result.output.answer`; `citations = await verify_citations(pool, run_result.output.citations)` inside the existing pool block; skip `ToolCallPart`/`ToolReturnPart` whose `tool_name == "final_result"` when building `tool_calls`.
- [ ] **Step 4:** Planner passes `details["citations"]` through; `app.py` shows "Sources" under assistant messages (`✅`/`⚠️ unverified` + doc, chunk, quote), also for history replays.
- [ ] **Step 5:** `answer_task` adds `"citations": result.get("citations", [])` to its output; register `citation_check` beside `quality_judge`.
- [ ] **Step 6:** `uv run --env-file .env pytest -q` → pass; `uv run --env-file .env python main.py search "Can the Ability Inc services agreement be terminated for convenience?"` prints an answer; a one-off script calling `run_agent_with_details` on the same question shows ≥1 citation with `verified: True`.
- [ ] **Step 7: Commit** (hunk-stage `evals/run_eval.py`) — "feat: structured answers with verified citations".
- [ ] **Step 8: Measure.** Answer eval; record correctness, faithfulness, `avg_citation_verified_rate`.

### Task 5: Step cap

**Files:**
- Create: `src/run_limits.py`, `tests/test_run_limits.py`
- Modify: `src/agent.py` (`run_agent_with_details`)

**Interfaces:**
- Produces: `@dataclass CappedRun: output: Any; messages: list[ModelMessage]; usage: RunUsage | None; capped: bool`
- Produces: `async run_with_step_cap(agent, prompt: str, *, deps, message_history: list[ModelMessage] | None, request_limit: int, fallback: Any) -> CappedRun` — uses `capture_run_messages()`; on `UsageLimitExceeded` returns `fallback` with the captured messages and `capped=True`.

- [ ] **Step 1: Failing test** `test_cap_returns_fallback`: a throwaway `Agent(FunctionModel(always_call_tool), output_type=str)` with a no-op tool; `run_with_step_cap(..., request_limit=3, fallback="stopped")` → `capped is True`, `output == "stopped"`, ≥ 2 tool calls in `messages`. `test_normal_run_not_capped`: a model that answers immediately → `capped is False`.
- [ ] **Step 2:** Run → FAIL; implement.
- [ ] **Step 3:** `run_agent_with_details` uses it with `request_limit=8` and fallback `Answer(answer="I couldn't finish this within the step limit. Please narrow the question, for example by naming the contract.", citations=[])`; tool-call extraction and usage work from `CappedRun`; add `"capped": bool` to the result and to the Langfuse span metadata.
- [ ] **Step 4:** `uv run pytest -q` → pass. **Commit** — "feat: cap agent steps at 8 requests with graceful fallback".

### Task 6: Conversation memory

**Files:**
- Create: `src/memory.py`, `tests/test_memory.py`
- Modify: `src/agent.py`, `src/planner.py`, `app.py`

**Interfaces:**
- Produces: `to_model_messages(history: list[dict] | None, max_messages: int = 6, max_chars: int = 2000) -> list[ModelMessage]` — keeps the last `max_messages` entries with role `user`/`assistant` and non-empty content; user → `ModelRequest(parts=[UserPromptPart(content)])`, assistant → `ModelResponse(parts=[TextPart(content)])`; content truncated to `max_chars` with a trailing `…`; drops a leading assistant message so history starts with a user turn.
- Produces: `run_agent_with_details(question: str, history: list[dict] | None = None)` and `run_planned_agent(question: str, history: list[dict] | None = None)`; both pass `to_model_messages(history)` as `message_history` (planner: to the planner agent and on to the retrieval agent).

- [ ] **Step 1: Failing tests** in `tests/test_memory.py`:
  - `test_keeps_last_six`: 10 alternating messages → 6 messages, last is the 10th.
  - `test_truncates_long_content`: a 5000-char assistant message → `len(content) == 2001`, ends with `…` (Review Focus 5)
  - `test_starts_with_user`: `[assistant, user, assistant]` → first message is a `ModelRequest`.
  - `test_none_and_empty`: `to_model_messages(None) == []`, skips `{"role": "user", "content": ""}`.
- [ ] **Step 2:** Run → FAIL; implement.
- [ ] **Step 3:** Wire into agent and planner. `app.py`: before appending the new user message, build `history` from `st.session_state.messages` (`role`, `content` only) and pass it to `run_planned_agent`. The clarification flow keeps working: the clarified question is the new turn; prior turns are history.
- [ ] **Step 4:** `uv run pytest -q` → pass. One-off script: `run_planned_agent("What is the governing law of the Lime Energy distributor agreement?")`, then `run_planned_agent("And does it have an exclusivity clause?", history=[...first Q/A...])` → second run's `retrieve_contracts` call has `document_name` = the Lime Energy file.
- [ ] **Step 5:** Manual check in the app (`make dev`): ask the two questions above in one chat; the second is answered about Lime Energy.
- [ ] **Step 6: Commit** — "feat: conversation memory for planner and agent".

### Task 7: Wrap-up

- [ ] **Step 1:** `uv run --env-file .env pytest -q`, `uv run ruff check src tests` (no new findings beyond the pre-existing BLE001/I001/SIM117), `make lint`.
- [ ] **Step 2:** README "Agent & Tools" section (hunk-staged): hybrid search, reranking switch and its eval result, citations, memory, step cap. Commit.
- [ ] **Step 3:** Report: per-step eval table (Tier 1 → hybrid → +rerank → +citations), rerank decision, anything left.
