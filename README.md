# Agentic RAG — Catalogue & Legal Contracts Tool

An Agentic RAG application using **Pydantic AI**, **Langfuse**, **OpenAI**, and **PostgreSQL (`pgvector`)** for intelligent retrieval and synthesis across e-commerce product catalogs and CUAD legal contracts.

---

## Tech Stack

| Layer | Technology |
|---|---|
| Agent Framework | [Pydantic AI](https://ai.pydantic.dev/) |
| LLM / Embeddings | OpenAI `gpt-4o-mini` + `text-embedding-3-small` |
| Vector Database | PostgreSQL + `pgvector` (HNSW index) |
| Observability | [Langfuse v4](https://langfuse.com/) (`@observe`, traces, LLM spans) |
| Evals | [Langfuse Datasets & Experiments](https://langfuse.com/docs/evaluation/experiments/overview) (`run_experiment`, scores) |
| Frontend | Streamlit |
| DB Migrations | Alembic |
| Python | 3.13 (pinned in `.python-version`; 3.15 is not supported yet) |
| Package Manager | [uv](https://docs.astral.sh/uv/) |

---

## Project Structure

```
.
├── app.py                      # Streamlit UI (chat, vector search, DB management)
├── main.py                     # CLI entry point (build / build-contracts / search)
├── data_collect.py             # Downloads CUAD contracts + clause annotations
├── estimate_tokens.py          # Pre-ingestion token & cost estimator
├── sample_products.csv         # E-commerce product catalog (seed data)
├── schema.sql                  # PostgreSQL schema (pgvector, HNSW + GIN indexes)
├── Makefile                    # Convenience targets for dev, ingestion, evals, migrations
├── pyproject.toml              # Project dependencies (uv/hatchling)
├── alembic.ini                 # Alembic migration config
├── alembic/                    # DB migration versions
│   └── versions/
│       ├── 001_stage_1_initial_schema.py
│       └── 002_stage_2_metadata_filtering.py
├── src/
│   ├── agent.py                # Pydantic AI agent + product & contract tools (search, discovery, context)
│   ├── hybrid.py               # Keyword + vector contract search, RRF fusion
│   ├── rerank.py               # Optional LLM reranking (RERANK_ENABLED)
│   ├── citations.py            # Citation extraction + verification against stored text
│   ├── memory.py               # Chat history → agent message history
│   ├── run_limits.py           # Step cap with graceful fallback
│   ├── database.py             # asyncpg pool, schema init, DB health check, migration helpers
│   ├── ingestion.py            # CSV & contract ingestion, chunking, CUAD annotation assignment
│   ├── models.py               # Pydantic dataclasses: ProductData, Deps, ContractAnnotation
│   └── tracing.py              # Langfuse singleton config & @observe re-exports
├── evals/
│   ├── cuad_loader.py          # CUAD JSON loader + multi-signal relevance labelling
│   ├── retrieval_cases.py      # Retrieval eval items (oracle benchmark)
│   ├── answer_cases.py         # Answer eval items (41 NL question templates)
│   ├── langfuse_datasets.py    # Upserts eval items into Langfuse Datasets
│   ├── metrics.py              # Recall@K, Precision@K, MRR, nDCG (pure Python)
│   ├── answer_evaluators.py    # LLM judge (correctness vs all gold passages, faithfulness) + citation check
│   ├── run_eval.py             # Langfuse experiment runner (--mode retrieval|answer|all)
│   └── results/                # Timestamped JSON eval snapshots
└── data/
    ├── contracts/              # Raw CUAD contract .txt files (from data_collect.py)
    └── contracts_annotations.json  # CUAD-QA clause annotations (from data_collect.py)
```

---

## Quick Start

### 1. Clone & install dependencies

```bash
git clone <repo-url>
cd "Agentic RAG - Catalogue Tool"
uv sync
```

### 2. Configure environment

Copy `.env.example` to `.env` and fill in your keys:

```bash
cp .env.example .env
```

```ini
# Required
OPENAI_API_KEY=sk-...

# Langfuse observability (optional but recommended)
LANGFUSE_PUBLIC_KEY=pk-lf-...
LANGFUSE_SECRET_KEY=sk-lf-...
LANGFUSE_HOST=https://cloud.langfuse.com

# PostgreSQL (defaults to local)
POSTGRES_SERVER_DSN=postgresql://postgres:postgres@localhost:5432
POSTGRES_DATABASE=agentic_rag
```

### 3. Collect contract data (first time only)

Downloads ~510 CUAD contract text files and CUAD-QA clause annotations:

```bash
make collect-data
# or: uv run python data_collect.py
```

### 4. Estimate embedding costs (optional)

```bash
make estimate-tokens                        # both products & contracts
uv run python estimate_tokens.py --source products
uv run python estimate_tokens.py --source contracts
```

### 5. Ingest data into pgvector

```bash
make backend-build        # ingest product catalog (sample_products.csv)
make backend-contracts    # ingest CUAD legal contracts
```

### 6. Run the Streamlit UI

```bash
make dev
# or: uv run streamlit run app.py
```

---

## Streamlit UI Features

- 🟢 **Live DB Status Indicator** — real-time PostgreSQL & pgvector health badge with product/contract/category counts
- 💬 **Agentic Chat** — conversational multi-source RAG with expandable step-by-step tool traces and token usage
- 🔎 **Direct Vector Search** — test similarity search on products or contracts without LLM overhead; supports category filtering for contracts
- 🛠️ **DB Management** — initialize schema or re-ingest data with one click
- 📊 **Observability** — full Langfuse traces for all agent decisions, tool calls, and retrieval spans

---

## CLI Reference

```bash
# Ingest product catalog
uv run python main.py build

# Ingest legal contracts
uv run python main.py build-contracts

# Run a natural-language search via the agent
uv run python main.py search "Find comfortable black running shoes"
uv run python main.py search "Show termination clauses for franchise agreements"
```

---

## Agent & Tools

The Pydantic AI agent (`src/agent.py`) uses `gpt-4o-mini` and works in a loop: it finds out what exists, narrows the search, checks what came back and searches again before answering.

| Tool | Description |
|---|---|
| `retrieve_products` | Semantic product search with optional structured filters: `min_price_inr`, `max_price_inr`, `brand`, `gender` (Men/Women also include Unisex), `color`, `limit` (≤ 20). Results include brand, gender, price and colour |
| `list_contracts` | Finds contracts by company/party name or title words (e.g. "Lime Energy distributor") and/or by a clause category they contain; returns exact `document_name`s with their tagged categories |
| `list_contract_categories` | Lists every CUAD clause category in the DB with how many contracts contain it |
| `retrieve_contracts` | Semantic search over contract chunks, optionally restricted to one `document_name` and/or one clause `category` (GIN-indexed array containment, with fuzzy category auto-correction) |
| `get_chunk_context` | Reads a chunk with its neighbours (window 1–3) when a clause is cut off or refers to text not yet seen |

**Self-correction.** When a tool finds nothing (filters too strict, unknown or ambiguous contract name, chunk out of range) it raises `ModelRetry` with a hint, so the model fixes its call — for example by relaxing a filter or picking one of the listed contracts. After `TOOL_RETRIES` (2) attempts the hint comes back as a normal `NO RESULTS:` result, so the run never fails. When the closest match is further than `WEAK_MATCH_DISTANCE` (1.25 L2), results are prefixed with a `LOW RELEVANCE` warning so the agent can say nothing relevant was found instead of answering from unrelated text.

**Hybrid contract search.** `retrieve_contracts` blends two rankings with Reciprocal Rank Fusion (k = 60): the 30 nearest chunks by embedding and the 30 best full-text matches (`tsv` column, English stemming, `ts_rank_cd`; migration `003`). Exact wording such as party names and defined legal terms is found even when the embedding misses it; a query with no searchable words falls back to vector-only. On 41 cross-contract questions it raised precision@8 (top-8 chunks tagged with the asked clause type) from 0.409 (vector only) to 0.485.

**Reranking (off by default).** With `RERANK_ENABLED=true`, searches across all contracts take the fused top 20 and let `gpt-4o-mini` order them before the top 8 return (`src/rerank.py`). It added +0.039 precision@8 (0.524) at roughly twice the cost of those searches; the answer eval can't measure it (almost every eval question names its contract), so it ships off.

**Filtered vector search.** Filtered queries run with `SET LOCAL hnsw.iterative_scan = strict_order` (pgvector ≥ 0.8), so a selective filter still returns a full page of nearest neighbours instead of whatever survived the first HNSW candidate list. The retrieval eval uses the same helper.

**Checked citations.** The agent answers in plain text; then one `gpt-4o-mini` call (`extract_citations`) cites each contract statement from the text the agent retrieved — document, chunk and a verbatim quote — and `verify_citations` checks every quote against the stored contract text (case, quote style, line breaks and `…` gaps ignored; a quote found in another chunk of the same contract has its `chunk_id` corrected). `run_agent_with_details` / `run_planned_agent` return them as `citations` (each with `verified`), the chat page lists them under 📎 Sources, and the answer eval scores `citation_verified_rate`. Citations are not part of the agent's own output on purpose: asked for a structured answer with citations, `gpt-4o-mini` read chunk after chunk (6.6–7.6 tool calls per question instead of 2.1).

**Conversation memory.** `run_planned_agent(question, history=...)` passes the last 6 chat messages (plain text, 2,000 characters each, never tool output) to both the planner and the agent, so follow-ups such as "And does it have an exclusivity clause?" resolve. The chat page sends its conversation; **Clear Chat History** clears it.

**Step cap.** Each agent run is limited to 8 model requests (`AGENT_REQUEST_LIMIT`). A run that hits it returns a short "couldn't finish within the step limit" answer with the tool calls it made (`capped: true`) instead of an error.

Contract names and categories are cached in-process for 5 minutes. All tool calls are wrapped in **Langfuse observations** (`tool_*`); retries are recorded at `WARNING` level.

---

## Database Schema

Two tables backed by `pgvector` HNSW indexes:

```sql
-- Products (e-commerce catalog)
CREATE TABLE products (
    ProductID integer PRIMARY KEY,
    ProductName text, ProductBrand text, Gender text,
    PriceInr decimal(10,2), NumImages integer,
    Description text, PrimaryColor text,
    embedding vector(1536)   -- HNSW index (L2)
);

-- Contracts (CUAD legal contracts, chunked with overlap)
CREATE TABLE contracts (
    contract_id SERIAL PRIMARY KEY,
    document_name TEXT,
    chunk_id INTEGER,
    category TEXT[],          -- GIN-indexed for metadata filtering
    page INTEGER,
    text TEXT,
    embedding vector(1536),   -- HNSW index (L2)
    UNIQUE (document_name, chunk_id)
);
```

Contract text is split into overlapping chunks (~1000 tokens, 200-token overlap) with paragraph-aware boundaries. Each chunk is tagged with CUAD clause categories derived from character-offset overlap with CUAD-QA annotations.

---

## Alembic Migrations

```bash
make migrate          # apply pending migrations (upgrade head)
make rollback         # revert latest migration
make migrate-status   # show current DB revision
make migrate-history  # show full migration history
```

Migrations live in `alembic/versions/`:
- `001` — initial schema (products + contracts Stage 1)
- `002` — Stage 2: adds `category TEXT[]`, `page`, GIN index, renames legacy columns
- `003` — hybrid search: adds the generated `tsv` full-text column and its GIN index on `contracts`

> **Existing databases must run `make migrate` after pulling this change.** Contract search reads the `tsv` column; on a database still at `002`, every `retrieve_contracts` call fails with `UndefinedColumnError`. New databases built from `schema.sql` already include it.

---

## Evaluation Suite (`evals/`)

Benchmarks retrieval quality and answer quality against CUAD ground-truth annotations.
See [`evals/README.md`](evals/README.md) for full details.

### Quick commands

```bash
make eval-smoke       # 5 retrieval cases, no LLM, fast sanity check
make eval-retrieval   # Recall@K / Precision@K / MRR / nDCG (limit=50/category)
make eval-answer      # Correctness + Faithfulness via LLM judge (10/category)
make eval-full        # Full benchmark: retrieval + answer
make eval-routing     # Tool routing: plan vs. clarify, intent, tools (49 labelled requests)
```

### Metrics targets

| Metric | Type | Target |
|---|---|---|
| Recall@K | Retrieval (deterministic) | > 0.70 |
| Precision@K | Retrieval (deterministic) | > 0.50 |
| MRR | Retrieval (deterministic) | > 0.60 |
| nDCG@K | Retrieval (deterministic) | > 0.65 |
| Correctness | LLM judge (gpt-4o-mini) | > 0.65 |
| Faithfulness | LLM judge (gpt-4o-mini) | > 0.80 |

Each run is recorded in Langfuse as a dataset run (Datasets → `cuad-retrieval` / `cuad-answer` → Runs) with every metric as a score, and saved to `evals/results/{mode}-YYYY-MM-DD_HH-MM-SS.json`. Add `--no-langfuse` to run locally only.

---

## Tests

```bash
uv run --env-file .env pytest -q   # database-backed tests skip without POSTGRES_SERVER_DSN
```

---

## Makefile Targets

```
make help               Show all available commands
make dev                Run Streamlit UI with watchdog auto-reload
make backend-build      Ingest product catalog into pgvector
make backend-contracts  Ingest CUAD legal contracts into pgvector
make backend-search     CLI agent search  (Q="your query")
make collect-data       Download CUAD contracts + clause annotations
make estimate-tokens    Token & cost estimate (SOURCE=products|contracts)
make migrate            Run Alembic migrations (upgrade head)
make rollback           Revert latest Alembic migration
make migrate-status     Show current DB revision
make migrate-history    Show full migration history
make eval-smoke         Smoke test: 5 retrieval cases, no LLM
make eval-retrieval     Full retrieval benchmark
make eval-answer        Answer quality eval (LLM judge)
make eval-full          Full benchmark: retrieval + answer
make eval-routing       Routing eval: planner decision/intent/tools
make eval-routing-full  Routing eval with the full agent (tools actually called)
make lint               Compile-check all Python source files
make clean              Remove __pycache__ and .pyc files
```

---

## Observability with Langfuse

Every agent run, tool call, and direct retrieval is traced via **Langfuse v4**:

- `@observe(name="run_agent_with_details", as_type="agent")` — top-level agent span
- `@observe(name="search_products_direct", as_type="retriever")` — direct product search
- `@observe(name="search_contracts_direct", as_type="retriever")` — direct contract search
- Tool-level observations for every agent tool (`tool_retrieve_products`, `tool_retrieve_contracts`, `tool_list_contracts`, `tool_list_contract_categories`, `tool_get_chunk_context`)

Configure `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, and `LANGFUSE_HOST` in `.env` to enable cloud observability. Traces flush automatically on shutdown via `flush_langfuse()`.
