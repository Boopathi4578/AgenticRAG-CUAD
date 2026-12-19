# Evaluation Walkthrough — Agentic RAG on CUAD

A complete explanation of what was built in `evals/` to measure how well the
RAG pipeline retrieves and answers questions about legal contract clauses.

---

## 1. The Problem We're Solving

Your RAG pipeline has two observable behaviours:

| Behaviour | Question it raises |
|-----------|-------------------|
| Retrieves chunks from pgvector | Are the **right** chunks surfacing? |
| Agent synthesises an answer | Is the answer **correct** and **grounded**? |

Both need to be measured independently. Retrieval quality can be bad while answer
quality looks fine (the model rephrases the wrong chunk convincingly). Retrieval can
be perfect while answer quality is poor (the model ignores the context). Splitting
them gives you a precise diagnosis.

---

## 2. The Ground Truth Source — CUAD

`data/contracts_annotations.json` contains the **CUAD dataset** (Contract Understanding
Atticus Dataset), which was created by lawyers who read 510 contracts and manually
highlighted 13,741 clause spans across 41 categories.

Each entry in the file looks like this:

```json
"LIMEENERGYCO_09_09_1999-EX-10-DISTRIBUTOR AGREEMENT.txt": [
  {
    "category": "Governing Law",
    "start_char": 4821,
    "end_char": 4999,
    "text": "This Agreement shall be governed by and construed in accordance with..."
  },
  ...
]
```

This gives us **exact character offsets** for where every clause lives in every
document — a gold standard most RAG benchmarks don't have.

---

## 3. File Architecture

```
evals/
├── cuad_loader.py        ← loads annotations, relevance logic, sampler
├── retrieval_cases.py    ← builds the retrieval Dataset (offline labelling)
├── answer_cases.py       ← builds the answer Dataset (NL question templates)
├── metrics.py            ← Recall@K, Precision@K, MRR, nDCG — pure Python
├── answer_evaluators.py  ← QualityJudge — one structured LLM call per case
├── run_eval.py           ← CLI runner, shared pool/client, mode switcher
└── results/              ← timestamped JSON snapshots of every run
```

```mermaid
flowchart TD
    A[contracts_annotations.json\n13 741 CUAD spans] --> B[cuad_loader.py\nload + sample]
    B --> C[retrieval_cases.py\noffline chunk labelling]
    B --> D[answer_cases.py\nNL question templates]
    C --> E[pydantic_evals Dataset\nRetrievalInput → RelevanceLabels]
    D --> F[pydantic_evals Dataset\nAnswerInput → AnswerOutput]
    E --> G[metrics.py\nRecall · Precision · MRR · nDCG]
    F --> H[answer_evaluators.py\nQualityJudge — gpt-4o-mini]
    G --> I[Logfire Experiments\n+ results/*.json]
    H --> I
```

---

## 4. Module Deep-Dive

### `cuad_loader.py` — The Foundation

Everything starts here. It loads the annotations JSON and provides three
functions used by both evaluation modes:

**`tokenize(text)`** — splits text into a word-frequency Counter using
`re.findall(r"\b\w+\b", text.lower())`. This is the basis of the soft
similarity signal.

**`is_relevant_chunk(annotation, chunk_text, chunk_start, chunk_end)`** —
the key decision: is this DB chunk relevant to this annotation? It applies
three signals in priority order:

```
Signal 1 — Character-offset overlap (strongest)
  ann.start_char < chunk_end AND ann.end_char > chunk_start
  ↳ Exact same logic as ingestion.py:assign_categories
  ↳ Confidence = 1.0

Signal 2 — Normalised substring containment
  " ".join(ann.text.lower().split()) ⊂ " ".join(chunk.text.lower().split())
  ↳ Catches cases where offsets aren't stored yet
  ↳ Confidence = 0.95

Signal 3 — Token overlap ratio ≥ 0.5
  |tokens(ann) ∩ tokens(chunk)| / |tokens(ann)|
  ↳ Soft fallback for long annotations that span chunk boundaries
  ↳ Confidence = the ratio itself
```

**`sample_annotations(data, categories, limit_per_category, seed=42)`** —
groups annotations by category, then draws `min(limit, len(items))` samples
per category using a seeded RNG for reproducibility.

---

### `retrieval_cases.py` — Oracle Benchmark

This builds what we call an **oracle / evidence retrieval benchmark**.

**Why use the gold clause text as the query?**  
It's the hardest meaningful test: if the vector store can't retrieve the chunk
containing the exact text it was ingested from, something is fundamentally wrong
with chunking, embedding, or distance thresholds. The score from this mode is an
**upper bound** — any realistic NL query will score equal or lower.

**Build steps** (runs once before any eval calls):

```
1. Sample CUAD annotations → (doc_name, Annotation) pairs
2. Fetch ALL chunks from DB in one query, grouped by document_name
3. For each annotation:
   a. Look up the document's chunks
   b. Run is_relevant_chunk() against every chunk
   c. Collect the frozenset of relevant chunk_ids → RelevanceLabels
4. Build a Case per annotation
5. Return Dataset[RetrievalInput, List[Dict], RelevanceLabels]
```

This offline labelling is crucial — it means **zero DB queries during the eval run
itself** (only the embedding API call + pgvector query per case, which is what
we're actually testing).

The `RetrievalInput` carries:

```python
@dataclass(frozen=True)
class RetrievalInput:
    query: str           # gold clause text as query
    category: str        # used as metadata filter (WHERE $n = ANY(category))
    document_name: str   # for analysis only — not sent to retrieval
    gold_text: str       # alias of query, available to evaluators
    k: int = 8           # retrieval depth
```

---

### `answer_cases.py` — Realistic End-to-End Eval

Instead of using gold text as the query, this module generates **natural-language
questions** that a real user would ask.

All 41 CUAD categories have bespoke templates. Examples:

| Category | Question template |
|----------|------------------|
| Governing Law | *"Which jurisdiction's laws govern {doc_short}, and where must disputes be resolved?"* |
| Anti-Assignment | *"Can either party in {doc_short} assign this agreement to a third party without the other party's prior written consent?"* |
| Termination For Convenience | *"Can either party terminate {doc_short} for convenience without cause? What notice period is required?"* |
| Audit Rights | *"What audit or inspection rights do the parties have under {doc_short}?"* |

The `AnswerInput` dataclass deliberately puts `gold_text` inside the **input** (not
in `expected_output`) to keep the `Dataset` type parameters clean — the judge
reads it via `ctx.inputs.gold_text`, not `ctx.expected_output`.

---

### `metrics.py` — Retrieval Metrics (Pure Python, No LLM)

Four standard IR metrics, each a `@dataclass` `Evaluator` subclass:

#### Recall@K
> What fraction of ALL relevant chunks did we retrieve in the top K?

```
Recall@K = |relevant ∩ retrieved[:K]| / |relevant|
```
Low recall with high MRR = the first hit is correct but the annotation spans
many chunks you're not surfacing.

#### Precision@K
> Of the K chunks we returned, what fraction were actually relevant?

```
Precision@K = |relevant ∩ retrieved[:K]| / K
```
High precision + low recall = tight, accurate retrieval but missing coverage.

#### MRR (Mean Reciprocal Rank)
> How early does the first relevant chunk appear?

```
MRR = 1 / rank_of_first_relevant   (0 if none in top-K)
```
MRR = 1.0 means the very first result is always relevant. This is the metric
your system scores highest on (~0.90), which means the **ranking is strong**.

#### nDCG@K (Normalised Discounted Cumulative Gain)
> Ranks-weighted measure — being relevant at position 1 is worth more than at K.

```
DCG@K  = Σ 1/log₂(rank+1)  for each relevant result in top-K
IDCG@K = DCG of the perfect ranking (all relevant results first)
nDCG@K = DCG@K / IDCG@K
```

---

### `answer_evaluators.py` — LLM Judge (One Call Per Case)

The key design decision: **one structured gpt-4o-mini call** returns both
correctness and faithfulness, instead of two separate calls.

The evaluator is a `pydantic_evals` `Evaluator` that returns a `dict` — 
`pydantic_evals` automatically creates two separate metric columns from it:

```python
async def evaluate(self, ctx) -> Dict[str, bool]:
    verdict = await _one_structured_llm_call(ctx.inputs, ctx.output)
    return {
        "correctness": verdict.correctness,
        "faithfulness": verdict.faithfulness,
    }
```

The judge prompt has explicit, asymmetric rubrics:

| Dimension | Rubric | Strictness |
|-----------|--------|-----------|
| **Correctness** | Does the answer capture the key substance of the gold clause? | **Lenient** — paraphrases, summaries, partial quotes all count |
| **Faithfulness** | Is every factual claim grounded in the retrieved context? | **Strict** — one hallucinated fact = False; no context retrieved = False |

The structured output uses Pydantic's `response_format=JudgeVerdict` to get
a guaranteed parseable JSON with reasons:

```python
class JudgeVerdict(BaseModel):
    correctness: bool
    correctness_reason: str
    faithfulness: bool
    faithfulness_reason: str
```

---

### `run_eval.py` — The Orchestrator

Three key design decisions:

**1. Shared pool + client (not per-case connections)**  
Instead of calling `search_contracts_direct()` directly (which creates a new DB
pool on every call), `run_eval.py` creates one shared `asyncpg.Pool` and one
`AsyncOpenAI` client, then uses a factory to bind them:

```python
async with database_connect(False) as pool:
    openai_client = AsyncOpenAI()
    task_fn = make_retrieval_task(pool, openai_client)
    report = await dataset.evaluate(task_fn)
```

This avoids 100+ pool create/close cycles for a typical eval run.

**2. Auto `.env` loading**  
The script reads `PROJECT_ROOT/.env` using only stdlib before any third-party
client is instantiated — `os.environ.setdefault` means shell-exported vars
always win. No `python-dotenv` dependency needed.

**3. Logfire defaults by mode**  
- Retrieval mode: Logfire **off** by default (pure metrics, no need to upload)
- Answer mode: Logfire **on** by default (you want the judge traces in Logfire)
- Override either with `--logfire` / `--no-logfire`

---

## 5. Data Flow — Retrieval Mode

```
run_eval.py  ──────────────────────────────────────────────────────────────────
  │
  ├─ cuad_loader.load_annotations()         reads contracts_annotations.json
  ├─ cuad_loader.sample_annotations()       e.g. 50 per category × 41 cats
  │
  ├─ retrieval_cases._fetch_all_chunks()    SELECT * FROM contracts  (one shot)
  ├─ retrieval_cases._label_relevant()      is_relevant_chunk() per (ann, chunk)
  │     → RelevanceLabels{chunk_ids: frozenset}
  │
  ├─ Dataset.evaluate(run_retrieval)   ──── pydantic_evals runs this per case:
  │     └─ openai.embeddings.create()       embed the gold clause text
  │     └─ pool.fetch(SQL + pgvector)       retrieve top-K chunks by distance
  │     └─ metrics.RecallAtK.evaluate()     |relevant ∩ retrieved| / |relevant|
  │     └─ metrics.PrecisionAtK.evaluate()  |relevant ∩ retrieved| / K
  │     └─ metrics.MRR.evaluate()           1 / rank_of_first_hit
  │     └─ metrics.NDCGAtK.evaluate()       DCG/IDCG
  │
  └─ report.print() + results/*.json
```

---

## 6. Data Flow — Answer Mode

```
run_eval.py  ──────────────────────────────────────────────────────────────────
  │
  ├─ answer_cases.build_answer_dataset()    NL question per (doc, category) pair
  │
  ├─ Dataset.evaluate(run_answer)   ──────── pydantic_evals runs this per case:
  │     └─ run_agent_with_details(question)
  │           ├─ agent calls retrieve_contracts(query, category)
  │           │     └─ pgvector search → top-8 chunks
  │           └─ agent synthesises answer from retrieved context
  │     └─ AnswerOutput{answer_text, retrieved_context}
  │
  │     └─ QualityJudge.evaluate()          one gpt-4o-mini structured call:
  │           ├─ Input: question + gold_text + answer_text + retrieved_context
  │           └─ Output: {correctness: bool, faithfulness: bool}
  │
  └─ report.print() + results/*.json + Logfire Experiments
```

---

## 7. Live Results (Smoke Run — 205 cases, all 41 categories)

| Metric | Score | Interpretation |
|--------|-------|---------------|
| **Recall@8** | 0.282 | 28% of all relevant chunks surface in top-8 |
| **Precision@8** | 0.702 | 70% of returned chunks are relevant |
| **MRR** | **0.898** | First hit is almost always relevant (rank 1 or 2) |
| **nDCG@8** | 0.799 | Strong rank-weighted score |

**What these numbers tell you:**

- **MRR 0.90 is excellent** — the vector search finds the right clause almost immediately.
- **Precision 0.70 is solid** — most returned chunks genuinely belong to the right category.
- **Recall 0.28 is the gap to investigate** — long clauses span 3–8 chunks in the DB
  (CHUNK_SIZE=1000 tokens, 200 overlap), but you only retrieve 8. When a "Governing Law"
  annotation spans 5 chunks, you can only recall 8/5 = 1.6× more than you need. The
  ceiling for recall is limited by how many chunks the annotation touches.

**Targeted run (Governing Law + Audit Rights, K=5):**

| Metric | Score |
|--------|-------|
| Recall@5 | 0.145 |
| Precision@5 | 0.618 |
| MRR | 0.806 |
| nDCG@5 | 0.647 |

Dropping K from 8 → 5 predictably cuts recall further. Both categories have
multi-chunk annotations, so K=8 is the right production default.

---

## 8. What to Do With These Numbers

| Finding | Action |
|---------|--------|
| Recall < 0.30 across all categories | Increase K (try 12–16) or reduce CHUNK_SIZE |
| MRR drops below 0.70 for a category | That category's clauses may embed poorly — consider adding category-specific prompt prefixes to the embedding |
| Faithfulness < 0.80 in answer eval | The agent is hallucinating — tighten the system prompt or add a "cite your sources" instruction |
| Correctness < 0.65 | The retrieved chunks don't contain enough of the clause — chunking or K issue |
| Per-category MRR variance is high | Some categories are systematically harder — investigate their chunk density in the DB |

---

## 9. Running the Suite

```bash
# Free smoke test — validates the entire pipeline in ~30s
make eval-smoke

# Full retrieval benchmark (~2000 cases, ~$0.05 in embeddings)
make eval-retrieval

# Answer quality eval (10 cases/category, ~$0.50–1 total)
make eval-answer

# Both in sequence
make eval-full

# Target specific categories or K
uv run python -m evals.run_eval --mode retrieval \
  --categories "Governing Law,Anti-Assignment" \
  --k 12 --limit 50
```
