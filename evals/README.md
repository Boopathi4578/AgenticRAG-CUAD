# CUAD RAG Evaluation Suite

Evaluates the `retrieve_contracts` RAG pipeline against CUAD ground-truth annotations,
measuring both retrieval quality and answer quality.

---

## Architecture

```
                        CUAD annotations
                     (data/contracts_annotations.json)
                               │
               ┌───────────────┴───────────────┐
               │                               │
          Gold spans                      Gold answers
      (Oracle benchmark)              (NL question templates)
               │                               │
               ▼                               ▼
        retrieval_cases.py              answer_cases.py
               │                               │
               └──────────────┬────────────────┘
                              ▼
                  langfuse_datasets.sync_dataset()
          Langfuse Datasets: cuad-retrieval / cuad-answer
                              │
                              ▼
                  Langfuse.run_experiment()
               │                               │
         retrieval task                    answer task
    embed + pgvector search       run_agent_with_details()
               │                               │
     ┌─────────┼──────────┐             ┌──────┴──────┐
     │         │          │             │             │
  Recall@K   MRR       nDCG       Correctness  Faithfulness
     │         │          │             │             │
     └─────────┴──────────┘             └──────┬──────┘
                              │
                              ▼
        Langfuse: one trace + scores per item, one dataset run
           per eval run  (+ evals/results/*.json snapshot)
```

### How it shows up in Langfuse

| Langfuse concept | What it holds here |
|---|---|
| **Dataset** (`cuad-retrieval`, `cuad-answer`) | One item per CUAD annotation: `input` (query or question), `expected_output` (the gold contract's `document_name` plus its relevant `chunk_id`s, or the gold clause text), `metadata` (category, document). Item ids are stable hashes, so re-running only uploads new or changed items. |
| **Dataset run** | One per `run_eval` invocation, named `<mode>-<timestamp>`, with `k` / `limit_per_category` in its metadata. Compare runs side by side under *Datasets → \<dataset\> → Runs*. |
| **Trace** | One per item: `experiment-item-task` (the agent run, tool calls, embeddings and LLM generations) and `experiment-item-evaluation` (the judge's LLM call). |
| **Scores** | Every metric on each trace (`recall@8`, `mrr`, `correctness`, …). The judge's reasoning is the score comment. Run-level `avg_<metric>` scores sit on the dataset run. |

---

## File Map

| File | Purpose |
|------|---------|
| `cuad_loader.py` | Loads CUAD JSON, multi-signal relevance, stratified sampler |
| `retrieval_cases.py` | Builds oracle retrieval items (offline DB label step) |
| `answer_cases.py` | Builds NL-question answer items (all 41 category templates) |
| `langfuse_datasets.py` | Stable item ids + upsert of items into Langfuse Datasets |
| `metrics.py` | Recall@K, Precision@K, MRR, nDCG — pure Python, no LLM — as a Langfuse evaluator |
| `answer_evaluators.py` | `quality_judge` — two gpt-4o-mini calls per case (correctness, faithfulness); `citation_check` |
| `routing_cases.py` | 49 hand-labelled requests for the tool-routing eval (12 groups) |
| `routing_evaluators.py` | Deterministic routing scores + clarification precision/recall |
| `run_eval.py` | CLI runner on `Langfuse.run_experiment`, `--mode retrieval\|answer\|all\|routing` |
| `results/` | Timestamped JSON snapshots of every completed run |

---

## Quick Start

```bash
# 1. Install eval dependencies (first time only)
uv sync

# 2. Smoke test — 5 retrieval cases, no LLM calls
make eval-smoke

# 3. Full retrieval benchmark (embedding calls only, cheap)
make eval-retrieval

# 4. Answer quality eval (LLM calls, moderate cost)
make eval-answer

# 5. Full benchmark (retrieval + answer)
make eval-full

# Tool routing: planner only, or the full agent
make eval-routing
make eval-routing-full
```

---

## CLI Reference

```
uv run python -m evals.run_eval [options]

Flags:
  --mode          retrieval | answer | all   (default: retrieval)
  --categories    "Governing Law,Audit Rights"  (all if omitted)
  --limit         Max cases/cat for retrieval   (default: 50)
  --answer-limit  Max cases/cat for answer eval (default: 10)
  --k             Retrieval depth K             (default: 8)
  --smoke         Run only 5 cases/category for a cheap sanity check
  --langfuse / --no-langfuse
                  Sync cases to Langfuse Datasets and record the run as an
                  experiment (default: ON when LANGFUSE_* keys are set).
                  --no-langfuse runs locally with tracing disabled.
  --concurrency   Max cases run at once           (default: 8)
  --no-save       Skip writing evals/results/*.json snapshots
```

---

## Ground-Truth Relevance Labelling

A DB chunk is considered **relevant** to a CUAD annotation if any of these signals fire:

| Signal | How | Confidence |
|--------|-----|-----------|
| Character-offset overlap | `ann.start < chunk_end AND ann.end > chunk_start` — mirrors `ingestion.py:assign_categories` exactly | 1.0 |
| Substring containment | normalised `ann.text` ⊂ `chunk.text` or vice-versa | 0.95 |
| Token overlap ratio | `\|tokens(ann) ∩ tokens(chunk)\| / \|tokens(ann)\| ≥ 0.5` | 0.5–1.0 |

> **Oracle benchmark warning**: using the gold annotation text verbatim as the query is
> the hardest possible test for the retrieval system (best-case recall). Realistic NL
> queries will achieve equal or lower scores. Use `answer` mode with NL question templates
> for end-to-end realistic evaluation.

---

## Metrics

### Retrieval (deterministic Python)

| Metric | Formula | Target |
|--------|---------|--------|
| Recall@K | `\|relevant ∩ retrieved[:K]\| / \|relevant\|` | > 0.70 |
| Precision@K | `\|relevant ∩ retrieved[:K]\| / K` | > 0.50 |
| MRR | `1 / rank(first relevant)` | > 0.60 |
| nDCG@K | `DCG@K / IDCG@K` (binary relevance) | > 0.65 |

A retrieved chunk counts as relevant only if both its `document_name` and its
`chunk_id` match a labelled chunk. `chunk_id` restarts at 0 in every contract, so
chunk 3 of a different contract is a miss, even when chunk 3 of the gold contract
is relevant. The search is not filtered by document, so clauses that read almost
the same in every contract (Governing Law, Effective Date) mostly retrieve other
contracts' versions and score near 0.

### Routing (deterministic Python, dataset `routing`)

Checks the decision layer (`src/planner.py` + the agent's tool choices) on 49
hand-labelled requests, not retrieval quality. Each case lists every *acceptable*
intent and first tool, so only real misroutes fail.

| Score | Meaning |
|-------|---------|
| `decision_correct` | Planned vs. asked a clarification question, as labelled |
| `intent_correct` | Intent is one of the acceptable ones (lookup, compare, enumerate, …) |
| `domains_correct` | Data sources (products / contracts) match exactly |
| `plan_first_tool_ok` / `run_first_tool_ok` | First planned / actually called tool is acceptable |
| `plan_tools_covered` / `run_tools_covered` | Share of required tools in the plan / the run |
| `filters_correct` | Share of stated product filters (price, brand, gender, colour) carried into the plan |
| `within_tool_budget` | Tool calls ≤ the case's budget (full level only) |
| `routing_accuracy` (run) | Share of cases where every check passed |
| `clarify_precision` / `clarify_recall` (run) | Asked only when needed / asked whenever needed |

Two levels: `--routing-level plan` runs only the planner (fast, no DB);
`--routing-level full` runs the whole planned agent and also scores the tools it
actually called. `--groups` limits the run to some case groups (e.g.
`needs_clarification,compare`). The terminal prints every failed check with the
reason. To add a case, append it to `CASES` in `routing_cases.py`; the next run
uploads it.

### Answer quality (LLM judge — gpt-4o-mini)

| Metric | Rubric |
|--------|--------|
| Correctness | Lenient: paraphrases + partial quotes count. Judged against **every** passage CUAD labels with the asked clause type in that contract (`expected_output.gold_texts`), not only the sampled one |
| Faithfulness | Strict: every claim must be in the retrieved context |

Target: Correctness > 0.65, Faithfulness > 0.80

**Why correctness uses every gold passage.** CUAD often labels several passages of one clause type in a contract (each party, each insurance requirement). With only the sampled passage as gold, correct answers drawn from the others were marked wrong. Re-judging the stored Tier 1 / Tier 2 answers with all passages moved correctness from 0.617 / 0.634 to 0.695 / 0.690; of answers an independent gpt-4o review had called "correct but from another passage", 72% now pass, while 73% of those it called real errors still fail. Faithfulness deliberately keeps the original prompt (one gold passage + context): judged alone over ~30k-character contexts, gpt-4o-mini flagged facts that were present (gpt-4o disagreed on 22 of 30). Re-running the judge on identical answers flips ~3% of scores, so treat differences under ~0.02 as noise.

---

## Results

Each run prints Langfuse's summary, a per-category table and a link to the dataset run,
and saves a JSON snapshot to `evals/results/{mode}-YYYY-MM-DD_HH-MM-SS.json` (inputs,
outputs, scores and trace id per item).

In Langfuse, open **Datasets → cuad-retrieval / cuad-answer / routing → Runs** to see and compare
runs; click an item to jump to its trace. Credentials come from `LANGFUSE_PUBLIC_KEY`,
`LANGFUSE_SECRET_KEY` and `LANGFUSE_BASE_URL` (or `LANGFUSE_HOST`) in `.env`.

---

## Cost Estimates

| Mode | Cases | API calls | Approx cost |
|------|-------|-----------|-------------|
| `eval-smoke` | 5 | 5 embeddings | < $0.001 |
| `eval-retrieval` | ~2000 | ~2000 embeddings | < $0.10 |
| `eval-answer` | ~410 | ~410 agent + 410 judge | ~$0.50–1.00 |
| `eval-full` | both | all of the above | ~$0.60–1.10 |
| `eval-routing` | 49 | 49 planner calls (gpt-4o) | ~$0.25 |
| `eval-routing-full` | 49 | planner + agent per case | ~$0.30–0.50 |

Costs are estimates based on `text-embedding-3-small` + `gpt-4o-mini` pricing.
