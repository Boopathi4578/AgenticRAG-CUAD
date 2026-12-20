"""CLI runner for the CUAD RAG Evaluation Suite, built on Langfuse Experiments.

Modes
─────
  retrieval   Vector retrieval metrics only (Recall@K, Precision@K, MRR, nDCG).
              Embedding API calls are made; no LLM generation → cheap.

  answer      Full agent pipeline + structured LLM judge (correctness + faithfulness).
              Each case = 1 agent run + 1 gpt-4o-mini judge call → moderate cost.

  all         Runs retrieval then answer in sequence.

  routing     Tool-routing eval on hand-labelled requests (evals/routing_cases.py):
              plan vs. clarify, intent, data sources, first tool, required tools.
              --routing-level plan   planner only (1 LLM call per case, no DB)
              --routing-level full   planner + agent; also scores the tools actually
                                     called and the tool-call budget

What happens in Langfuse (when LANGFUSE_* keys are set)
───────────────────────────────────────────────────────
  1. Cases are upserted into a Langfuse Dataset ("cuad-retrieval" or
     "cuad-answer"). Item ids are stable, so re-runs don't duplicate items.
  2. `Langfuse.run_experiment` runs the task on every selected item. Each item
     gets its own trace (task → retrieval / agent → LLM calls), linked to the
     dataset item.
  3. Evaluators turn each output into scores (recall@8, mrr, correctness, …)
     attached to that trace. A run evaluator adds run-level averages.
  4. The run appears under Datasets → <dataset> → Runs, where runs (e.g. two
     values of --k, or two prompt versions) can be compared side by side.

  --no-langfuse (or missing keys) runs the same experiment locally with
  tracing disabled: you still get the terminal report and the JSON snapshot.

Quick start
───────────
  # Smoke test — 5 cases per category, retrieval only
  uv run python -m evals.run_eval --mode retrieval --smoke

  # Answer eval, Governing Law only, 10 cases/category
  uv run python -m evals.run_eval --mode answer --categories "Governing Law"

  # Full retrieval benchmark, all categories, K=5
  uv run python -m evals.run_eval --mode retrieval --k 5 --limit 50

  # Same, but nothing sent to Langfuse
  uv run python -m evals.run_eval --mode retrieval --no-langfuse

  # Routing eval: planner only, then the full agent on just the ambiguous cases
  uv run python -m evals.run_eval --mode routing
  uv run python -m evals.run_eval --mode routing --routing-level full \
      --groups needs_clarification,clarified_followup
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Awaitable, Dict, List, Optional, TypeVar

# ---------------------------------------------------------------------------
# Auto-load .env from the project root
# Uses os.environ.setdefault — already-exported shell vars always win.
# ---------------------------------------------------------------------------
_ENV_FILE = Path(__file__).parent.parent / ".env"
if _ENV_FILE.exists():
    for _line in _ENV_FILE.read_text(encoding="utf-8").splitlines():
        _line = _line.strip()
        if _line and not _line.startswith("#") and "=" in _line:
            _k, _, _v = _line.partition("=")
            os.environ.setdefault(_k.strip(), _v.strip().strip('"').strip("'"))

import pydantic_core
from langfuse import Evaluation
from langfuse.openai import AsyncOpenAI

from evals import answer_cases, retrieval_cases, routing_cases
from evals.answer_evaluators import citation_check, quality_judge
from evals.langfuse_datasets import EvalItem, sync_dataset
from evals.metrics import make_retrieval_evaluator
from evals.routing_evaluators import routing_evaluator, routing_run_scores
from src.agent import fetch_vector_search, run_agent_with_details
from src.planner import NeedsClarification, plan_query, run_planned_agent
from src.database import database_connect
from src.tracing import flush_langfuse, get_langfuse

logger = logging.getLogger("evals.run_eval")

RESULTS_DIR = Path(__file__).parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

T = TypeVar("T")

# Agent tools whose results are contract text the answer may draw on; the judge's
# faithfulness check needs all of it, not just the first search.
CONTRACT_TEXT_TOOLS = {"retrieve_contracts", "get_chunk_context"}

# ---------------------------------------------------------------------------
# Retrieval SQL (same queries as production retrieve_contracts)
# ---------------------------------------------------------------------------

_SQL_WITH_CAT = """
    SELECT contract_id, document_name, chunk_id, page, text, category,
           (embedding <-> $1) AS distance
    FROM contracts
    WHERE $3 = ANY(category)
    ORDER BY embedding <-> $1
    LIMIT $2
"""

_SQL_NO_CAT = """
    SELECT contract_id, document_name, chunk_id, page, text, category,
           (embedding <-> $1) AS distance
    FROM contracts
    ORDER BY embedding <-> $1
    LIMIT $2
"""


# ---------------------------------------------------------------------------
# Event-loop bridge
# ---------------------------------------------------------------------------


class _MainLoopBridge:
    """Run coroutines on the main event loop from Langfuse's experiment loop.

    `Langfuse.run_experiment` is synchronous and runs the experiment on its own
    event loop. We call it via `asyncio.to_thread`, so that loop lives in a
    worker thread while the main loop stays free. An asyncpg pool belongs to
    the loop that created it, so DB queries are sent back to the main loop
    through this bridge instead of opening a new pool per case.
    """

    def __init__(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    async def run(self, coro: Awaitable[T]) -> T:
        future = asyncio.run_coroutine_threadsafe(coro, self._loop)  # type: ignore[arg-type]
        return await asyncio.wrap_future(future)


# ---------------------------------------------------------------------------
# Task functions (called by run_experiment once per dataset item)
# ---------------------------------------------------------------------------


def _item_input(item: Any) -> Dict[str, Any]:
    """Dataset items are Langfuse DatasetItem objects or plain dicts (--no-langfuse)."""
    return item["input"] if isinstance(item, dict) else item.input


def make_retrieval_task(pool, bridge: _MainLoopBridge, k: int):
    """Return a task that embeds the query and runs the pgvector search."""
    openai_client = AsyncOpenAI()  # langfuse.openai → embedding call is traced

    async def retrieval_task(*, item: Any, **kwargs: Any) -> List[Dict[str, Any]]:
        inp = _item_input(item)
        embedding = await openai_client.embeddings.create(
            input=inp["query"],
            model="text-embedding-3-small",
        )
        emb_json = pydantic_core.to_json(embedding.data[0].embedding).decode()

        if inp.get("category"):
            query = fetch_vector_search(
                pool, _SQL_WITH_CAT, emb_json, k, inp["category"], filtered=True
            )
        else:
            query = fetch_vector_search(pool, _SQL_NO_CAT, emb_json, k, filtered=False)
        rows = await bridge.run(query)

        return [
            {
                "chunk_id": row["chunk_id"],
                "document_name": row["document_name"],
                "text": row["text"],
                "category": list(row["category"]) if row["category"] else [],
                "distance": float(row["distance"]),
            }
            for row in rows
        ]

    return retrieval_task


async def answer_task(*, item: Any, **kwargs: Any) -> Dict[str, Any]:
    """Run the full agent and return its answer plus the contract context it saw.

    run_agent_with_details is @observe-decorated, so the agent run, its tool
    calls and retrieval spans nest under this item's trace in Langfuse.
    """
    inp = _item_input(item)
    result = await run_agent_with_details(inp["question"])

    retrieved_context = "\n\n---\n\n".join(
        tc["result"]
        for tc in result.get("tool_calls", [])
        if tc.get("result") and tc.get("tool_name") in CONTRACT_TEXT_TOOLS
    )
    return {
        "answer_text": result["output"],
        "retrieved_context": retrieved_context,
        "citations": result.get("citations", []),
    }


def _routing_output(
    level: str,
    plan: Optional[Dict[str, Any]],
    clarification: Optional[Dict[str, Any]],
    tool_calls: Optional[List[str]] = None,
    answer: str = "",
) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "level": level,
        "decision": "clarify" if clarification else "plan",
        "clarification_question": (clarification or {}).get("question"),
        "intent": (plan or {}).get("intent"),
        "domains": (plan or {}).get("domains") or [],
        "planned_tools": [s["tool"] for s in (plan or {}).get("steps") or []],
        "product_constraints": {
            k: v for k, v in ((plan or {}).get("product_constraints") or {}).items() if v is not None
        },
    }
    if level == "full":
        out["tool_calls"] = tool_calls or []
        out["answer"] = answer[:1000]
    return out


def make_routing_task(level: str):
    """Planner only ("plan") or the whole planned agent ("full")."""

    async def routing_task(*, item: Any, **kwargs: Any) -> Dict[str, Any]:
        question = _item_input(item)["question"]
        if level == "plan":
            decision, _ = await plan_query(question)
            if isinstance(decision, NeedsClarification):
                return _routing_output(level, None, decision.model_dump())
            return _routing_output(level, decision.model_dump(), None)

        result = await run_planned_agent(question)
        return _routing_output(
            level,
            result.get("plan"),
            result.get("clarification"),
            [tc["tool_name"] for tc in result.get("tool_calls", [])],
            result.get("output", ""),
        )

    return routing_task


# ---------------------------------------------------------------------------
# Run-level evaluator
# ---------------------------------------------------------------------------


def mean_scores(*, item_results: List[Any], **kwargs: Any) -> List[Evaluation]:
    """Average every numeric item score into a run-level `avg_<name>` score."""
    values: Dict[str, List[float]] = defaultdict(list)
    for result in item_results:
        for ev in result.evaluations:
            if isinstance(ev.value, (int, float)) and not isinstance(ev.value, bool):
                values[ev.name].append(float(ev.value))
    return [
        Evaluation(
            name=f"avg_{name}",
            value=sum(vals) / len(vals),
            comment=f"Mean over {len(vals)} items",
        )
        for name, vals in values.items()
    ]


# ---------------------------------------------------------------------------
# Experiment runner
# ---------------------------------------------------------------------------


async def _run_experiment(
    *,
    mode: str,
    dataset_name: str,
    dataset_description: str,
    items: List[EvalItem],
    task: Any,
    evaluators: List[Any],
    run_metadata: Dict[str, str],
    use_langfuse: bool,
    concurrency: int,
    run_evaluators: Optional[List[Any]] = None,
    description: Optional[str] = None,
) -> Any:
    lf = get_langfuse()

    if use_langfuse:
        data: List[Any] = await asyncio.to_thread(
            sync_dataset, lf, dataset_name, dataset_description, items
        )
    else:
        data = [dict(it) for it in items]

    run_name = f"{mode}-{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}"
    logger.info("Running experiment %s on %d items (concurrency=%d)", run_name, len(data), concurrency)

    return await asyncio.to_thread(
        lf.run_experiment,
        name=dataset_name,
        run_name=run_name,
        description=description or f"CUAD {mode} eval",
        data=data,
        task=task,
        evaluators=evaluators,
        run_evaluators=[mean_scores, *(run_evaluators or [])],
        max_concurrency=concurrency,
        metadata=run_metadata,
    )


async def run_retrieval_eval(
    categories: Optional[List[str]],
    limit: int,
    k: int,
    smoke: bool,
    save_results: bool,
    use_langfuse: bool,
    concurrency: int,
) -> Dict[str, Any]:
    effective_limit = 5 if smoke else limit
    logger.info(
        "Building retrieval items — categories=%s  limit=%d/cat  k=%d",
        categories or "all",
        effective_limit,
        k,
    )
    items = await retrieval_cases.build_retrieval_items(
        categories=categories, limit_per_category=effective_limit
    )
    if not items:
        logger.warning(
            "No retrieval cases built. Is the contracts table populated? "
            "Run `make backend-contracts` first."
        )
        return {"mode": "retrieval", "case_count": 0}

    async with database_connect(False) as pool:
        bridge = _MainLoopBridge(asyncio.get_running_loop())
        result = await _run_experiment(
            mode="retrieval",
            dataset_name=retrieval_cases.DATASET_NAME,
            dataset_description=retrieval_cases.DATASET_DESCRIPTION,
            items=items,
            task=make_retrieval_task(pool, bridge, k),
            evaluators=[make_retrieval_evaluator(k)],
            run_metadata={"k": str(k), "limit_per_category": str(effective_limit)},
            use_langfuse=use_langfuse,
            concurrency=concurrency,
        )

    _report(result, mode="retrieval", save=save_results)
    return {"mode": "retrieval", "case_count": len(items), "url": result.dataset_run_url}


async def run_answer_eval(
    categories: Optional[List[str]],
    limit: int,
    smoke: bool,
    save_results: bool,
    use_langfuse: bool,
    concurrency: int,
) -> Dict[str, Any]:
    effective_limit = 5 if smoke else limit
    logger.info(
        "Building answer items — categories=%s  limit=%d/cat",
        categories or "all",
        effective_limit,
    )
    items = answer_cases.build_answer_items(
        categories=categories, limit_per_category=effective_limit
    )
    if not items:
        logger.warning("No answer cases built — check your CUAD annotations file.")
        return {"mode": "answer", "case_count": 0}

    # Warn before full (non-smoke) runs about LLM cost
    if not smoke and len(items) > 20:
        print(
            f"\n⚠️  About to run {len(items)} agent calls + {len(items)} judge calls "
            f"(gpt-4o-mini). Press Ctrl-C within 5 s to abort...\n"
        )
        await asyncio.sleep(5)

    result = await _run_experiment(
        mode="answer",
        dataset_name=answer_cases.DATASET_NAME,
        dataset_description=answer_cases.DATASET_DESCRIPTION,
        items=items,
        task=answer_task,
        evaluators=[quality_judge, citation_check],
        run_metadata={"limit_per_category": str(effective_limit)},
        use_langfuse=use_langfuse,
        concurrency=concurrency,
    )

    _report(result, mode="answer", save=save_results)
    return {"mode": "answer", "case_count": len(items), "url": result.dataset_run_url}


async def run_routing_eval(
    level: str,
    groups: Optional[List[str]],
    save_results: bool,
    use_langfuse: bool,
    concurrency: int,
) -> Dict[str, Any]:
    items = routing_cases.build_routing_items(groups)
    if not items:
        logger.warning("No routing cases match groups=%s", groups)
        return {"mode": "routing", "case_count": 0}
    logger.info("Routing eval — level=%s  cases=%d  groups=%s", level, len(items), groups or "all")

    result = await _run_experiment(
        mode=f"routing-{level}",
        dataset_name=routing_cases.DATASET_NAME,
        dataset_description=routing_cases.DATASET_DESCRIPTION,
        items=items,
        task=make_routing_task(level),
        evaluators=[routing_evaluator],
        run_evaluators=[routing_run_scores],
        run_metadata={
            "level": level,
            "groups": ",".join(groups) if groups else "all",
            "planner_model": os.getenv("PLANNER_MODEL", "openai:gpt-4o"),
        },
        use_langfuse=use_langfuse,
        concurrency=concurrency,
        description=f"Tool-routing eval ({level})",
    )

    _report(result, mode=f"routing-{level}", save=save_results)
    _report_routing_failures(result)
    return {"mode": f"routing-{level}", "case_count": len(items), "url": result.dataset_run_url}


def _report_routing_failures(result: Any) -> None:
    """Lists every case with a failed check, with the reason, so fixes are obvious."""
    lines = []
    for r in result.item_results:
        failed = [
            ev for ev in r.evaluations
            if ev.name != "tool_calls" and isinstance(ev.value, (int, float)) and ev.value < 1.0
        ]
        if failed:
            question = _item_input(r.item)["question"].replace("\n", " | ")
            lines.append(f"  ✗ {question}")
            lines.extend(f"      {ev.name}: {ev.comment}" for ev in failed)
    print("\nRouting failures" if lines else "\nRouting failures: none")
    if lines:
        print("\n".join(lines))


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


def _item_metadata(item: Any) -> Dict[str, Any]:
    meta = item.get("metadata") if isinstance(item, dict) else getattr(item, "metadata", None)
    return meta if isinstance(meta, dict) else {}


def _per_category_table(result: Any) -> str:
    """Mean of every numeric score, grouped by CUAD category."""
    by_cat: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    score_names: List[str] = []
    for r in result.item_results:
        cat = _item_metadata(r.item).get("category", "?")
        for ev in r.evaluations:
            if isinstance(ev.value, (int, float)) and not isinstance(ev.value, bool):
                by_cat[cat][ev.name].append(float(ev.value))
                if ev.name not in score_names:
                    score_names.append(ev.name)
    if not by_cat:
        return ""

    cat_width = max(len("category"), *(len(c) for c in by_cat))
    header = f"  {'category':<{cat_width}}  {'n':>4}  " + "  ".join(f"{n:>12}" for n in score_names)
    lines = [header, "  " + "─" * (len(header) - 2)]
    for cat in sorted(by_cat):
        scores = by_cat[cat]
        n = max(len(v) for v in scores.values())
        cells = "  ".join(
            f"{sum(scores[s]) / len(scores[s]):>12.3f}" if scores.get(s) else f"{'—':>12}"
            for s in score_names
        )
        lines.append(f"  {cat:<{cat_width}}  {n:>4}  {cells}")
    return "\n".join(lines)


def _report(result: Any, mode: str, save: bool) -> None:
    print(result.format())
    table = _per_category_table(result)
    if table:
        print("\nPer-category averages\n" + table)
    if result.dataset_run_url:
        print(f"\n🔗 Langfuse run → {result.dataset_run_url}")
    if save:
        _save_result(result, mode)


def _save_result(result: Any, mode: str) -> None:
    """Persist a Langfuse ExperimentResult to evals/results/ as timestamped JSON."""
    path = RESULTS_DIR / f"{result.run_name}.json"

    def _ev(ev: Evaluation) -> Dict[str, Any]:
        return {"name": ev.name, "value": ev.value, "comment": ev.comment}

    data = {
        "mode": mode,
        "experiment": result.name,
        "run_name": result.run_name,
        "dataset_run_id": result.dataset_run_id,
        "dataset_run_url": result.dataset_run_url,
        "run_evaluations": [_ev(ev) for ev in result.run_evaluations],
        "items": [
            {
                "dataset_item_id": r.item["id"] if isinstance(r.item, dict) else r.item.id,
                "input": _item_input(r.item),
                "metadata": _item_metadata(r.item),
                "output": r.output,
                "evaluations": [_ev(ev) for ev in r.evaluations],
                "trace_id": r.trace_id,
            }
            for r in result.item_results
        ],
    }
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, default=str)
        print(f"💾 Results saved → {path}")
    except Exception as exc:
        logger.warning("Could not save results snapshot: %s", exc)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="CUAD RAG Evaluation Suite",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument(
        "--mode",
        choices=["retrieval", "answer", "all", "routing"],
        default="retrieval",
        help="Evaluation mode (default: retrieval)",
    )
    p.add_argument(
        "--categories",
        default=None,
        metavar="CAT1,CAT2",
        help='Comma-separated category filter, e.g. "Governing Law,Audit Rights"',
    )
    p.add_argument(
        "--limit",
        type=int,
        default=50,
        metavar="N",
        help="Max cases per category for retrieval eval (default: 50)",
    )
    p.add_argument(
        "--answer-limit",
        type=int,
        default=10,
        metavar="N",
        dest="answer_limit",
        help="Max cases per category for answer eval (default: 10)",
    )
    p.add_argument(
        "--k",
        type=int,
        default=8,
        metavar="K",
        help="Retrieval depth K (default: 8, matches production LIMIT 8)",
    )
    p.add_argument(
        "--smoke",
        action="store_true",
        help="Smoke mode: run only 5 cases per category to validate setup cheaply",
    )
    p.add_argument(
        "--langfuse",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Sync cases to Langfuse Datasets and record the run as a Langfuse "
            "experiment (default: on when LANGFUSE_* keys are set)."
        ),
    )
    p.add_argument(
        "--concurrency",
        type=int,
        default=8,
        metavar="N",
        help="Max cases run at once (default: 8; each answer case opens its own DB pool)",
    )
    p.add_argument(
        "--routing-level",
        choices=["plan", "full"],
        default="plan",
        dest="routing_level",
        help="Routing eval: planner only (plan, default) or planner + agent (full)",
    )
    p.add_argument(
        "--groups",
        default=None,
        metavar="G1,G2",
        help="Routing eval: only these case groups, e.g. needs_clarification,out_of_scope",
    )
    p.add_argument(
        "--no-save",
        action="store_true",
        help="Skip saving JSON snapshot to evals/results/",
    )
    return p.parse_args()


async def _main(args: argparse.Namespace, use_langfuse: bool) -> None:
    categories = (
        [c.strip() for c in args.categories.split(",")]
        if args.categories
        else None
    )
    save = not args.no_save
    summaries: List[Dict[str, Any]] = []

    if args.mode in ("retrieval", "all"):
        summaries.append(
            await run_retrieval_eval(
                categories=categories,
                limit=args.limit,
                k=args.k,
                smoke=args.smoke,
                save_results=save,
                use_langfuse=use_langfuse,
                concurrency=args.concurrency,
            )
        )

    if args.mode in ("answer", "all"):
        summaries.append(
            await run_answer_eval(
                categories=categories,
                limit=args.answer_limit,
                smoke=args.smoke,
                save_results=save,
                use_langfuse=use_langfuse,
                concurrency=args.concurrency,
            )
        )

    if args.mode == "routing":
        summaries.append(
            await run_routing_eval(
                level=args.routing_level,
                groups=[g.strip() for g in args.groups.split(",")] if args.groups else None,
                save_results=save,
                use_langfuse=use_langfuse,
                concurrency=args.concurrency,
            )
        )

    flush_langfuse()

    print("\n" + "═" * 50)
    print("  Evaluation Complete")
    print("═" * 50)
    for s in summaries:
        print(f"  {s['mode']:12s}  {s['case_count']} cases")
        if s.get("url"):
            print(f"  {'':12s}  {s['url']}")
    print()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(name)-30s  %(levelname)s  %(message)s",
    )
    args = _parse_args()

    has_keys = bool(os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"))
    use_langfuse = args.langfuse and has_keys
    if args.langfuse and not has_keys:
        logger.warning(
            "LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY not set — running locally "
            "without Langfuse. Add them to .env to see runs in Langfuse."
        )
    if not use_langfuse:
        # Must be set before the Langfuse client is created (first get_langfuse()).
        os.environ["LANGFUSE_TRACING_ENABLED"] = "false"

    asyncio.run(_main(args, use_langfuse))


if __name__ == "__main__":
    main()
