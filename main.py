import asyncio
import logging
import sys

from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)

logger = logging.getLogger("agentic_rag.main")

from estimate_tokens import (
    DEFAULT_CONTRACTS_DIR,
    DEFAULT_CSV_PATH,
    estimate_contracts,
    estimate_products,
    format_estimate_summary,
    get_encoder,
)
from src.ingestion import build_contracts_db, build_search_db
from src.planner import build_clarified_question, run_planned_agent
from src.tracing import configure_langfuse, flush_langfuse

# Eagerly configure the Langfuse client so it is ready before any agent runs
configure_langfuse()


def _log_token_estimate(results: list) -> None:
    """Log the token estimation summary and print to stdout."""
    summary = format_estimate_summary(results)
    logger.info("Pre-ingestion token estimate:\n%s", summary)
    print(f"\n{summary}\n")


async def _search_with_clarification(q: str) -> dict:
    """Plans and answers q, asking in the terminal if the planner needs clarification.

    Both runs share one event loop: Pydantic AI's cached HTTP client breaks if a
    second asyncio.run() starts a new loop.
    """
    result = await run_planned_agent(q)
    if result["clarification"]:
        clar = result["clarification"]
        print(f"\n❓ {clar['question']}")
        for i, option in enumerate(clar["options"], 1):
            print(f"  {i}. {option}")
        reply = input("Pick a number or type an answer: ").strip()
        if reply.isdigit() and 1 <= int(reply) <= len(clar["options"]):
            reply = clar["options"][int(reply) - 1]
        result = await run_planned_agent(build_clarified_question(q, clar, reply))
    return result


if __name__ == "__main__":
    action = sys.argv[1] if len(sys.argv) > 1 else None
    try:
        if action == "build":
            enc = get_encoder()
            _log_token_estimate([estimate_products(DEFAULT_CSV_PATH, enc)])
            asyncio.run(build_search_db())
        elif action == "build-contracts":
            enc = get_encoder()
            _log_token_estimate([estimate_contracts(DEFAULT_CONTRACTS_DIR, enc)])
            asyncio.run(build_contracts_db())
        elif action == "search":
            if len(sys.argv) == 3:
                q = sys.argv[2]
            else:
                q = "Show me casual cotton shirts under ₹1000"
            logger.info("Question processing... %s", q)
            result = asyncio.run(_search_with_clarification(q))
            if result["plan"]:
                plan = result["plan"]
                steps = " → ".join(s["tool"] for s in plan["steps"]) or "none"
                print(f"\nPlan: intent={plan['intent']} | steps: {steps}")
            print(f"\nAnswer:\n{result['output']}")
        else:
            print(
                "Usage: uv run main.py build|build-contracts|search [query]",
                file=sys.stderr,
            )
            sys.exit(1)
    finally:
        flush_langfuse()
