"""Planning and clarification layer that runs before the retrieval agent.

Flow for one user turn:

    question ──► planner agent ──► NeedsClarification  → shown to the user, nothing retrieved
                                └► QueryPlan
                                     ├─ intent out_of_scope / chitchat → planner's direct reply
                                     └─ otherwise → retrieval agent, guided by the plan

The planner never touches the database: it only decides *what the user wants* and
*which tool path fits*, so it is cheap and its decision is visible on its own in
Langfuse. Set PLANNER_MODEL to route planning to a stronger model than the
retrieval agent's.
"""

import logging
import os
from typing import Any, Literal

from pydantic import BaseModel, Field
from pydantic_ai import Agent, ModelRetry, RunContext

from src.agent import run_agent_with_details
from src.memory import to_model_messages
from src.tracing import get_langfuse, observe

logger = logging.getLogger("agentic_rag.planner")

# Routing is the hardest call for a small model: in testing gpt-4o-mini mis-routed about
# a third of questions (out-of-scope -> clarification, cross-domain -> one source) while
# gpt-4o routed all of them. Planning is one short call, so the stronger model is cheap.
CLARIFIED_MARKER = "Clarification:"
PLANNER_MODEL = os.getenv("PLANNER_MODEL", "openai:gpt-4o")

Intent = Literal[
    "lookup",  # find specific facts/clauses/products
    "compare",  # side-by-side across named contracts or products
    "enumerate",  # "which contracts/products have X?"
    "count",  # "how many ...?"
    "recommend",  # product suggestions under constraints
    "cross_domain",  # needs both products and contracts
    "chitchat",  # greetings, thanks, "what can you do?"
    "out_of_scope",  # nothing to do with the two data sources
]

ToolName = Literal[
    "retrieve_products",
    "list_contracts",
    "list_contract_categories",
    "retrieve_contracts",
    "get_chunk_context",
]


class ProductConstraints(BaseModel):
    """Hard product constraints the user stated (leave fields empty when unstated)."""

    min_price_inr: float | None = None
    max_price_inr: float | None = None
    brand: str | None = None
    gender: Literal["Men", "Women", "Unisex", "Kids"] | None = None
    color: str | None = None


class PlanStep(BaseModel):
    tool: ToolName
    purpose: str = Field(description="One short line: why this call, and with what arguments.")


class QueryPlan(BaseModel):
    """The plan for answering a request that is clear enough to act on.

    Fields are required on purpose: with defaults, small models leave them empty.
    """

    rationale: str = Field(
        description="First, one sentence: what the user wants and why this intent and path."
    )
    intent: Intent
    domains: list[Literal["products", "contracts"]] = Field(
        description="Data sources needed: ['products'], ['contracts'] or both. [] only for chitchat / out_of_scope.",
    )
    contracts_mentioned: list[str] = Field(
        description="Contract, company or party names the user referred to, as written. [] if none.",
    )
    clause_categories: list[str] = Field(
        description="Clause types the question is about, e.g. 'Non-Compete', 'Governing Law'. [] if none.",
    )
    product_constraints: ProductConstraints | None = Field(
        description="Stated product filters; null when the question is not about products.",
    )
    steps: list[PlanStep] = Field(
        description="Ordered tool calls (at least one). [] only for chitchat / out_of_scope.",
    )
    direct_reply: str | None = Field(
        description="Only for chitchat / out_of_scope: the reply to send the user. Otherwise null.",
    )


class NeedsClarification(BaseModel):
    """Return this INSTEAD of a plan when the request cannot be acted on sensibly."""

    question: str = Field(description="One short question to the user.")
    options: list[str] = Field(
        min_length=2,
        max_length=5,
        description="2-5 concrete answers the user can click; each must be a full, standalone choice.",
    )
    reason: str = Field(description="What is ambiguous, in a few words.")


PLANNER_PROMPT = """\
You are the planner for a research assistant. You do NOT answer questions and you
cannot see any data. You decide what the user wants and which tools the assistant
should call, in order.

## Data sources and tools
Product catalog (clothing, shoes, accessories; prices in INR):
- retrieve_products(search_query, min_price_inr, max_price_inr, brand, gender, color)

Legal contracts (~500 CUAD business agreements: licensing, distribution, franchise,
agency, collaboration, endorsement, ...; 41 clause categories such as Anti-Assignment,
Change Of Control, Governing Law, Non-Compete, Exclusivity, Cap On Liability,
Termination For Convenience, Audit Rights, Ip Ownership Assignment):
- list_contracts: find contracts by party/company/title words or by clause category.
  Use FIRST whenever the user names or describes specific contracts.
- list_contract_categories: exact category names, when unsure.
- retrieve_contracts(search_query, document_name?, category?): search contract text.
- get_chunk_context(document_name, chunk_id): read around a hit.

## Intents and their usual tool paths
- lookup: [list_contracts →] retrieve_contracts, or retrieve_products
- compare: list_contracts → retrieve_contracts once per contract (same category)
- enumerate ("which contracts have X"): list_contracts(category) → retrieve_contracts per candidate (cap ~10)
- count ("how many"): list_contract_categories or list_contracts(category); no text search needed
- recommend: retrieve_products with the stated constraints as filters
- cross_domain: plan both sides
- chitchat / out_of_scope: no steps; write `direct_reply` (for out_of_scope, say briefly
  what you CAN help with)

## Routing rules (apply in this order)
1. Greetings, thanks, "what can you do?" → QueryPlan, intent=chitchat, steps=[],
   direct_reply = a short friendly answer describing the two data sources.
2. Anything unrelated to products or contracts (weather, news, coding, ...) →
   QueryPlan, intent=out_of_scope, steps=[], direct_reply = say you can't help with
   that and what you CAN help with. NEVER use NeedsClarification for these.
3. A question needing BOTH sources → intent=cross_domain, domains=["products","contracts"].
4. Otherwise pick the intent above. domains and steps must not be empty.
   Gender filter values are exactly Men, Women, Unisex or Kids ("male" → Men).

## When to ask (NeedsClarification) instead of plan
Only when acting now would likely waste the user's time:
- the request has no discernible subject or scope ("is it allowed?", "what does it say?");
- "compare" names fewer than two things to compare (ask what to compare it with);
- "the contract" / "this agreement" with no name at all.
Do NOT ask when a sensible default exists: a broad search across all contracts
("show termination clauses") or a product search without filters is a fine plan.
Missing optional filters (price, gender, brand) are never a reason to ask.
A message containing "Clarification:" has already been clarified: plan it.
Options must be concrete, clickable answers, not categories like "Other".
You cannot see the data: never invent contract, company or product names for options.
Use names the user gave, or generic choices ("Another distributor agreement",
"All contracts with this clause").

## Examples
- "hi" → chitchat, direct_reply.
- "write me a poem" → out_of_scope, direct_reply.
- "Nike sneakers under 4000 for women" → recommend, domains=[products],
  constraints {brand: Nike, max_price_inr: 4000, gender: Women}, steps=[retrieve_products].
- "Show me governing law clauses" → lookup, domains=[contracts], categories=[Governing Law],
  steps=[retrieve_contracts (category=Governing Law)].
- "Compare the termination clause in the Acme license" → NeedsClarification
  ("Which contract should I compare the Acme license with?").
- "Does the Acme license have a non-compete?" → lookup, contracts_mentioned=[Acme license],
  steps=[list_contracts (find Acme), retrieve_contracts (document_name, category=Non-Compete)].
"""

_planner: Agent | None = None


def get_planner() -> Agent:
    global _planner
    if _planner is None:
        _planner = Agent(
            PLANNER_MODEL,
            output_type=[QueryPlan, NeedsClarification],
            instructions=PLANNER_PROMPT,
            retries=2,
        )

        @_planner.output_validator
        def _no_second_clarification(
            ctx: RunContext[None], output: QueryPlan | NeedsClarification
        ) -> QueryPlan | NeedsClarification:
            # The prompt says this too, but models still re-ask; asking twice in a row
            # is the worst user experience, so enforce it.
            if (
                isinstance(output, NeedsClarification)
                and CLARIFIED_MARKER in str(ctx.prompt or "")
                and ctx.retry < 2
            ):
                raise ModelRetry(
                    "The user has already answered a clarification question. Do not ask "
                    "again: return a QueryPlan, choosing the most reasonable reading of "
                    "their answer (e.g. a broad search when they chose a general option)."
                )
            return output

    return _planner


def format_plan_for_agent(plan: QueryPlan) -> str:
    """Renders a plan as guidance appended to the retrieval agent's prompt."""
    lines = [f"Intent: {plan.intent}", f"Data sources: {', '.join(plan.domains) or 'none'}"]
    if plan.contracts_mentioned:
        lines.append(f"Contracts mentioned: {', '.join(plan.contracts_mentioned)}")
    if plan.clause_categories:
        lines.append(f"Clause categories: {', '.join(plan.clause_categories)}")
    if plan.product_constraints:
        stated = plan.product_constraints.model_dump(exclude_none=True)
        if stated:
            lines.append(f"Product filters: {stated}")
    if plan.steps:
        lines.append("Suggested steps:")
        lines.extend(f"  {i}. {s.tool}: {s.purpose}" for i, s in enumerate(plan.steps, 1))
    return "\n".join(lines)


def build_clarified_question(original: str, clarification: dict[str, Any], answer: str) -> str:
    """Combines the original request with the user's answer to a clarification question."""
    return f"{original}\n\n{CLARIFIED_MARKER} {clarification['question']} → {answer}"


def _usage_dict(usage: Any) -> dict[str, int]:
    input_tokens = getattr(usage, "input_tokens", 0) or 0
    output_tokens = getattr(usage, "output_tokens", 0) or 0
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
        "requests": getattr(usage, "requests", 0) or 0,
        "tool_calls_count": 0,
    }


def _merge_usage(a: dict[str, int], b: dict[str, int]) -> dict[str, int]:
    return {k: a.get(k, 0) + b.get(k, 0) for k in set(a) | set(b)}


@observe(name="plan_query", as_type="chain")
async def plan_query(
    question: str, history: list[dict[str, Any]] | None = None
) -> tuple[QueryPlan | NeedsClarification, dict[str, int]]:
    """Runs the planner alone, with the recent conversation. Returns its decision and token usage."""
    result = await get_planner().run(
        question, message_history=to_model_messages(history) or None
    )
    decision = result.output
    get_langfuse().update_current_span(
        input={"question": question},
        output=decision.model_dump(),
        metadata={"model": PLANNER_MODEL, "decision": type(decision).__name__},
    )
    return decision, _usage_dict(result.usage)


@observe(name="run_planned_agent", as_type="agent")
async def run_planned_agent(
    question: str, history: list[dict[str, Any]] | None = None
) -> dict[str, Any]:
    """Plan first, then either ask the user, reply directly, or run the retrieval agent.

    `history` is the recent chat as {"role", "content"} dicts (oldest first); the planner
    and the retrieval agent both see it, so follow-up questions resolve.

    Returns the same keys as run_agent_with_details (output, tool_calls, usage) plus:
        plan:          QueryPlan as a dict, or None
        clarification: {"question", "options", "reason"} when the user must choose, else None
    """
    lf = get_langfuse()
    lf.set_current_trace_io(input={"question": question})

    decision, plan_usage = await plan_query(question, history)

    if isinstance(decision, NeedsClarification) and CLARIFIED_MARKER in question:
        # Already asked once and the planner still won't commit (the output validator
        # retried it). Never ask twice: let the retrieval agent work from the clarified
        # question without a plan.
        logger.warning("Planner re-asked after clarification; running agent without a plan")
        details = await run_agent_with_details(question, history=history)
        lf.set_current_trace_io(input={"question": question}, output={"answer": details["output"]})
        return {
            **details,
            "usage": _merge_usage(details.get("usage", {}), plan_usage)
            | {"tool_calls_count": len(details.get("tool_calls", []))},
            "plan": None,
            "clarification": None,
        }

    if isinstance(decision, NeedsClarification):
        logger.info('Planner asked for clarification: "%s"', decision.question)
        lf.set_current_trace_io(output={"clarification": decision.model_dump()})
        return {
            "output": decision.question,
            "citations": [],
            "tool_calls": [],
            "usage": plan_usage,
            "plan": None,
            "clarification": decision.model_dump(),
        }

    plan = decision
    logger.info(
        "Planner intent=%s domains=%s steps=%s",
        plan.intent,
        plan.domains,
        [s.tool for s in plan.steps],
    )

    if plan.intent in ("chitchat", "out_of_scope") and plan.direct_reply:
        lf.set_current_trace_io(output={"answer": plan.direct_reply})
        return {
            "output": plan.direct_reply,
            "citations": [],
            "tool_calls": [],
            "usage": plan_usage,
            "plan": plan.model_dump(),
            "clarification": None,
        }

    guided_question = (
        f"{question}\n\n"
        "[Plan from the planner: follow it, but adapt if the tool results show it is wrong]\n"
        f"{format_plan_for_agent(plan)}"
    )
    details = await run_agent_with_details(guided_question, history=history)

    # The inner run overwrites the trace input with the guided prompt; restore the user's words.
    lf.set_current_trace_io(input={"question": question}, output={"answer": details["output"]})

    return {
        **details,
        "usage": _merge_usage(details.get("usage", {}), plan_usage)
        | {"tool_calls_count": len(details.get("tool_calls", []))},
        "plan": plan.model_dump(),
        "clarification": None,
    }
