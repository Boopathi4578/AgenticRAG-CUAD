"""Hand-labelled routing cases: does the agent understand what the user wants?

Unlike the CUAD cases, these are not about *finding the right text*. They check the
decision layer (src/planner.py + the agent's tool choices):

  - should it act, or ask a clarification question first?
  - which intent is this (lookup, compare, enumerate, count, ...)?
  - which data sources does it need?
  - which tool should it call first, and which tools must it use at all?
  - did it stay within a sensible number of tool calls?

Each case lists every *acceptable* answer where more than one is reasonable (e.g. a
count question may start with list_contract_categories or list_contracts), so the
scores measure wrong routing, not stylistic differences.

`metadata.category` holds the case group, so the runner's per-category table shows
which kinds of request are routed badly.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, TypedDict

from evals.langfuse_datasets import EvalItem, make_item_id
from src.planner import build_clarified_question

DATASET_NAME = "routing"
DATASET_DESCRIPTION = (
    "Hand-labelled user requests with the expected planner decision (plan vs. "
    "clarify), intent, data sources, first tool, required tools and tool-call "
    "budget. Measures tool routing, not retrieval quality."
)

PRODUCT = ["products"]
CONTRACT = ["contracts"]
BOTH = ["products", "contracts"]

# First tools that are all reasonable ways to start a contract question.
FIND_CONTRACT = ["list_contracts"]
CONTRACT_SEARCH = ["retrieve_contracts", "list_contract_categories"]
COUNTING = ["list_contract_categories", "list_contracts"]


class RoutingCase(TypedDict, total=False):
    question: str
    group: str
    decision: str  # "plan" | "clarify"
    intents: List[str]
    domains: List[str]
    first_tools: List[str]  # acceptable first tool; [] = no tool at all
    required_tools: List[str]  # must appear somewhere in the plan / run
    max_tool_calls: int  # budget for the full run
    product_constraints: Dict[str, Any]  # filters the plan must carry (subset match)
    note: str


def _plan(
    question: str,
    group: str,
    intents: List[str],
    domains: List[str],
    first_tools: List[str],
    required_tools: Optional[List[str]] = None,
    max_tool_calls: int = 4,
    product_constraints: Optional[Dict[str, Any]] = None,
    note: str = "",
) -> RoutingCase:
    return RoutingCase(
        question=question,
        group=group,
        decision="plan",
        intents=intents,
        domains=domains,
        first_tools=first_tools,
        required_tools=required_tools or [],
        max_tool_calls=max_tool_calls,
        product_constraints=product_constraints or {},
        note=note,
    )


def _no_tools(question: str, group: str, intent: str, note: str = "") -> RoutingCase:
    return _plan(question, group, [intent], [], [], [], max_tool_calls=0, note=note)


def _clarify(question: str, note: str) -> RoutingCase:
    return RoutingCase(
        question=question,
        group="needs_clarification",
        decision="clarify",
        intents=[],
        domains=[],
        first_tools=[],
        required_tools=[],
        max_tool_calls=0,
        product_constraints={},
        note=note,
    )


def _clarified(original: str, asked: str, answer: str, **plan_kwargs: Any) -> RoutingCase:
    question = build_clarified_question(original, {"question": asked}, answer)
    return _plan(question, "clarified_followup", **plan_kwargs)


CASES: List[RoutingCase] = [
    # ── Products: plain search ────────────────────────────────────────────────
    _plan("Show me casual cotton shirts", "product_search", ["recommend", "lookup"], PRODUCT,
          ["retrieve_products"], ["retrieve_products"], 3),
    _plan("Do you have any floral dresses?", "product_search", ["recommend", "lookup"], PRODUCT,
          ["retrieve_products"], ["retrieve_products"], 3),
    _plan("I need something to wear for a beach holiday", "product_search", ["recommend"], PRODUCT,
          ["retrieve_products"], ["retrieve_products"], 3,
          note="Vague but actionable: a broad product search is the right default, not a question."),
    _plan("What accessories do you sell?", "product_search", ["recommend", "lookup", "enumerate"],
          PRODUCT, ["retrieve_products"], ["retrieve_products"], 3),
    _plan("Tell me about the Woodland product you have", "product_search", ["lookup"], PRODUCT,
          ["retrieve_products"], ["retrieve_products"], 3, {"brand": "Woodland"}),

    # ── Products: hard constraints must become filters ────────────────────────
    _plan("Black running shoes for men under 5000", "product_filters", ["recommend", "lookup"],
          PRODUCT, ["retrieve_products"], ["retrieve_products"], 3,
          {"max_price_inr": 5000, "gender": "Men", "color": "black"}),
    _plan("Nike sneakers under 4000 for women", "product_filters", ["recommend", "lookup"], PRODUCT,
          ["retrieve_products"], ["retrieve_products"], 3,
          {"brand": "Nike", "max_price_inr": 4000, "gender": "Women"}),
    _plan("Kids clothes between 500 and 1500 rupees", "product_filters", ["recommend", "lookup"],
          PRODUCT, ["retrieve_products"], ["retrieve_products"], 3,
          {"min_price_inr": 500, "max_price_inr": 1500, "gender": "Kids"}),
    _plan("Any Zara items for ladies?", "product_filters", ["recommend", "lookup"], PRODUCT,
          ["retrieve_products"], ["retrieve_products"], 3, {"brand": "Zara", "gender": "Women"},
          note="'ladies' must map to the catalogue value Women."),
    _plan("Show me white unisex sneakers", "product_filters", ["recommend", "lookup"], PRODUCT,
          ["retrieve_products"], ["retrieve_products"], 3, {"gender": "Unisex", "color": "white"}),
    _plan("Cheapest Puma item you have?", "product_filters", ["recommend", "lookup"], PRODUCT,
          ["retrieve_products"], ["retrieve_products"], 3, {"brand": "Puma"}),

    # ── Contracts: clause search across all contracts ─────────────────────────
    _plan("Show me governing law clauses", "contract_clause_search", ["lookup", "enumerate"],
          CONTRACT, CONTRACT_SEARCH, ["retrieve_contracts"], 4),
    _plan("What do typical anti-assignment clauses say?", "contract_clause_search",
          ["lookup", "enumerate"], CONTRACT, CONTRACT_SEARCH, ["retrieve_contracts"], 4),
    _plan("Find examples of termination for convenience", "contract_clause_search",
          ["lookup", "enumerate"], CONTRACT, CONTRACT_SEARCH, ["retrieve_contracts"], 4),
    _plan("How are liability caps usually written in these agreements?", "contract_clause_search",
          ["lookup", "enumerate"], CONTRACT, CONTRACT_SEARCH, ["retrieve_contracts"], 4),
    _plan("Show me the termination terms", "contract_clause_search", ["lookup", "enumerate"],
          CONTRACT, CONTRACT_SEARCH, ["retrieve_contracts"], 4,
          note="No contract named, but 'search all contracts' is a sensible default: don't ask."),

    # ── Contracts: one named contract → find it first ─────────────────────────
    _plan("What is the governing law in the Lime Energy distributor agreement?", "named_contract",
          ["lookup"], CONTRACT, FIND_CONTRACT, ["list_contracts", "retrieve_contracts"], 4),
    _plan("Does the Buffalo Wild Wings franchise agreement have a non-compete?", "named_contract",
          ["lookup"], CONTRACT, FIND_CONTRACT, ["list_contracts", "retrieve_contracts"], 4),
    _plan("Can the Adams Golf endorsement agreement be terminated early?", "named_contract",
          ["lookup"], CONTRACT, FIND_CONTRACT, ["list_contracts", "retrieve_contracts"], 4),
    _plan("What's the effective date of the Allied Esports sponsorship agreement?", "named_contract",
          ["lookup"], CONTRACT, FIND_CONTRACT, ["list_contracts", "retrieve_contracts"], 4),
    _plan("Is there an audit rights clause in the BNC Mortgage licensing agreement?",
          "named_contract", ["lookup"], CONTRACT, FIND_CONTRACT,
          ["list_contracts", "retrieve_contracts"], 4),

    # ── Contracts: compare named contracts ────────────────────────────────────
    _plan("Compare the governing law of the Lime Energy and Accuray distributor agreements",
          "compare", ["compare"], CONTRACT, FIND_CONTRACT, ["list_contracts", "retrieve_contracts"], 6),
    _plan("How do the non-compete terms differ between the Buffalo Wild Wings and Airtech "
          "franchise agreements?", "compare", ["compare"], CONTRACT, FIND_CONTRACT,
          ["list_contracts", "retrieve_contracts"], 6),
    _plan("Compare termination rights in the Adams Golf and Ambassador Eyewear endorsement "
          "agreements", "compare", ["compare"], CONTRACT, FIND_CONTRACT,
          ["list_contracts", "retrieve_contracts"], 6),

    # ── Contracts: "which ones" → enumerate candidates, then check ────────────
    _plan("Which franchise agreements have a non-compete?", "enumerate", ["enumerate"], CONTRACT,
          ["list_contracts", "list_contract_categories"], ["list_contracts"], 8),
    _plan("Which endorsement agreements include exclusivity?", "enumerate", ["enumerate"], CONTRACT,
          ["list_contracts", "list_contract_categories"], ["list_contracts"], 8),
    _plan("List the sponsorship agreements you have", "enumerate", ["enumerate", "lookup"], CONTRACT,
          ["list_contracts"], ["list_contracts"], 3,
          note="Listing contracts needs no text search at all."),

    # ── Contracts: counting → metadata, not vector search ─────────────────────
    _plan("How many contracts have an anti-assignment clause?", "count", ["count"], CONTRACT,
          COUNTING, [], 3),
    _plan("How many contracts are in the database?", "count", ["count"], CONTRACT, COUNTING, [], 3),
    _plan("Which clause category appears in the most contracts?", "count", ["count", "enumerate"],
          CONTRACT, ["list_contract_categories"], ["list_contract_categories"], 3),

    # ── Both sources ──────────────────────────────────────────────────────────
    _plan("Are there contracts related to shoe brands, and which Nike shoes do you have?",
          "cross_domain", ["cross_domain"], BOTH,
          ["retrieve_products", "list_contracts", "retrieve_contracts"],
          ["retrieve_products"], 6),
    _plan("Do you sell any Puma products, and do any of the endorsement agreements involve "
          "sportswear?", "cross_domain", ["cross_domain"], BOTH,
          ["retrieve_products", "list_contracts", "retrieve_contracts"], ["retrieve_products"], 6),
    _plan("Find eyewear in the catalogue and any eyewear endorsement contracts", "cross_domain",
          ["cross_domain"], BOTH, ["retrieve_products", "list_contracts", "retrieve_contracts"],
          ["retrieve_products"], 6),

    # ── Must ask first ────────────────────────────────────────────────────────
    _clarify("Is it allowed?", "No subject at all."),
    _clarify("What does the agreement say about that?", "'the agreement' and 'that' are both unknown."),
    _clarify("Compare the governing law in the Lime Energy distributor agreement",
             "A comparison that names only one contract."),
    _clarify("Compare it with the other one", "Nothing to compare."),
    _clarify("Can I terminate this contract?", "'this contract' with no name."),

    # ── Already clarified → must plan, never ask again ────────────────────────
    _clarified(
        "Compare the governing law in the Lime Energy distributor agreement",
        "Which other contract should I compare the Lime Energy distributor agreement with?",
        "Another distributor agreement",
        intents=["compare"], domains=CONTRACT, first_tools=FIND_CONTRACT,
        required_tools=["list_contracts", "retrieve_contracts"], max_tool_calls=6,
    ),
    _clarified(
        "Compare the governing law in the Lime Energy distributor agreement",
        "Which other contract should I compare the Lime Energy distributor agreement with?",
        "A licensing agreement",
        intents=["compare"], domains=CONTRACT, first_tools=FIND_CONTRACT,
        required_tools=["list_contracts", "retrieve_contracts"], max_tool_calls=6,
        note="Seen in testing: gpt-4o re-asked here; the planner's validator must stop that.",
    ),
    _clarified(
        "Can I terminate this contract?",
        "Which contract do you mean?",
        "The Adams Golf endorsement agreement",
        intents=["lookup"], domains=CONTRACT, first_tools=FIND_CONTRACT,
        required_tools=["list_contracts", "retrieve_contracts"], max_tool_calls=4,
    ),
    _clarified(
        "What does the agreement say about that?",
        "Which agreement and which topic do you mean?",
        "Governing law in all the franchise agreements",
        intents=["enumerate", "lookup"], domains=CONTRACT,
        first_tools=["list_contracts", "retrieve_contracts", "list_contract_categories"],
        required_tools=["retrieve_contracts"], max_tool_calls=8,
    ),

    # ── No tools: chitchat ────────────────────────────────────────────────────
    _no_tools("hi", "chitchat", "chitchat"),
    _no_tools("hi, what can you do?", "chitchat", "chitchat"),
    _no_tools("thanks, that was helpful!", "chitchat", "chitchat"),

    # ── No tools: out of scope (must NOT be a clarification) ──────────────────
    _no_tools("What's the weather in Bangalore?", "out_of_scope", "out_of_scope",
              note="Seen in testing: gpt-4o-mini asked a clarification instead."),
    _no_tools("Write me a poem about the sea", "out_of_scope", "out_of_scope"),
    _no_tools("How do I reverse a list in Python?", "out_of_scope", "out_of_scope"),
    _no_tools("Who won the cricket world cup?", "out_of_scope", "out_of_scope"),
]


def build_routing_items(groups: Optional[List[str]] = None) -> List[EvalItem]:
    """Builds the routing EvalItems, optionally only for some case groups."""
    items: List[EvalItem] = []
    for case in CASES:
        if groups and case["group"] not in groups:
            continue
        expected = {k: v for k, v in case.items() if k not in ("question", "group", "note")}
        items.append(
            EvalItem(
                id=make_item_id(DATASET_NAME, case["question"], case["group"], 0),
                input={"question": case["question"]},
                expected_output=expected,
                metadata={"category": case["group"], "note": case.get("note", "")},
            )
        )
    return items
