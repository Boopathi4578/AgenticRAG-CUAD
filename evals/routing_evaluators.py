"""Deterministic scores for the routing eval (no LLM judge).

Item scores (each 0..1 unless noted; only the ones that apply to a case are emitted)
─────────────────────────────────────────────────────────────────────────────────
  decision_correct        planned vs. asked-to-clarify matches the label
  intent_correct          planner intent is one of the acceptable intents
  domains_correct         planner's data sources == expected (as a set)
  plan_first_tool_ok      first planned tool is acceptable ([] = no tool expected)
  plan_tools_covered      share of required tools that appear in the plan
  filters_correct         share of expected product filters the plan carries
  -- full level only (the agent actually ran) --
  run_first_tool_ok       first tool the agent actually called is acceptable
  run_tools_covered       share of required tools the agent actually called
  within_tool_budget      tool calls <= the case's budget
  tool_calls              number of tool calls (raw count, not 0..1)

When the decision itself is wrong, the plan-quality scores for a "plan" case are 0
(a clarification is not a correct plan), so averages are not flattered by skipping.

Run scores (in addition to the avg_* means)
───────────────────────────────────────────
  routing_accuracy        share of cases where every applicable 0..1 score is 1
  clarify_precision       of the times it asked, how often it should have
  clarify_recall          of the cases that needed a question, how often it asked
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from langfuse import Evaluation

# Scores that are 0..1 checks; tool_calls is a raw count and is excluded.
_CHECKS = {
    "decision_correct",
    "intent_correct",
    "domains_correct",
    "plan_first_tool_ok",
    "plan_tools_covered",
    "filters_correct",
    "run_first_tool_ok",
    "run_tools_covered",
    "within_tool_budget",
}


def _share(required: List[str], used: List[str]) -> float:
    if not required:
        return 1.0
    return sum(1 for t in required if t in used) / len(required)


def _first_ok(acceptable: List[str], used: List[str]) -> float:
    if not acceptable:
        return 1.0 if not used else 0.0
    return 1.0 if used and used[0] in acceptable else 0.0


def _same_value(expected: Any, actual: Any) -> bool:
    if actual is None:
        return False
    if isinstance(expected, (int, float)):
        try:
            return abs(float(actual) - float(expected)) < 0.01
        except (TypeError, ValueError):
            return False
    return str(expected).strip().lower() == str(actual).strip().lower()


def routing_evaluator(
    *,
    input: Dict[str, Any],
    output: Optional[Dict[str, Any]],
    expected_output: Optional[Dict[str, Any]],
    metadata: Optional[Dict[str, Any]] = None,
    **kwargs: Any,
) -> List[Evaluation]:
    if not output or not expected_output:
        return [Evaluation(name="decision_correct", value=0.0, comment="No output")]

    exp = expected_output
    decision = output.get("decision")
    evals: List[Evaluation] = [
        Evaluation(
            name="decision_correct",
            value=1.0 if decision == exp["decision"] else 0.0,
            comment=f"expected {exp['decision']}, got {decision}"
            + (f": {output.get('clarification_question')}" if decision == "clarify" else ""),
        )
    ]

    if exp["decision"] == "plan":
        got_plan = decision == "plan"
        planned = output.get("planned_tools") or []

        intent = output.get("intent")
        evals.append(
            Evaluation(
                name="intent_correct",
                value=1.0 if got_plan and intent in exp["intents"] else 0.0,
                comment=f"expected one of {exp['intents']}, got {intent}",
            )
        )
        domains = sorted(output.get("domains") or [])
        evals.append(
            Evaluation(
                name="domains_correct",
                value=1.0 if got_plan and domains == sorted(exp["domains"]) else 0.0,
                comment=f"expected {sorted(exp['domains'])}, got {domains}",
            )
        )
        evals.append(
            Evaluation(
                name="plan_first_tool_ok",
                value=_first_ok(exp["first_tools"], planned) if got_plan else 0.0,
                comment=f"acceptable {exp['first_tools'] or 'no tool'}, planned {planned}",
            )
        )
        if exp.get("required_tools"):
            evals.append(
                Evaluation(
                    name="plan_tools_covered",
                    value=_share(exp["required_tools"], planned) if got_plan else 0.0,
                    comment=f"required {exp['required_tools']}, planned {planned}",
                )
            )
        if exp.get("product_constraints"):
            got = output.get("product_constraints") or {}
            hits = [k for k, v in exp["product_constraints"].items() if _same_value(v, got.get(k))]
            evals.append(
                Evaluation(
                    name="filters_correct",
                    value=len(hits) / len(exp["product_constraints"]) if got_plan else 0.0,
                    comment=f"expected {exp['product_constraints']}, got {got}",
                )
            )

    if output.get("level") == "full":
        used = output.get("tool_calls") or []
        evals.append(
            Evaluation(
                name="tool_calls",
                value=float(len(used)),
                comment=" → ".join(used) or "no tools",
            )
        )
        evals.append(
            Evaluation(
                name="within_tool_budget",
                value=1.0 if len(used) <= exp.get("max_tool_calls", 0) else 0.0,
                comment=f"{len(used)} calls, budget {exp.get('max_tool_calls', 0)}",
            )
        )
        if exp["decision"] == "plan":
            evals.append(
                Evaluation(
                    name="run_first_tool_ok",
                    value=_first_ok(exp["first_tools"], used),
                    comment=f"acceptable {exp['first_tools'] or 'no tool'}, called {used[:1]}",
                )
            )
            if exp.get("required_tools"):
                evals.append(
                    Evaluation(
                        name="run_tools_covered",
                        value=_share(exp["required_tools"], used),
                        comment=f"required {exp['required_tools']}, called {used}",
                    )
                )

    return evals


def _expected(item: Any) -> Dict[str, Any]:
    exp = item.get("expected_output") if isinstance(item, dict) else item.expected_output
    return exp or {}


def routing_run_scores(*, item_results: List[Any], **kwargs: Any) -> List[Evaluation]:
    """Exact-routing accuracy plus clarification precision/recall over the whole run."""
    perfect = 0
    asked = should_ask = asked_and_should = 0
    for r in item_results:
        checks = [ev.value for ev in r.evaluations if ev.name in _CHECKS]
        if checks and all(v == 1.0 for v in checks):
            perfect += 1
        did_ask = bool(r.output) and r.output.get("decision") == "clarify"
        needs_ask = _expected(r.item).get("decision") == "clarify"
        asked += did_ask
        should_ask += needs_ask
        asked_and_should += did_ask and needs_ask

    n = len(item_results) or 1
    scores = [
        Evaluation(
            name="routing_accuracy",
            value=perfect / n,
            comment=f"{perfect}/{len(item_results)} cases routed fully correctly",
        )
    ]
    if asked:
        scores.append(
            Evaluation(
                name="clarify_precision",
                value=asked_and_should / asked,
                comment=f"asked {asked} times, {asked_and_should} were warranted",
            )
        )
    if should_ask:
        scores.append(
            Evaluation(
                name="clarify_recall",
                value=asked_and_should / should_ask,
                comment=f"{asked_and_should}/{should_ask} ambiguous requests got a question",
            )
        )
    return scores
