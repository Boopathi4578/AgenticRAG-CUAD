"""Structured single-call LLM judge for answer correctness + faithfulness.

Design
──────
  • ONE OpenAI structured-output call per case  (not two separate calls)
  • Returns two Langfuse `Evaluation`s — "correctness" and "faithfulness",
    each 1.0 or 0.0 — which Langfuse stores as two scores on the item's trace.
    The judge's reasoning is attached as the score comment, so it is visible
    when hovering the score in the Langfuse UI.
  • Model: gpt-4o-mini (cheap, reliable for binary boolean rubrics)
  • run_experiment already wraps every evaluator in a Langfuse "evaluator"
    observation named after the function. The OpenAI client comes from
    `langfuse.openai`, so the judge prompt, response, token usage and cost
    appear as a "quality_judge_llm" generation nested under it.

Rubric philosophy
─────────────────
  Correctness  — LENIENT
    Paraphrases, summaries, and partial quotes all count.
    The agent only needs to capture the key substance of the gold clause.

  Faithfulness — STRICT
    Every factual claim in the answer must be verifiable from the retrieved
    context.  Even one hallucinated fact → False.
    If no context was retrieved, faithfulness is always False.

Task output
───────────
  The answer task in run_eval.py returns a dict:
    {"answer_text": <agent answer>, "retrieved_context": <retrieve_contracts results>}
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from langfuse import Evaluation
from langfuse.openai import AsyncOpenAI
from pydantic import BaseModel

JUDGE_MODEL = "gpt-4o-mini"


# ---------------------------------------------------------------------------
# Judge prompt
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """\
You are an expert legal contract QA evaluator.

You receive:
  1. A QUESTION about a specific contract clause
  2. An EXPECTED ANSWER (gold annotation from the CUAD dataset — the ground truth)
  3. A SYSTEM ANSWER (the RAG system's response)
  4. RETRIEVED CONTEXT (the chunks returned by the retrieval tool, if any)

Evaluate two dimensions and respond with a JSON object only — no prose.

──────────────────────────────────────────────────────────────────
CORRECTNESS
──────────────────────────────────────────────────────────────────
Does the system answer accurately capture the key substance of the
expected answer?

  true   The answer contains, paraphrases, or summarises the expected
         answer's core clause information.
  false  The answer is wrong, says the clause is absent when it is
         present, or omits the key information entirely.

Leniency rules:
  • Paraphrases and summaries count as correct.
  • Partial quotes that include the key clause language count.
  • Short gold texts (≤ 20 chars, e.g. a date or party name) require
    a near-exact match.

──────────────────────────────────────────────────────────────────
FAITHFULNESS
──────────────────────────────────────────────────────────────────
Is every factual claim in the system answer grounded in the
retrieved context?

  true   Every fact stated in the answer can be directly verified from
         the retrieved chunks.
  false  The answer introduces at least one fact not present in the
         retrieved context (hallucination), OR no context was retrieved.

Strictness rules:
  • If retrieved context is empty or "(none retrieved)" → false.
  • A single ungrounded claim makes the whole answer unfaithful.
  • Inferences that are logically entailed by the retrieved text are
    acceptable; invented facts are not.
──────────────────────────────────────────────────────────────────
"""

_USER_TEMPLATE = """\
QUESTION:
{question}

EXPECTED ANSWER (CUAD ground truth):
{expected_answer}

SYSTEM ANSWER:
{system_answer}

RETRIEVED CONTEXT:
{retrieved_context}
"""


# ---------------------------------------------------------------------------
# Structured judge verdict
# ---------------------------------------------------------------------------


class JudgeVerdict(BaseModel):
    correctness: bool
    correctness_reason: str
    faithfulness: bool
    faithfulness_reason: str


# ---------------------------------------------------------------------------
# Evaluator
# ---------------------------------------------------------------------------

_client: Optional[AsyncOpenAI] = None


def _openai() -> AsyncOpenAI:
    global _client
    if _client is None:
        _client = AsyncOpenAI()
    return _client


async def quality_judge(
    *,
    input: Dict[str, Any],
    output: Optional[Dict[str, Any]],
    expected_output: Optional[Dict[str, Any]],
    metadata: Optional[Dict[str, Any]] = None,
    **kwargs: Any,
) -> List[Evaluation]:
    """Langfuse item-level evaluator: one LLM call → correctness + faithfulness."""
    # Guard: task function failed to produce output
    if not output:
        return [
            Evaluation(name="correctness", value=0.0, comment="No task output"),
            Evaluation(name="faithfulness", value=0.0, comment="No task output"),
        ]

    user_msg = _USER_TEMPLATE.format(
        question=input["question"],
        expected_answer=(expected_output or {}).get("gold_text", ""),
        system_answer=output.get("answer_text", ""),
        retrieved_context=output.get("retrieved_context") or "(none retrieved)",
    )

    response = await _openai().beta.chat.completions.parse(
        model=JUDGE_MODEL,
        messages=[
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ],
        response_format=JudgeVerdict,
        temperature=0,
        name="quality_judge_llm",
        metadata={"category": input.get("category")},
    )
    verdict: JudgeVerdict = response.choices[0].message.parsed

    return [
        Evaluation(
            name="correctness",
            value=1.0 if verdict.correctness else 0.0,
            comment=verdict.correctness_reason,
        ),
        Evaluation(
            name="faithfulness",
            value=1.0 if verdict.faithfulness else 0.0,
            comment=verdict.faithfulness_reason,
        ),
    ]


async def citation_check(
    *, output: Optional[Dict[str, Any]], **kwargs: Any
) -> List[Evaluation]:
    """Deterministic evaluator: share of the answer's citations whose quote was verified.

    Verification happens in the agent (src/citations.py): a quote counts only if it
    appears in the chunk it cites. Answers without citations score 0.
    """
    citations = (output or {}).get("citations") or []
    if not citations:
        return [Evaluation(name="citation_verified_rate", value=0.0, comment="no citations")]
    verified = sum(1 for c in citations if c.get("verified"))
    return [
        Evaluation(
            name="citation_verified_rate",
            value=verified / len(citations),
            comment=f"{verified}/{len(citations)} quotes found in the cited chunk",
        )
    ]
