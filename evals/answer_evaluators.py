"""LLM judge for answer correctness + faithfulness, plus a citation check.

Design
──────
  • TWO OpenAI structured-output calls per case, run in parallel:
      correctness  — sees the question, EVERY gold passage of the clause type in the
                     contract (CUAD often labels several), and the answer.
      faithfulness — the original single-call prompt (one gold passage + the
                     retrieved context); only its faithfulness verdict is used, so
                     faithfulness stays comparable with earlier runs. gpt-4o-mini
                     judging faithfulness without the gold passage flagged grounded
                     facts in long contexts (gpt-4o disagreed on 22 of 30).
  • Returns two Langfuse `Evaluation`s — "correctness" and "faithfulness",
    each 1.0 or 0.0 — which Langfuse stores as two scores on the item's trace.
    The judge's reasoning is attached as the score comment, so it is visible
    when hovering the score in the Langfuse UI.
  • Model: gpt-4o-mini (cheap; re-running it on the same answers flips ~3% of
    scores, so differences under ~0.02 are noise)
  • run_experiment already wraps every evaluator in a Langfuse "evaluator"
    observation named after the function. The OpenAI client comes from
    `langfuse.openai`, so the judge prompts, responses, token usage and cost
    appear as "correctness_judge_llm" / "faithfulness_judge_llm" generations.

Rubric philosophy
─────────────────
  Correctness  — LENIENT
    Paraphrases, summaries, and partial quotes all count.
    The agent only needs to capture the key substance of any gold passage.

  Faithfulness — STRICT
    Every factual claim in the answer must be verifiable from the retrieved
    context.  Even one hallucinated fact → False.
    If no context was retrieved, faithfulness is always False.

Task output
───────────
  The answer task in run_eval.py returns a dict:
    {"answer_text": <agent answer>,
     "retrieved_context": <retrieve_contracts / get_chunk_context results>,
     "citations": <verified citations>}
"""

from __future__ import annotations

import asyncio
from typing import Any, Dict, List, Optional

from langfuse import Evaluation
from langfuse.openai import AsyncOpenAI
from pydantic import BaseModel

JUDGE_MODEL = "gpt-4o-mini"


# ---------------------------------------------------------------------------
# Judge prompt
# ---------------------------------------------------------------------------

_CORRECTNESS_PROMPT = """\
You are an expert legal contract QA evaluator.

You receive:
  1. A QUESTION about a specific contract clause
  2. An EXPECTED ANSWER (gold annotation from the CUAD dataset — the ground truth).
     It may list several numbered passages: every passage lawyers labelled with
     this clause type in the contract.
  3. A SYSTEM ANSWER (the RAG system's response)

CORRECTNESS: does the system answer accurately capture the key substance of the
expected answer?

  true   The answer contains, paraphrases, or summarises the core clause
         information of the expected answer. When several passages are
         listed, capturing the substance of any of them that answers the
         question is enough; it need not cover them all.
  false  The answer is wrong, says the clause is absent when it is
         present, or omits the key information entirely.

Leniency rules:
  • Paraphrases and summaries count as correct.
  • Partial quotes that include the key clause language count.
  • Extra detail beyond the expected answer is not by itself an error.
  • Short gold texts (≤ 20 chars, e.g. a date or party name) require
    a near-exact match.
"""

# Faithfulness keeps the original single-call judge prompt (one gold passage plus the
# retrieved context); only its faithfulness verdict is used. Judged on its own, without
# the gold passage, gpt-4o-mini wrongly flagged grounded facts in long contexts: gpt-4o
# found 22 of 30 such "unfaithful" answers faithful.
_ORIGINAL_SYSTEM_PROMPT = """\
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

_ORIGINAL_USER_TEMPLATE = """\
QUESTION:
{question}

EXPECTED ANSWER (CUAD ground truth):
{expected_answer}

SYSTEM ANSWER:
{system_answer}

RETRIEVED CONTEXT:
{retrieved_context}
"""


def correctness_messages(
    question: str, expected_output: Optional[Dict[str, Any]], answer: str
) -> List[Dict[str, str]]:
    """Judge input for correctness: the gold passages and the answer, no context."""
    user = (
        f"QUESTION:\n{question}\n\n"
        f"EXPECTED ANSWER (CUAD ground truth):\n{expected_answer_text(expected_output)}\n\n"
        f"SYSTEM ANSWER:\n{answer}\n"
    )
    return [
        {"role": "system", "content": _CORRECTNESS_PROMPT},
        {"role": "user", "content": user},
    ]


def faithfulness_messages(
    question: str,
    expected_output: Optional[Dict[str, Any]],
    answer: str,
    retrieved_context: Optional[str],
) -> List[Dict[str, str]]:
    """Judge input for faithfulness: the original prompt, with the single sampled gold passage."""
    user = _ORIGINAL_USER_TEMPLATE.format(
        question=question,
        expected_answer=(expected_output or {}).get("gold_text", ""),
        system_answer=answer,
        retrieved_context=retrieved_context or "(none retrieved)",
    )
    return [
        {"role": "system", "content": _ORIGINAL_SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


# ---------------------------------------------------------------------------
# Structured judge verdicts
# ---------------------------------------------------------------------------


class CorrectnessVerdict(BaseModel):
    correctness: bool
    correctness_reason: str


class JudgeVerdict(BaseModel):
    """The original judge's verdict; only its faithfulness half is used."""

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


def expected_answer_text(expected_output: Optional[Dict[str, Any]]) -> str:
    """The expected answer as shown to the judge: one passage, or all of them numbered."""
    expected = expected_output or {}
    passages = expected.get("gold_texts") or [expected.get("gold_text", "")]
    if len(passages) == 1:
        return passages[0]
    return "\n".join(f"[{i}] {text}" for i, text in enumerate(passages, start=1))


async def _verdict(
    messages: List[Dict[str, str]], model: type, name: str, category: Any
):
    response = await _openai().beta.chat.completions.parse(
        model=JUDGE_MODEL,
        messages=messages,
        response_format=model,
        temperature=0,
        name=name,
        metadata={"category": category},
    )
    return response.choices[0].message.parsed


async def quality_judge(
    *,
    input: Dict[str, Any],
    output: Optional[Dict[str, Any]],
    expected_output: Optional[Dict[str, Any]],
    metadata: Optional[Dict[str, Any]] = None,
    **kwargs: Any,
) -> List[Evaluation]:
    """Langfuse item-level evaluator: two LLM calls → correctness + faithfulness."""
    # Guard: task function failed to produce output
    if not output:
        return [
            Evaluation(name="correctness", value=0.0, comment="No task output"),
            Evaluation(name="faithfulness", value=0.0, comment="No task output"),
        ]

    answer = output.get("answer_text", "")
    correct, faithful = await asyncio.gather(
        _verdict(
            correctness_messages(input["question"], expected_output, answer),
            CorrectnessVerdict,
            "correctness_judge_llm",
            input.get("category"),
        ),
        _verdict(
            faithfulness_messages(
                input["question"],
                expected_output,
                answer,
                output.get("retrieved_context"),
            ),
            JudgeVerdict,
            "faithfulness_judge_llm",
            input.get("category"),
        ),
    )

    return [
        Evaluation(
            name="correctness",
            value=1.0 if correct.correctness else 0.0,
            comment=correct.correctness_reason,
        ),
        Evaluation(
            name="faithfulness",
            value=1.0 if faithful.faithfulness else 0.0,
            comment=faithful.faithfulness_reason,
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
        return [
            Evaluation(name="citation_verified_rate", value=0.0, comment="no citations")
        ]
    verified = sum(1 for c in citations if c.get("verified"))
    return [
        Evaluation(
            name="citation_verified_rate",
            value=verified / len(citations),
            comment=f"{verified}/{len(citations)} quotes found in the cited chunk",
        )
    ]
