import asyncio
import os

import pytest
from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.models.function import FunctionModel

from src.agent import get_agent, run_agent_with_details

ABILITY = "ABILITYINC_06_15_2020-EX-4.25-SERVICES AGREEMENT.txt"

needs_db = pytest.mark.skipif(
    not os.getenv("POSTGRES_SERVER_DSN"), reason="needs Postgres (POSTGRES_SERVER_DSN)"
)


def _answering_model(answer: dict):
    """A model that replies at once through the agent's structured-output tool."""

    def model(messages, info):
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, answer)])

    return FunctionModel(model)


@needs_db
def test_answer_text_and_verified_citations_returned():
    answer = {
        "answer": "Either party may terminate on 90 days' notice.",
        "citations": [
            {
                "document_name": ABILITY,
                "chunk_id": 3,
                "quote": "terminate this Agreement in whole or in part",
            },
            {"document_name": ABILITY, "chunk_id": 3, "quote": "invented words"},
        ],
    }
    with get_agent().override(model=_answering_model(answer)):
        result = asyncio.run(run_agent_with_details("Can it be terminated?"))

    assert result["output"] == "Either party may terminate on 90 days' notice."
    assert [c["verified"] for c in result["citations"]] == [True, False]
    # The structured-output call is plumbing, not a retrieval step.
    assert result["tool_calls"] == []


@needs_db
def test_endless_tool_use_is_capped_with_fallback_answer():
    def never_finishes(messages, info):
        return ModelResponse(parts=[ToolCallPart("list_contract_categories", {})])

    with get_agent().override(model=FunctionModel(never_finishes)):
        result = asyncio.run(run_agent_with_details("Loop forever"))

    assert result["capped"] is True
    assert result["output"].startswith("I couldn't finish this within the step limit")
    assert result["citations"] == []
    assert (
        len(result["tool_calls"]) == 8
    )  # each of the 8 allowed requests called a tool
