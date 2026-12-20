import asyncio
import os

import pytest
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import FunctionModel

import src.agent as agent_module
from src.agent import contract_passages, get_agent, run_agent_with_details
from src.citations import Citation

ABILITY = "ABILITYINC_06_15_2020-EX-4.25-SERVICES AGREEMENT.txt"

needs_db = pytest.mark.skipif(
    not os.getenv("POSTGRES_SERVER_DSN"), reason="needs Postgres (POSTGRES_SERVER_DSN)"
)


def _read_then_answer_model(text: str):
    """A model that reads one contract chunk, then answers in plain text."""

    def model(messages, info):
        if len(messages) == 1:
            args = {"document_name": ABILITY, "chunk_id": 3}
            return ModelResponse(parts=[ToolCallPart("get_chunk_context", args)])
        return ModelResponse(parts=[TextPart(text)])

    return FunctionModel(model)


@needs_db
def test_answer_text_and_verified_citations_returned(monkeypatch):
    async def fake_extract(openai, question, answer, passages):
        return [
            Citation(
                document_name=ABILITY,
                chunk_id=3,
                quote="terminate this Agreement in whole or in part",
            ),
            Citation(document_name=ABILITY, chunk_id=3, quote="invented words"),
        ]

    monkeypatch.setattr(agent_module, "extract_citations", fake_extract)
    with get_agent().override(
        model=_read_then_answer_model("Either party may terminate on 90 days' notice.")
    ):
        result = asyncio.run(run_agent_with_details("Can it be terminated?"))

    assert result["output"] == "Either party may terminate on 90 days' notice."
    assert [c["verified"] for c in result["citations"]] == [True, False]
    assert [tc["tool_name"] for tc in result["tool_calls"]] == ["get_chunk_context"]


def test_contract_passages_keep_only_contract_text():
    tool_calls = [
        {"tool_name": "retrieve_products", "result": "# 1003 shoes"},
        {"tool_name": "retrieve_contracts", "result": "# A.txt (chunk 1) text one"},
        {"tool_name": "list_contracts", "result": "1 contract(s) match"},
        {"tool_name": "get_chunk_context", "result": "# A.txt (chunk 2) text two"},
        {"tool_name": "retrieve_contracts", "result": None},
    ]
    assert contract_passages(tool_calls) == (
        "# A.txt (chunk 1) text one\n\n# A.txt (chunk 2) text two"
    )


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
