"""Conversation memory: recent chat turns as Pydantic AI message history."""

from typing import Any

from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    UserPromptPart,
)

HISTORY_MESSAGES = 6
HISTORY_CHARS_PER_MESSAGE = 2000


def to_model_messages(
    history: list[dict[str, Any]] | None,
    max_messages: int = HISTORY_MESSAGES,
    max_chars: int = HISTORY_CHARS_PER_MESSAGE,
) -> list[ModelMessage]:
    """Turns the last chat turns into message history for an agent.

    Only plain question and answer text is kept (never tool output), each message cut
    to `max_chars`, so follow-ups like "what about its termination clause?" resolve
    without the history growing the prompt much. The agent retrieves again as needed.
    """
    turns = [
        (m["role"], m["content"])
        for m in history or []
        if m.get("role") in ("user", "assistant") and (m.get("content") or "").strip()
    ][-max_messages:]
    # A conversation must open with the user's turn.
    while turns and turns[0][0] != "user":
        turns.pop(0)

    messages: list[ModelMessage] = []
    for role, content in turns:
        if len(content) > max_chars:
            content = content[:max_chars] + "…"
        if role == "user":
            messages.append(ModelRequest(parts=[UserPromptPart(content=content)]))
        else:
            messages.append(ModelResponse(parts=[TextPart(content=content)]))
    return messages
