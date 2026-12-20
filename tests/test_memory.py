from pydantic_ai.messages import ModelRequest, ModelResponse

from src.memory import to_model_messages


def _turns(n: int) -> list[dict]:
    return [
        {"role": "user" if i % 2 == 0 else "assistant", "content": f"message {i + 1}"}
        for i in range(n)
    ]


def _content(message) -> str:
    return message.parts[0].content


def test_keeps_last_six():
    messages = to_model_messages(_turns(10))
    assert len(messages) == 6
    assert _content(messages[-1]) == "message 10"


def test_truncates_long_content():
    history = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "x" * 5000},
    ]
    answer = to_model_messages(history)[1]
    assert isinstance(answer, ModelResponse)
    assert len(_content(answer)) == 2001
    assert _content(answer).endswith("…")


def test_starts_with_user():
    history = [
        {"role": "assistant", "content": "hello"},
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "a"},
    ]
    messages = to_model_messages(history)
    assert isinstance(messages[0], ModelRequest)
    assert [_content(m) for m in messages] == ["q", "a"]


def test_none_and_empty():
    assert to_model_messages(None) == []
    assert to_model_messages([{"role": "user", "content": ""}]) == []
    assert to_model_messages([{"role": "system", "content": "ignore me"}]) == []
