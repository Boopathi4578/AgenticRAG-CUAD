from evals.answer_cases import build_answer_items, gold_passages
from evals.answer_evaluators import expected_answer_text
from evals.cuad_loader import Annotation


def _ann(category, start, text):
    return Annotation(
        category=category, start_char=start, end_char=start + len(text), text=text
    )


def test_gold_passages_chosen_first_then_same_type_in_order():
    anns = [
        _ann("Insurance", 500, "general liability of $1,000,000"),
        _ann("Parties", 10, "Acme Corp"),
        _ann("Insurance", 900, "workers compensation of $100,000"),
        _ann("Insurance", 200, "insurance with an A-rated carrier"),
    ]
    assert gold_passages(
        anns, "Insurance", chosen="workers compensation of $100,000"
    ) == [
        "workers compensation of $100,000",
        "insurance with an A-rated carrier",
        "general liability of $1,000,000",
    ]


def test_gold_passages_drop_duplicates_and_blanks():
    anns = [
        _ann("Parties", 10, "Acme Corp"),
        _ann("Parties", 40, "Acme Corp"),
        _ann("Parties", 70, " "),
    ]
    assert gold_passages(anns, "Parties", chosen="Acme Corp") == ["Acme Corp"]


def test_items_carry_all_gold_passages():
    items = build_answer_items(categories=["Insurance"], limit_per_category=5)
    assert items
    for item in items:
        expected = item["expected_output"]
        assert expected["gold_texts"][0] == expected["gold_text"]
    assert any(len(item["expected_output"]["gold_texts"]) > 1 for item in items)


def test_judge_sees_every_passage():
    text = expected_answer_text({"gold_text": "A", "gold_texts": ["A", "B", "C"]})
    assert "[1] A" in text and "[2] B" in text and "[3] C" in text


def test_judge_single_passage_unchanged():
    assert expected_answer_text({"gold_text": "A", "gold_texts": ["A"]}) == "A"
    # Items created before gold_texts existed still work.
    assert expected_answer_text({"gold_text": "A"}) == "A"
    assert expected_answer_text(None) == ""


def test_correctness_judge_sees_gold_not_context():
    from evals.answer_evaluators import correctness_messages

    msgs = correctness_messages(
        "Q?", {"gold_text": "GOLD-A", "gold_texts": ["GOLD-A", "GOLD-B"]}, "ANSWER"
    )
    text = " ".join(m["content"] for m in msgs)
    assert "GOLD-A" in text and "GOLD-B" in text and "ANSWER" in text
    assert "RETRIEVED CONTEXT" not in text


def test_faithfulness_judge_unchanged_from_original():
    # Faithfulness keeps the original single-call prompt (one gold passage + context),
    # so its scores stay comparable with earlier runs.
    from evals.answer_evaluators import faithfulness_messages

    msgs = faithfulness_messages(
        "Q?",
        {"gold_text": "GOLD-A", "gold_texts": ["GOLD-A", "GOLD-B"]},
        "ANSWER",
        "CONTEXT-TEXT",
    )
    text = " ".join(m["content"] for m in msgs)
    assert "CONTEXT-TEXT" in text and "ANSWER" in text and "GOLD-A" in text
    assert "GOLD-B" not in text
    assert "FAITHFULNESS" in msgs[0]["content"]


def test_faithfulness_without_context_says_so():
    from evals.answer_evaluators import faithfulness_messages

    msgs = faithfulness_messages("Q?", {"gold_text": "G"}, "ANSWER", "")
    assert "(none retrieved)" in " ".join(m["content"] for m in msgs)
