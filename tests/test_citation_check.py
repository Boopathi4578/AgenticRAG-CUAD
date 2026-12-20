import asyncio

from evals.answer_evaluators import citation_check


def _rate(output):
    [evaluation] = asyncio.run(citation_check(output=output))
    assert evaluation.name == "citation_verified_rate"
    return evaluation


def test_rate_is_share_of_verified_citations():
    output = {"citations": [{"verified": True}, {"verified": False}]}
    assert _rate(output).value == 0.5


def test_no_citations_scores_zero():
    evaluation = _rate({"citations": []})
    assert evaluation.value == 0.0
    assert evaluation.comment == "no citations"


def test_missing_output_scores_zero():
    assert _rate(None).value == 0.0
