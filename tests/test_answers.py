"""Offline tests: retrieval and both models are replaced with fakes."""

import pytest
from fastapi.testclient import TestClient

from sec_rag.generation import answer_generator as ag
from sec_rag.generation import groq_llm
from sec_rag.generation.companies import companies_in
from sec_rag.generation.grounding import (
    GroundingError,
    normalize_citations,
    validate_answer,
)
from sec_rag.retrieval import SearchResult
from sec_rag.web import app as web

INDEXED = {"AMZN": "AMAZON COM INC", "MSFT": "MICROSOFT CORP"}
AMZN_TEXT = (
    "We face intense competition in retail and cloud services. Cash capital "
    "expenditures were $77.7 billion and $128.3 billion in 2024 and 2025."
)
MSFT_TEXT = (
    "Our AI models may be flawed. Datasets may contain biased information. "
    "Our segments are Productivity and Business Processes and Intelligent Cloud. "
    "We face intense competition across all markets for our products."
)


def passage(rank, ticker, text):
    return SearchResult(
        rank, 0.8, ticker, INDEXED[ticker], 2026 if ticker == "MSFT" else 2025,
        "1A", "Risk Factors", f"{ticker}-{rank}", text, "https://example.com",
    )


AMZN = passage(1, "AMZN", AMZN_TEXT)
MSFT = passage(2, "MSFT", MSFT_TEXT)


@pytest.fixture
def pipeline(monkeypatch):
    calls = {"search": [], "groq": [], "local": 0}
    replies = []

    def search(question, tickers=None, top_k=4, **_):
        calls["search"].append(tickers)
        texts = {"AMZN": AMZN_TEXT, "MSFT": MSFT_TEXT}
        return [passage(n, t, texts[t]) for n, t in enumerate(tickers or texts, 1)]

    def groq(messages, max_new_tokens):
        calls["groq"].append(list(messages))
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    def local(*_, **__):
        calls["local"] += 1
        return "Microsoft says its AI models may be flawed [1]."

    monkeypatch.setattr(ag, "indexed_companies", lambda: INDEXED)
    monkeypatch.setattr(ag, "search", search)
    monkeypatch.setattr(ag, "groq_configured", lambda: True)
    monkeypatch.setattr(ag, "generate_with_groq", groq)
    monkeypatch.setattr(ag, "generate_answer", local)
    return calls, replies


def test_supported_answer_passes():
    validate_answer(
        "Amazon's cash capital expenditures were $77.7 billion in 2024 and $128.3 "
        "billion in 2025 [1].",
        [AMZN],
    )


@pytest.mark.parametrize(
    "answer, reason",
    [
        ("Amazon faces intense competition.", "no citation"),
        ("Amazon faces intense competition [7].", "invalid citation"),
        ("Amazon spent $99.9 billion [1].", "figures"),
        ("Microsoft has segments including Dynamics and Xbox [2].", "not in the cited"),
        ("Amazon says its AI models may be flawed [2].", "wrong company"),
        ("Its AI models may be flawed [2].", "does not name"),
        ("Amazon warns volcanic eruptions threaten lunar mining [1].", "not support"),
    ],
)
def test_bad_answers_are_rejected(answer, reason):
    with pytest.raises(GroundingError, match=reason):
        validate_answer(answer, [AMZN, MSFT])


def test_other_company_is_rejected_when_only_one_was_retrieved():
    with pytest.raises(GroundingError, match="'Amazon' is not in"):
        validate_answer(
            "Both Microsoft and Amazon say AI models may be flawed [1].", [MSFT]
        )


def test_comparison_must_cover_each_company():
    with pytest.raises(GroundingError, match="leaves out MSFT"):
        validate_answer(
            "Amazon faces intense competition [1].", [AMZN, MSFT], ["AMZN", "MSFT"]
        )


def test_citation_styles_are_normalized():
    assert normalize_citations("One. [1] Two【2†L1】. Three [1, 2].") == (
        "One [1]. Two[2]. Three [1][2]."
    )


def test_company_names():
    assert companies_in("whats apples biggest risk", INDEXED) == ["AAPL"]
    assert companies_in("What target markets does it serve?", INDEXED) == []


def test_ai_counts_as_a_keyword():
    filler = "The weather in the region was mild for most of the year. " * 6
    excerpt = ag._relevant_excerpt(
        "What AI risks?", filler + "Flawed AI systems could cause serious harm to users."
    )
    assert "Flawed AI systems" in excerpt


def test_unindexed_company_is_declined(pipeline):
    calls, _ = pipeline
    result = ag.answer_question("What is Apple's biggest risk?")
    assert result.mode == "insufficient" and "Apple" in result.answer
    assert calls["search"] == [] and calls["groq"] == []


def test_named_company_narrows_search(pipeline):
    calls, replies = pipeline
    replies.append("Microsoft says its AI models may be flawed [1].")
    ag.answer_question("What are Microsoft's AI risks?", tickers=["AMZN", "MSFT"])
    assert calls["search"] == [["MSFT"]]


def test_comparison_searches_each_company_and_keeps_both_paragraphs(pipeline):
    calls, replies = pipeline
    replies.append(
        "Amazon faces intense competition in retail [1].\n\n"
        "Microsoft faces intense competition across all markets [2]."
    )
    result = ag.answer_question("How do Amazon and Microsoft describe competition?")
    assert calls["search"] == [["AMZN"], ["MSFT"]]
    assert result.mode == "generated"
    assert "Amazon" in result.answer and "Microsoft" in result.answer
    assert [source.rank for source in result.sources] == [1, 2]


def test_rejected_answer_is_retried_then_quoted(pipeline):
    calls, replies = pipeline
    replies += ["Microsoft lost $5 billion [1]."] * 2
    result = ag.answer_question("What are Microsoft's AI risks?")
    assert len(calls["groq"]) == 2 and calls["local"] == 0
    assert result.mode == "extractive" and "flawed" in result.answer


def test_groq_failure_uses_local_model(pipeline):
    calls, replies = pipeline
    replies.append(groq_llm.GroqError("HTTP 429"))
    result = ag.answer_question("What are Microsoft's AI risks?")
    assert calls["local"] == 1 and "Qwen" in result.model


def test_model_can_say_evidence_is_missing(pipeline):
    _, replies = pipeline
    replies.append(ag.INSUFFICIENT_MARKER)
    result = ag.answer_question("Who is Microsoft's chef?")
    assert result.mode == "insufficient" and result.sources == []


def test_api(pipeline):
    _, replies = pipeline
    replies.append("Microsoft says its AI models may be flawed [1].")
    client = TestClient(web.app)
    assert client.get("/api/health").status_code == 200
    body = client.post("/api/ask", json={"question": "Microsoft AI risks?"}).json()
    assert body["mode"] == "generated" and body["model"] == "openai/gpt-oss-120b"
    assert [source["ticker"] for source in body["sources"]] == ["MSFT"]
    assert client.post("/api/ask", json={"question": ""}).status_code == 422
