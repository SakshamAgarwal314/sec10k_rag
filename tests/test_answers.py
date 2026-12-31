"""Offline tests: retrieval and both models are replaced with fakes."""

import pytest
from fastapi.testclient import TestClient

from sec_rag.generation import answer_generator as ag
from sec_rag.generation import groq_llm, verifier
from sec_rag.generation.companies import companies_in
from sec_rag.generation.grounding import (
    GroundingError,
    normalize_citations,
    repair_figure_citations,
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
    calls = {"search": [], "groq": [], "local": 0, "unsupported": {}}
    replies = []

    def verify(answer, results):
        if isinstance(calls["unsupported"], Exception):
            raise calls["unsupported"]
        return {s: p for s, p in calls["unsupported"].items() if s in answer}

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
    monkeypatch.setattr(ag, "find_unsupported", verify)
    monkeypatch.setattr(ag, "double_check_enabled", lambda: True)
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


def test_answer_without_a_final_full_stop_is_kept():
    cleaned = ag._clean_generated_answer("Sales grew [1]\n\nUsage grew 【2】")
    assert cleaned == "Sales grew [1].\n\nUsage grew [2]."
    assert ag._clean_generated_answer("Sales grew [1]. Usage was cut o") == (
        "Sales grew [1]."
    )


def test_percent_can_be_written_as_a_word():
    source = passage(1, "MSFT", "Microsoft Cloud gross margin decreased to 66%.")
    validate_answer("Microsoft Cloud gross margin decreased to 66 percent [1].", [source])
    with pytest.raises(GroundingError, match="figures"):
        validate_answer(
            "Microsoft Cloud gross margin decreased to 67 percent [1].", [source]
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


GOOD = "Microsoft says its AI models may be flawed [1]."
BAD = "Microsoft says its datasets contain biased information [1]."


def test_second_check_removes_only_the_unsupported_sentence(pipeline):
    calls, replies = pipeline
    calls["unsupported"] = {BAD: "states a possibility as fact"}
    replies.append(f"{GOOD} {BAD}")
    result = ag.answer_question("What are Microsoft's AI risks?")
    assert result.answer == GOOD and result.verified
    assert len(calls["groq"]) == 1


def test_second_check_asks_for_a_rewrite_when_nothing_is_left(pipeline):
    calls, replies = pipeline
    calls["unsupported"] = {BAD: "states a possibility as fact"}
    replies += [BAD, GOOD]
    result = ag.answer_question("What are Microsoft's AI risks?")
    assert result.answer == GOOD and result.verified
    assert "states a possibility as fact" in calls["groq"][1][-1]["content"]


def test_answer_is_marked_unverified_when_the_second_check_cannot_run(pipeline):
    calls, replies = pipeline
    calls["unsupported"] = groq_llm.GroqError("HTTP 429")
    replies.append(GOOD)
    result = ag.answer_question("What are Microsoft's AI risks?")
    assert result.answer == GOOD and not result.verified


def test_second_check_is_off_unless_requested(pipeline, monkeypatch):
    calls, replies = pipeline
    monkeypatch.setattr(groq_llm, "load_dotenv", lambda *_: None)
    monkeypatch.delenv("GROQ_DOUBLE_CHECK", raising=False)
    monkeypatch.setattr(ag, "double_check_enabled", groq_llm.double_check_enabled)
    calls["unsupported"] = {BAD: "states a possibility as fact"}
    replies += [f"{GOOD} {BAD}"] * 2
    result = ag.answer_question("What are Microsoft's AI risks?")
    assert result.answer == f"{GOOD} {BAD}" and not result.verified
    monkeypatch.setenv("GROQ_DOUBLE_CHECK", "1")
    result = ag.answer_question("What are Microsoft's AI risks?")
    assert result.answer == GOOD and result.verified


OPENAI = (
    "We have a long-term strategic partnership with OpenAI which was originally "
    "established in 2019. In October 2025 and April 2026, we extended this partnership "
    "and continue to build on our shared vision. Azure revenue increased 41%. "
    "Dynamics revenue increased 18%."
)


def test_figures_can_come_from_separate_sentences():
    source = passage(1, "MSFT", OPENAI)
    validate_answer(
        "Microsoft has a long-term strategic partnership with OpenAI that was originally "
        "established in 2019 and was extended in October 2025 and April 2026 to build on "
        "a shared vision [1].",
        [source],
    )
    validate_answer(
        "Microsoft's Azure revenue increased 41%, while Dynamics revenue increased 18% [1].",
        [source],
    )


@pytest.mark.parametrize(
    "answer",
    [
        "Microsoft's Azure revenue increased 18%, while Dynamics revenue increased 41% [1].",
        "Microsoft's Azure revenue increased 41%, and 18% [1].",
        "Microsoft's Azure revenue increased 41% from 18% [1].",
        "Microsoft's partnership with OpenAI was established in 2019 and extended in October 2024 [1].",
    ],
)
def test_figures_from_separate_sentences_cannot_be_mixed_up(answer):
    with pytest.raises(GroundingError, match="figures"):
        validate_answer(answer, [passage(1, "MSFT", OPENAI)])


def test_irrelevant_quotes_are_not_used(pipeline):
    _, replies = pipeline
    replies += ["Microsoft lost $5 billion [1]."] * 2
    result = ag.answer_question("What are Microsoft's plans for lunar mining?")
    assert result.mode == "insufficient" and result.sources == []


def test_comparison_quotes_say_which_company_is_missing():
    quote = ag._extractive_answer(
        "How do Amazon and Microsoft describe flawed AI models?",
        [AMZN, MSFT],
        ["AMZN", "MSFT"],
    )
    assert "couldn’t find a passage that answers this for Amazon" in quote
    assert "Microsoft's filing says: Our AI models may be flawed [2]." in quote


@pytest.mark.parametrize(
    "reply", ["not json", "{}", '{"verdicts": []}', '{"verdicts": [{"sentence": 1}]}']
)
def test_unreadable_verdicts_are_errors(monkeypatch, reply):
    monkeypatch.setattr(verifier, "generate_with_groq", lambda *_, **__: reply)
    with pytest.raises(groq_llm.GroqError):
        verifier.find_unsupported(GOOD, [MSFT])


def test_verdicts_are_matched_to_sentences(monkeypatch):
    reply = (
        '{"verdicts": [{"sentence": 1, "supported": true},'
        ' {"sentence": 2, "supported": false, "problem": "too strong"}]}'
    )
    monkeypatch.setattr(verifier, "generate_with_groq", lambda *_, **__: reply)
    assert verifier.find_unsupported(f"{GOOD} {BAD}", [MSFT]) == {BAD: "too strong"}


def test_figures_cited_to_the_wrong_passage_are_repaired():
    sources = [passage(1, "AMZN", "We sell many things."), passage(2, "AMZN", AMZN_TEXT)]
    answer = "Amazon's cash capital expenditures were $77.7 billion in 2024 [1]."
    repaired = repair_figure_citations(answer, sources)
    assert repaired.endswith("[1][2].")
    validate_answer(repaired, sources)


def test_figures_are_never_repaired_from_another_company():
    answer = "Microsoft's capital expenditures were $77.7 billion [2]."
    assert repair_figure_citations(answer, [AMZN, MSFT]) == answer


def test_failed_rewrite_quotes_the_filing_instead_of_using_qwen(pipeline):
    calls, replies = pipeline
    replies += ["Microsoft lost $5 billion [1].", groq_llm.GroqError("HTTP 429")]
    result = ag.answer_question("What are Microsoft's flawed AI models?")
    assert calls["local"] == 0 and result.mode == "extractive"
