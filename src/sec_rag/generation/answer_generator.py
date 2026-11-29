"""Retrieve filing passages and generate a citation-grounded answer."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

from sec_rag.retrieval import RetrievalError, SearchResult, search

from .local_llm import DEFAULT_MAX_NEW_TOKENS, LocalLLMError, generate_answer


SYSTEM_PROMPT = """Answer the user's question directly and naturally, like a
helpful financial research assistant. Use only the supplied SEC 10-K evidence.
Write one or two short paragraphs and stay under 120 words. Do not summarize
irrelevant evidence, restate the question, or add a separate sources section.
Cite factual claims with the supplied source numbers, such as [1] or [1][3].
Preserve every number, date, unit, and comparison exactly as stated in one
source; never combine or reassign financial figures while paraphrasing. If the
evidence is insufficient, say so clearly instead of guessing."""


class AnswerError(RuntimeError):
    """Raised when a grounded answer cannot be created."""


@dataclass(frozen=True)
class GroundedAnswer:
    question: str
    answer: str
    sources: list[SearchResult]
    mode: str


STOP_WORDS = {
    "about",
    "after",
    "also",
    "amazon",
    "and",
    "are",
    "company",
    "disclose",
    "does",
    "filing",
    "for",
    "from",
    "has",
    "have",
    "how",
    "its",
    "microsoft",
    "that",
    "the",
    "their",
    "this",
    "what",
    "when",
    "which",
    "with",
}
NUMERIC_QUERY_TERMS = {
    "amount",
    "capital",
    "cash",
    "cost",
    "expenditure",
    "expenditures",
    "financial",
    "increase",
    "revenue",
    "spending",
}


def _matching_source_numbers(
    question: str, results: list[SearchResult]
) -> list[int]:
    return [
        number
        for number, result in enumerate(results, start=1)
        if _relevant_excerpt(question, result.text) is not None
    ]


def _source_block(question: str, results: list[SearchResult]) -> str:
    blocks = []
    for number, result in enumerate(results, start=1):
        excerpt = _relevant_excerpt(question, result.text)
        if excerpt is None:
            continue
        blocks.append(
            f"[{number}] {result.company_name} ({result.ticker}), "
            f"{result.report_year} Form 10-K, Item {result.item} — "
            f"{result.section_title}\nChunk: {result.chunk_id}\n{excerpt}"
        )
    if blocks:
        return "\n\n".join(blocks)

    first = results[0]
    return (
        f"[1] {first.company_name} ({first.ticker}), {first.report_year} Form "
        f"10-K, Item {first.item} — {first.section_title}\n"
        f"Chunk: {first.chunk_id}\n{first.text}"
    )


def _content_words(text: str) -> set[str]:
    return {
        word
        for word in re.findall(r"[a-z][a-z0-9-]{2,}", text.lower())
        if word not in STOP_WORDS
    }


def _citation_numbers(answer: str, source_count: int) -> list[int]:
    substantive_words = re.findall(r"[A-Za-z]{2,}", answer)
    if len(substantive_words) < 5:
        raise AnswerError(
            "The local model did not produce a substantive answer."
        )
    citations = [int(value) for value in re.findall(r"\[(\d+)\]", answer)]
    if not citations:
        raise AnswerError("The local model answered without source citations.")
    invalid = sorted({number for number in citations if not 1 <= number <= source_count})
    if invalid:
        rendered = ", ".join(f"[{number}]" for number in invalid)
        raise AnswerError(f"The local model produced invalid citations: {rendered}.")
    return list(dict.fromkeys(citations))


def _validate_generated_answer(
    answer: str,
    question: str,
    results: list[SearchResult],
) -> None:
    citations = _citation_numbers(answer, len(results))
    uncited_answer = re.sub(r"\[\d+\]", "", answer)

    answer_words = _content_words(uncited_answer)
    question_words = _content_words(question)
    cited_text = " ".join(results[number - 1].text for number in citations)
    source_words = _content_words(cited_text)

    if question_words and not answer_words.intersection(question_words):
        raise AnswerError("Generated answer is not relevant to the question.")
    if answer_words:
        support_ratio = len(answer_words.intersection(source_words)) / len(answer_words)
        if support_ratio < 0.55:
            raise AnswerError("Generated answer is not sufficiently supported by its citations.")

    _validate_numeric_claims(uncited_answer, [results[number - 1] for number in citations])


def _numeric_tokens(text: str) -> list[str]:
    tokens = re.findall(r"[$€£]?\(?\d[\d,.]*\)?%?", text)
    return [
        token.replace("$", "")
        .replace("€", "")
        .replace("£", "")
        .replace(",", "")
        .rstrip(".")
        for token in tokens
    ]


def _validate_numeric_claims(
    answer: str, cited_results: list[SearchResult]
) -> None:
    source_sentences = [
        sentence
        for result in cited_results
        for sentence in _sentences(result.text)
    ]
    for sentence in _sentences(answer):
        answer_numbers = _numeric_tokens(sentence)
        if not answer_numbers:
            continue
        answer_counts = Counter(answer_numbers)
        if not any(
            answer_counts <= Counter(_numeric_tokens(source_sentence))
            for source_sentence in source_sentences
        ):
            raise AnswerError(
                "Generated answer rearranged or introduced unsupported numerical facts."
            )


def _clean_generated_answer(answer: str) -> str:
    paragraphs = [value.strip() for value in re.split(r"\n\s*\n", answer) if value.strip()]
    if not paragraphs:
        return answer.strip()
    cleaned = paragraphs[0]
    cleaned = re.sub(r"^(answer|response)\s*:\s*", "", cleaned, flags=re.IGNORECASE)
    return cleaned.strip()


def _attach_missing_citations(
    answer: str, question: str, results: list[SearchResult]
) -> str:
    """Add deterministic citations when the small local model omits formatting."""

    if re.search(r"\[\d+\]", answer):
        return answer
    eligible = _matching_source_numbers(question, results) or [1]
    rendered = []
    for sentence in re.split(r"(?<=[.!?])\s+", answer.strip()):
        if not sentence.strip():
            continue
        sentence_words = _content_words(sentence)
        source_number = max(
            eligible,
            key=lambda number: len(
                sentence_words.intersection(_content_words(results[number - 1].text))
            ),
        )
        punctuation = sentence[-1] if sentence[-1] in ".!?" else ""
        claim = sentence[:-1].rstrip() if punctuation else sentence.rstrip()
        rendered.append(f"{claim} [{source_number}]{punctuation}")
    return " ".join(rendered)


def _sentences(text: str) -> list[str]:
    normalized = re.sub(r"\s+", " ", text).strip()
    return [
        re.sub(r"^[•-]\s*", "", sentence.strip())
        for sentence in re.split(r"(?<=[.!?])\s+", normalized)
        if len(sentence.split()) >= 6
    ]


def _expanded_question_words(question: str) -> set[str]:
    words = _content_words(question)
    normalized = question.lower()
    if re.search(r"\bai\b", normalized):
        words.update({"artificial", "intelligence"})
    if "cybersecurity" in normalized:
        words.update({"cyber", "security"})
    if "capex" in normalized:
        words.update({"capital", "expenditure", "expenditures"})
    return words


def _relevant_excerpt(question: str, text: str, limit: int = 3) -> str | None:
    question_words = _expanded_question_words(question)
    candidates = []
    for position, sentence in enumerate(_sentences(text)):
        sentence_words = _content_words(sentence)
        overlap = len(question_words.intersection(sentence_words))
        score = overlap * 4.0 - (position * 0.001)
        candidates.append((score, sentence))
    if not candidates:
        return None

    ranked = sorted(candidates, key=lambda candidate: candidate[0], reverse=True)
    selected = [sentence for score, sentence in ranked if score > 0][:limit]
    if not selected:
        return None
    return " ".join(selected)


def _requires_extractive_answer(question: str) -> bool:
    normalized = question.lower()
    return (
        "how much" in normalized
        or "how many" in normalized
        or bool(_content_words(question).intersection(NUMERIC_QUERY_TERMS))
    )


def _requested_quarter(question: str) -> str | None:
    normalized = question.lower()
    numbered = re.search(r"\bq([1-4])\b", normalized)
    if numbered:
        return f"Q{numbered.group(1)}"
    named = re.search(
        r"\b(first|second|third|fourth)\s+(?:fiscal\s+)?quarter\b",
        normalized,
    )
    if named:
        names = {"first": "Q1", "second": "Q2", "third": "Q3", "fourth": "Q4"}
        return names[named.group(1)]
    if re.search(r"\bquarter(?:ly)?\b", normalized):
        return "quarterly"
    return None


def _has_requested_quarter(
    requested_quarter: str, results: list[SearchResult]
) -> bool:
    evidence = " ".join(result.text for result in results).lower()
    if requested_quarter == "quarterly":
        return "quarter" in evidence
    number = requested_quarter[-1]
    names = {"1": "first", "2": "second", "3": "third", "4": "fourth"}
    return bool(
        re.search(rf"\bq{number}\b", evidence)
        or re.search(
            rf"\b{names[number]}\s+(?:fiscal\s+)?quarter\b",
            evidence,
        )
    )


def _quarterly_data_unavailable_answer(requested_quarter: str) -> str:
    period = (
        "quarterly earnings"
        if requested_quarter == "quarterly"
        else f"{requested_quarter} earnings"
    )
    return (
        f"I can’t answer the {period} question accurately from the current index. "
        "It contains annual 10-K filings, while quarterly results are normally "
        "reported in a 10-Q. Index the relevant company’s 10-Q and include the "
        "fiscal year in the question."
    )


def _extractive_answer(question: str, results: list[SearchResult]) -> str:
    question_words = _expanded_question_words(question)
    numeric_intent = _requires_extractive_answer(question)
    candidates: list[tuple[float, int, str]] = []
    for source_number, result in enumerate(results, start=1):
        for sentence in _sentences(result.text):
            sentence_words = _content_words(sentence)
            overlap = len(question_words.intersection(sentence_words))
            score = overlap * 4.0 + (1.0 / source_number)
            if numeric_intent and re.search(r"[$€£]|\b\d+(?:\.\d+)?%?\b", sentence):
                score += 2.0
            if sentence[:1].isupper():
                score += 0.25
            candidates.append((score, source_number, sentence))

    if not candidates:
        raise AnswerError("No usable filing evidence was found for this question.")

    selected: list[tuple[int, str]] = []
    seen: set[str] = set()
    total_words = 0
    for score, source_number, sentence in sorted(candidates, reverse=True):
        key = re.sub(r"\W+", " ", sentence.lower()).strip()
        word_count = len(sentence.split())
        if key in seen or word_count > 110:
            continue
        if selected and (score <= 1.0 or total_words + word_count > 150):
            continue
        selected.append((source_number, sentence))
        seen.add(key)
        total_words += word_count
        if len(selected) == 2:
            break

    if not selected:
        source_number = 1
        sentence = _sentences(results[0].text)[0]
        selected.append((source_number, sentence))

    evidence = []
    for source_number, sentence in selected:
        rendered = sentence.rstrip(".!?")
        evidence.append(f"{rendered} [{source_number}].")
    return "According to the filing, " + " ".join(evidence)


def answer_question(
    question: str,
    tickers: list[str] | None = None,
    year: int | None = None,
    item: str | None = None,
    top_k: int = 4,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
) -> GroundedAnswer:
    """Retrieve relevant 10-K passages and answer from only that context."""

    cleaned = question.strip()
    if not cleaned:
        raise AnswerError("Question cannot be empty.")
    if max_new_tokens <= 0:
        raise AnswerError("max-new-tokens must be greater than zero.")
    try:
        results = search(
            cleaned,
            tickers=tickers,
            year=year,
            item=item,
            top_k=top_k,
        )
    except RetrievalError as exc:
        raise AnswerError(str(exc)) from exc

    requested_quarter = _requested_quarter(cleaned)
    if requested_quarter and not _has_requested_quarter(requested_quarter, results):
        return GroundedAnswer(
            question=cleaned,
            answer=_quarterly_data_unavailable_answer(requested_quarter),
            sources=[],
            mode="insufficient",
        )

    user_prompt = (
        f"Question: {cleaned}\n\n"
        f"Source passages:\n\n{_source_block(cleaned, results)}\n\n"
        "Give the user a direct answer first. Every factual sentence must end "
        "with one or more bracketed source numbers."
    )
    try:
        answer = _clean_generated_answer(generate_answer(
            SYSTEM_PROMPT,
            user_prompt,
            max_new_tokens=max_new_tokens,
        ))
        answer = _attach_missing_citations(answer, cleaned, results)
        _validate_generated_answer(answer, cleaned, results)
        mode = "generated"
    except (LocalLLMError, AnswerError):
        answer = _extractive_answer(cleaned, results)
        mode = "extractive"

    return GroundedAnswer(
        question=cleaned,
        answer=answer,
        sources=results,
        mode=mode,
    )
