"""Check each sentence of an answer against the passages it cites."""

from __future__ import annotations

import re
from collections import Counter

from sec_rag.retrieval import SearchResult

from .companies import display_name, mentions


class GroundingError(RuntimeError):
    """Raised when an answer is not supported by its citations."""


MIN_SENTENCE_SUPPORT = 0.5
WORD = r"\b(?:ai|[a-z][a-z0-9-]{2,})\b"
CITATION = re.compile(r"\[(\d+)\]")
COMMON_WORDS = set(
    """about after also and are because been being both but can could does for from
    had has have how into its may might more not other our over says states such
    than that the their them these they this those through under was were what when
    where which while will with would company disclose discloses filing""".split()
)
# Capitalized words that are not claims about the company.
FILING_WORDS = {"form", "item", "sec", "10-k", "inc", "corp", "corporation"}


def split_sentences(text: str) -> list[str]:
    compact = re.sub(r"\s+", " ", text).strip()
    parts = re.split(
        r"(?<=[.!?])(?<!U\.S\.)(?<!Inc\.)(?<!Corp\.)(?<!vs\.)\s+", compact
    )
    return [part for part in parts if part]


def normalize_citations(answer: str) -> str:
    """Rewrite common citation styles as [1][2] placed before the full stop."""

    answer = re.sub(r"【(\d+)[^】]*】", r"[\1]", answer)
    answer = re.sub(
        r"\[(\d+(?:\s*,\s*\d+)+)\]",
        lambda match: "".join(f"[{n}]" for n in re.findall(r"\d+", match.group(1))),
        answer,
    )
    answer = re.sub(r"\](?:,\s*|\s+)\[(?=\d+\])", "][", answer)
    return re.sub(r"([.!?])\s*((?:\[\d+\])+)(?=\s|$)", r" \2\1", answer)


def _stems(text: str) -> set[str]:
    words = {
        part
        for word in re.findall(WORD, text.lower())
        for part in word.split("-")
        if len(part) > 2 or part == "ai"
    }
    return {word[:6] for word in words - COMMON_WORDS}


def numeric_tokens(text: str) -> list[str]:
    return [
        re.sub(r"[$€£,]", "", token).rstrip(".")
        for token in re.findall(r"[$€£]?\(?\d[\d,.]*\)?%?", text)
    ]


def _check_numbers(claim: str, cited: list[SearchResult]) -> None:
    years = {str(source.report_year) for source in cited}
    numbers = Counter(n for n in numeric_tokens(claim) if n not in years)
    if numbers and not any(
        numbers <= Counter(numeric_tokens(sentence))
        for source in cited
        for sentence in split_sentences(source.text)
    ):
        raise GroundingError(
            f"These figures are not together in one cited sentence: {claim!r}"
        )


def _check_names(claim: str, cited: list[SearchResult]) -> None:
    known = " ".join(
        [source.text for source in cited]
        + [display_name(source.ticker, source.company_name) for source in cited]
    ).lower()
    # The first word is capitalized by grammar, so it proves nothing.
    for name in re.findall(r"(?<=\s)[\"“(]?([A-Z][\w&-]+)", claim):
        lowered = name.lower()
        if lowered not in FILING_WORDS and not all(
            part in known for part in lowered.split("-")
        ):
            raise GroundingError(f"{name!r} is not in the cited passage: {claim!r}")


def _check_companies(
    claim: str, cited: list[SearchResult], results: list[SearchResult]
) -> None:
    filing_names = {source.ticker: source.company_name for source in results}
    if len(filing_names) < 2:
        return
    named = {t for t, name in filing_names.items() if mentions(claim, t, name)}
    if not named:
        # "Both companies" is fine only when both are actually cited.
        named = set(filing_names) if re.search(r"\bboth\b", claim, re.I) else set()
    if not named:
        raise GroundingError(f"This sentence does not name its company: {claim!r}")
    cited_tickers = {source.ticker for source in cited}
    cited_text = " ".join(source.text for source in cited)
    unsupported = {
        ticker
        for ticker in named - cited_tickers
        if not mentions(cited_text, ticker, filing_names[ticker])
    }
    if unsupported or not cited_tickers <= named:
        raise GroundingError(f"This sentence cites the wrong company: {claim!r}")


def validate_answer(
    answer: str,
    results: list[SearchResult],
    required_tickers: list[str] | None = None,
) -> None:
    """Raise GroundingError unless every sentence passes every check.

    These are word-level checks. They catch unsupported wording, figures, names
    and companies, but not every wrong relationship between supported words.
    """

    used: set[str] = set()
    for sentence in split_sentences(answer):
        numbers = [int(value) for value in CITATION.findall(sentence)]
        claim = re.sub(r"\s+([.!?,;])", r"\1", CITATION.sub("", sentence)).strip()
        if not numbers:
            raise GroundingError(f"This sentence has no citation: {claim!r}")
        if any(not 1 <= number <= len(results) for number in numbers):
            raise GroundingError(f"This sentence has an invalid citation: {claim!r}")
        cited = [results[number - 1] for number in dict.fromkeys(numbers)]
        _check_companies(claim, cited, results)
        _check_names(claim, cited)
        _check_numbers(claim, cited)

        words = _stems(claim)
        for source in cited:
            words -= _stems(display_name(source.ticker, source.company_name))
        source_words = _stems(" ".join(source.text for source in cited))
        if words and len(words & source_words) / len(words) < MIN_SENTENCE_SUPPORT:
            raise GroundingError(f"The citation does not support: {claim!r}")
        used.update(source.ticker for source in cited)

    if not used:
        raise GroundingError("The answer is empty.")
    missing = set(required_tickers or []) - used
    if missing:
        raise GroundingError(f"The answer leaves out {', '.join(sorted(missing))}.")
