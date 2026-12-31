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
UNIT_STEMS = {"billio", "millio", "percen"}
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
    answer = re.sub(r"([.!?])\s*((?:\[\d+\])+)(?=\s|$)", r" \2\1", answer)
    # A paragraph ending in a citation is complete even without a full stop.
    return re.sub(r"(\[\d+\])[ \t]*(?=\n\s*\n|\Z)", r"\1.", answer)


def _stems(text: str) -> set[str]:
    words = {
        part
        for word in re.findall(WORD, text.lower())
        for part in word.split("-")
        if len(part) > 2 or part == "ai"
    }
    return {word[:6] for word in words - COMMON_WORDS}


def numeric_tokens(text: str) -> list[str]:
    text = re.sub(r"(?<=\d)\s*(?:percent\b|%)", "%", text)
    return [
        re.sub(r"[$€£,]", "", token).rstrip(".")
        for token in re.findall(r"[$€£]?\(?\d[\d,.]*\)?%?", text)
    ]


def _figure_clauses(claim: str, years: set[str]) -> list[str]:
    """Split a claim into clauses that each state at least one figure."""

    clauses: list[str] = []
    pending = ""
    for part in re.split(r"[,;]\s+(?!or\b)|\s+(?:and|while)\s+", claim):
        pending = f"{pending} {part}".strip()
        if set(numeric_tokens(part)) - years:
            clauses.append(pending)
            pending = ""
    if pending and clauses:
        clauses[-1] += f" {pending}"
    return clauses


def _clause_matches(
    clause: str, sentence: str, years: set[str], company_words: set[str]
) -> bool:
    """Check a clause's figures, names and wording against one filing sentence."""

    numbers = Counter(n for n in numeric_tokens(clause) if n not in years)
    if not numbers <= Counter(numeric_tokens(sentence)):
        return False
    lowered = sentence.lower()
    names = {name.lower() for name in re.findall(r"\b[A-Z][\w&-]+", clause)}
    if any(
        name not in lowered for name in names - company_words - COMMON_WORDS
    ):
        return False
    words = _stems(clause) - {word[:6] for word in company_words} - UNIT_STEMS
    return bool(words) and (
        len(words & _stems(sentence)) / len(words) >= MIN_SENTENCE_SUPPORT
    )


def _figures_found(claim: str, cited: list[SearchResult]) -> bool:
    """Check that the claim's figures belong together in a cited passage.

    Either one filing sentence has them all, or the claim joins several filing
    sentences and each of its clauses matches one of them.
    """

    years = {str(source.report_year) for source in cited}
    numbers = Counter(n for n in numeric_tokens(claim) if n not in years)
    if not numbers:
        return True
    clauses = _figure_clauses(claim, years)
    for source in cited:
        sentences = split_sentences(source.text)
        if any(numbers <= Counter(numeric_tokens(s)) for s in sentences):
            return True
        name = display_name(source.ticker, source.company_name)
        company_words = set(re.findall(r"\w+", f"{name} {source.company_name}".lower()))
        if len(clauses) > 1 and all(
            any(_clause_matches(c, s, years, company_words) for s in sentences)
            for c in clauses
        ):
            return True
    return False


def repair_figure_citations(answer: str, results: list[SearchResult]) -> str:
    """Add the right citation when figures sit in another passage by the company.

    The repaired sentence still has to pass every other check.
    """

    paragraphs = []
    for paragraph in answer.split("\n\n"):
        sentences = []
        for sentence in split_sentences(paragraph):
            numbers = [int(value) for value in CITATION.findall(sentence)]
            if numbers and all(1 <= number <= len(results) for number in numbers):
                claim = CITATION.sub("", sentence)
                cited = [results[number - 1] for number in numbers]
                if not _figures_found(claim, cited):
                    tickers = {source.ticker for source in cited}
                    for number, source in enumerate(results, start=1):
                        if source.ticker in tickers and _figures_found(claim, [source]):
                            last = f"[{numbers[-1]}]"
                            head, _, tail = sentence.rpartition(last)
                            sentence = f"{head}{last}[{number}]{tail}"
                            break
            sentences.append(sentence)
        paragraphs.append(" ".join(sentences))
    return "\n\n".join(paragraphs)


def _check_numbers(claim: str, cited: list[SearchResult]) -> None:
    if not _figures_found(claim, cited):
        raise GroundingError(
            f"These figures do not match a cited sentence: {claim!r}"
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
