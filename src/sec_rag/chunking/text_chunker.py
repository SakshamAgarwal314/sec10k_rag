"""Create paragraph-aware chunks from parsed SEC 10-K sections."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[3]
PROCESSED_DATA_ROOT = PROJECT_ROOT / "data" / "processed"
CHUNK_DATA_ROOT = PROJECT_ROOT / "data" / "chunks"
DEFAULT_CHUNK_SIZE = 500
DEFAULT_OVERLAP = 75
MIN_BOUNDARY_RATIO = 0.6


class ChunkingError(RuntimeError):
    """Raised when parsed filing text cannot be chunked."""


@dataclass(frozen=True)
class FilingChunk:
    """One retrieval-ready piece of a parsed 10-K section."""

    chunk_id: str
    chunk_index: int
    section_chunk_index: int
    ticker: str
    report_year: int
    item: str
    section_title: str
    text: str
    word_count: int
    filing_url: str


@dataclass(frozen=True)
class _ParagraphSpan:
    start: int
    end: int


def _normalize_ticker(ticker: str) -> str:
    normalized = ticker.strip().upper()
    if not normalized:
        raise ChunkingError("Ticker cannot be empty.")
    if not re.fullmatch(r"[A-Z0-9.-]+", normalized):
        raise ChunkingError(
            f"Ticker '{ticker}' contains unsupported characters."
        )
    return normalized


def _validate_settings(chunk_size: int, overlap: int) -> None:
    if chunk_size <= 0:
        raise ChunkingError("Chunk size must be greater than zero.")
    if overlap < 0:
        raise ChunkingError("Overlap cannot be negative.")
    if overlap >= chunk_size:
        raise ChunkingError("Overlap must be smaller than the chunk size.")


def _resolve_processed_directory(
    ticker: str, year: int | None
) -> tuple[Path, int]:
    ticker_dir = PROCESSED_DATA_ROOT / ticker

    if year is not None:
        processed_dir = ticker_dir / str(year)
        if not processed_dir.is_dir():
            raise ChunkingError(
                f"No parsed {ticker} filing was found for report year {year}. "
                f"Run python scripts/parse_10k.py {ticker} --year {year} first."
            )
        return processed_dir, year

    if not ticker_dir.is_dir():
        raise ChunkingError(
            f"No parsed filings were found for ticker {ticker}. "
            f"Run python scripts/parse_10k.py {ticker} first."
        )

    available_years = sorted(
        (
            int(path.name)
            for path in ticker_dir.iterdir()
            if path.is_dir() and path.name.isdigit() and len(path.name) == 4
        ),
        reverse=True,
    )
    if not available_years:
        raise ChunkingError(f"No parsed report-year folders were found for {ticker}.")

    selected_year = available_years[0]
    return ticker_dir / str(selected_year), selected_year


def _read_sections(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ChunkingError(f"Parsed sections file is missing: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ChunkingError(f"Could not read parsed sections {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise ChunkingError(f"Parsed sections contain malformed JSON: {path}") from exc

    if not isinstance(payload, dict):
        raise ChunkingError(f"Parsed sections must be a JSON object: {path}")
    return payload


def _validate_sections(
    payload: dict[str, Any], ticker: str, year: int, path: Path
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    filing = payload.get("filing")
    sections = payload.get("sections")
    if not isinstance(filing, dict):
        raise ChunkingError(f"Parsed filing metadata is missing or malformed: {path}")
    if not isinstance(sections, list) or not sections:
        raise ChunkingError(f"Parsed filing has no sections: {path}")

    required_filing_fields = (
        "cik",
        "ticker",
        "form",
        "filing_date",
        "report_date",
        "accession_number",
        "filing_url",
    )
    missing_fields = [field for field in required_filing_fields if not filing.get(field)]
    if missing_fields:
        raise ChunkingError(
            "Parsed filing metadata is missing required fields: "
            + ", ".join(missing_fields)
        )

    filing_ticker = str(filing["ticker"]).upper()
    if filing_ticker != ticker:
        raise ChunkingError(
            f"Parsed filing ticker {filing_ticker} does not match requested ticker {ticker}."
        )
    if not str(filing["report_date"]).startswith(str(year)):
        raise ChunkingError(
            f"Parsed filing report date {filing['report_date']} does not match "
            f"report-year folder {year}."
        )

    validated_sections: list[dict[str, Any]] = []
    seen_items: set[str] = set()
    for index, section in enumerate(sections):
        if not isinstance(section, dict):
            raise ChunkingError(f"Section {index} is not a JSON object in {path}.")

        item = str(section.get("item", "")).strip()
        title = str(section.get("title", "")).strip()
        text = section.get("text")
        if not item or not title or not isinstance(text, str) or not text.strip():
            raise ChunkingError(
                f"Section {index} must contain a non-empty item, title, and text."
            )
        if item in seen_items:
            raise ChunkingError(f"Parsed filing contains duplicate Item {item} sections.")
        seen_items.add(item)
        validated_sections.append({"item": item, "title": title, "text": text.strip()})

    return filing, validated_sections


def _word_layout(text: str) -> tuple[list[str], list[_ParagraphSpan]]:
    words: list[str] = []
    spans: list[_ParagraphSpan] = []

    for raw_paragraph in re.split(r"\n\s*\n", text.strip()):
        paragraph_words = raw_paragraph.split()
        if not paragraph_words:
            continue
        start = len(words)
        words.extend(paragraph_words)
        spans.append(_ParagraphSpan(start=start, end=len(words)))

    return words, spans


def _choose_chunk_end(
    start: int,
    total_words: int,
    paragraph_spans: list[_ParagraphSpan],
    chunk_size: int,
) -> int:
    target_end = min(start + chunk_size, total_words)
    if target_end == total_words:
        return total_words

    minimum_end = start + max(1, int(chunk_size * MIN_BOUNDARY_RATIO))
    paragraph_ends = [
        span.end
        for span in paragraph_spans
        if minimum_end <= span.end <= target_end
    ]
    return max(paragraph_ends) if paragraph_ends else target_end


def _render_word_range(
    words: list[str], paragraph_spans: list[_ParagraphSpan], start: int, end: int
) -> str:
    paragraphs: list[str] = []
    for span in paragraph_spans:
        range_start = max(start, span.start)
        range_end = min(end, span.end)
        if range_start < range_end:
            paragraphs.append(" ".join(words[range_start:range_end]))
    return "\n\n".join(paragraphs)


def _chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    words, paragraph_spans = _word_layout(text)
    if not words:
        return []

    chunks: list[str] = []
    start = 0
    while start < len(words):
        end = _choose_chunk_end(start, len(words), paragraph_spans, chunk_size)
        chunk_text = _render_word_range(words, paragraph_spans, start, end).strip()
        if not chunk_text:
            raise ChunkingError("Chunking produced an empty text range.")
        chunks.append(chunk_text)

        if end == len(words):
            break
        next_start = end - overlap
        if next_start <= start:
            next_start = start + 1
        start = next_start

    return chunks


def _chunk_id(ticker: str, year: int, item: str, section_index: int) -> str:
    safe_item = re.sub(r"[^a-z0-9]+", "-", item.lower()).strip("-")
    return f"{ticker}-{year}-item-{safe_item}-{section_index + 1:04d}"


def _cache_matches(path: Path, chunk_size: int, overlap: int) -> bool:
    if not path.is_file():
        return False
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if not isinstance(payload, dict):
        return False
    settings = payload.get("settings")
    return isinstance(settings, dict) and settings == {
        "chunk_size_words": chunk_size,
        "overlap_words": overlap,
    }


def _project_relative(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def _write_output(
    path: Path,
    filing: dict[str, Any],
    source_path: Path,
    chunks: list[FilingChunk],
    chunk_size: int,
    overlap: int,
) -> None:
    payload = {
        "schema_version": 1,
        "filing": filing,
        "source_sections_path": _project_relative(source_path),
        "chunked_at": datetime.now(timezone.utc).isoformat(),
        "settings": {
            "chunk_size_words": chunk_size,
            "overlap_words": overlap,
        },
        "chunks": [asdict(chunk) for chunk in chunks],
    }
    try:
        path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    except OSError as exc:
        raise ChunkingError(f"Could not write chunks to {path}: {exc}") from exc


def _print_summary(
    ticker: str,
    year: int,
    output_path: Path,
    chunks: list[FilingChunk] | None,
) -> None:
    if chunks is None:
        print(f"Using cached chunks: {_project_relative(output_path)}")
        return

    counts: dict[tuple[str, str], int] = {}
    for chunk in chunks:
        key = (chunk.item, chunk.section_title)
        counts[key] = counts.get(key, 0) + 1

    print(f"Ticker: {ticker}")
    print(f"Report year: {year}")
    print(f"Source sections: {len(counts)}")
    print(f"Total chunks: {len(chunks)}")
    for (item, title), count in counts.items():
        print(f"Item {item} — {title}: {count} chunks")
    print(f"Saved: {_project_relative(output_path)}")


def chunk_10k(
    ticker: str,
    year: int | None = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_OVERLAP,
    force: bool = False,
) -> Path:
    """Chunk a locally parsed 10-K and return the generated JSON path."""

    normalized_ticker = _normalize_ticker(ticker)
    _validate_settings(chunk_size, overlap)
    processed_dir, selected_year = _resolve_processed_directory(
        normalized_ticker, year
    )
    source_path = processed_dir / "sections.json"
    payload = _read_sections(source_path)
    filing, sections = _validate_sections(
        payload, normalized_ticker, selected_year, source_path
    )

    output_dir = CHUNK_DATA_ROOT / normalized_ticker / str(selected_year)
    output_path = output_dir / "chunks.json"
    if not force and _cache_matches(output_path, chunk_size, overlap):
        _print_summary(normalized_ticker, selected_year, output_path, chunks=None)
        return output_path

    filing_url = str(filing["filing_url"])
    chunks: list[FilingChunk] = []
    for section in sections:
        section_texts = _chunk_text(section["text"], chunk_size, overlap)
        if not section_texts:
            raise ChunkingError(f"Item {section['item']} produced no chunks.")

        for section_index, text in enumerate(section_texts):
            chunks.append(
                FilingChunk(
                    chunk_id=_chunk_id(
                        normalized_ticker,
                        selected_year,
                        section["item"],
                        section_index,
                    ),
                    chunk_index=len(chunks),
                    section_chunk_index=section_index,
                    ticker=normalized_ticker,
                    report_year=selected_year,
                    item=section["item"],
                    section_title=section["title"],
                    text=text,
                    word_count=len(text.split()),
                    filing_url=filing_url,
                )
            )

    chunk_ids = [chunk.chunk_id for chunk in chunks]
    if len(chunk_ids) != len(set(chunk_ids)):
        raise ChunkingError("Chunking produced duplicate chunk IDs.")

    try:
        output_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise ChunkingError(
            f"Could not create output directory {output_dir}: {exc}"
        ) from exc

    _write_output(output_path, filing, source_path, chunks, chunk_size, overlap)
    _print_summary(normalized_ticker, selected_year, output_path, chunks)
    return output_path

