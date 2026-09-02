"""Extract useful sections from locally cached SEC 10-K HTML filings."""

from __future__ import annotations

import json
import re
import warnings
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup, NavigableString, XMLParsedAsHTMLWarning


PROJECT_ROOT = Path(__file__).resolve().parents[3]
RAW_DATA_ROOT = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_ROOT = PROJECT_ROOT / "data" / "processed"
MIN_SECTION_CHARACTERS = 500
PAGE_NUMBER_PATTERN = re.compile(r"^\d{1,3}$")
PART_HEADER_PATTERN = re.compile(r"^part\s+[ivx]+$", re.IGNORECASE)
ITEM_PAGE_HEADER_PATTERN = re.compile(
    r"^item\s+\d{1,2}[a-z]?(?:\s*,\s*\d{1,2}[a-z]?)*$", re.IGNORECASE
)

BLOCK_TAGS = (
    "address",
    "article",
    "blockquote",
    "div",
    "footer",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "header",
    "li",
    "p",
    "section",
    "td",
    "th",
    "tr",
)

HEADING_PATTERNS = {
    "1": re.compile(r"^item\s*1\s*[.:\-–—]?\s*business\s*$", re.IGNORECASE),
    "1A": re.compile(r"^item\s*1a\s*[.:\-–—]?\s*risk\s+factors\s*$", re.IGNORECASE),
    "1B": re.compile(
        r"^item\s*1b\s*[.:\-–—]?\s*unresolved\s+staff\s+comments\s*$",
        re.IGNORECASE,
    ),
    "7": re.compile(
        r"^item\s*7\s*[.:\-–—]?\s*management[’']s\s+discussion\s+and\s+analysis"
        r"(?:\s+of\s+financial\s+condition\s+and\s+results\s+of\s+operations)?\s*$",
        re.IGNORECASE,
    ),
    "7A": re.compile(
        r"^item\s*7a\s*[.:\-–—]?\s*quantitative\s+and\s+qualitative\s+"
        r"disclosures\s+about\s+market\s+risk\s*$",
        re.IGNORECASE,
    ),
}

TARGET_SECTIONS = (
    ("1", "Business", "1A"),
    ("1A", "Risk Factors", "1B"),
    ("7", "Management's Discussion and Analysis", "7A"),
)

FILING_METADATA_FIELDS = (
    "cik",
    "ticker",
    "company_name",
    "form",
    "filing_date",
    "report_date",
    "accession_number",
    "primary_document",
    "filing_url",
    "submissions_url",
)


class SecParsingError(RuntimeError):
    """Raised when a locally cached SEC filing cannot be parsed."""


@dataclass(frozen=True)
class ParsedSection:
    """Clean text and identifying information for one 10-K section."""

    item: str
    title: str
    text: str
    character_count: int


@dataclass(frozen=True)
class _HeadingCandidate:
    line_index: int
    content_index: int


def _normalize_ticker(ticker: str) -> str:
    normalized = ticker.strip().upper()
    if not normalized:
        raise SecParsingError("Ticker cannot be empty.")
    if not re.fullmatch(r"[A-Z0-9.-]+", normalized):
        raise SecParsingError(
            f"Ticker '{ticker}' contains unsupported characters."
        )
    return normalized


def _resolve_raw_directory(ticker: str, year: int | None) -> tuple[Path, int]:
    ticker_dir = RAW_DATA_ROOT / ticker

    if year is not None:
        raw_dir = ticker_dir / str(year)
        if not raw_dir.is_dir():
            raise SecParsingError(
                f"No locally downloaded {ticker} filing was found for report year {year}."
            )
        return raw_dir, year

    if not ticker_dir.is_dir():
        raise SecParsingError(
            f"No locally downloaded filings were found for ticker {ticker}. "
            f"Run python scripts/download_10k.py {ticker} first."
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
        raise SecParsingError(
            f"No report-year folders were found for ticker {ticker}."
        )

    selected_year = available_years[0]
    return ticker_dir / str(selected_year), selected_year


def _read_metadata(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise SecParsingError(f"Filing metadata is missing: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise SecParsingError(f"Could not read filing metadata {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise SecParsingError(f"Filing metadata is malformed JSON: {path}") from exc

    if not isinstance(payload, dict):
        raise SecParsingError(f"Filing metadata must be a JSON object: {path}")
    return payload


def _validate_metadata(
    metadata: dict[str, Any], ticker: str, selected_year: int, path: Path
) -> None:
    required_fields = (
        "cik",
        "ticker",
        "form",
        "filing_date",
        "report_date",
        "accession_number",
        "filing_url",
    )
    missing_fields = [field for field in required_fields if not metadata.get(field)]
    if missing_fields:
        raise SecParsingError(
            f"Filing metadata {path} is missing required fields: "
            + ", ".join(missing_fields)
        )

    metadata_ticker = str(metadata["ticker"]).upper()
    if metadata_ticker != ticker:
        raise SecParsingError(
            f"Filing metadata ticker {metadata_ticker} does not match requested ticker {ticker}."
        )

    report_date = str(metadata["report_date"])
    if not report_date.startswith(str(selected_year)):
        raise SecParsingError(
            f"Filing report date {report_date} does not match report-year folder "
            f"{selected_year}."
        )


def _read_html(path: Path) -> bytes:
    if not path.is_file():
        raise SecParsingError(f"Filing HTML is missing: {path}")
    try:
        html = path.read_bytes()
    except OSError as exc:
        raise SecParsingError(f"Could not read filing HTML {path}: {exc}") from exc
    if not html.strip():
        raise SecParsingError(f"Filing HTML is empty: {path}")
    return html


def _is_hidden_style(style: object) -> bool:
    if not isinstance(style, str):
        return False
    compact_style = re.sub(r"\s+", "", style.lower())
    return "display:none" in compact_style or "visibility:hidden" in compact_style


def _visible_text_lines(html: bytes) -> list[str]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", XMLParsedAsHTMLWarning)
        soup = BeautifulSoup(html, "lxml")

    for tag in soup.find_all(
        ["script", "style", "noscript", "template", "ix:header", "ix:hidden"]
    ):
        tag.decompose()

    for tag in soup.find_all(style=_is_hidden_style):
        tag.decompose()
    for tag in soup.select("[hidden]"):
        tag.decompose()

    for tag in soup.find_all("br"):
        tag.replace_with(NavigableString("\n"))
    for tag in soup.find_all(BLOCK_TAGS):
        tag.append(NavigableString("\n"))

    lines = []
    for raw_line in soup.get_text().splitlines():
        normalized_line = " ".join(raw_line.replace("\u00a0", " ").split())
        if normalized_line:
            lines.append(normalized_line)

    if not lines:
        raise SecParsingError("The filing contained no visible text after HTML cleanup.")
    return lines


def _heading_candidates(lines: list[str], item: str) -> list[_HeadingCandidate]:
    pattern = HEADING_PATTERNS[item]
    candidates: list[_HeadingCandidate] = []

    for index, line in enumerate(lines):
        if pattern.fullmatch(line):
            candidates.append(_HeadingCandidate(index, index + 1))
            continue

        if index + 1 < len(lines):
            combined = f"{line} {lines[index + 1]}"
            if pattern.fullmatch(combined):
                candidates.append(_HeadingCandidate(index, index + 2))

    return candidates


def _clean_section_lines(lines: list[str]) -> list[str]:
    def is_page_furniture(line: str) -> bool:
        return (
            line.casefold() == "table of contents"
            or bool(PART_HEADER_PATTERN.fullmatch(line))
            or bool(ITEM_PAGE_HEADER_PATTERN.fullmatch(line))
        )

    cleaned_lines: list[str] = []
    for index, line in enumerate(lines):
        if is_page_furniture(line):
            continue
        if PAGE_NUMBER_PATTERN.fullmatch(line):
            nearby_lines = lines[max(0, index - 2) : index + 3]
            if any(is_page_furniture(nearby_line) for nearby_line in nearby_lines):
                continue

        line = re.sub(r"^([•▪◦])(?=\S)", r"\1 ", line)
        cleaned_lines.append(line)
    return cleaned_lines


def _extract_section(
    lines: list[str], item: str, title: str, next_item: str
) -> ParsedSection:
    starts = _heading_candidates(lines, item)
    ends = _heading_candidates(lines, next_item)

    possible_sections: list[str] = []
    for start in starts:
        next_heading = next(
            (end for end in ends if end.line_index > start.line_index), None
        )
        if next_heading is None:
            continue

        section_lines = _clean_section_lines(
            lines[start.content_index : next_heading.line_index]
        )
        section_text = "\n\n".join(section_lines).strip()
        if section_text:
            possible_sections.append(section_text)

    if not possible_sections:
        raise SecParsingError(
            f"Could not find a complete Item {item} — {title} section."
        )

    section_text = max(possible_sections, key=len)
    if len(section_text) < MIN_SECTION_CHARACTERS:
        raise SecParsingError(
            f"Item {item} — {title} was only {len(section_text)} characters; "
            "the parser may have selected a table-of-contents entry."
        )

    return ParsedSection(
        item=item,
        title=title,
        text=section_text,
        character_count=len(section_text),
    )


def _project_relative(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def _write_output(
    path: Path,
    metadata: dict[str, Any],
    html_path: Path,
    sections: list[ParsedSection],
) -> None:
    filing_metadata = {
        field: metadata[field]
        for field in FILING_METADATA_FIELDS
        if field in metadata
    }
    payload = {
        "schema_version": 1,
        "filing": filing_metadata,
        "parsed_at": datetime.now(timezone.utc).isoformat(),
        "source_html_path": _project_relative(html_path),
        "sections": [asdict(section) for section in sections],
    }

    try:
        path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    except OSError as exc:
        raise SecParsingError(f"Could not write parsed filing to {path}: {exc}") from exc


def _print_summary(
    ticker: str,
    year: int,
    html_path: Path,
    output_path: Path,
    sections: list[ParsedSection] | None,
) -> None:
    if sections is None:
        print(f"Using cached parsed filing: {_project_relative(output_path)}")
        return

    print(f"Ticker: {ticker}")
    print(f"Report year: {year}")
    print(f"Source: {_project_relative(html_path)}")
    for section in sections:
        print(
            f"Extracted: Item {section.item} — {section.title} "
            f"({section.character_count:,} characters)"
        )
    print(f"Saved: {_project_relative(output_path)}")


def parse_10k(ticker: str, year: int | None = None, force: bool = False) -> Path:
    """Parse target sections from a locally cached 10-K and return the JSON path."""

    normalized_ticker = _normalize_ticker(ticker)
    raw_dir, selected_year = _resolve_raw_directory(normalized_ticker, year)
    html_path = raw_dir / "10k.html"
    metadata_path = raw_dir / "metadata.json"
    output_dir = PROCESSED_DATA_ROOT / normalized_ticker / str(selected_year)
    output_path = output_dir / "sections.json"

    metadata = _read_metadata(metadata_path)
    _validate_metadata(metadata, normalized_ticker, selected_year, metadata_path)

    if not html_path.is_file():
        raise SecParsingError(f"Filing HTML is missing: {html_path}")
    try:
        if html_path.stat().st_size == 0:
            raise SecParsingError(f"Filing HTML is empty: {html_path}")
    except OSError as exc:
        raise SecParsingError(f"Could not inspect filing HTML {html_path}: {exc}") from exc

    if output_path.is_file() and not force:
        _print_summary(
            normalized_ticker,
            selected_year,
            html_path,
            output_path,
            sections=None,
        )
        return output_path

    html = _read_html(html_path)
    lines = _visible_text_lines(html)

    sections: list[ParsedSection] = []
    errors: list[str] = []
    for item, title, next_item in TARGET_SECTIONS:
        try:
            sections.append(_extract_section(lines, item, title, next_item))
        except SecParsingError as exc:
            errors.append(str(exc))

    if errors:
        raise SecParsingError("Section extraction failed: " + " ".join(errors))

    try:
        output_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise SecParsingError(
            f"Could not create output directory {output_dir}: {exc}"
        ) from exc

    _write_output(output_path, metadata, html_path, sections)
    _print_summary(
        normalized_ticker,
        selected_year,
        html_path,
        output_path,
        sections,
    )
    return output_path
