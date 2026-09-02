"""Download and cache 10-K filings from SEC EDGAR."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv


SEC_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SEC_SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
SEC_ARCHIVES_URL = "https://www.sec.gov/Archives/edgar/data"
REQUEST_TIMEOUT_SECONDS = 30
PROJECT_ROOT = Path(__file__).resolve().parents[3]


class SecIngestionError(RuntimeError):
    """Raised when an SEC filing cannot be located or downloaded."""


@dataclass(frozen=True)
class FilingMetadata:
    """Metadata needed to identify and reproduce an SEC filing download."""

    cik: int
    ticker: str | None
    company_name: str | None
    form: str
    filing_date: str
    report_date: str
    accession_number: str
    primary_document: str
    filing_url: str
    submissions_url: str


def _get_user_agent() -> str:
    load_dotenv(PROJECT_ROOT / ".env")
    user_agent = os.environ.get("SEC_USER_AGENT", "").strip()
    if not user_agent:
        raise SecIngestionError(
            "SEC_USER_AGENT is missing. Copy .env.example to .env and set it "
            'to an identifying value such as "Your Name your_email@example.com".'
        )
    return user_agent


def _session() -> requests.Session:
    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": _get_user_agent(),
            "Accept-Encoding": "gzip, deflate",
        }
    )
    return session


def _get_json(session: requests.Session, url: str) -> dict[str, Any]:
    try:
        response = session.get(url, timeout=REQUEST_TIMEOUT_SECONDS)
        response.raise_for_status()
        payload = response.json()
    except requests.RequestException as exc:
        raise SecIngestionError(f"SEC request failed for {url}: {exc}") from exc
    except ValueError as exc:
        raise SecIngestionError(f"SEC returned malformed JSON from {url}.") from exc

    if not isinstance(payload, dict):
        raise SecIngestionError(f"SEC returned an unexpected response from {url}.")
    return payload


def get_cik(ticker: str) -> int:
    """Resolve a case-insensitive stock ticker to its SEC CIK number."""

    normalized_ticker = ticker.strip().upper()
    if not normalized_ticker:
        raise SecIngestionError("Ticker cannot be empty.")

    with _session() as session:
        companies = _get_json(session, SEC_TICKERS_URL)

    for company in companies.values():
        if not isinstance(company, dict):
            continue
        if str(company.get("ticker", "")).upper() == normalized_ticker:
            try:
                return int(company["cik_str"])
            except (KeyError, TypeError, ValueError) as exc:
                raise SecIngestionError(
                    f"SEC ticker data for {normalized_ticker} has no valid CIK."
                ) from exc

    raise SecIngestionError(f"Ticker '{normalized_ticker}' was not found by the SEC.")


def _archive_url(cik: int, accession_number: str, primary_document: str) -> str:
    accession_path = accession_number.replace("-", "")
    return f"{SEC_ARCHIVES_URL}/{cik}/{accession_path}/{primary_document}"


def get_latest_10k(cik: int) -> FilingMetadata:
    """Return metadata for the latest 10-K listed in SEC submissions data."""

    submissions_url = SEC_SUBMISSIONS_URL.format(cik=cik)
    with _session() as session:
        submissions = _get_json(session, submissions_url)

    try:
        recent = submissions["filings"]["recent"]
        forms = recent["form"]
        filing_index = forms.index("10-K")
        accession_number = recent["accessionNumber"][filing_index]
        filing_date = recent["filingDate"][filing_index]
        report_date = recent["reportDate"][filing_index]
        primary_document = recent["primaryDocument"][filing_index]
    except (KeyError, TypeError, ValueError, IndexError) as exc:
        if isinstance(locals().get("forms"), list) and "10-K" not in forms:
            raise SecIngestionError(f"No 10-K filing was found for CIK {cik}.") from exc
        raise SecIngestionError(
            f"SEC submissions data for CIK {cik} is malformed or incomplete."
        ) from exc

    tickers = submissions.get("tickers") or []
    ticker = str(tickers[0]).upper() if tickers else None

    return FilingMetadata(
        cik=cik,
        ticker=ticker,
        company_name=submissions.get("name"),
        form="10-K",
        filing_date=filing_date,
        report_date=report_date,
        accession_number=accession_number,
        primary_document=primary_document,
        filing_url=_archive_url(cik, accession_number, primary_document),
        submissions_url=submissions_url,
    )


def _write_metadata(path: Path, metadata: FilingMetadata) -> None:
    payload = asdict(metadata)
    payload["downloaded_at"] = datetime.now(timezone.utc).isoformat()
    payload["local_html_path"] = str(path.parent / "10k.html")
    try:
        path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    except OSError as exc:
        raise SecIngestionError(f"Could not write metadata to {path}: {exc}") from exc


def _print_summary(metadata: FilingMetadata, html_path: Path, cached: bool) -> None:
    if cached:
        print(f"Using cached filing: {html_path}")
        return

    print(f"Ticker: {metadata.ticker or 'Unknown'}")
    print(f"CIK: {metadata.cik}")
    print(f"Form: {metadata.form}")
    print(f"Report date: {metadata.report_date}")
    print(f"Filing date: {metadata.filing_date}")
    print(f"Downloading: {metadata.filing_url}")
    print(f"Saved: {html_path}")
    print(f"Metadata: {html_path.parent / 'metadata.json'}")


def download_10k(ticker: str, force: bool = False) -> Path:
    """Download the latest 10-K for a ticker and return its local HTML path."""

    normalized_ticker = ticker.strip().upper()
    cik = get_cik(normalized_ticker)
    metadata = get_latest_10k(cik)

    if not metadata.report_date or len(metadata.report_date) < 4:
        raise SecIngestionError(
            f"Latest 10-K for {normalized_ticker} has an invalid report date."
        )

    output_dir = PROJECT_ROOT / "data" / "raw" / normalized_ticker / metadata.report_date[:4]
    html_path = output_dir / "10k.html"
    metadata_path = output_dir / "metadata.json"

    try:
        output_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise SecIngestionError(f"Could not create output directory {output_dir}: {exc}") from exc

    if html_path.exists() and not force:
        if not metadata_path.exists():
            _write_metadata(metadata_path, metadata)
        _print_summary(metadata, html_path, cached=True)
        return html_path

    try:
        with _session() as session:
            response = session.get(metadata.filing_url, timeout=REQUEST_TIMEOUT_SECONDS)
            response.raise_for_status()
            html = response.content
    except requests.RequestException as exc:
        raise SecIngestionError(
            f"Failed to download filing from {metadata.filing_url}: {exc}"
        ) from exc

    if not html:
        raise SecIngestionError(f"SEC returned an empty filing from {metadata.filing_url}.")

    try:
        html_path.write_bytes(html)
    except OSError as exc:
        raise SecIngestionError(f"Could not write filing to {html_path}: {exc}") from exc

    _write_metadata(metadata_path, metadata)
    _print_summary(metadata, html_path, cached=False)
    return html_path

