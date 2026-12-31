"""Build and search small local NumPy indexes for SEC 10-K chunks."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .embeddings import (
    DEFAULT_MODEL,
    EMBEDDING_DIMENSIONS,
    EmbeddingError,
    embed_passages,
    embed_query,
    load_model,
)
from .keywords import bm25_scores


PROJECT_ROOT = Path(__file__).resolve().parents[3]
CHUNK_DATA_ROOT = PROJECT_ROOT / "data" / "chunks"
INDEX_DATA_ROOT = PROJECT_ROOT / "data" / "indexes"
# Standard reciprocal-rank-fusion constant; larger values flatten rank gaps.
FUSION_CONSTANT = 60
REQUIRED_RECORD_FIELDS = (
    "chunk_id",
    "chunk_index",
    "section_chunk_index",
    "ticker",
    "report_year",
    "item",
    "section_title",
    "text",
    "word_count",
    "filing_url",
)


class RetrievalError(RuntimeError):
    """Raised when a local index cannot be built or searched."""


@dataclass(frozen=True)
class SearchResult:
    rank: int
    score: float
    ticker: str
    company_name: str
    report_year: int
    item: str
    section_title: str
    chunk_id: str
    text: str
    filing_url: str


def _normalize_ticker(ticker: str) -> str:
    normalized = ticker.strip().upper()
    if not normalized or not re.fullmatch(r"[A-Z0-9.-]+", normalized):
        raise RetrievalError(f"Invalid ticker: {ticker!r}.")
    return normalized


def _normalize_item(item: str) -> str:
    normalized = item.strip().upper().removeprefix("ITEM").strip()
    if not re.fullmatch(r"\d+[A-Z]?", normalized):
        raise RetrievalError(f"Invalid Item filter: {item!r}.")
    return normalized


def _select_year(root: Path, ticker: str, year: int | None, kind: str) -> int:
    ticker_dir = root / ticker
    if year is not None:
        if year < 1900 or year > 9999:
            raise RetrievalError(f"Invalid report year: {year}.")
        if not (ticker_dir / str(year)).is_dir():
            raise RetrievalError(
                f"No local {kind} found for {ticker} report year {year}."
            )
        return year
    years = sorted(
        (
            int(path.name)
            for path in ticker_dir.glob("[0-9][0-9][0-9][0-9]")
            if path.is_dir()
        ),
        reverse=True,
    )
    if not years:
        raise RetrievalError(f"No local {kind} found for ticker {ticker}.")
    return years[0]


def _load_json(path: Path, description: str) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise RetrievalError(f"Missing {description}: {path}") from exc
    except OSError as exc:
        raise RetrievalError(f"Could not read {description} {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise RetrievalError(f"Malformed JSON in {description}: {path}") from exc


def _load_chunks(
    path: Path, ticker: str, year: int
) -> tuple[list[dict[str, Any]], str]:
    payload = _load_json(path, "chunks file")
    if not isinstance(payload, dict) or not isinstance(payload.get("chunks"), list):
        raise RetrievalError(f"Chunks file has an invalid structure: {path}")
    filing = payload.get("filing")
    chunks = payload["chunks"]
    if not isinstance(filing, dict) or not str(filing.get("company_name", "")).strip():
        raise RetrievalError(f"Chunks file is missing the company name: {path}")
    if not chunks:
        raise RetrievalError(f"Chunks file contains no chunks: {path}")

    seen_ids: set[str] = set()
    for position, record in enumerate(chunks):
        if not isinstance(record, dict):
            raise RetrievalError(f"Chunk {position} is not an object: {path}")
        missing = [field for field in REQUIRED_RECORD_FIELDS if field not in record]
        if missing:
            raise RetrievalError(f"Chunk {position} is missing: {', '.join(missing)}.")
        if record["ticker"] != ticker or record["report_year"] != year:
            raise RetrievalError(f"Chunk {position} does not match {ticker} {year}.")
        if record["chunk_index"] != position:
            raise RetrievalError(f"Chunk order is inconsistent at position {position}.")
        if not isinstance(record["text"], str) or not record["text"].strip():
            raise RetrievalError(f"Chunk {position} has empty text.")
        chunk_id = str(record["chunk_id"])
        if chunk_id in seen_ids:
            raise RetrievalError(f"Duplicate chunk ID: {chunk_id}.")
        seen_ids.add(chunk_id)

    return chunks, str(filing["company_name"]).strip()


def _fingerprint(records: list[dict[str, Any]]) -> str:
    content = [
        {"chunk_id": record["chunk_id"], "text": record["text"]}
        for record in records
    ]
    encoded = json.dumps(content, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


def _relative(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def _cache_is_compatible(index_dir: Path, fingerprint: str, count: int) -> bool:
    metadata_path = index_dir / "index_metadata.json"
    records_path = index_dir / "records.json"
    embeddings_path = index_dir / "embeddings.npy"
    if not all(path.is_file() for path in (metadata_path, records_path, embeddings_path)):
        return False
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        records = json.loads(records_path.read_text(encoding="utf-8"))
        vectors = np.load(embeddings_path, allow_pickle=False, mmap_mode="r")
        records_fingerprint = (
            _fingerprint(records) if isinstance(records, list) else None
        )
    except (KeyError, OSError, TypeError, ValueError, json.JSONDecodeError):
        return False
    return (
        metadata.get("model") == DEFAULT_MODEL
        and metadata.get("source_fingerprint") == fingerprint
        and metadata.get("vector_count") == count
        and metadata.get("dimensions") == EMBEDDING_DIMENSIONS
        and isinstance(records, list)
        and len(records) == count
        and records_fingerprint == fingerprint
        and vectors.shape == (count, EMBEDDING_DIMENSIONS)
        and vectors.dtype == np.float32
    )


def build_index(ticker: str, year: int | None = None, force: bool = False) -> Path:
    """Embed one filing's chunks locally and return its index directory."""

    normalized_ticker = _normalize_ticker(ticker)
    selected_year = _select_year(CHUNK_DATA_ROOT, normalized_ticker, year, "chunks")
    chunks_path = (
        CHUNK_DATA_ROOT / normalized_ticker / str(selected_year) / "chunks.json"
    )
    chunks, company_name = _load_chunks(chunks_path, normalized_ticker, selected_year)
    source_fingerprint = _fingerprint(chunks)
    index_dir = INDEX_DATA_ROOT / normalized_ticker / str(selected_year)

    if not force and _cache_is_compatible(index_dir, source_fingerprint, len(chunks)):
        print(f"Using cached index: {_relative(index_dir)}")
        return index_dir

    try:
        model = load_model()
        vectors = embed_passages(model, [record["text"] for record in chunks])
    except EmbeddingError as exc:
        raise RetrievalError(str(exc)) from exc

    records = [{**record, "company_name": company_name} for record in chunks]
    metadata = {
        "schema_version": 1,
        "model": DEFAULT_MODEL,
        "dimensions": EMBEDDING_DIMENSIONS,
        "vector_count": len(records),
        "source_chunks_path": _relative(chunks_path),
        "source_fingerprint": source_fingerprint,
        "built_at": datetime.now(timezone.utc).isoformat(),
    }
    try:
        index_dir.mkdir(parents=True, exist_ok=True)
        np.save(index_dir / "embeddings.npy", vectors, allow_pickle=False)
        (index_dir / "records.json").write_text(
            json.dumps(records, indent=2) + "\n", encoding="utf-8"
        )
        (index_dir / "index_metadata.json").write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
        )
    except OSError as exc:
        raise RetrievalError(f"Could not save index {index_dir}: {exc}") from exc

    print(f"Ticker: {normalized_ticker}")
    print(f"Report year: {selected_year}")
    print(f"Model: {DEFAULT_MODEL}")
    print(f"Vectors: {len(records)} x {EMBEDDING_DIMENSIONS}")
    print(f"Saved: {_relative(index_dir)}")
    return index_dir


def _discover_index_dirs(tickers: list[str] | None, year: int | None) -> list[Path]:
    if year is not None and (year < 1900 or year > 9999):
        raise RetrievalError(f"Invalid report year: {year}.")
    if tickers:
        normalized = list(dict.fromkeys(_normalize_ticker(value) for value in tickers))
        directories = []
        for ticker in normalized:
            if year is None:
                selected_year = _select_year(INDEX_DATA_ROOT, ticker, None, "index")
            else:
                selected_year = _select_year(INDEX_DATA_ROOT, ticker, year, "index")
            directories.append(INDEX_DATA_ROOT / ticker / str(selected_year))
        return directories

    pattern = f"*/{year}" if year is not None else "*/*"
    return sorted(path for path in INDEX_DATA_ROOT.glob(pattern) if path.is_dir())


def _load_index(index_dir: Path) -> tuple[np.ndarray, list[dict[str, Any]]]:
    metadata = _load_json(index_dir / "index_metadata.json", "index metadata")
    records = _load_json(index_dir / "records.json", "index records")
    if not isinstance(metadata, dict) or metadata.get("model") != DEFAULT_MODEL:
        raise RetrievalError(f"Incompatible embedding model in index: {index_dir}")
    if not isinstance(records, list):
        raise RetrievalError(f"Index records must be an array: {index_dir}")
    if metadata.get("vector_count") != len(records):
        raise RetrievalError(
            f"Vector count does not match records in index: {index_dir}"
        )
    if metadata.get("dimensions") != EMBEDDING_DIMENSIONS:
        raise RetrievalError(f"Unexpected embedding dimensions in index: {index_dir}")
    try:
        records_fingerprint = _fingerprint(records)
    except (KeyError, TypeError) as exc:
        raise RetrievalError(f"Malformed records in index: {index_dir}") from exc
    if metadata.get("source_fingerprint") != records_fingerprint:
        raise RetrievalError(f"Index records do not match its fingerprint: {index_dir}")
    try:
        vectors = np.load(index_dir / "embeddings.npy", allow_pickle=False)
    except (OSError, ValueError) as exc:
        raise RetrievalError(f"Could not load vectors from {index_dir}: {exc}") from exc
    expected = (len(records), EMBEDDING_DIMENSIONS)
    if vectors.shape != expected or vectors.dtype != np.float32:
        raise RetrievalError(
            f"Invalid vector matrix in {index_dir}; expected float32 {expected}."
        )
    if not np.isfinite(vectors).all():
        raise RetrievalError(f"Index contains non-finite vectors: {index_dir}")
    if not np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-4):
        raise RetrievalError(f"Index contains vectors that are not normalized: {index_dir}")
    return vectors, records


def _fused_order(similarities: list[float], keyword_scores: list[float]) -> list[int]:
    """Rank passages by combining their meaning-based and keyword ranks."""

    fused = [0.0] * len(similarities)
    for scores in (similarities, keyword_scores):
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        for rank, index in enumerate(order, start=1):
            if scores is similarities or scores[index] > 0:
                fused[index] += 1 / (FUSION_CONSTANT + rank)
    return sorted(range(len(fused)), key=lambda i: fused[i], reverse=True)


def search(
    query: str,
    tickers: list[str] | None = None,
    year: int | None = None,
    item: str | None = None,
    top_k: int = 5,
) -> list[SearchResult]:
    """Rank passages by meaning and exact words combined.

    Each result's score is its embedding similarity, so scores may not be in
    descending order.
    """

    cleaned_query = query.strip()
    if not cleaned_query:
        raise RetrievalError("Search query cannot be empty.")
    if top_k <= 0:
        raise RetrievalError("top-k must be greater than zero.")
    normalized_item = _normalize_item(item) if item is not None else None
    index_dirs = _discover_index_dirs(tickers, year)
    if not index_dirs:
        raise RetrievalError("No local indexes match the requested filters.")

    candidates: list[tuple[np.ndarray, dict[str, Any]]] = []
    for index_dir in index_dirs:
        vectors, records = _load_index(index_dir)
        for position, record in enumerate(records):
            record_item = str(record.get("item", "")).upper()
            if normalized_item is None or record_item == normalized_item:
                candidates.append((vectors[position], record))
    if not candidates:
        raise RetrievalError("No indexed chunks match the requested Item filter.")

    try:
        query_vector = embed_query(load_model(), cleaned_query)
    except EmbeddingError as exc:
        raise RetrievalError(str(exc)) from exc

    similarities = [float(np.dot(vector, query_vector)) for vector, _ in candidates]
    keyword_scores = bm25_scores(
        cleaned_query, [str(record["text"]) for _, record in candidates]
    )
    scored = [
        (similarities[index], candidates[index][1])
        for index in _fused_order(similarities, keyword_scores)[:top_k]
    ]
    return [
        SearchResult(
            rank=rank,
            score=score,
            ticker=str(record["ticker"]),
            company_name=str(record["company_name"]),
            report_year=int(record["report_year"]),
            item=str(record["item"]),
            section_title=str(record["section_title"]),
            chunk_id=str(record["chunk_id"]),
            text=str(record["text"]),
            filing_url=str(record["filing_url"]),
        )
        for rank, (score, record) in enumerate(scored, start=1)
    ]
