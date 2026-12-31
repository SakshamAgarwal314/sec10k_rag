"""FastAPI application for the local SEC 10-K research interface."""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from sec_rag.generation import AnswerError, answer_question
from sec_rag.generation.groq_llm import DEFAULT_GROQ_MODEL, groq_configured
from sec_rag.generation.local_llm import (
    DEFAULT_GENERATION_MODEL,
    DEFAULT_MAX_NEW_TOKENS,
)
from sec_rag.retrieval import RetrievalError, SearchResult, search
from sec_rag.retrieval.embeddings import DEFAULT_MODEL


PROJECT_ROOT = Path(__file__).resolve().parents[3]
STATIC_ROOT = Path(__file__).resolve().parent / "static"
INDEX_ROOT = PROJECT_ROOT / "data" / "indexes"
BASELINE_PATH = PROJECT_ROOT / "evals" / "results" / "retrieval_hybrid.json"
GENERATION_LOCK = asyncio.Lock()


class SearchRequest(BaseModel):
    """Request body shared by semantic search and grounded answers."""

    question: str = Field(min_length=1, max_length=1_000)
    tickers: list[str] | None = None
    year: int | None = Field(default=None, ge=1900, le=9999)
    item: str | None = None
    top_k: int = Field(default=4, ge=1, le=10)


class AnswerRequest(SearchRequest):
    max_new_tokens: int = Field(default=DEFAULT_MAX_NEW_TOKENS, ge=1, le=500)


app = FastAPI(
    title="SEC 10-K Financial Research",
    description="Local semantic search and grounded answers over SEC 10-K filings.",
    version="0.1.0",
)
app.mount("/assets", StaticFiles(directory=STATIC_ROOT), name="assets")


def _source_payload(result: SearchResult) -> dict[str, Any]:
    return {
        "rank": result.rank,
        "score": result.score,
        "ticker": result.ticker,
        "company_name": result.company_name,
        "report_year": result.report_year,
        "item": result.item,
        "section_title": result.section_title,
        "chunk_id": result.chunk_id,
        "text": result.text,
        "filing_url": result.filing_url,
    }


def _available_filings() -> list[dict[str, Any]]:
    filings = []
    for metadata_path in sorted(INDEX_ROOT.glob("*/*/index_metadata.json")):
        index_dir = metadata_path.parent
        records_path = index_dir / "records.json"
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            records = json.loads(records_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(records, list) or not records:
            continue
        first = records[0]
        filings.append(
            {
                "ticker": first.get("ticker"),
                "company_name": first.get("company_name"),
                "report_year": first.get("report_year"),
                "chunk_count": len(records),
                "embedding_model": metadata.get("model"),
            }
        )
    return filings


def _baseline_summary() -> dict[str, Any] | None:
    try:
        payload = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    summary = payload.get("summary")
    return summary if isinstance(summary, dict) else None


@app.get("/", include_in_schema=False)
async def home() -> FileResponse:
    return FileResponse(STATIC_ROOT / "index.html")


@app.get("/api/health")
async def health() -> dict[str, Any]:
    filings = _available_filings()
    use_groq = groq_configured()
    return {
        "status": "ready" if filings else "needs_index",
        "local_only": not use_groq,
        "embedding_model": DEFAULT_MODEL,
        "generation_model": DEFAULT_GROQ_MODEL if use_groq else DEFAULT_GENERATION_MODEL,
        "filings": filings,
        "baseline": _baseline_summary(),
    }


@app.post("/api/search")
async def semantic_search(request: SearchRequest) -> dict[str, Any]:
    try:
        results = await run_in_threadpool(
            lambda: search(
                request.question,
                tickers=request.tickers,
                year=request.year,
                item=request.item,
                top_k=request.top_k,
            )
        )
    except RetrievalError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "question": request.question.strip(),
        "result_count": len(results),
        "results": [_source_payload(result) for result in results],
    }


@app.post("/api/ask")
async def ask(request: AnswerRequest) -> dict[str, Any]:
    try:
        async with GENERATION_LOCK:
            result = await run_in_threadpool(
                lambda: answer_question(
                    request.question,
                    tickers=request.tickers,
                    year=request.year,
                    item=request.item,
                    top_k=request.top_k,
                    max_new_tokens=request.max_new_tokens,
                )
            )
    except AnswerError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    cited_ranks = {
        int(value) for value in re.findall(r"\[(\d+)\]", result.answer)
    }
    cited_sources = [
        source for source in result.sources if source.rank in cited_ranks
    ]
    return {
        "question": result.question,
        "answer": result.answer,
        "mode": result.mode,
        "model": result.model,
        "verified": result.verified,
        "sources": [_source_payload(source) for source in cited_sources],
    }
