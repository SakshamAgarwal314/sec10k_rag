#!/usr/bin/env python3
"""Search local SEC 10-K embedding indexes."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from sec_rag.retrieval import RetrievalError, search  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Semantically search local 10-K indexes.")
    parser.add_argument("query", help="Natural-language search query")
    parser.add_argument(
        "--ticker",
        action="append",
        dest="tickers",
        help="Ticker filter; repeat for multiple companies",
    )
    parser.add_argument("--year", type=int, help="Report-year filter")
    parser.add_argument("--item", help="10-K Item filter, for example 1A or 7")
    parser.add_argument("--top-k", type=int, default=5, help="Number of results (default: 5)")
    return parser.parse_args()


def _excerpt(text: str, limit: int = 500) -> str:
    compact = re.sub(r"\s+", " ", text).strip()
    return compact if len(compact) <= limit else compact[: limit - 1].rstrip() + "…"


def main() -> int:
    args = parse_args()
    try:
        results = search(
            args.query,
            tickers=args.tickers,
            year=args.year,
            item=args.item,
            top_k=args.top_k,
        )
    except RetrievalError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    for result in results:
        print(
            f"{result.rank}. {result.ticker} {result.report_year} — "
            f"Item {result.item}: {result.section_title}"
        )
        print(f"Score: {result.score:.4f}")
        print(f"Chunk: {result.chunk_id}")
        print(f"Passage: {_excerpt(result.text)}")
        print(f"Source: {result.filing_url}")
        if result.rank != len(results):
            print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
