#!/usr/bin/env python3
"""Build a local semantic-search index from 10-K chunks."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from sec_rag.retrieval import RetrievalError, build_index  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a local 10-K embedding index.")
    parser.add_argument("ticker", help="Stock ticker, for example AMZN or MSFT")
    parser.add_argument("--year", type=int, help="Report year (defaults to newest chunks)")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Replace a compatible cached index",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        build_index(args.ticker, year=args.year, force=args.force)
    except RetrievalError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
