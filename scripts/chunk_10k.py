#!/usr/bin/env python3
"""Command-line entry point for chunking a locally parsed SEC 10-K."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from sec_rag.chunking import ChunkingError, chunk_10k  # noqa: E402
from sec_rag.chunking.text_chunker import (  # noqa: E402
    DEFAULT_CHUNK_SIZE,
    DEFAULT_OVERLAP,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create retrieval-ready chunks from a parsed SEC 10-K."
    )
    parser.add_argument("ticker", help="Stock ticker, for example AMZN or MSFT")
    parser.add_argument(
        "--year",
        type=int,
        help="Report year to chunk (defaults to the newest parsed year)",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
        help=f"Target words per chunk (default: {DEFAULT_CHUNK_SIZE})",
    )
    parser.add_argument(
        "--overlap",
        type=int,
        default=DEFAULT_OVERLAP,
        help=f"Overlapping words between chunks (default: {DEFAULT_OVERLAP})",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Chunk again even when matching output is already cached",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        chunk_10k(
            args.ticker,
            year=args.year,
            chunk_size=args.chunk_size,
            overlap=args.overlap,
            force=args.force,
        )
    except ChunkingError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

