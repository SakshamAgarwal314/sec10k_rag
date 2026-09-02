#!/usr/bin/env python3
"""Command-line entry point for parsing a locally cached SEC 10-K."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from sec_rag.parsing import SecParsingError, parse_10k  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract useful sections from a locally cached SEC 10-K."
    )
    parser.add_argument("ticker", help="Stock ticker, for example AMZN or MSFT")
    parser.add_argument(
        "--year",
        type=int,
        help="Report year to parse (defaults to the newest local year)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Parse again even when processed output is already cached",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        parse_10k(args.ticker, year=args.year, force=args.force)
    except SecParsingError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

